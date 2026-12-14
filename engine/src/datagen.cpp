#include "datagen.hpp"
#include "movegen.hpp"
#include "search.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

namespace nnue_chess {

namespace {

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct PendingSample {
    BulletChessBoard board;
    Color stm = WHITE;
};

}  // namespace

BulletChessBoard pack_bullet_board(const Position& pos, int16_t stm_score, uint8_t stm_result) {
    BulletChessBoard out{};
    const Color stm = pos.side_to_move();
    const bool flip = (stm == BLACK);

    uint8_t nib_at_sq[64]{};
    uint64_t occ = 0;
    Bitboard all = pos.pieces();
    while (all) {
        Square orig_sq = pop_lsb(all);
        Piece p = pos.piece_on(orig_sq);
        int s = flip ? (static_cast<int>(orig_sq) ^ 56) : static_cast<int>(orig_sq);
        uint8_t col_bit = (piece_color(p) == stm) ? 0U : 8U;
        uint8_t pt = static_cast<uint8_t>(piece_type(p));
        occ |= (1ULL << s);
        nib_at_sq[s] = static_cast<uint8_t>(col_bit | pt);
    }

    out.occ = occ;
    int idx = 0;
    uint64_t occ_iter = occ;
    while (occ_iter && idx < 32) {
        Square sq = pop_lsb(occ_iter);
        uint8_t pc = nib_at_sq[static_cast<int>(sq)];
        out.pcs[idx / 2] |= static_cast<uint8_t>(pc << (4 * (idx & 1)));
        ++idx;
    }

    Square wk = pos.king_sq(WHITE);
    Square bk = pos.king_sq(BLACK);
    out.ksq = static_cast<uint8_t>(flip ? (static_cast<int>(bk) ^ 56) : static_cast<int>(wk));
    out.opp_ksq = static_cast<uint8_t>(flip ? static_cast<int>(wk) : (static_cast<int>(bk) ^ 56));
    out.score = stm_score;
    out.result = stm_result;
    return out;
}

DatagenSummary run_selfplay_datagen(const NNUENetwork& net, const DatagenConfig& cfg,
                                    std::ostream& out) {
    DatagenSummary summary{};
    if (cfg.out_path.empty()) return summary;

    std::ofstream ofs(cfg.out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return summary;

    const int n_threads = std::max(1, cfg.threads);
    const uint64_t target_pos = std::max<uint64_t>(1, cfg.target_positions);
    const uint64_t nodes_lim = std::max<uint64_t>(200, cfg.nodes_per_move);
    const int base_rand_plies = std::clamp(cfg.random_plies, 2, 16);

    std::atomic<uint64_t> total_pos{0};
    std::atomic<uint64_t> total_games{0};
    std::atomic<uint64_t> w_wins{0};
    std::atomic<uint64_t> draws{0};
    std::atomic<uint64_t> b_wins{0};
    std::atomic<bool> stop{false};
    std::mutex io_mtx;
    auto t0 = std::chrono::steady_clock::now();

    auto worker_fn = [&](int tid) {
        uint64_t rng = cfg.seed ^ (static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL);
        Searcher searcher;
        searcher.set_hash_mb(static_cast<size_t>(std::max(1, cfg.hash_mb)));
        searcher.set_threads(1);

        std::vector<PendingSample> game_buf;
        game_buf.reserve(256);

        while (!stop.load(std::memory_order_relaxed)) {
            if (cfg.max_games > 0 && total_games.load(std::memory_order_relaxed) >= cfg.max_games) {
                stop.store(true, std::memory_order_relaxed);
                break;
            }
            if (total_pos.load(std::memory_order_relaxed) >= target_pos) {
                stop.store(true, std::memory_order_relaxed);
                break;
            }

            Position pos;
            pos.set_fen(Position::STARTPOS_FEN);
            searcher.clear_tt();
            game_buf.clear();

            // 1. Randomized 8 or 9-ply opening with quick opening sanity filter (|score| <= 350 cp)
            int rand_plies = base_rand_plies + static_cast<int>(splitmix64(rng) & 1ULL);
            bool valid_opening = true;
            for (int p = 0; p < rand_plies; ++p) {
                Move legal[MAX_MOVES];
                int n = generate_legal(pos, legal, false);
                if (n == 0 || pos.is_draw(0)) {
                    valid_opening = false;
                    break;
                }
                Move m = legal[splitmix64(rng) % static_cast<uint64_t>(n)];
                pos.make_move(m);
            }
            if (!valid_opening) continue;

            {
                Move legal[MAX_MOVES];
                if (generate_legal(pos, legal, false) == 0 || pos.is_draw(0)) continue;
                SearchLimits open_lim;
                open_lim.max_nodes = 1200;
                open_lim.max_depth = 8;
                auto ores = searcher.search(pos, net, open_lim, false);
                if (ores.best_move == MOVE_NONE || std::abs(ores.score) > 350) continue;
            }

            // 2. Self-play game loop with clean filtering and adjudication
            int white_outcome = 1;  // 2 = White win, 1 = draw, 0 = Black win
            int win_streak = 0;
            int loss_streak = 0;
            int draw_streak = 0;

            for (int ply = rand_plies; ply < 320; ++ply) {
                if (pos.is_repetition(0) || pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
                    white_outcome = 1;
                    break;
                }
                Move legal[MAX_MOVES];
                int n = generate_legal(pos, legal, false);
                if (n == 0) {
                    if (pos.in_check()) {
                        white_outcome = (pos.side_to_move() == WHITE) ? 0 : 2;
                    } else {
                        white_outcome = 1;
                    }
                    break;
                }

                SearchLimits lim;
                lim.max_nodes = nodes_lim;
                lim.max_depth = 20;
                auto res = searcher.search(pos, net, lim, false);
                Move bm = res.best_move;
                if (bm == MOVE_NONE) bm = legal[0];
                int stm_score = res.score;
                int white_score = (pos.side_to_move() == WHITE) ? stm_score : -stm_score;

                // Record clean quiet non-check non-extreme positions (cap |score| <= 2000 for sharp RL signal)
                bool quiet_best = !is_capture(bm) && !is_promotion(bm) && !is_ep(bm);
                if (!pos.in_check() && quiet_best && std::abs(stm_score) <= 2000 &&
                    popcount(pos.pieces()) >= 5) {
                    PendingSample ps;
                    ps.stm = pos.side_to_move();
                    ps.board = pack_bullet_board(pos, static_cast<int16_t>(stm_score), 1);
                    game_buf.push_back(ps);
                }

                // Adjudication
                if (white_score >= 1600) {
                    ++win_streak;
                    loss_streak = 0;
                    draw_streak = 0;
                } else if (white_score <= -1600) {
                    ++loss_streak;
                    win_streak = 0;
                    draw_streak = 0;
                } else if (ply >= 55 && std::abs(white_score) <= 12) {
                    ++draw_streak;
                    win_streak = 0;
                    loss_streak = 0;
                } else {
                    win_streak = 0;
                    loss_streak = 0;
                    draw_streak = 0;
                }

                if (win_streak >= 5) {
                    white_outcome = 2;
                    break;
                }
                if (loss_streak >= 5) {
                    white_outcome = 0;
                    break;
                }
                if (draw_streak >= 8) {
                    white_outcome = 1;
                    break;
                }

                pos.make_move(bm);
            }

            if (game_buf.empty()) continue;

            // Stamp STM-relative WDL outcome onto every recorded position from this game
            std::vector<BulletChessBoard> out_recs;
            out_recs.reserve(game_buf.size());
            for (auto& ps : game_buf) {
                uint8_t stm_res = (ps.stm == WHITE)
                                      ? static_cast<uint8_t>(white_outcome)
                                      : static_cast<uint8_t>(2 - white_outcome);
                ps.board.result = stm_res;
                out_recs.push_back(ps.board);
            }

            uint64_t cur_games = 0;
            uint64_t cur_pos = 0;
            {
                std::lock_guard<std::mutex> lock(io_mtx);
                if (stop.load(std::memory_order_relaxed)) break;
                uint64_t already = total_pos.load(std::memory_order_relaxed);
                uint64_t remain = (already < target_pos) ? (target_pos - already) : 0ULL;
                if (remain == 0) {
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
                size_t to_write = std::min<size_t>(out_recs.size(), static_cast<size_t>(remain));
                ofs.write(reinterpret_cast<const char*>(out_recs.data()),
                          static_cast<std::streamsize>(to_write * sizeof(BulletChessBoard)));
                cur_pos = total_pos.fetch_add(to_write, std::memory_order_relaxed) + to_write;
                cur_games = total_games.fetch_add(1, std::memory_order_relaxed) + 1;
                if (white_outcome == 2) w_wins.fetch_add(1, std::memory_order_relaxed);
                else if (white_outcome == 0) b_wins.fetch_add(1, std::memory_order_relaxed);
                else draws.fetch_add(1, std::memory_order_relaxed);

                if (cur_pos >= target_pos || (cfg.max_games > 0 && cur_games >= cfg.max_games)) {
                    stop.store(true, std::memory_order_relaxed);
                }
                if ((cur_games % 250ULL) == 0ULL || stop.load(std::memory_order_relaxed)) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    double pps = sec > 0.001 ? static_cast<double>(cur_pos) / sec : 0.0;
                    out << "info string datagen games " << cur_games
                        << " positions " << cur_pos << "/" << target_pos
                        << " pos_per_sec " << static_cast<uint64_t>(pps)
                        << " W/D/B " << w_wins.load() << "/" << draws.load() << "/" << b_wins.load()
                        << "\n" << std::flush;
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back(worker_fn, t);
    }
    for (auto& th : threads) th.join();

    ofs.flush();
    summary.games = total_games.load();
    summary.positions = total_pos.load();
    summary.white_wins = w_wins.load();
    summary.draws = draws.load();
    summary.black_wins = b_wins.load();
    summary.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return summary;
}

}  // namespace nnue_chess
