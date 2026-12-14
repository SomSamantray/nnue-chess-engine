#include "search.hpp"
#include "movegen.hpp"
#include "movepicker.hpp"
#include "syzygy.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <thread>

namespace nnue_chess {

namespace {

constexpr std::array<int, 7> PIECE_ORDER_VAL = {100, 320, 330, 500, 900, 20000, 0};
constexpr std::array<int, 7> SEE_VAL = {100, 320, 330, 500, 900, 20000, 0};
constexpr int HIST_MAX = 16384;
constexpr int CORR_MAX = 16384;
constexpr int CORR_SCALE = 128;

inline int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline int score_to_tt(int score, int ply) {
    if (score >= TB_WIN_IN_MAX_PLY) return score + ply;
    if (score <= -TB_WIN_IN_MAX_PLY) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score >= TB_WIN_IN_MAX_PLY) return score - ply;
    if (score <= -TB_WIN_IN_MAX_PLY) return score + ply;
    return score;
}

inline void update_gravity(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -HIST_MAX, HIST_MAX);
    int cur = static_cast<int>(entry);
    int next = cur + clamped - (cur * std::abs(clamped)) / HIST_MAX;
    entry = static_cast<int16_t>(std::clamp(next, -HIST_MAX, HIST_MAX));
}

inline size_t cont_hist_idx(Piece prev_piece, Square prev_to, Piece cur_piece, Square cur_to) {
    size_t p1 = static_cast<size_t>(prev_piece) * 64ULL + static_cast<size_t>(prev_to);
    size_t p2 = static_cast<size_t>(cur_piece) * 64ULL + static_cast<size_t>(cur_to);
    return p1 * (12ULL * 64ULL) + p2;
}

}  // namespace

SearchWorker::SearchWorker(int tid)
    : thread_id(tid),
      cont_history(12ULL * 64ULL * 12ULL * 64ULL, 0),
      corrhist(2ULL * CORRHIST_SIZE, 0),
      non_pawn_corrhist(4ULL * CORRHIST_SIZE, 0),
      minor_corrhist(2ULL * CORRHIST_SIZE, 0),
      major_corrhist(2ULL * CORRHIST_SIZE, 0),
      pv_table(static_cast<size_t>(MAX_PLY) * static_cast<size_t>(MAX_PLY), MOVE_NONE) {}

void SearchWorker::clear_heuristics() {
    for (auto& k : killers) k = {MOVE_NONE, MOVE_NONE};
    for (auto& row : countermove) row.fill(MOVE_NONE);
    for (auto& side : history) {
        for (auto& row : side) row.fill(0);
    }
    for (auto& p : cap_history) {
        for (auto& sq : p) sq.fill(0);
    }
    std::fill(cont_history.begin(), cont_history.end(), 0);
    std::fill(corrhist.begin(), corrhist.end(), 0);
    std::fill(non_pawn_corrhist.begin(), non_pawn_corrhist.end(), 0);
    std::fill(minor_corrhist.begin(), minor_corrhist.end(), 0);
    std::fill(major_corrhist.begin(), major_corrhist.end(), 0);
    for (auto& s : cont_corrhist) {
        for (auto& p : s) p.fill(0);
    }
    for (auto& s : cont2_corrhist) {
        for (auto& p : s) p.fill(0);
    }
    for (auto& row : root_nodes) row.fill(0);
    std::fill(pv_table.begin(), pv_table.end(), MOVE_NONE);
    pv_len.fill(0);
}

void SearchWorker::prepare_for_search() {
    local_nodes = 0;
    nodes.store(0, std::memory_order_relaxed);
    local_tb_hits = 0;
    tb_hits.store(0, std::memory_order_relaxed);
    time_up = false;
    for (auto& e : ss) e = SearchStackEntry{};
    for (auto& k : killers) k = {MOVE_NONE, MOVE_NONE};
    for (auto& side : history) {
        for (auto& row : side) {
            for (int16_t& v : row) v = static_cast<int16_t>(v / 2);
        }
    }
    pv_len.fill(0);
}

Searcher::Searcher() : tt_(64) {
    workers_.push_back(std::make_unique<SearchWorker>(0));
    init_lmr_table();
}

void Searcher::set_threads(int n) {
    num_threads_ = std::clamp(n, 1, MAX_THREADS);
    while (static_cast<int>(workers_.size()) < num_threads_) {
        int tid = static_cast<int>(workers_.size());
        workers_.push_back(std::make_unique<SearchWorker>(tid));
    }
    if (static_cast<int>(workers_.size()) > num_threads_) {
        workers_.resize(static_cast<size_t>(num_threads_));
    }
}

void Searcher::clear_tt() {
    tt_.clear();
    for (auto& w : workers_) {
        w->clear_heuristics();
    }
}

void Searcher::prepare_go(bool ponder) {
    start_time_ns_.store(steady_now_ns(), std::memory_order_release);
    pondering_.store(ponder, std::memory_order_release);
    stop_flag_.store(false, std::memory_order_release);
}

void Searcher::ponderhit() {
    start_time_ns_.store(steady_now_ns(), std::memory_order_release);
    pondering_.store(false, std::memory_order_release);
}

int64_t Searcher::elapsed_ms() const {
    int64_t delta_ns = steady_now_ns() - start_time_ns_.load(std::memory_order_acquire);
    return std::max<int64_t>(0, delta_ns / 1000000LL);
}

void Searcher::init_lmr_table() {
    double base = static_cast<double>(params_.lmr_base) / 100.0;
    double div = std::max(0.5, static_cast<double>(params_.lmr_div) / 100.0);
    for (int d = 0; d < MAX_PLY; ++d) {
        for (int m = 0; m < MAX_MOVES; ++m) {
            if (d == 0 || m == 0) {
                lmr_table_[d][m] = 0;
            } else {
                double plies = base + std::log(d) * std::log(m) / div;
                lmr_table_[d][m] = std::max(0, static_cast<int>(plies * 1024.0));
            }
        }
    }
}

bool Searcher::see_ge(const Position& pos, Move m, int threshold) {
    MoveFlag flag = move_flag(m);
    if (flag == FLAG_KCASTLE || flag == FLAG_QCASTLE) {
        return 0 >= threshold;
    }

    Square from = move_from(m);
    Square to = move_to(m);
    Piece moving = pos.piece_on(from);
    if (moving >= NO_PIECE) return false;

    PieceType next_victim = is_promotion(m) ? promo_piece_type(m) : piece_type(moving);

    int balance = 0;
    if (flag == FLAG_EP) {
        balance = SEE_VAL[PAWN];
    } else if (is_capture(m)) {
        Piece cap = pos.piece_on(to);
        balance = (cap < NO_PIECE) ? SEE_VAL[piece_type(cap)] : 0;
    }
    if (is_promotion(m)) {
        balance += SEE_VAL[next_victim] - SEE_VAL[PAWN];
    }

    balance -= threshold;
    if (balance < 0) return false;

    balance -= SEE_VAL[next_victim];
    if (balance >= 0) return true;

    Bitboard occ = (pos.pieces() ^ sq_bb(from)) | sq_bb(to);
    if (flag == FLAG_EP) {
        Square cap_sq = static_cast<Square>(pos.side_to_move() == WHITE ? to - 8 : to + 8);
        occ ^= sq_bb(cap_sq);
    }

    Bitboard diag = pos.pieces(BISHOP) | pos.pieces(QUEEN);
    Bitboard ortho = pos.pieces(ROOK) | pos.pieces(QUEEN);
    Bitboard attackers = pos.attackers_to(to, occ) & occ;

    Color stm = ~pos.side_to_move();
    int res = 1;  // 1 means side that made move `m` currently meets threshold

    while (true) {
        Bitboard stm_attackers = attackers & pos.pieces(stm);
        if (!stm_attackers) break;

        PieceType pt = PAWN;
        Bitboard bb = 0;
        for (int pti = 0; pti < 6; ++pti) {
            pt = static_cast<PieceType>(pti);
            bb = stm_attackers & pos.pieces(pt);
            if (bb) break;
        }
        if (!bb) break;

        res ^= 1;
        balance = -balance - 1 - SEE_VAL[pt];

        if (balance >= 0) {
            // If capturing with king while opponent still attacks `to`, capture is illegal.
            if (pt == KING && (attackers & pos.pieces(~stm))) {
                res ^= 1;
            }
            break;
        }

        Square sq = lsb(bb);
        occ ^= sq_bb(sq);
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) {
            attackers |= bb::bishop_attacks(to, occ) & diag;
        }
        if (pt == ROOK || pt == QUEEN) {
            attackers |= bb::rook_attacks(to, occ) & ortho;
        }
        attackers &= occ;
        stm = ~stm;
    }

    return res != 0;
}

uint64_t Searcher::total_nodes() const {
    uint64_t sum = 0;
    for (const auto& w : workers_) {
        sum += w->nodes.load(std::memory_order_relaxed);
    }
    return sum;
}

uint64_t Searcher::total_tb_hits() const {
    uint64_t sum = 0;
    for (const auto& w : workers_) {
        sum += w->tb_hits.load(std::memory_order_relaxed);
    }
    return sum;
}

void Searcher::check_limits(SearchWorker& w) {
    w.nodes.store(w.local_nodes, std::memory_order_relaxed);
    w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
    if (stop_flag_.load(std::memory_order_relaxed)) {
        w.time_up = true;
        return;
    }
    if (pondering_.load(std::memory_order_acquire)) {
        return;
    }
    if (w.thread_id == 0) {
        if (max_nodes_ > 0) {
            uint64_t cur = (num_threads_ == 1) ? w.local_nodes : total_nodes();
            if (cur >= max_nodes_) {
                w.time_up = true;
                stop_flag_.store(true, std::memory_order_relaxed);
                return;
            }
        }
        if (hard_limit_ms_ > 0 && elapsed_ms() >= hard_limit_ms_) {
            w.time_up = true;
            stop_flag_.store(true, std::memory_order_relaxed);
        }
    }
}

int Searcher::quiet_history_score(const SearchWorker& w, Color us, Piece moved_piece, Move m, int ply) const {
    Square from = move_from(m);
    Square to = move_to(m);
    int h = w.history[static_cast<uint8_t>(us)][from][to];
    if (moved_piece < NO_PIECE) {
        if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE && w.ss[ply - 1].move != MOVE_NONE) {
            h += (static_cast<int>(w.cont_history[cont_hist_idx(w.ss[ply - 1].moved_piece,
                                                                move_to(w.ss[ply - 1].move),
                                                                moved_piece, to)]) *
                  params_.cont1_hist_weight) /
                 128;
        }
        if (ply >= 2 && w.ss[ply - 2].moved_piece < NO_PIECE && w.ss[ply - 2].move != MOVE_NONE) {
            h += (static_cast<int>(w.cont_history[cont_hist_idx(w.ss[ply - 2].moved_piece,
                                                                move_to(w.ss[ply - 2].move),
                                                                moved_piece, to)]) *
                  params_.cont2_hist_weight) /
                 128;
        }
        if (ply >= 4 && w.ss[ply - 4].moved_piece < NO_PIECE && w.ss[ply - 4].move != MOVE_NONE) {
            h += (static_cast<int>(w.cont_history[cont_hist_idx(w.ss[ply - 4].moved_piece,
                                                                move_to(w.ss[ply - 4].move),
                                                                moved_piece, to)]) *
                  params_.cont4_hist_weight) /
                 128;
        }
    }
    return h;
}

void Searcher::update_quiet_histories(SearchWorker& w, Color us, Piece moved_piece, Move m, int ply,
                                      int bonus) {
    Square from = move_from(m);
    Square to = move_to(m);
    update_gravity(w.history[static_cast<uint8_t>(us)][from][to], bonus);
    if (moved_piece < NO_PIECE) {
        if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE && w.ss[ply - 1].move != MOVE_NONE) {
            update_gravity(w.cont_history[cont_hist_idx(w.ss[ply - 1].moved_piece,
                                                        move_to(w.ss[ply - 1].move),
                                                        moved_piece, to)],
                           bonus);
        }
        if (ply >= 2 && w.ss[ply - 2].moved_piece < NO_PIECE && w.ss[ply - 2].move != MOVE_NONE) {
            update_gravity(w.cont_history[cont_hist_idx(w.ss[ply - 2].moved_piece,
                                                        move_to(w.ss[ply - 2].move),
                                                        moved_piece, to)],
                           bonus);
        }
        if (ply >= 4 && w.ss[ply - 4].moved_piece < NO_PIECE && w.ss[ply - 4].move != MOVE_NONE) {
            update_gravity(w.cont_history[cont_hist_idx(w.ss[ply - 4].moved_piece,
                                                        move_to(w.ss[ply - 4].move),
                                                        moved_piece, to)],
                           bonus / 2);
        }
    }
}

void Searcher::update_capture_history(SearchWorker& w, Piece moved_piece, Square to,
                                      PieceType captured_pt, int bonus) {
    if (moved_piece < NO_PIECE && static_cast<int>(captured_pt) < 6) {
        update_gravity(w.cap_history[static_cast<uint8_t>(moved_piece)][to][static_cast<uint8_t>(captured_pt)],
                       bonus);
    }
}

int Searcher::apply_corrhist(const SearchWorker& w, const Position& pos, int raw_eval, int ply) const {
    if (std::abs(raw_eval) >= MATE_IN_MAX_PLY) return raw_eval;
    size_t stm = static_cast<size_t>(pos.side_to_move());
    size_t p_idx = stm * CORRHIST_SIZE + (pos.pawn_hash() & CORRHIST_MASK);
    size_t npw_idx = (stm * 2ULL + 0ULL) * CORRHIST_SIZE + (pos.non_pawn_hash(WHITE) & CORRHIST_MASK);
    size_t npb_idx = (stm * 2ULL + 1ULL) * CORRHIST_SIZE + (pos.non_pawn_hash(BLACK) & CORRHIST_MASK);
    size_t min_idx = stm * CORRHIST_SIZE + (pos.minor_hash() & CORRHIST_MASK);
    size_t maj_idx = stm * CORRHIST_SIZE + (pos.major_hash() & CORRHIST_MASK);

    int total = params_.pawn_corr_weight * static_cast<int>(w.corrhist[p_idx]) +
                params_.nonpawn_corr_weight * static_cast<int>(w.non_pawn_corrhist[npw_idx]) +
                params_.nonpawn_corr_weight * static_cast<int>(w.non_pawn_corrhist[npb_idx]) +
                params_.minor_corr_weight * static_cast<int>(w.minor_corrhist[min_idx]) +
                params_.major_corr_weight * static_cast<int>(w.major_corrhist[maj_idx]);
    if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE && w.ss[ply - 1].move != MOVE_NONE) {
        total += params_.cont1_corr_weight * static_cast<int>(
                                                 w.cont_corrhist[stm][static_cast<uint8_t>(w.ss[ply - 1].moved_piece)]
                                                                [move_to(w.ss[ply - 1].move)]);
    }
    if (ply >= 2 && w.ss[ply - 2].moved_piece < NO_PIECE && w.ss[ply - 2].move != MOVE_NONE) {
        total += params_.cont2_corr_weight * static_cast<int>(
                                                 w.cont2_corrhist[stm][static_cast<uint8_t>(w.ss[ply - 2].moved_piece)]
                                                                 [move_to(w.ss[ply - 2].move)]);
    }
    int corr = (total * params_.corrhist_weight) / (CORR_SCALE * 100 * 128);
    return std::clamp(raw_eval + corr, -MATE_IN_MAX_PLY + 1, MATE_IN_MAX_PLY - 1);
}

void Searcher::update_corrhist(SearchWorker& w, const Position& pos, int diff, int depth, int ply) {
    int weight = std::min(depth * depth + 2 * depth + 1, params_.corr_update_max);
    int scaled_diff = std::clamp(diff * CORR_SCALE, -CORR_MAX, CORR_MAX);
    auto update_entry = [&](int16_t& entry) {
        int cur = static_cast<int>(entry);
        int next = (cur * (256 - weight) + scaled_diff * weight) / 256;
        entry = static_cast<int16_t>(std::clamp(next, -CORR_MAX, CORR_MAX));
    };

    size_t stm = static_cast<size_t>(pos.side_to_move());
    update_entry(w.corrhist[stm * CORRHIST_SIZE + (pos.pawn_hash() & CORRHIST_MASK)]);
    update_entry(w.non_pawn_corrhist[(stm * 2ULL + 0ULL) * CORRHIST_SIZE +
                                     (pos.non_pawn_hash(WHITE) & CORRHIST_MASK)]);
    update_entry(w.non_pawn_corrhist[(stm * 2ULL + 1ULL) * CORRHIST_SIZE +
                                     (pos.non_pawn_hash(BLACK) & CORRHIST_MASK)]);
    update_entry(w.minor_corrhist[stm * CORRHIST_SIZE + (pos.minor_hash() & CORRHIST_MASK)]);
    update_entry(w.major_corrhist[stm * CORRHIST_SIZE + (pos.major_hash() & CORRHIST_MASK)]);
    if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE && w.ss[ply - 1].move != MOVE_NONE) {
        update_entry(w.cont_corrhist[stm][static_cast<uint8_t>(w.ss[ply - 1].moved_piece)]
                                    [move_to(w.ss[ply - 1].move)]);
    }
    if (ply >= 2 && w.ss[ply - 2].moved_piece < NO_PIECE && w.ss[ply - 2].move != MOVE_NONE) {
        update_entry(w.cont2_corrhist[stm][static_cast<uint8_t>(w.ss[ply - 2].moved_piece)]
                                     [move_to(w.ss[ply - 2].move)]);
    }
}

int Searcher::score_capture(const SearchWorker& w, const Position& pos, Move m) const {
    Piece moved = pos.piece_on(move_from(m));
    int score = 0;
    if (is_capture(m)) {
        PieceType attacker = (moved < NO_PIECE) ? piece_type(moved) : PAWN;
        PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
        int mvv = PIECE_ORDER_VAL[victim] * 10 - PIECE_ORDER_VAL[attacker];
        int ch = (moved < NO_PIECE && static_cast<int>(victim) < 6)
                     ? static_cast<int>(w.cap_history[static_cast<uint8_t>(moved)][move_to(m)]
                                                     [static_cast<uint8_t>(victim)])
                     : 0;
        score += mvv + ch / std::max(1, params_.caphist_div);
    }
    if (is_promotion(m)) {
        score += 50000 + PIECE_ORDER_VAL[promo_piece_type(m)];
    }
    return score;
}

int Searcher::qsearch(SearchWorker& w, Position& pos, const NNUENetwork& net, int ply, int alpha, int beta) {
    if (ply < MAX_PLY) w.pv_len[ply] = 0;
    if ((w.local_nodes & 1023ULL) == 0) check_limits(w);
    if (w.time_up) return 0;

    ++w.local_nodes;

    if (pos.is_insufficient_material()) {
        return 0;
    }
    if (pos.is_repetition(ply)) {
        return draw_score(pos.side_to_move());
    }

    bool is_pv = (beta - alpha) > 1;
    bool in_chk = pos.in_check();
    if (ply >= MAX_PLY - 1) {
        return apply_corrhist(w, pos, evaluate(pos, net, w.nnue_stack), ply);
    }

    int orig_alpha = alpha;
    Move tt_move = MOVE_NONE;
    TTEntry tte;
    bool tt_hit = tt_.probe(pos.hash(), tte);
    bool tt_pv = is_pv || (tt_hit && tte.tt_pv);
    if (tt_hit) {
        tt_move = tte.move;
        if (!is_pv) {
            int tt_score = score_from_tt(tte.score, ply);
            if (tte.bound == BOUND_EXACT) return tt_score;
            if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
            if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    int raw_eval = TT_EVAL_NONE;
    int stand_pat = -INF_SCORE;
    if (!in_chk) {
        if (pos.is_fifty_move_draw()) return draw_score(pos.side_to_move());
        raw_eval = (tt_hit && tte.raw_eval != TT_EVAL_NONE)
                       ? static_cast<int>(tte.raw_eval)
                       : evaluate(pos, net, w.nnue_stack);
        stand_pat = apply_corrhist(w, pos, raw_eval, ply);
        if (stand_pat >= beta) return stand_pat;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    int best_score = in_chk ? -INF_SCORE : stand_pat;
    Move best_move = MOVE_NONE;

    Color us = pos.side_to_move();
    Move k1 = (ply < MAX_PLY) ? w.killers[ply][0] : MOVE_NONE;
    Move k2 = (ply < MAX_PLY) ? w.killers[ply][1] : MOVE_NONE;
    Move cm = MOVE_NONE;
    if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE && w.ss[ply - 1].move != MOVE_NONE) {
        cm = w.countermove[static_cast<uint8_t>(w.ss[ply - 1].moved_piece)][move_to(w.ss[ply - 1].move)];
    }

    MovePicker picker(
        pos, w.main_mp_scratch[ply], tt_move, k1, k2, cm,
        [&](Move m) { return score_capture(w, pos, m); },
        [&](Move m) { return quiet_history_score(w, us, pos.piece_on(move_from(m)), m, ply); },
        [&](Move m) {
            Piece moved = pos.piece_on(move_from(m));
            PieceType attacker = (moved < NO_PIECE) ? piece_type(moved) : PAWN;
            PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            return (PIECE_ORDER_VAL[victim] >= PIECE_ORDER_VAL[attacker]) || see_ge(pos, m, 0);
        },
        !in_chk);

    DirtyList dirty;
    int legal_moves = 0;
    Move m = MOVE_NONE;
    while ((m = picker.next()) != MOVE_NONE) {
        bool delta_prune_candidate = false;
        bool see_prune_candidate = false;
        if (!in_chk && !is_promotion(m)) {
            PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            delta_prune_candidate =
                (stand_pat + PIECE_ORDER_VAL[victim] + params_.delta_margin < alpha);
            see_prune_candidate = picker.last_was_bad_capture() ||
                                  (m == tt_move && !see_ge(pos, m, 0));
        }

        Piece moved_piece = pos.piece_on(move_from(m));
        pos.make_move(m, net.is_loaded() ? &dirty : nullptr);
        if (pos.in_check(us)) {
            pos.unmake_move();
            continue;
        }
        ++legal_moves;
        if (in_chk && pos.is_fifty_move_draw()) {
            pos.unmake_move();
            return draw_score(us);
        }
        // Never delta-prune or SEE-prune captures that deliver check.
        if ((delta_prune_candidate || see_prune_candidate) && !pos.in_check()) {
            pos.unmake_move();
            continue;
        }
        tt_.prefetch(pos.hash());
        if (net.is_loaded()) w.nnue_stack.push_apply(net, pos, dirty);

        w.ss[ply].move = m;
        w.ss[ply].moved_piece = moved_piece;

        int score = -qsearch(w, pos, net, ply + 1, -beta, -alpha);

        if (net.is_loaded()) w.nnue_stack.pop();
        pos.unmake_move();

        if (w.time_up) return 0;
        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (in_chk && legal_moves == 0) {
        return -MATE_SCORE + ply;
    }

    if (!w.time_up) {
        TTBound bound = BOUND_UPPER;
        if (best_score >= beta) bound = BOUND_LOWER;
        else if (best_score > orig_alpha) bound = BOUND_EXACT;
        tt_.store(pos.hash(), best_move, score_to_tt(best_score, ply), 0, bound, raw_eval, tt_pv);
    }

    return best_score;
}

int Searcher::alphabeta(SearchWorker& w, Position& pos, const NNUENetwork& net, int depth, int ply,
                        int alpha, int beta, bool allow_null, bool cut_node) {
    if ((w.local_nodes & 1023ULL) == 0) check_limits(w);
    if (w.time_up) return 0;

    bool is_root = (ply == 0);
    bool is_pv = (beta - alpha) > 1;
    if (ply < MAX_PLY) {
        w.pv_len[ply] = 0;
    }
    bool in_chk = pos.in_check();
    Move excluded = w.ss[ply].excluded_move;
    w.ss[ply].double_extensions = (ply > 0) ? w.ss[ply - 1].double_extensions : 0;
    w.ss[ply].reduction = 0;

    if (!is_root) {
        if (pos.is_insufficient_material()) return 0;
        if (pos.is_repetition(ply)) return draw_score(pos.side_to_move());
        // Under FIDE rules, checkmate on halfmove_clock == 100 overrides the 50-move draw.
        if (pos.is_fifty_move_draw() && !in_chk) return draw_score(pos.side_to_move());
        if (ply >= MAX_PLY - 1) return apply_corrhist(w, pos, evaluate(pos, net, w.nnue_stack), ply);
        // Mate distance pruning
        alpha = std::max(alpha, -MATE_SCORE + ply);
        beta = std::min(beta, MATE_SCORE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    if (in_chk && ply < MAX_PLY - 2) {
        ++depth;
    }

    if (depth <= 0) {
        return qsearch(w, pos, net, ply, alpha, beta);
    }

    ++w.local_nodes;

    int orig_alpha = alpha;
    Move tt_move = MOVE_NONE;
    TTEntry tte;
    bool tt_hit = false;
    int tt_score = 0;

    if (excluded == MOVE_NONE) {
        tt_hit = tt_.probe(pos.hash(), tte);
        if (tt_hit) {
            tt_move = tte.move;
            tt_score = score_from_tt(tte.score, ply);
            if (!is_root && !is_pv && tte.depth >= depth) {
                if (tte.bound == BOUND_EXACT) return tt_score;
                if (tte.bound == BOUND_LOWER && tt_score >= beta) {
                    if (tt_move != MOVE_NONE && !is_capture(tt_move) && !is_promotion(tt_move)) {
                        Piece mp = pos.piece_on(move_from(tt_move));
                        if (mp < NO_PIECE && piece_color(mp) == pos.side_to_move()) {
                            int tt_bonus = std::min(depth * depth * params_.tt_cutoff_quad + depth * 16,
                                                    params_.tt_cutoff_max);
                            update_quiet_histories(w, pos.side_to_move(), mp, tt_move, ply, tt_bonus);
                        }
                    }
                    return tt_score;
                }
                if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
            }
        }
    }

    bool tt_pv = is_pv || (tt_hit && tte.tt_pv);

    // Native in-search Syzygy WDL tablebase probing (dedicated depth >= 6 floor for 6-piece disk tables)
    if (!is_root && excluded == MOVE_NONE && tb_max_pieces_ > 0 &&
        pos.castling_rights() == NO_CASTLING && pos.halfmove_clock() == 0) {
        int limit = std::min(params_.syzygy_probe_limit, tb_max_pieces_);
        int pc = popcount(pos.pieces());
        int req_tb_depth = (pc >= 6) ? std::max(params_.syzygy_probe_depth, 6) : params_.syzygy_probe_depth;
        if (pc <= limit && depth >= req_tb_depth) {
            SyzygyWDL wdl = syzygy::probe_wdl(pos);
            if (wdl != SyzygyWDL::FAILED) {
                ++w.local_tb_hits;
                int tb_score = 0;
                TTBound tb_bound = BOUND_EXACT;
                if (wdl == SyzygyWDL::WIN) {
                    tb_score = TB_WIN_SCORE - ply;
                    tb_bound = BOUND_LOWER;
                } else if (wdl == SyzygyWDL::LOSS) {
                    tb_score = -TB_WIN_SCORE + ply;
                    tb_bound = BOUND_UPPER;
                } else {
                    // DRAW, CURSED_WIN, BLESSED_LOSS -> FIDE 50-move draw score 0
                    tb_score = 0;
                    tb_bound = BOUND_EXACT;
                }
                if (tb_bound == BOUND_EXACT ||
                    (tb_bound == BOUND_LOWER && tb_score >= beta) ||
                    (tb_bound == BOUND_UPPER && tb_score <= alpha)) {
                    tt_.store(pos.hash(), MOVE_NONE, score_to_tt(tb_score, ply),
                              std::min(MAX_PLY - 1, depth + 6), tb_bound, TT_EVAL_NONE, tt_pv);
                    return tb_score;
                }
                if (is_pv) {
                    if (tb_bound == BOUND_LOWER) alpha = std::max(alpha, tb_score);
                    else if (tb_bound == BOUND_UPPER) beta = std::min(beta, tb_score);
                }
            }
        }
    }

    // Internal Iterative Reductions (IIR)
    if (depth >= params_.iir_min_depth && tt_move == MOVE_NONE && excluded == MOVE_NONE) {
        --depth;
    }

    int raw_eval = TT_EVAL_NONE;
    int static_eval = TT_EVAL_NONE;
    bool improving = false;

    if (!in_chk) {
        if (tt_hit && tte.raw_eval != TT_EVAL_NONE) {
            raw_eval = static_cast<int>(tte.raw_eval);
        } else {
            raw_eval = evaluate(pos, net, w.nnue_stack);
        }
        static_eval = apply_corrhist(w, pos, raw_eval, ply);
        w.ss[ply].static_eval = static_eval;
        improving = (ply >= 2 && w.ss[ply - 2].static_eval != TT_EVAL_NONE &&
                     static_eval > w.ss[ply - 2].static_eval);

        // Hindsight un-reduction when a heavily reduced parent move causes a sharp negative eval swing
        if (!is_root && !is_pv && excluded == MOVE_NONE && ply >= 1 &&
            w.ss[ply - 1].reduction >= params_.hindsight_min_red &&
            w.ss[ply - 1].static_eval != TT_EVAL_NONE &&
            static_eval + w.ss[ply - 1].static_eval < -params_.hindsight_swing && depth < 14) {
            ++depth;
        }

        // Refine eval using TT bound when available (without mutating w.ss[ply].static_eval)
        int eval = static_eval;
        if (tt_hit && std::abs(tt_score) < TB_WIN_IN_MAX_PLY) {
            if ((tte.bound == BOUND_LOWER && tt_score > eval) ||
                (tte.bound == BOUND_UPPER && tt_score < eval) ||
                tte.bound == BOUND_EXACT) {
                eval = tt_score;
            }
        }

        if (!is_pv && excluded == MOVE_NONE) {
            // Reverse futility pruning (static null move)
            int rfp_margin = params_.rfp_margin * std::max(1, depth - (improving ? 1 : 0)) +
                             (tt_pv ? params_.rfp_ttpv_bonus : 0);
            if (depth <= params_.rfp_max_depth && eval - rfp_margin >= beta &&
                std::abs(beta) < TB_WIN_IN_MAX_PLY) {
                return eval;
            }

            // Razoring at shallow depth
            if (depth <= 2 && eval + params_.razoring_margin * depth <= alpha &&
                std::abs(alpha) < TB_WIN_IN_MAX_PLY) {
                int qscore = qsearch(w, pos, net, ply, alpha, beta);
                if (w.time_up) return 0;
                if (qscore <= alpha) return qscore;
            }

            // Null move pruning
            if (allow_null && depth >= 3 && eval >= beta &&
                pos.has_non_pawn_material(pos.side_to_move())) {
                int R = params_.nmp_base_red + depth / std::max(1, params_.nmp_depth_div) +
                        std::clamp((eval - beta) / std::max(1, params_.nmp_eval_div), 0, 3);
                w.ss[ply].move = MOVE_NONE;
                w.ss[ply].moved_piece = NO_PIECE;
                pos.make_null_move();
                tt_.prefetch(pos.hash());
                int score = -alphabeta(w, pos, net, depth - 1 - R, ply + 1, -beta, -beta + 1, false, !cut_node);
                pos.unmake_null_move();
                if (w.time_up) return 0;
                if (score >= beta) {
                    return (score >= TB_WIN_IN_MAX_PLY) ? beta : score;
                }
            }

            // ProbCut: shallow reduced search on winning captures
            if (depth >= params_.probcut_min_depth && std::abs(beta) < TB_WIN_IN_MAX_PLY) {
                int pc_beta = std::min(beta + params_.probcut_margin, TB_WIN_IN_MAX_PLY - 1);
                int pc_depth = depth - 4;
                if (!tt_hit || tte.depth < pc_depth || tt_score >= pc_beta) {
                    MovePicker pc_picker(
                        pos, w.aux_mp_scratch[ply], tt_move, MOVE_NONE, MOVE_NONE, MOVE_NONE,
                        [&](Move m) { return score_capture(w, pos, m); },
                        [&](Move) { return 0; },
                        [&](Move m) { return see_ge(pos, m, pc_beta - static_eval); },
                        true);
                    Color us_pc = pos.side_to_move();
                    DirtyList pc_dirty;
                    Move m = MOVE_NONE;
                    while ((m = pc_picker.next()) != MOVE_NONE) {
                        if (pc_picker.last_was_bad_capture()) break;
                        if (m == tt_move && !see_ge(pos, m, pc_beta - static_eval)) continue;
                        Piece mp = pos.piece_on(move_from(m));
                        pos.make_move(m, net.is_loaded() ? &pc_dirty : nullptr);
                        if (pos.in_check(us_pc)) {
                            pos.unmake_move();
                            continue;
                        }
                        tt_.prefetch(pos.hash());
                        if (net.is_loaded()) w.nnue_stack.push_apply(net, pos, pc_dirty);
                        w.ss[ply].move = m;
                        w.ss[ply].moved_piece = mp;

                        int pc_score = -qsearch(w, pos, net, ply + 1, -pc_beta, -pc_beta + 1);
                        if (!w.time_up && pc_score >= pc_beta) {
                            pc_score = -alphabeta(w, pos, net, pc_depth, ply + 1, -pc_beta, -pc_beta + 1, true, !cut_node);
                        }

                        if (net.is_loaded()) w.nnue_stack.pop();
                        pos.unmake_move();
                        if (w.time_up) return 0;
                        if (pc_score >= pc_beta) {
                            tt_.store(pos.hash(), m, score_to_tt(pc_score, ply), pc_depth + 1,
                                      BOUND_LOWER, raw_eval, tt_pv);
                            return pc_score;
                        }
                    }
                }
            }
        }
    } else {
        w.ss[ply].static_eval = (ply >= 2) ? w.ss[ply - 2].static_eval : TT_EVAL_NONE;
    }

    Color us = pos.side_to_move();
    bool tt_capture = (tt_move != MOVE_NONE && is_capture(tt_move));
    Move k1 = (ply < MAX_PLY) ? w.killers[ply][0] : MOVE_NONE;
    Move k2 = (ply < MAX_PLY) ? w.killers[ply][1] : MOVE_NONE;
    Move cm = MOVE_NONE;
    if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE && w.ss[ply - 1].move != MOVE_NONE) {
        cm = w.countermove[static_cast<uint8_t>(w.ss[ply - 1].moved_piece)][move_to(w.ss[ply - 1].move)];
    }

    MovePickerScratch& mp_scratch =
        (excluded == MOVE_NONE) ? w.main_mp_scratch[ply] : w.aux_mp_scratch[ply];
    MovePicker picker(
        pos, mp_scratch, (excluded == MOVE_NONE) ? tt_move : MOVE_NONE, k1, k2, cm,
        [&](Move m) { return score_capture(w, pos, m); },
        [&](Move m) { return quiet_history_score(w, us, pos.piece_on(move_from(m)), m, ply); },
        [&](Move m) {
            Piece moved = pos.piece_on(move_from(m));
            PieceType attacker = (moved < NO_PIECE) ? piece_type(moved) : PAWN;
            PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            return (PIECE_ORDER_VAL[victim] >= PIECE_ORDER_VAL[attacker]) || see_ge(pos, m, 0);
        },
        false);

    static constexpr int MAX_MALUS_QUIETS = 64;
    static constexpr int MAX_MALUS_CAPS = 32;
    Move quiet_tried[MAX_MALUS_QUIETS];
    Piece quiet_pieces[MAX_MALUS_QUIETS];
    int quiet_count = 0;

    Move cap_tried[MAX_MALUS_CAPS];
    Piece cap_pieces[MAX_MALUS_CAPS];
    PieceType cap_victims[MAX_MALUS_CAPS];
    int cap_count = 0;

    DirtyList dirty;
    int legal_moves = 0;
    int best_score = -INF_SCORE;
    Move best_move = MOVE_NONE;

    Move m = MOVE_NONE;
    while ((m = picker.next()) != MOVE_NONE) {
        if (m == excluded) continue;

        bool capture = is_capture(m);
        bool promo = is_promotion(m);
        bool quiet = !capture && !promo;
        Piece moved_piece = pos.piece_on(move_from(m));
        PieceType captured_pt = NO_PIECE_TYPE;
        if (capture) {
            captured_pt = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
        }

        // Pre-move pruning (LMP & SEE) on non-root nodes after at least one legal move
        if (!is_root && legal_moves > 0 && best_score > -MATE_IN_MAX_PLY && !in_chk && m != tt_move) {
            if (quiet) {
                // Late Move Pruning (LMP) — also tells MovePicker to skip remaining quiets
                if (!is_pv && depth <= params_.lmp_max_depth) {
                    int lmp_limit = (params_.lmp_base + depth * depth) / (improving ? 1 : 2);
                    if (quiet_count >= lmp_limit) {
                        picker.skip_quiets();
                        continue;
                    }
                }
                // Quiet SEE pruning at shallow depths
                if (depth <= 5 && !see_ge(pos, m, -params_.quiet_see_margin * depth * depth)) continue;
            } else if (capture && !promo) {
                // Bad-capture SEE pruning at shallow depths
                if (depth <= 6 && !see_ge(pos, m, -params_.cap_see_margin * depth)) continue;
            }
        }

        // Singular Extensions (Single, Path-Bounded Double, Negative) + Multi-Cut on TT move
        int extension = 0;
        if (!is_root && depth >= params_.se_min_depth && m == tt_move && excluded == MOVE_NONE &&
            tt_hit && tte.depth >= depth - 3 &&
            (tte.bound == BOUND_LOWER || tte.bound == BOUND_EXACT) &&
            std::abs(tt_score) < TB_WIN_IN_MAX_PLY && ply < MAX_PLY - 4) {
            int s_beta = std::max(-TB_WIN_IN_MAX_PLY + 1, tt_score - params_.se_depth_mult * depth);
            int s_depth = (depth - 1) / 2;

            w.ss[ply].excluded_move = tt_move;
            int s_score = alphabeta(w, pos, net, s_depth, ply, s_beta - 1, s_beta, true, cut_node);
            w.ss[ply].excluded_move = MOVE_NONE;
            if (w.time_up) return 0;

            if (s_score < s_beta) {
                extension = 1;
                if (!is_pv && s_score < s_beta - params_.se_double_margin && w.ss[ply].double_extensions <= 6) {
                    extension = 2;
                    ++w.ss[ply].double_extensions;
                }
            } else if (s_beta >= beta) {
                // Multi-Cut: alternative moves already beat beta
                return s_beta;
            } else if (tt_score >= beta) {
                // Negative Extension: TT move is not singular and TT already indicates fail-high
                extension = -1;
            }
        }

        pos.make_move(m, net.is_loaded() ? &dirty : nullptr);
        if (pos.in_check(us)) {
            pos.unmake_move();
            continue;
        }
        if (!is_root && in_chk && pos.is_fifty_move_draw()) {
            pos.unmake_move();
            return draw_score(us);
        }

        bool gives_check = pos.in_check();

        // Futility pruning on quiet non-checking moves at shallow depth
        if (!is_root && legal_moves > 0 && best_score > -TB_WIN_IN_MAX_PLY &&
            !is_pv && !in_chk && !gives_check && quiet && depth <= params_.futility_max_depth &&
            static_eval != TT_EVAL_NONE &&
            static_eval + params_.futility_margin * depth <= alpha) {
            pos.unmake_move();
            continue;
        }

        tt_.prefetch(pos.hash());
        if (net.is_loaded()) w.nnue_stack.push_apply(net, pos, dirty);

        w.ss[ply].move = m;
        w.ss[ply].moved_piece = moved_piece;

        ++legal_moves;
        int new_depth = std::max(0, depth - 1 + extension);
        uint64_t nodes_before_move = w.local_nodes;

        int score = 0;
        if (legal_moves == 1) {
            w.ss[ply].reduction = 0;
            score = -alphabeta(w, pos, net, new_depth, ply + 1, -beta, -alpha, true, is_pv ? false : !cut_node);
        } else {
            int reduction = 0;
            if (depth >= 3 && legal_moves >= 3 && !in_chk && !gives_check) {
                int d_idx = std::min(depth, MAX_PLY - 1);
                int m_idx = std::min(legal_moves, MAX_MOVES - 1);
                if (quiet) {
                    int qh = quiet_history_score(w, us, moved_piece, m, ply);
                    int r1024 = lmr_table_[d_idx][m_idx];
                    if (is_pv) r1024 -= params_.lmr_pv_red;
                    else if (tt_pv) r1024 -= params_.lmr_ttpv_red;
                    if (!improving) r1024 += params_.lmr_non_improv;
                    if (cut_node && !is_pv) r1024 += params_.lmr_cutnode;
                    if (!is_pv && tt_capture) r1024 += params_.lmr_tt_cap;
                    r1024 -= std::clamp((qh * 1024) / std::max(1, params_.lmr_hist_div), -2048, 2048);
                    reduction = std::clamp(r1024 / 1024, 0, std::max(0, new_depth - 1));
                }
            }

            // Reduced zero-window search (expecting child to be a cut node)
            w.ss[ply].reduction = reduction;
            score = -alphabeta(w, pos, net, new_depth - reduction, ply + 1, -alpha - 1, -alpha, true, true);
            w.ss[ply].reduction = 0;

            // Re-search at full (or deeper) depth if reduced search beat alpha
            if (score > alpha && reduction > 0) {
                int research_depth = new_depth;
                if (best_score > -TB_WIN_IN_MAX_PLY &&
                    score > best_score + params_.lmr_deeper_base + params_.lmr_deeper_mult * new_depth) {
                    research_depth = new_depth + 1;
                }
                score = -alphabeta(w, pos, net, research_depth, ply + 1, -alpha - 1, -alpha, true, !cut_node);
            }
            // Full PV re-search if zero-window beat alpha inside PV node
            if (score > alpha && score < beta) {
                score = -alphabeta(w, pos, net, new_depth, ply + 1, -beta, -alpha, true, false);
            }
        }

        if (net.is_loaded()) w.nnue_stack.pop();
        pos.unmake_move();

        if (is_root && w.thread_id == 0) {
            w.root_nodes[move_from(m)][move_to(m)] += (w.local_nodes - nodes_before_move);
        }

        if (w.time_up) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (is_pv && score < beta && ply < MAX_PLY) {
                    size_t dst_off = static_cast<size_t>(ply) * static_cast<size_t>(MAX_PLY);
                    w.pv_table[dst_off] = m;
                    int child_len = (ply + 1 < MAX_PLY) ? w.pv_len[ply + 1] : 0;
                    int copy_len = std::min(child_len, MAX_PLY - 1 - ply);
                    if (copy_len > 0) {
                        size_t src_off = static_cast<size_t>(ply + 1) * static_cast<size_t>(MAX_PLY);
                        for (int i = 0; i < copy_len; ++i) {
                            w.pv_table[dst_off + 1 + static_cast<size_t>(i)] =
                                w.pv_table[src_off + static_cast<size_t>(i)];
                        }
                    }
                    w.pv_len[ply] = copy_len + 1;
                }
                if (alpha >= beta) {
                    int h_depth = depth + (!in_chk && static_eval != TT_EVAL_NONE && static_eval <= orig_alpha ? 1 : 0);
                    int bonus = std::min(h_depth * h_depth * params_.hist_bonus_quad +
                                             h_depth * params_.hist_bonus_lin,
                                         params_.hist_bonus_max);
                    if (quiet) {
                        if (ply < MAX_PLY) {
                            if (w.killers[ply][0] != m) {
                                w.killers[ply][1] = w.killers[ply][0];
                                w.killers[ply][0] = m;
                            }
                            if (ply >= 1 && w.ss[ply - 1].moved_piece < NO_PIECE &&
                                w.ss[ply - 1].move != MOVE_NONE) {
                                w.countermove[static_cast<uint8_t>(w.ss[ply - 1].moved_piece)]
                                             [move_to(w.ss[ply - 1].move)] = m;
                            }
                        }
                        update_quiet_histories(w, us, moved_piece, m, ply, bonus);
                        // History malus for previously tried quiet moves that failed to cut off
                        for (int q = 0; q < quiet_count; ++q) {
                            update_quiet_histories(w, us, quiet_pieces[q], quiet_tried[q], ply, -bonus);
                        }
                    } else if (capture) {
                        update_capture_history(w, moved_piece, move_to(m), captured_pt, bonus);
                    }
                    // Capture history malus for previously tried captures
                    for (int c = 0; c < cap_count; ++c) {
                        update_capture_history(w, cap_pieces[c], move_to(cap_tried[c]), cap_victims[c], -bonus);
                    }
                    break;
                }
            }
        }

        if (quiet && quiet_count < MAX_MALUS_QUIETS) {
            quiet_tried[quiet_count] = m;
            quiet_pieces[quiet_count] = moved_piece;
            ++quiet_count;
        } else if (capture && cap_count < MAX_MALUS_CAPS) {
            cap_tried[cap_count] = m;
            cap_pieces[cap_count] = moved_piece;
            cap_victims[cap_count] = captured_pt;
            ++cap_count;
        }
    }

    if (legal_moves == 0) {
        if (excluded != MOVE_NONE) return alpha;
        return in_chk ? (-MATE_SCORE + ply) : 0;
    }

    if (excluded == MOVE_NONE && !w.time_up) {
        TTBound bound = BOUND_EXACT;
        if (best_score <= orig_alpha) bound = BOUND_UPPER;
        else if (best_score >= beta) bound = BOUND_LOWER;
        tt_.store(pos.hash(), best_move, score_to_tt(best_score, ply), depth, bound, raw_eval, tt_pv);

        // Update Correction History on quiet/non-tactical outcomes
        bool best_is_quiet = (best_move == MOVE_NONE) || (!is_capture(best_move) && !is_promotion(best_move));
        if (!in_chk && raw_eval != TT_EVAL_NONE && best_is_quiet && std::abs(best_score) < TB_WIN_IN_MAX_PLY) {
            bool should_update =
                (bound == BOUND_EXACT) ||
                (bound == BOUND_LOWER && best_score > static_eval) ||
                (bound == BOUND_UPPER && best_score < static_eval);
            if (should_update) {
                update_corrhist(w, pos, best_score - raw_eval, depth, ply);
            }
        }
    }

    return best_score;
}

void Searcher::helper_loop(SearchWorker& w, Position pos, const NNUENetwork& net, int max_d) {
    if (net.is_loaded()) {
        w.nnue_stack.reset(net, pos);
    }

    int prev_score = 0;
    int start_d = std::min(max_d, 1 + (w.thread_id & 1));
    int asp_base = params_.asp_window + (w.thread_id % 4) * 8;

    for (int d = start_d; d <= max_d; ++d) {
        if (w.time_up || stop_flag_.load(std::memory_order_relaxed)) break;
        // Stagger depths across Lazy SMP helpers to diversify tree exploration.
        if (d >= 4 && d + 1 <= max_d && ((d + w.thread_id) % 3 == 0)) {
            ++d;
        }

        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        int delta = asp_base;

        if (d >= 4 && std::abs(prev_score) < TB_WIN_IN_MAX_PLY) {
            alpha = std::max(-INF_SCORE, prev_score - delta);
            beta = std::min(INF_SCORE, prev_score + delta);
        }

        int score = 0;
        while (true) {
            score = alphabeta(w, pos, net, d, 0, alpha, beta, true, false);
            if (w.time_up || stop_flag_.load(std::memory_order_relaxed)) break;

            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-INF_SCORE, alpha - delta);
                delta = std::min(delta * 2, INF_SCORE);
            } else if (score >= beta) {
                beta = std::min(INF_SCORE, beta + delta);
                delta = std::min(delta * 2, INF_SCORE);
            } else {
                break;
            }
            if (delta >= 2000) {
                alpha = -INF_SCORE;
                beta = INF_SCORE;
            }
        }
        w.nodes.store(w.local_nodes, std::memory_order_relaxed);
        w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
        if (w.time_up || stop_flag_.load(std::memory_order_relaxed)) break;
        prev_score = score;
    }
    w.nodes.store(w.local_nodes, std::memory_order_relaxed);
    w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
}

SearchResult Searcher::search(Position& pos, const NNUENetwork& net, const SearchLimits& limits,
                              bool print_uci_info, std::ostream* out_stream, std::mutex* out_mtx,
                              bool flags_prepared) {
    init_lmr_table();
    tb_max_pieces_ = syzygy::max_pieces();
    root_color_ = pos.side_to_move();
    if (!flags_prepared) {
        prepare_go(limits.ponder);
    }
    max_nodes_ = limits.max_nodes;
    std::ostream& uci_out = out_stream ? *out_stream : std::cout;

    auto emit_line = [&](const std::string& line) {
        if (!print_uci_info) return;
        if (out_mtx) {
            std::lock_guard<std::mutex> lock(*out_mtx);
            uci_out << line << "\n" << std::flush;
        } else {
            uci_out << line << "\n" << std::flush;
        }
    };

    // Compute Blitz/Rapid time allocation with strict safety margin against flagging.
    soft_limit_ms_ = 0;
    hard_limit_ms_ = 0;
    if (!limits.infinite) {
        if (limits.move_time_ms > 0) {
            hard_limit_ms_ = std::max<int64_t>(5, limits.move_time_ms - 10);
            soft_limit_ms_ = hard_limit_ms_;
        } else if (limits.has_clock) {
            if (limits.time_ms <= 0) {
                int64_t emergency = limits.inc_ms > 0
                                        ? std::clamp<int64_t>(limits.inc_ms / 4, 5, 100)
                                        : 5;
                soft_limit_ms_ = emergency;
                hard_limit_ms_ = emergency;
            } else {
                int64_t overhead = 50;
                int64_t usable = std::max<int64_t>(10, limits.time_ms - overhead);
                int mtg = limits.moves_to_go > 0 ? std::clamp(limits.moves_to_go, 1, 60) : 28;
                int64_t base = usable / mtg + (limits.inc_ms * 3) / 4;
                soft_limit_ms_ = std::clamp<int64_t>(base, 10, std::max<int64_t>(10, usable / 3));
                hard_limit_ms_ = std::clamp<int64_t>(base * 3, 15, std::max<int64_t>(15, (usable * 2) / 3));
                if (limits.time_ms < 1000) {
                    soft_limit_ms_ = std::max<int64_t>(5, limits.time_ms / 20);
                    hard_limit_ms_ = std::max<int64_t>(10, limits.time_ms / 10);
                }
                if (limits.time_ms < 250) {
                    soft_limit_ms_ = std::max<int64_t>(5, limits.time_ms / 25);
                    hard_limit_ms_ = std::max<int64_t>(5, limits.time_ms / 12);
                }
            }
        }
    }

    tt_.new_search();
    for (auto& w : workers_) {
        w->prepare_for_search();
    }

    SearchWorker& main_w = *workers_[0];
    if (net.is_loaded()) {
        main_w.nnue_stack.reset(net, pos);
    }

    // Always pre-populate a legal fallback move in case time expires immediately.
    Move legal[MAX_MOVES];
    int legal_count = generate_legal(pos, legal, false);
    SearchResult res;
    if (legal_count == 0) {
        if (pos.in_check()) {
            res.score = -MATE_SCORE;
            emit_line("info depth 0 score mate 0");
        } else {
            res.score = 0;
            emit_line("info depth 0 score cp 0");
        }
        while (pondering_.load(std::memory_order_acquire) && !stop_flag_.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return res;
    }
    res.best_move = legal[0];

    // Native root Syzygy DTZ/WDL probe when piece count <= min(SyzygyProbeLimit, TB_LARGEST)
    if (tb_max_pieces_ > 0 && !limits.infinite && !limits.ponder &&
        pos.castling_rights() == NO_CASTLING &&
        popcount(pos.pieces()) <= std::min(params_.syzygy_probe_limit, tb_max_pieces_)) {
        Move tb_move = MOVE_NONE;
        int tb_score = 0;
        if (syzygy::probe_root(pos, tb_move, tb_score) && tb_move != MOVE_NONE) {
            res.best_move = tb_move;
            res.score = tb_score;
            res.depth = 1;
            res.nodes = 1;
            res.tb_hits = 1;
            res.elapsed_ms = 1;
            if (print_uci_info) {
                emit_line("info depth 1 score cp " + std::to_string(tb_score) +
                          " nodes 1 nps 1000 tbhits 1 time 1 pv " + move_to_uci(tb_move));
            }
            return res;
        }
    }

    int max_d = std::clamp(limits.max_depth, 1, MAX_PLY - 1);

    // Spawn Lazy SMP helper workers when Threads > 1 (unless already stopped before start).
    std::vector<std::thread> helper_threads;
    if (num_threads_ > 1 && !stop_flag_.load(std::memory_order_acquire)) {
        helper_threads.reserve(static_cast<size_t>(num_threads_ - 1));
        for (int tid = 1; tid < num_threads_; ++tid) {
            SearchWorker* hw = workers_[static_cast<size_t>(tid)].get();
            Position hpos = pos;
            helper_threads.emplace_back([this, hw, hpos = std::move(hpos), &net, max_d]() mutable {
                helper_loop(*hw, std::move(hpos), net, max_d);
            });
        }
    }

    auto extract_ponder_move = [&](Move bm) -> Move {
        if (bm == MOVE_NONE) return MOVE_NONE;
        if (res.pv.size() >= 2 && res.pv[0] == bm) {
            Position tmp = pos;
            tmp.make_move(bm);
            Move replies[MAX_MOVES];
            int rc = generate_legal(tmp, replies, false);
            for (int i = 0; i < rc; ++i) {
                if (replies[i] == res.pv[1]) return res.pv[1];
            }
        }
        Position tmp = pos;
        tmp.make_move(bm);
        TTEntry p_tte;
        if (tt_.probe(tmp.hash(), p_tte) && p_tte.move != MOVE_NONE) {
            Move replies[MAX_MOVES];
            int rc = generate_legal(tmp, replies, false);
            for (int i = 0; i < rc; ++i) {
                if (replies[i] == p_tte.move) return p_tte.move;
            }
        }
        return MOVE_NONE;
    };

    int prev_score = 0;
    Move prev_best_move = MOVE_NONE;
    int best_move_stability = 0;

    for (int d = 1; d <= max_d; ++d) {
        if (stop_flag_.load(std::memory_order_acquire)) break;
        for (auto& row : main_w.root_nodes) row.fill(0);
        uint64_t iter_start_nodes = main_w.local_nodes;

        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        int delta = params_.asp_window;

        if (d >= 4 && std::abs(prev_score) < TB_WIN_IN_MAX_PLY) {
            alpha = std::max(-INF_SCORE, prev_score - delta);
            beta = std::min(INF_SCORE, prev_score + delta);
        }

        int score = 0;
        while (true) {
            score = alphabeta(main_w, pos, net, d, 0, alpha, beta, true, false);
            if (main_w.time_up) break;

            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-INF_SCORE, alpha - delta);
                delta = std::min(delta * 2, INF_SCORE);
            } else if (score >= beta) {
                beta = std::min(INF_SCORE, beta + delta);
                delta = std::min(delta * 2, INF_SCORE);
            } else {
                break;
            }
            if (delta >= 2000) {
                alpha = -INF_SCORE;
                beta = INF_SCORE;
            }
        }

        main_w.nodes.store(main_w.local_nodes, std::memory_order_relaxed);
        main_w.tb_hits.store(main_w.local_tb_hits, std::memory_order_relaxed);
        if (main_w.time_up) break;

        int prev_iter_score = prev_score;
        prev_score = score;
        res.score = score;
        res.depth = d;

        bool pv_valid = false;
        if (main_w.pv_len[0] > 0 && main_w.pv_table[0] != MOVE_NONE) {
            for (int i = 0; i < legal_count; ++i) {
                if (legal[i] == main_w.pv_table[0]) {
                    res.best_move = main_w.pv_table[0];
                    res.pv.clear();
                    Position pv_pos = pos;
                    for (int k = 0; k < main_w.pv_len[0]; ++k) {
                        Move pm = main_w.pv_table[static_cast<size_t>(k)];
                        if (pm == MOVE_NONE) break;
                        Move plegal[MAX_MOVES];
                        int plc = generate_legal(pv_pos, plegal, false);
                        bool ok = false;
                        for (int j = 0; j < plc; ++j) {
                            if (plegal[j] == pm) {
                                ok = true;
                                break;
                            }
                        }
                        if (!ok) break;
                        res.pv.push_back(pm);
                        pv_pos.make_move(pm);
                        if (pv_pos.is_fifty_move_draw() || pv_pos.is_insufficient_material() ||
                            pv_pos.is_repetition(k + 1)) {
                            break;
                        }
                    }
                    if (res.pv.empty()) res.pv = {res.best_move};
                    pv_valid = true;
                    break;
                }
            }
        }
        if (!pv_valid) {
            TTEntry root_tte;
            if (tt_.probe(pos.hash(), root_tte) && root_tte.move != MOVE_NONE) {
                for (int i = 0; i < legal_count; ++i) {
                    if (legal[i] == root_tte.move) {
                        res.best_move = root_tte.move;
                        break;
                    }
                }
            }
            res.pv = {res.best_move};
        }
        res.ponder_move = extract_ponder_move(res.best_move);

        if (res.best_move == prev_best_move) {
            ++best_move_stability;
        } else {
            prev_best_move = res.best_move;
            best_move_stability = 0;
        }

        int64_t elapsed = std::max<int64_t>(1, elapsed_ms());
        uint64_t cur_nodes = (num_threads_ == 1) ? main_w.local_nodes : total_nodes();
        uint64_t cur_tbhits = (num_threads_ == 1) ? main_w.local_tb_hits : total_tb_hits();
        uint64_t nps = (cur_nodes * 1000ULL) / static_cast<uint64_t>(elapsed);

        if (print_uci_info) {
            std::string line = "info depth " + std::to_string(d);
            if (std::abs(score) > MATE_IN_MAX_PLY) {
                int plies = MATE_SCORE - std::abs(score);
                int moves_to_mate = (plies + 1) / 2;
                line += " score mate " + std::to_string(score > 0 ? moves_to_mate : -moves_to_mate);
            } else {
                line += " score cp " + std::to_string(score);
            }
            line += " nodes " + std::to_string(cur_nodes) +
                    " nps " + std::to_string(nps);
            if (cur_tbhits > 0) {
                line += " tbhits " + std::to_string(cur_tbhits);
            }
            line += " time " + std::to_string(elapsed) + " pv";
            for (Move pm : res.pv) {
                line += " " + move_to_uci(pm);
            }
            emit_line(line);
        }

        if (!pondering_.load(std::memory_order_acquire) && soft_limit_ms_ > 0) {
            int64_t dynamic_soft = soft_limit_ms_;
            if (limits.has_clock && limits.move_time_ms == 0 && limits.time_ms >= 1000 && d >= 5) {
                uint64_t iter_nodes = std::max<uint64_t>(1, main_w.local_nodes - iter_start_nodes);
                uint64_t bm_nodes = main_w.root_nodes[move_from(res.best_move)][move_to(res.best_move)];
                double bm_frac = std::clamp(
                    static_cast<double>(bm_nodes) / static_cast<double>(iter_nodes), 0.0, 1.0);
                double scale = 1.45 - 0.90 * bm_frac;
                if (best_move_stability >= 4) scale *= 0.85;
                if (score < prev_iter_score - 25) scale *= 1.35;
                if (score < prev_iter_score - 60) scale *= 1.25;
                dynamic_soft = std::clamp<int64_t>(
                    static_cast<int64_t>(static_cast<double>(soft_limit_ms_) * scale),
                    std::max<int64_t>(10, soft_limit_ms_ / 3),
                    hard_limit_ms_);
            }
            if (elapsed >= dynamic_soft) {
                break;
            }
        }
    }

    // Per UCI protocol, during `go ponder` never emit `bestmove` until `ponderhit` or `stop`.
    while (pondering_.load(std::memory_order_acquire) && !stop_flag_.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Signal and cleanly join all Lazy SMP helper threads before returning bestmove.
    stop_flag_.store(true, std::memory_order_relaxed);
    for (auto& t : helper_threads) {
        if (t.joinable()) t.join();
    }

    if (res.ponder_move == MOVE_NONE) {
        res.ponder_move = extract_ponder_move(res.best_move);
    }

    uint64_t final_nodes = 0;
    uint64_t final_tbhits = 0;
    for (const auto& w : workers_) {
        final_nodes += w->local_nodes;
        final_tbhits += w->local_tb_hits;
    }
    res.nodes = final_nodes;
    res.tb_hits = final_tbhits;
    res.elapsed_ms = elapsed_ms();
    return res;
}

}  // namespace nnue_chess
