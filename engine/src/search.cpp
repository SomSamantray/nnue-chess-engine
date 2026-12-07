#include "search.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace nnue_chess {

namespace {

constexpr std::array<int, 7> PIECE_ORDER_VAL = {100, 320, 330, 500, 900, 20000, 0};

inline int score_to_tt(int score, int ply) {
    if (score > MATE_IN_MAX_PLY) return score + ply;
    if (score < -MATE_IN_MAX_PLY) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score > MATE_IN_MAX_PLY) return score - ply;
    if (score < -MATE_IN_MAX_PLY) return score + ply;
    return score;
}

}  // namespace

Searcher::Searcher() : tt_(64) {
    init_lmr_table();
}

void Searcher::init_lmr_table() {
    double base = static_cast<double>(params_.lmr_base) / 100.0;
    double div = std::max(0.5, static_cast<double>(params_.lmr_div) / 100.0);
    for (int d = 0; d < MAX_PLY; ++d) {
        for (int m = 0; m < MAX_MOVES; ++m) {
            if (d == 0 || m == 0) {
                lmr_table_[d][m] = 0;
            } else {
                lmr_table_[d][m] = std::max(0, static_cast<int>(base + std::log(d) * std::log(m) / div));
            }
        }
    }
}

void Searcher::check_limits() {
    if (stop_flag_.load(std::memory_order_relaxed)) {
        time_up_ = true;
        return;
    }
    if (max_nodes_ > 0 && nodes_ >= max_nodes_) {
        time_up_ = true;
        return;
    }
    if (hard_limit_ms_ > 0) {
        auto now = std::chrono::steady_clock::now();
        int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();
        if (elapsed >= hard_limit_ms_) {
            time_up_ = true;
        }
    }
}

int Searcher::score_move(const Position& pos, Move m, Move tt_move, int ply) const {
    if (m == tt_move) return 2000000;
    if (is_capture(m)) {
        PieceType attacker = piece_type(pos.piece_on(move_from(m)));
        PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
        return 1000000 + PIECE_ORDER_VAL[victim] * 10 - PIECE_ORDER_VAL[attacker];
    }
    if (is_promotion(m)) {
        return 900000 + PIECE_ORDER_VAL[promo_piece_type(m)];
    }
    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 800000;
        if (m == killers_[ply][1]) return 790000;
    }
    return history_[static_cast<uint8_t>(pos.side_to_move())][move_from(m)][move_to(m)];
}

void Searcher::pick_next_move(Move* moves, int* scores, int count, int index) const {
    int best = index;
    for (int i = index + 1; i < count; ++i) {
        if (scores[i] > scores[best]) best = i;
    }
    if (best != index) {
        std::swap(moves[index], moves[best]);
        std::swap(scores[index], scores[best]);
    }
}

int Searcher::qsearch(Position& pos, const NNUENetwork& net, int ply, int alpha, int beta) {
    if ((nodes_ & 1023ULL) == 0) check_limits();
    if (time_up_) return 0;

    ++nodes_;

    if (pos.is_repetition(ply) || pos.is_insufficient_material()) {
        return 0;
    }

    bool in_chk = pos.in_check();
    if (ply >= MAX_PLY - 1) {
        return evaluate(pos, net, nnue_stack_);
    }

    int stand_pat = -INF_SCORE;
    if (!in_chk) {
        if (pos.is_fifty_move_draw()) return 0;
        stand_pat = evaluate(pos, net, nnue_stack_);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    // Generate all evasions when in check; only captures/queen promotions otherwise.
    int n = generate_pseudo_legal(pos, moves, !in_chk);
    for (int i = 0; i < n; ++i) {
        scores[i] = score_move(pos, moves[i], MOVE_NONE, ply);
    }

    Color us = pos.side_to_move();
    DirtyList dirty;
    int legal_moves = 0;
    for (int i = 0; i < n; ++i) {
        pick_next_move(moves, scores, n, i);
        Move m = moves[i];

        bool delta_prune_candidate = false;
        if (!in_chk && !is_promotion(m)) {
            PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            delta_prune_candidate =
                (stand_pat + PIECE_ORDER_VAL[victim] + params_.delta_margin < alpha);
        }

        pos.make_move(m, net.is_loaded() ? &dirty : nullptr);
        if (pos.in_check(us)) {
            pos.unmake_move();
            continue;
        }
        ++legal_moves;
        if (in_chk && pos.is_fifty_move_draw()) {
            pos.unmake_move();
            return 0;
        }
        // Never delta-prune captures that deliver check (prevents missing back-rank mates).
        if (delta_prune_candidate && !pos.in_check()) {
            pos.unmake_move();
            continue;
        }
        if (net.is_loaded()) nnue_stack_.push_apply(net, dirty);

        int score = -qsearch(pos, net, ply + 1, -beta, -alpha);

        if (net.is_loaded()) nnue_stack_.pop();
        pos.unmake_move();

        if (time_up_) return 0;
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    if (in_chk && legal_moves == 0) {
        return -MATE_SCORE + ply;
    }

    return alpha;
}

int Searcher::alphabeta(Position& pos, const NNUENetwork& net, int depth, int ply,
                        int alpha, int beta, bool allow_null) {
    if ((nodes_ & 1023ULL) == 0) check_limits();
    if (time_up_) return 0;

    bool is_root = (ply == 0);
    bool is_pv = (beta - alpha) > 1;
    bool in_chk = pos.in_check();

    if (!is_root) {
        if (pos.is_repetition(ply) || pos.is_insufficient_material()) return 0;
        // Under FIDE rules, checkmate on halfmove_clock == 100 overrides the 50-move draw.
        if (pos.is_fifty_move_draw() && !in_chk) return 0;
        if (ply >= MAX_PLY - 1) return evaluate(pos, net, nnue_stack_);
        // Mate distance pruning
        alpha = std::max(alpha, -MATE_SCORE + ply);
        beta = std::min(beta, MATE_SCORE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    if (in_chk && ply < MAX_PLY - 2) {
        ++depth;
    }

    if (depth <= 0) {
        return qsearch(pos, net, ply, alpha, beta);
    }

    ++nodes_;

    int orig_alpha = alpha;
    Move tt_move = MOVE_NONE;
    TTEntry tte;
    if (tt_.probe(pos.hash(), tte)) {
        tt_move = tte.move;
        if (!is_root && !is_pv && tte.depth >= depth) {
            int tt_score = score_from_tt(tte.score, ply);
            if (tte.bound == BOUND_EXACT) return tt_score;
            if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
            if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    int static_eval = 0;
    if (!in_chk && !is_pv) {
        static_eval = evaluate(pos, net, nnue_stack_);

        // Reverse futility pruning (static null move)
        if (depth <= 6 && static_eval - params_.rfp_margin * depth >= beta &&
            std::abs(beta) < MATE_IN_MAX_PLY) {
            return static_eval;
        }

        // Null move pruning
        if (allow_null && depth >= 3 && static_eval >= beta &&
            pos.has_non_pawn_material(pos.side_to_move())) {
            int R = params_.nmp_base_red + depth / 4;
            pos.make_null_move();
            int score = -alphabeta(pos, net, depth - 1 - R, ply + 1, -beta, -beta + 1, false);
            pos.unmake_null_move();
            if (time_up_) return 0;
            if (score >= beta && score < MATE_IN_MAX_PLY) {
                return beta;
            }
        }
    }

    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    int n = generate_pseudo_legal(pos, moves, false);
    for (int i = 0; i < n; ++i) {
        scores[i] = score_move(pos, moves[i], tt_move, ply);
    }

    Color us = pos.side_to_move();
    DirtyList dirty;
    int legal_moves = 0;
    int best_score = -INF_SCORE;
    Move best_move = MOVE_NONE;

    for (int i = 0; i < n; ++i) {
        pick_next_move(moves, scores, n, i);
        Move m = moves[i];

        pos.make_move(m, net.is_loaded() ? &dirty : nullptr);
        if (pos.in_check(us)) {
            pos.unmake_move();
            continue;
        }
        if (!is_root && in_chk && pos.is_fifty_move_draw()) {
            pos.unmake_move();
            return 0;
        }
        if (net.is_loaded()) nnue_stack_.push_apply(net, dirty);

        ++legal_moves;
        bool gives_check = pos.in_check();
        bool quiet = !is_capture(m) && !is_promotion(m);

        int score = 0;
        if (legal_moves == 1) {
            score = -alphabeta(pos, net, depth - 1, ply + 1, -beta, -alpha, true);
        } else {
            int reduction = 0;
            if (depth >= 3 && legal_moves >= 4 && quiet && !in_chk && !gives_check) {
                int d_idx = std::min(depth, MAX_PLY - 1);
                int m_idx = std::min(legal_moves, MAX_MOVES - 1);
                reduction = lmr_table_[d_idx][m_idx];
                if (is_pv) reduction = std::max(0, reduction - 1);
                reduction = std::min(reduction, depth - 2);
            }

            // Reduced zero-window search
            score = -alphabeta(pos, net, depth - 1 - reduction, ply + 1, -alpha - 1, -alpha, true);

            // Re-search at full depth if reduced search beat alpha
            if (score > alpha && reduction > 0) {
                score = -alphabeta(pos, net, depth - 1, ply + 1, -alpha - 1, -alpha, true);
            }
            // Full PV re-search if zero-window beat alpha inside PV node
            if (score > alpha && score < beta) {
                score = -alphabeta(pos, net, depth - 1, ply + 1, -beta, -alpha, true);
            }
        }

        if (net.is_loaded()) nnue_stack_.pop();
        pos.unmake_move();

        if (time_up_) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    if (quiet && ply < MAX_PLY) {
                        if (killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        int& h = history_[static_cast<uint8_t>(us)][move_from(m)][move_to(m)];
                        h = std::min(500000, h + depth * depth);
                    }
                    break;
                }
            }
        }
    }

    if (legal_moves == 0) {
        return in_chk ? (-MATE_SCORE + ply) : 0;
    }

    TTBound bound = BOUND_EXACT;
    if (best_score <= orig_alpha) bound = BOUND_UPPER;
    else if (best_score >= beta) bound = BOUND_LOWER;
    tt_.store(pos.hash(), best_move, score_to_tt(best_score, ply), depth, bound);

    return best_score;
}

SearchResult Searcher::search(Position& pos, const NNUENetwork& net, const SearchLimits& limits,
                              bool print_uci_info, std::ostream* out_stream, std::mutex* out_mtx) {
    init_lmr_table();
    stop_flag_.store(false, std::memory_order_relaxed);
    time_up_ = false;
    nodes_ = 0;
    max_nodes_ = limits.max_nodes;
    start_time_ = std::chrono::steady_clock::now();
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
                int64_t overhead = 40;
                int64_t usable = std::max<int64_t>(10, limits.time_ms - overhead);
                int mtg = limits.moves_to_go > 0 ? std::clamp(limits.moves_to_go, 1, 60) : 28;
                int64_t base = usable / mtg + (limits.inc_ms * 3) / 4;
                soft_limit_ms_ = std::clamp<int64_t>(base, 10, std::max<int64_t>(10, usable / 3));
                hard_limit_ms_ = std::clamp<int64_t>(base * 3, 15, std::max<int64_t>(15, (usable * 2) / 3));
                if (limits.time_ms < 1000) {
                    soft_limit_ms_ = std::max<int64_t>(10, limits.time_ms / 20);
                    hard_limit_ms_ = std::max<int64_t>(15, limits.time_ms / 10);
                }
            }
        }
    }

    tt_.new_search();
    for (auto& k : killers_) k = {MOVE_NONE, MOVE_NONE};
    for (auto& side : history_) {
        for (auto& row : side) {
            for (int& v : row) v /= 2;
        }
    }

    if (net.is_loaded()) {
        nnue_stack_.reset(net, pos);
    }

    // Always pre-populate a legal fallback move in case time expires immediately.
    Move legal[MAX_MOVES];
    int legal_count = generate_legal(pos, legal, false);
    SearchResult res;
    if (legal_count == 0) {
        if (pos.in_check()) {
            res.score = -MATE_SCORE;
            emit_line("info depth 0 score mate 0 nodes 0 nps 0 time 0");
        } else {
            res.score = 0;
            emit_line("info depth 0 score cp 0 nodes 0 nps 0 time 0");
        }
        return res;
    }
    res.best_move = legal[0];

    int max_d = std::clamp(limits.max_depth, 1, MAX_PLY - 2);
    int prev_score = 0;

    for (int d = 1; d <= max_d; ++d) {
        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        int delta = params_.asp_window;

        if (d >= 5 && std::abs(prev_score) < MATE_IN_MAX_PLY) {
            alpha = std::max(-INF_SCORE, prev_score - delta);
            beta = std::min(INF_SCORE, prev_score + delta);
        }

        int score = 0;
        while (true) {
            score = alphabeta(pos, net, d, 0, alpha, beta, true);
            if (time_up_) break;
            if (score <= alpha && alpha > -INF_SCORE) {
                delta = (delta > 2000) ? INF_SCORE : delta * 2;
                alpha = (delta >= INF_SCORE) ? -INF_SCORE : std::max(-INF_SCORE, alpha - delta);
            } else if (score >= beta && beta < INF_SCORE) {
                delta = (delta > 2000) ? INF_SCORE : delta * 2;
                beta = (delta >= INF_SCORE) ? INF_SCORE : std::min(INF_SCORE, beta + delta);
            } else {
                break;
            }
        }

        if (time_up_ && d > 1) break;

        TTEntry root_tte;
        if (tt_.probe(pos.hash(), root_tte) && root_tte.move != MOVE_NONE) {
            for (int i = 0; i < legal_count; ++i) {
                if (legal[i] == root_tte.move) {
                    res.best_move = root_tte.move;
                    break;
                }
            }
        }

        prev_score = score;
        res.score = score;
        res.depth = d;
        res.nodes = nodes_;
        auto now = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();

        if (print_uci_info) {
            int64_t ms = std::max<int64_t>(1, res.elapsed_ms);
            uint64_t nps = (nodes_ * 1000ULL) / static_cast<uint64_t>(ms);
            std::string info = "info depth " + std::to_string(d);
            if (std::abs(score) > MATE_IN_MAX_PLY) {
                int mate_plies = MATE_SCORE - std::abs(score);
                int mate_moves = (mate_plies + 1) / 2;
                info += " score mate " + std::to_string(score > 0 ? mate_moves : -mate_moves);
            } else {
                info += " score cp " + std::to_string(score);
            }
            info += " nodes " + std::to_string(nodes_) +
                    " nps " + std::to_string(nps) +
                    " time " + std::to_string(res.elapsed_ms) +
                    " pv " + move_to_uci(res.best_move);
            emit_line(info);
        }

        if (legal_count == 1 && !limits.infinite && limits.has_clock && d >= 4) break;
        if (soft_limit_ms_ > 0 && res.elapsed_ms >= soft_limit_ms_) break;
        if (std::abs(score) > MATE_IN_MAX_PLY && !limits.infinite) break;
    }

    res.nodes = nodes_;
    auto now = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();
    return res;
}

}  // namespace nnue_chess
