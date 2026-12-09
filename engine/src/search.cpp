#include "search.hpp"
#include "movegen.hpp"
#include "movepicker.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace nnue_chess {

namespace {

constexpr std::array<int, 7> PIECE_ORDER_VAL = {100, 320, 330, 500, 900, 20000, 0};
constexpr std::array<int, 7> SEE_VAL = {100, 320, 330, 500, 900, 20000, 0};
constexpr int HIST_MAX = 16384;
constexpr int CORR_MAX = 16384;
constexpr int CORR_SCALE = 128;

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

Searcher::Searcher()
    : tt_(64),
      cont_history_(12ULL * 64ULL * 12ULL * 64ULL, 0),
      corrhist_(2ULL * CORRHIST_SIZE, 0),
      non_pawn_corrhist_(4ULL * CORRHIST_SIZE, 0),
      minor_corrhist_(2ULL * CORRHIST_SIZE, 0) {
    init_lmr_table();
}

void Searcher::clear_tt() {
    tt_.clear();
    for (auto& k : killers_) k = {MOVE_NONE, MOVE_NONE};
    for (auto& row : countermove_) row.fill(MOVE_NONE);
    for (auto& side : history_) {
        for (auto& row : side) row.fill(0);
    }
    for (auto& p : cap_history_) {
        for (auto& sq : p) sq.fill(0);
    }
    std::fill(cont_history_.begin(), cont_history_.end(), 0);
    std::fill(corrhist_.begin(), corrhist_.end(), 0);
    std::fill(non_pawn_corrhist_.begin(), non_pawn_corrhist_.end(), 0);
    std::fill(minor_corrhist_.begin(), minor_corrhist_.end(), 0);
    for (auto& s : cont_corrhist_) {
        for (auto& p : s) p.fill(0);
    }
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

int Searcher::quiet_history_score(Color us, Piece moved_piece, Move m, int ply) const {
    int h = history_[static_cast<uint8_t>(us)][move_from(m)][move_to(m)];
    if (moved_piece < NO_PIECE) {
        Square to = move_to(m);
        if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE && ss_[ply - 1].move != MOVE_NONE) {
            h += cont_history_[cont_hist_idx(ss_[ply - 1].moved_piece, move_to(ss_[ply - 1].move),
                                             moved_piece, to)];
        }
        if (ply >= 2 && ss_[ply - 2].moved_piece < NO_PIECE && ss_[ply - 2].move != MOVE_NONE) {
            h += cont_history_[cont_hist_idx(ss_[ply - 2].moved_piece, move_to(ss_[ply - 2].move),
                                             moved_piece, to)];
        }
    }
    return h;
}

void Searcher::update_quiet_histories(Color us, Piece moved_piece, Move m, int ply, int bonus) {
    update_gravity(history_[static_cast<uint8_t>(us)][move_from(m)][move_to(m)], bonus);
    if (moved_piece < NO_PIECE) {
        Square to = move_to(m);
        if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE && ss_[ply - 1].move != MOVE_NONE) {
            update_gravity(cont_history_[cont_hist_idx(ss_[ply - 1].moved_piece,
                                                       move_to(ss_[ply - 1].move),
                                                       moved_piece, to)],
                           bonus);
        }
        if (ply >= 2 && ss_[ply - 2].moved_piece < NO_PIECE && ss_[ply - 2].move != MOVE_NONE) {
            update_gravity(cont_history_[cont_hist_idx(ss_[ply - 2].moved_piece,
                                                       move_to(ss_[ply - 2].move),
                                                       moved_piece, to)],
                           bonus);
        }
    }
}

void Searcher::update_capture_history(Piece moved_piece, Square to, PieceType captured_pt, int bonus) {
    if (moved_piece < NO_PIECE && static_cast<int>(captured_pt) < 6) {
        update_gravity(cap_history_[static_cast<uint8_t>(moved_piece)][to][static_cast<uint8_t>(captured_pt)],
                       bonus);
    }
}

int Searcher::apply_corrhist(const Position& pos, int raw_eval, int ply) const {
    if (std::abs(raw_eval) >= MATE_IN_MAX_PLY) return raw_eval;
    size_t stm = static_cast<size_t>(pos.side_to_move());
    size_t p_idx = stm * CORRHIST_SIZE + (pos.pawn_hash() & CORRHIST_MASK);
    size_t npw_idx = (stm * 2ULL + 0ULL) * CORRHIST_SIZE + (pos.non_pawn_hash(WHITE) & CORRHIST_MASK);
    size_t npb_idx = (stm * 2ULL + 1ULL) * CORRHIST_SIZE + (pos.non_pawn_hash(BLACK) & CORRHIST_MASK);
    size_t min_idx = stm * CORRHIST_SIZE + (pos.minor_hash() & CORRHIST_MASK);

    int total = 35 * static_cast<int>(corrhist_[p_idx]) +
                20 * static_cast<int>(non_pawn_corrhist_[npw_idx]) +
                20 * static_cast<int>(non_pawn_corrhist_[npb_idx]) +
                15 * static_cast<int>(minor_corrhist_[min_idx]);
    if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE && ss_[ply - 1].move != MOVE_NONE) {
        total += 10 * static_cast<int>(
                          cont_corrhist_[stm][static_cast<uint8_t>(ss_[ply - 1].moved_piece)]
                                        [move_to(ss_[ply - 1].move)]);
    }
    int corr = (total * params_.corrhist_weight) / (CORR_SCALE * 100 * 128);
    return std::clamp(raw_eval + corr, -MATE_IN_MAX_PLY + 1, MATE_IN_MAX_PLY - 1);
}

void Searcher::update_corrhist(const Position& pos, int diff, int depth, int ply) {
    int weight = std::min(depth * depth + 2 * depth + 1, 128);
    int scaled_diff = std::clamp(diff * CORR_SCALE, -CORR_MAX, CORR_MAX);
    auto update_entry = [&](int16_t& entry) {
        int cur = static_cast<int>(entry);
        int next = (cur * (256 - weight) + scaled_diff * weight) / 256;
        entry = static_cast<int16_t>(std::clamp(next, -CORR_MAX, CORR_MAX));
    };

    size_t stm = static_cast<size_t>(pos.side_to_move());
    update_entry(corrhist_[stm * CORRHIST_SIZE + (pos.pawn_hash() & CORRHIST_MASK)]);
    update_entry(non_pawn_corrhist_[(stm * 2ULL + 0ULL) * CORRHIST_SIZE +
                                    (pos.non_pawn_hash(WHITE) & CORRHIST_MASK)]);
    update_entry(non_pawn_corrhist_[(stm * 2ULL + 1ULL) * CORRHIST_SIZE +
                                    (pos.non_pawn_hash(BLACK) & CORRHIST_MASK)]);
    update_entry(minor_corrhist_[stm * CORRHIST_SIZE + (pos.minor_hash() & CORRHIST_MASK)]);
    if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE && ss_[ply - 1].move != MOVE_NONE) {
        update_entry(cont_corrhist_[stm][static_cast<uint8_t>(ss_[ply - 1].moved_piece)]
                                   [move_to(ss_[ply - 1].move)]);
    }
}

int Searcher::score_capture(const Position& pos, Move m) const {
    Piece moved = pos.piece_on(move_from(m));
    int score = 0;
    if (is_capture(m)) {
        PieceType attacker = (moved < NO_PIECE) ? piece_type(moved) : PAWN;
        PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
        int mvv = PIECE_ORDER_VAL[victim] * 10 - PIECE_ORDER_VAL[attacker];
        int ch = (moved < NO_PIECE && static_cast<int>(victim) < 6)
                     ? static_cast<int>(cap_history_[static_cast<uint8_t>(moved)][move_to(m)]
                                                    [static_cast<uint8_t>(victim)])
                     : 0;
        score += mvv + ch / 8;
    }
    if (is_promotion(m)) {
        score += 50000 + PIECE_ORDER_VAL[promo_piece_type(m)];
    }
    return score;
}

int Searcher::qsearch(Position& pos, const NNUENetwork& net, int ply, int alpha, int beta) {
    if ((nodes_ & 1023ULL) == 0) check_limits();
    if (time_up_) return 0;

    ++nodes_;

    if (pos.is_repetition(ply) || pos.is_insufficient_material()) {
        return 0;
    }

    bool is_pv = (beta - alpha) > 1;
    bool in_chk = pos.in_check();
    if (ply >= MAX_PLY - 1) {
        return apply_corrhist(pos, evaluate(pos, net, nnue_stack_), ply);
    }

    int orig_alpha = alpha;
    Move tt_move = MOVE_NONE;
    TTEntry tte;
    if (tt_.probe(pos.hash(), tte)) {
        tt_move = tte.move;
        if (!is_pv) {
            int tt_score = score_from_tt(tte.score, ply);
            if (tte.bound == BOUND_EXACT) return tt_score;
            if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
            if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    int stand_pat = -INF_SCORE;
    if (!in_chk) {
        if (pos.is_fifty_move_draw()) return 0;
        stand_pat = apply_corrhist(pos, evaluate(pos, net, nnue_stack_), ply);
        if (stand_pat >= beta) return stand_pat;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    int best_score = in_chk ? -INF_SCORE : stand_pat;
    Move best_move = MOVE_NONE;

    Color us = pos.side_to_move();
    Move k1 = (ply < MAX_PLY) ? killers_[ply][0] : MOVE_NONE;
    Move k2 = (ply < MAX_PLY) ? killers_[ply][1] : MOVE_NONE;
    Move cm = MOVE_NONE;
    if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE && ss_[ply - 1].move != MOVE_NONE) {
        cm = countermove_[static_cast<uint8_t>(ss_[ply - 1].moved_piece)][move_to(ss_[ply - 1].move)];
    }

    MovePicker picker(
        pos, tt_move, k1, k2, cm,
        [&](Move m) { return score_capture(pos, m); },
        [&](Move m) { return quiet_history_score(us, pos.piece_on(move_from(m)), m, ply); },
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
            return 0;
        }
        // Never delta-prune or SEE-prune captures that deliver check.
        if ((delta_prune_candidate || see_prune_candidate) && !pos.in_check()) {
            pos.unmake_move();
            continue;
        }
        if (net.is_loaded()) nnue_stack_.push_apply(net, pos, dirty);

        ss_[ply].move = m;
        ss_[ply].moved_piece = moved_piece;

        int score = -qsearch(pos, net, ply + 1, -beta, -alpha);

        if (net.is_loaded()) nnue_stack_.pop();
        pos.unmake_move();

        if (time_up_) return 0;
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

    if (!time_up_) {
        TTBound bound = BOUND_UPPER;
        if (best_score >= beta) bound = BOUND_LOWER;
        else if (best_score > orig_alpha) bound = BOUND_EXACT;
        tt_.store(pos.hash(), best_move, score_to_tt(best_score, ply), 0, bound);
    }

    return best_score;
}

int Searcher::alphabeta(Position& pos, const NNUENetwork& net, int depth, int ply,
                        int alpha, int beta, bool allow_null) {
    if ((nodes_ & 1023ULL) == 0) check_limits();
    if (time_up_) return 0;

    bool is_root = (ply == 0);
    bool is_pv = (beta - alpha) > 1;
    bool in_chk = pos.in_check();
    Move excluded = ss_[ply].excluded_move;

    if (!is_root) {
        if (pos.is_repetition(ply) || pos.is_insufficient_material()) return 0;
        // Under FIDE rules, checkmate on halfmove_clock == 100 overrides the 50-move draw.
        if (pos.is_fifty_move_draw() && !in_chk) return 0;
        if (ply >= MAX_PLY - 1) return apply_corrhist(pos, evaluate(pos, net, nnue_stack_), ply);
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
    bool tt_hit = false;
    int tt_score = 0;

    if (excluded == MOVE_NONE) {
        tt_hit = tt_.probe(pos.hash(), tte);
        if (tt_hit) {
            tt_move = tte.move;
            tt_score = score_from_tt(tte.score, ply);
            if (!is_root && !is_pv && tte.depth >= depth) {
                if (tte.bound == BOUND_EXACT) return tt_score;
                if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
                if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
            }
        }
    }

    // Internal Iterative Reductions (IIR)
    if (depth >= 4 && tt_move == MOVE_NONE && excluded == MOVE_NONE) {
        --depth;
    }

    int raw_eval = 0;
    int static_eval = 0;
    bool improving = false;

    if (!in_chk) {
        raw_eval = evaluate(pos, net, nnue_stack_);
        static_eval = apply_corrhist(pos, raw_eval, ply);
        ss_[ply].static_eval = static_eval;
        improving = (ply >= 2 && static_eval > ss_[ply - 2].static_eval);

        // Refine eval using TT bound when available (without mutating ss_[ply].static_eval)
        int eval = static_eval;
        if (tt_hit && std::abs(tt_score) < MATE_IN_MAX_PLY) {
            if ((tte.bound == BOUND_LOWER && tt_score > eval) ||
                (tte.bound == BOUND_UPPER && tt_score < eval) ||
                tte.bound == BOUND_EXACT) {
                eval = tt_score;
            }
        }

        if (!is_pv && excluded == MOVE_NONE) {
            // Reverse futility pruning (static null move)
            int rfp_margin = params_.rfp_margin * std::max(1, depth - (improving ? 1 : 0));
            if (depth <= 6 && eval - rfp_margin >= beta &&
                std::abs(beta) < MATE_IN_MAX_PLY) {
                return eval;
            }

            // Razoring at shallow depth
            if (depth <= 2 && eval + params_.razoring_margin * depth <= alpha &&
                std::abs(alpha) < MATE_IN_MAX_PLY) {
                int qscore = qsearch(pos, net, ply, alpha, beta);
                if (time_up_) return 0;
                if (qscore <= alpha) return qscore;
            }

            // Null move pruning
            if (allow_null && depth >= 3 && eval >= beta &&
                pos.has_non_pawn_material(pos.side_to_move())) {
                int R = params_.nmp_base_red + depth / 4 + std::clamp((eval - beta) / 200, 0, 3);
                ss_[ply].move = MOVE_NONE;
                ss_[ply].moved_piece = NO_PIECE;
                pos.make_null_move();
                int score = -alphabeta(pos, net, depth - 1 - R, ply + 1, -beta, -beta + 1, false);
                pos.unmake_null_move();
                if (time_up_) return 0;
                if (score >= beta) {
                    return (score >= MATE_IN_MAX_PLY) ? beta : score;
                }
            }

            // ProbCut: shallow reduced search on winning captures
            if (depth >= 5 && std::abs(beta) < MATE_IN_MAX_PLY) {
                int pc_beta = std::min(beta + params_.probcut_margin, MATE_IN_MAX_PLY - 1);
                int pc_depth = depth - 4;
                if (!tt_hit || tte.depth < pc_depth || tt_score >= pc_beta) {
                    MovePicker pc_picker(
                        pos, tt_move, MOVE_NONE, MOVE_NONE, MOVE_NONE,
                        [&](Move m) { return score_capture(pos, m); },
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
                        if (net.is_loaded()) nnue_stack_.push_apply(net, pos, pc_dirty);
                        ss_[ply].move = m;
                        ss_[ply].moved_piece = mp;

                        int pc_score = -qsearch(pos, net, ply + 1, -pc_beta, -pc_beta + 1);
                        if (!time_up_ && pc_score >= pc_beta) {
                            pc_score = -alphabeta(pos, net, pc_depth, ply + 1, -pc_beta, -pc_beta + 1, true);
                        }

                        if (net.is_loaded()) nnue_stack_.pop();
                        pos.unmake_move();
                        if (time_up_) return 0;
                        if (pc_score >= pc_beta) {
                            tt_.store(pos.hash(), m, score_to_tt(pc_score, ply), pc_depth + 1, BOUND_LOWER);
                            return pc_score;
                        }
                    }
                }
            }
        }
    } else {
        ss_[ply].static_eval = (ply >= 2) ? ss_[ply - 2].static_eval : 0;
    }

    Color us = pos.side_to_move();
    Move k1 = (ply < MAX_PLY) ? killers_[ply][0] : MOVE_NONE;
    Move k2 = (ply < MAX_PLY) ? killers_[ply][1] : MOVE_NONE;
    Move cm = MOVE_NONE;
    if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE && ss_[ply - 1].move != MOVE_NONE) {
        cm = countermove_[static_cast<uint8_t>(ss_[ply - 1].moved_piece)][move_to(ss_[ply - 1].move)];
    }

    MovePicker picker(
        pos, (excluded == MOVE_NONE) ? tt_move : MOVE_NONE, k1, k2, cm,
        [&](Move m) { return score_capture(pos, m); },
        [&](Move m) { return quiet_history_score(us, pos.piece_on(move_from(m)), m, ply); },
        [&](Move m) {
            Piece moved = pos.piece_on(move_from(m));
            PieceType attacker = (moved < NO_PIECE) ? piece_type(moved) : PAWN;
            PieceType victim = is_ep(m) ? PAWN : piece_type(pos.piece_on(move_to(m)));
            return (PIECE_ORDER_VAL[victim] >= PIECE_ORDER_VAL[attacker]) || see_ge(pos, m, 0);
        },
        false);

    Move quiet_tried[MAX_MOVES];
    Piece quiet_pieces[MAX_MOVES];
    int quiet_count = 0;

    Move cap_tried[MAX_MOVES];
    Piece cap_pieces[MAX_MOVES];
    PieceType cap_victims[MAX_MOVES];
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
                // Late Move Pruning (LMP) — also tells MovePicker to skip remaining quiets!
                if (!is_pv && depth <= 4) {
                    int lmp_limit = (params_.lmp_base + depth * depth) / (improving ? 1 : 2);
                    if (quiet_count >= lmp_limit) {
                        picker.skip_quiets();
                        continue;
                    }
                }
                // Quiet SEE pruning at shallow depths
                if (depth <= 5 && !see_ge(pos, m, -50 * depth * depth)) continue;
            } else if (capture && !promo) {
                // Bad-capture SEE pruning at shallow depths
                if (depth <= 6 && !see_ge(pos, m, -90 * depth)) continue;
            }
        }

        // Singular Extensions + Multi-Cut on TT move
        int extension = 0;
        if (!is_root && depth >= 8 && m == tt_move && excluded == MOVE_NONE &&
            tt_hit && tte.depth >= depth - 3 &&
            (tte.bound == BOUND_LOWER || tte.bound == BOUND_EXACT) &&
            std::abs(tt_score) < MATE_IN_MAX_PLY && ply < MAX_PLY - 4) {
            int s_beta = std::max(-MATE_IN_MAX_PLY + 1, tt_score - 2 * depth);
            int s_depth = (depth - 1) / 2;

            ss_[ply].excluded_move = tt_move;
            int s_score = alphabeta(pos, net, s_depth, ply, s_beta - 1, s_beta, true);
            ss_[ply].excluded_move = MOVE_NONE;
            if (time_up_) return 0;

            if (s_score < s_beta) {
                extension = 1;
            } else if (s_beta >= beta) {
                // Multi-Cut: alternative moves already beat beta
                return s_beta;
            }
        }

        pos.make_move(m, net.is_loaded() ? &dirty : nullptr);
        if (pos.in_check(us)) {
            pos.unmake_move();
            continue;
        }
        if (!is_root && in_chk && pos.is_fifty_move_draw()) {
            pos.unmake_move();
            return 0;
        }

        bool gives_check = pos.in_check();

        // Futility pruning on quiet non-checking moves at shallow depth
        if (!is_root && legal_moves > 0 && best_score > -MATE_IN_MAX_PLY &&
            !is_pv && !in_chk && !gives_check && quiet && depth <= 6 &&
            static_eval + params_.futility_margin * depth <= alpha) {
            pos.unmake_move();
            continue;
        }

        if (net.is_loaded()) nnue_stack_.push_apply(net, pos, dirty);

        ss_[ply].move = m;
        ss_[ply].moved_piece = moved_piece;

        ++legal_moves;
        int new_depth = depth - 1 + extension;
        uint64_t nodes_before_move = nodes_;

        int score = 0;
        if (legal_moves == 1) {
            score = -alphabeta(pos, net, new_depth, ply + 1, -beta, -alpha, true);
        } else {
            int reduction = 0;
            if (depth >= 3 && legal_moves >= 3 && quiet && !in_chk && !gives_check) {
                int d_idx = std::min(depth, MAX_PLY - 1);
                int m_idx = std::min(legal_moves, MAX_MOVES - 1);
                reduction = lmr_table_[d_idx][m_idx];
                if (is_pv) reduction -= 1;
                if (!improving) reduction += 1;
                int qh = quiet_history_score(us, moved_piece, m, ply);
                reduction -= std::clamp(qh / 4096, -2, 2);
                reduction = std::clamp(reduction, 0, std::max(0, new_depth - 1));
            }

            // Reduced zero-window search
            score = -alphabeta(pos, net, new_depth - reduction, ply + 1, -alpha - 1, -alpha, true);

            // Re-search at full depth if reduced search beat alpha
            if (score > alpha && reduction > 0) {
                score = -alphabeta(pos, net, new_depth, ply + 1, -alpha - 1, -alpha, true);
            }
            // Full PV re-search if zero-window beat alpha inside PV node
            if (score > alpha && score < beta) {
                score = -alphabeta(pos, net, new_depth, ply + 1, -beta, -alpha, true);
            }
        }

        if (net.is_loaded()) nnue_stack_.pop();
        pos.unmake_move();

        if (is_root) {
            root_nodes_[move_from(m)][move_to(m)] += (nodes_ - nodes_before_move);
        }

        if (time_up_) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    int bonus = std::min(depth * depth * 16 + depth * 32, 2000);
                    if (quiet) {
                        if (ply < MAX_PLY) {
                            if (killers_[ply][0] != m) {
                                killers_[ply][1] = killers_[ply][0];
                                killers_[ply][0] = m;
                            }
                            if (ply >= 1 && ss_[ply - 1].moved_piece < NO_PIECE &&
                                ss_[ply - 1].move != MOVE_NONE) {
                                countermove_[static_cast<uint8_t>(ss_[ply - 1].moved_piece)]
                                            [move_to(ss_[ply - 1].move)] = m;
                            }
                        }
                        update_quiet_histories(us, moved_piece, m, ply, bonus);
                        // History malus for previously tried quiet moves that failed to cut off
                        for (int q = 0; q < quiet_count; ++q) {
                            update_quiet_histories(us, quiet_pieces[q], quiet_tried[q], ply, -bonus);
                        }
                    } else if (capture) {
                        update_capture_history(moved_piece, move_to(m), captured_pt, bonus);
                    }
                    // Capture history malus for previously tried captures
                    for (int c = 0; c < cap_count; ++c) {
                        update_capture_history(cap_pieces[c], move_to(cap_tried[c]), cap_victims[c], -bonus);
                    }
                    break;
                }
            }
        }

        if (quiet && quiet_count < MAX_MOVES) {
            quiet_tried[quiet_count] = m;
            quiet_pieces[quiet_count] = moved_piece;
            ++quiet_count;
        } else if (capture && cap_count < MAX_MOVES) {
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

    if (excluded == MOVE_NONE && !time_up_) {
        TTBound bound = BOUND_EXACT;
        if (best_score <= orig_alpha) bound = BOUND_UPPER;
        else if (best_score >= beta) bound = BOUND_LOWER;
        tt_.store(pos.hash(), best_move, score_to_tt(best_score, ply), depth, bound);

        // Update Pawn Correction History on quiet/non-tactical outcomes
        bool best_is_quiet = (best_move == MOVE_NONE) || (!is_capture(best_move) && !is_promotion(best_move));
        if (!in_chk && best_is_quiet && std::abs(best_score) < MATE_IN_MAX_PLY) {
            bool should_update =
                (bound == BOUND_EXACT) ||
                (bound == BOUND_LOWER && best_score > static_eval) ||
                (bound == BOUND_UPPER && best_score < static_eval);
            if (should_update) {
                update_corrhist(pos, best_score - raw_eval, depth, ply);
            }
        }
    }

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
    for (auto& e : ss_) e = SearchStackEntry{};
    for (auto& k : killers_) k = {MOVE_NONE, MOVE_NONE};
    for (auto& side : history_) {
        for (auto& row : side) {
            for (int16_t& v : row) v = static_cast<int16_t>(v / 2);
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
            emit_line("info depth 0 score mate 0");
        } else {
            res.score = 0;
            emit_line("info depth 0 score cp 0");
        }
        return res;
    }
    res.best_move = legal[0];

    int max_d = std::clamp(limits.max_depth, 1, MAX_PLY - 1);
    int prev_score = 0;
    Move prev_best_move = MOVE_NONE;
    int best_move_stability = 0;

    for (int d = 1; d <= max_d; ++d) {
        for (auto& row : root_nodes_) row.fill(0);
        uint64_t iter_start_nodes = nodes_;

        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        int delta = params_.asp_window;

        if (d >= 4 && std::abs(prev_score) < MATE_IN_MAX_PLY) {
            alpha = std::max(-INF_SCORE, prev_score - delta);
            beta = std::min(INF_SCORE, prev_score + delta);
        }

        int score = 0;
        while (true) {
            score = alphabeta(pos, net, d, 0, alpha, beta, true);
            if (time_up_) break;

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

        if (time_up_) break;

        int prev_iter_score = prev_score;
        prev_score = score;
        res.score = score;
        res.depth = d;

        TTEntry root_tte;
        if (tt_.probe(pos.hash(), root_tte) && root_tte.move != MOVE_NONE) {
            for (int i = 0; i < legal_count; ++i) {
                if (legal[i] == root_tte.move) {
                    res.best_move = root_tte.move;
                    break;
                }
            }
        }
        if (res.best_move == prev_best_move) {
            ++best_move_stability;
        } else {
            prev_best_move = res.best_move;
            best_move_stability = 0;
        }

        auto now = std::chrono::steady_clock::now();
        int64_t elapsed = std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
        uint64_t nps = (nodes_ * 1000ULL) / static_cast<uint64_t>(elapsed);

        if (print_uci_info) {
            std::string line = "info depth " + std::to_string(d);
            if (std::abs(score) > MATE_IN_MAX_PLY) {
                int plies = MATE_SCORE - std::abs(score);
                int moves_to_mate = (plies + 1) / 2;
                line += " score mate " + std::to_string(score > 0 ? moves_to_mate : -moves_to_mate);
            } else {
                line += " score cp " + std::to_string(score);
            }
            line += " nodes " + std::to_string(nodes_) +
                    " nps " + std::to_string(nps) +
                    " time " + std::to_string(elapsed) +
                    " pv " + move_to_uci(res.best_move);
            emit_line(line);
        }

        if (soft_limit_ms_ > 0) {
            int64_t dynamic_soft = soft_limit_ms_;
            if (limits.has_clock && limits.move_time_ms == 0 && limits.time_ms >= 1000 && d >= 5) {
                uint64_t iter_nodes = std::max<uint64_t>(1, nodes_ - iter_start_nodes);
                uint64_t bm_nodes = root_nodes_[move_from(res.best_move)][move_to(res.best_move)];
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

    auto end = std::chrono::steady_clock::now();
    res.nodes = nodes_;
    res.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start_time_).count();
    return res;
}

}  // namespace nnue_chess
