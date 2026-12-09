#pragma once

#include "movegen.hpp"
#include "position.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace nnue_chess {

// Heap-hosted per-ply scratch buffers owned by SearchWorker so deep searches
// stay well within small secondary-thread stacks (e.g. 512 KB on macOS).
struct MovePickerScratch {
    Move moves[MAX_MOVES];
    int scores[MAX_MOVES];
    Move bad_caps[MAX_MOVES];
    int bad_scores[MAX_MOVES];
};

// Lazy staged move picker avoiding quiet move generation & scoring on early cutoffs.
template <typename CapScorer, typename QuietScorer, typename SeeFn>
class MovePicker {
public:
    enum Stage : uint8_t {
        STAGE_TT = 0,
        STAGE_GEN_CAPTURES,
        STAGE_GOOD_CAPTURES,
        STAGE_KILLER_1,
        STAGE_KILLER_2,
        STAGE_COUNTERMOVE,
        STAGE_GEN_QUIETS,
        STAGE_QUIETS,
        STAGE_BAD_CAPTURES,
        STAGE_DONE
    };

    MovePicker(const Position& pos, MovePickerScratch& scratch, Move tt_move, Move killer1,
               Move killer2, Move countermove, CapScorer cap_scorer, QuietScorer quiet_scorer,
               SeeFn see_ge_zero, bool captures_only = false)
        : pos_(pos),
          scratch_(scratch),
          tt_move_(tt_move),
          killer1_(killer1),
          killer2_(killer2),
          countermove_(countermove),
          cap_scorer_(cap_scorer),
          quiet_scorer_(quiet_scorer),
          see_ge_zero_(see_ge_zero),
          captures_only_(captures_only),
          stage_(STAGE_TT) {}

    void skip_quiets() { skip_quiets_ = true; }
    bool last_was_bad_capture() const { return last_bad_cap_; }

    Move next() {
        last_bad_cap_ = false;
        while (stage_ != STAGE_DONE) {
            switch (stage_) {
                case STAGE_TT: {
                    stage_ = STAGE_GEN_CAPTURES;
                    if (tt_move_ != MOVE_NONE) {
                        bool ok = !captures_only_ || is_capture(tt_move_) || is_promotion(tt_move_);
                        if (ok && pos_.is_pseudo_legal(tt_move_)) {
                            return tt_move_;
                        }
                    }
                    break;
                }
                case STAGE_GEN_CAPTURES: {
                    int n = generate_captures(pos_, scratch_.moves, !captures_only_);
                    cap_count_ = 0;
                    bad_cap_count_ = 0;
                    for (int i = 0; i < n; ++i) {
                        Move m = scratch_.moves[i];
                        if (m == tt_move_) continue;
                        int score = cap_scorer_(m);
                        bool good = is_promotion(m) ? (promo_piece_type(m) == QUEEN)
                                                    : see_ge_zero_(m);
                        if (good) {
                            scratch_.moves[cap_count_] = m;
                            scratch_.scores[cap_count_] = score;
                            ++cap_count_;
                        } else {
                            scratch_.bad_caps[bad_cap_count_] = m;
                            scratch_.bad_scores[bad_cap_count_] = score;
                            ++bad_cap_count_;
                        }
                    }
                    cur_idx_ = 0;
                    stage_ = STAGE_GOOD_CAPTURES;
                    break;
                }
                case STAGE_GOOD_CAPTURES: {
                    if (cur_idx_ < cap_count_) {
                        Move m = pick_best(scratch_.moves, scratch_.scores, cap_count_, cur_idx_++);
                        return m;
                    }
                    stage_ = captures_only_ ? STAGE_BAD_CAPTURES : STAGE_KILLER_1;
                    cur_idx_ = 0;
                    break;
                }
                case STAGE_KILLER_1: {
                    stage_ = STAGE_KILLER_2;
                    if (!skip_quiets_ && killer1_ != MOVE_NONE && killer1_ != tt_move_ &&
                        !is_capture(killer1_) && !is_promotion(killer1_) &&
                        pos_.is_pseudo_legal(killer1_)) {
                        yielded_k1_ = killer1_;
                        return killer1_;
                    }
                    break;
                }
                case STAGE_KILLER_2: {
                    stage_ = STAGE_COUNTERMOVE;
                    if (!skip_quiets_ && killer2_ != MOVE_NONE && killer2_ != tt_move_ &&
                        killer2_ != yielded_k1_ && !is_capture(killer2_) &&
                        !is_promotion(killer2_) && pos_.is_pseudo_legal(killer2_)) {
                        yielded_k2_ = killer2_;
                        return killer2_;
                    }
                    break;
                }
                case STAGE_COUNTERMOVE: {
                    stage_ = STAGE_GEN_QUIETS;
                    if (!skip_quiets_ && countermove_ != MOVE_NONE && countermove_ != tt_move_ &&
                        countermove_ != yielded_k1_ && countermove_ != yielded_k2_ &&
                        !is_capture(countermove_) && !is_promotion(countermove_) &&
                        pos_.is_pseudo_legal(countermove_)) {
                        yielded_cm_ = countermove_;
                        return countermove_;
                    }
                    break;
                }
                case STAGE_GEN_QUIETS: {
                    if (skip_quiets_) {
                        cur_idx_ = 0;
                        stage_ = STAGE_BAD_CAPTURES;
                        break;
                    }
                    int n = generate_quiets(pos_, scratch_.moves);
                    quiet_count_ = 0;
                    for (int i = 0; i < n; ++i) {
                        Move m = scratch_.moves[i];
                        if (m == tt_move_ || m == yielded_k1_ || m == yielded_k2_ || m == yielded_cm_) {
                            continue;
                        }
                        scratch_.moves[quiet_count_] = m;
                        scratch_.scores[quiet_count_] = quiet_scorer_(m);
                        ++quiet_count_;
                    }
                    cur_idx_ = 0;
                    stage_ = STAGE_QUIETS;
                    break;
                }
                case STAGE_QUIETS: {
                    if (!skip_quiets_ && cur_idx_ < quiet_count_) {
                        return pick_best(scratch_.moves, scratch_.scores, quiet_count_, cur_idx_++);
                    }
                    cur_idx_ = 0;
                    stage_ = STAGE_BAD_CAPTURES;
                    break;
                }
                case STAGE_BAD_CAPTURES: {
                    if (cur_idx_ < bad_cap_count_) {
                        last_bad_cap_ = true;
                        return pick_best(scratch_.bad_caps, scratch_.bad_scores, bad_cap_count_, cur_idx_++);
                    }
                    stage_ = STAGE_DONE;
                    break;
                }
                case STAGE_DONE:
                    break;
            }
        }
        return MOVE_NONE;
    }

private:
    static Move pick_best(Move* arr, int* sc, int count, int idx) {
        int best = idx;
        for (int i = idx + 1; i < count; ++i) {
            if (sc[i] > sc[best]) best = i;
        }
        if (best != idx) {
            std::swap(arr[idx], arr[best]);
            std::swap(sc[idx], sc[best]);
        }
        return arr[idx];
    }

    const Position& pos_;
    MovePickerScratch& scratch_;
    Move tt_move_;
    Move killer1_;
    Move killer2_;
    Move countermove_;
    Move yielded_k1_ = MOVE_NONE;
    Move yielded_k2_ = MOVE_NONE;
    Move yielded_cm_ = MOVE_NONE;
    CapScorer cap_scorer_;
    QuietScorer quiet_scorer_;
    SeeFn see_ge_zero_;
    bool captures_only_ = false;
    bool skip_quiets_ = false;
    bool last_bad_cap_ = false;
    Stage stage_ = STAGE_TT;

    int cap_count_ = 0;
    int quiet_count_ = 0;
    int bad_cap_count_ = 0;
    int cur_idx_ = 0;
};

}  // namespace nnue_chess
