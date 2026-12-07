#pragma once

#include "eval.hpp"
#include "nnue.hpp"
#include "position.hpp"
#include "tt.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <ostream>

namespace nnue_chess {

struct SearchParams {
    int rfp_margin = 90;       // Reverse futility pruning margin per depth
    int nmp_base_red = 3;      // Null-move pruning base reduction
    int lmr_base = 75;         // LMR table base * 100
    int lmr_div = 225;         // LMR table divisor * 100
    int asp_window = 35;       // Aspiration window initial half-width
    int delta_margin = 200;    // Quiescence delta pruning margin
};

struct SearchLimits {
    int max_depth = MAX_PLY - 1;
    uint64_t max_nodes = 0;       // 0 = unlimited
    int64_t move_time_ms = 0;     // 0 = compute from clock
    int64_t time_ms = 0;          // remaining clock for side to move
    int64_t inc_ms = 0;           // increment for side to move
    int moves_to_go = 0;
    bool has_clock = false;
    bool infinite = false;
};

struct SearchResult {
    Move best_move = MOVE_NONE;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    int64_t elapsed_ms = 0;
};

class Searcher {
public:
    Searcher();

    void set_hash_mb(size_t mb) { tt_.resize_mb(mb); }
    void clear_tt() { tt_.clear(); }
    void request_stop() { stop_flag_.store(true, std::memory_order_relaxed); }

    SearchParams& params() { return params_; }
    const SearchParams& params() const { return params_; }

    SearchResult search(Position& pos, const NNUENetwork& net, const SearchLimits& limits,
                        bool print_uci_info = true, std::ostream* out = nullptr,
                        std::mutex* out_mtx = nullptr);

private:
    int alphabeta(Position& pos, const NNUENetwork& net, int depth, int ply,
                  int alpha, int beta, bool allow_null);
    int qsearch(Position& pos, const NNUENetwork& net, int ply, int alpha, int beta);
    int score_move(const Position& pos, Move m, Move tt_move, int ply) const;
    void pick_next_move(Move* moves, int* scores, int count, int index) const;
    void check_limits();
    void init_lmr_table();

    TranspositionTable tt_;
    NNUEStack nnue_stack_;
    SearchParams params_{};

    std::array<std::array<Move, 2>, MAX_PLY> killers_{};
    std::array<std::array<std::array<int, 64>, 64>, 2> history_{};
    std::array<std::array<int, MAX_MOVES>, MAX_PLY> lmr_table_{};

    std::atomic<bool> stop_flag_{false};
    bool time_up_ = false;
    uint64_t nodes_ = 0;
    uint64_t max_nodes_ = 0;
    std::chrono::steady_clock::time_point start_time_{};
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
};

}  // namespace nnue_chess
