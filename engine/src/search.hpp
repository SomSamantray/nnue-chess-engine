#pragma once

#include "eval.hpp"
#include "movepicker.hpp"
#include "nnue.hpp"
#include "position.hpp"
#include "tt.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <ostream>
#include <vector>

namespace nnue_chess {

struct SearchParams {
    // 50 hardware-neutral search/pruning/LMR/corrhist/history parameters (NO time-management constants!)
    // Defaults tuned via 5,120-game SPSA on tuning.epd (+20.9 Elo on held-out validation.epd)
    int rfp_margin = 83;          // Reverse futility pruning margin per depth
    int rfp_ttpv_bonus = 35;      // RFP extra margin on tt_pv nodes
    int rfp_max_depth = 6;        // RFP maximum depth
    int razoring_margin = 277;    // Shallow razoring margin per depth
    int nmp_base_red = 3;         // Null-move pruning base reduction
    int nmp_depth_div = 4;        // NMP depth divisor
    int nmp_eval_div = 200;       // NMP (eval - beta) divisor
    int probcut_margin = 201;     // ProbCut beta margin
    int probcut_min_depth = 5;    // ProbCut minimum depth
    int delta_margin = 205;       // Quiescence delta pruning margin
    int futility_margin = 122;    // Quiet futility pruning margin per depth
    int futility_max_depth = 6;   // Quiet futility maximum depth
    int lmp_base = 3;             // Late Move Pruning base move count
    int lmp_max_depth = 4;        // LMP maximum depth
    int quiet_see_margin = 50;    // Quiet SEE pruning coeff (-margin * d * d)
    int cap_see_margin = 86;      // Capture SEE pruning coeff (-margin * d)
    int iir_min_depth = 4;        // Internal iterative reduction minimum depth
    int lmr_base = 75;            // LMR table base * 100
    int lmr_div = 226;            // LMR table divisor * 100
    int lmr_pv_red = 1024;        // LMR PV un-reduction (1024 = 1 ply)
    int lmr_ttpv_red = 498;       // LMR tt_pv un-reduction
    int lmr_non_improv = 1030;    // LMR !improving extra reduction
    int lmr_cutnode = 2056;       // LMR cut_node extra reduction
    int lmr_tt_cap = 1000;        // LMR !is_pv && tt_capture extra reduction
    int lmr_hist_div = 4136;      // LMR quiet history divisor
    int lmr_deeper_base = 62;     // Deeper LMR re-search base margin
    int lmr_deeper_mult = 2;      // Deeper LMR re-search depth multiplier
    int hindsight_swing = 121;    // Hindsight un-reduction negative eval swing
    int hindsight_min_red = 3;    // Hindsight minimum parent reduction
    int se_min_depth = 8;         // Singular extension minimum depth
    int se_depth_mult = 2;        // Singular beta depth multiplier
    int se_double_margin = 20;    // Double singular extension margin
    int asp_window = 35;          // Aspiration window initial half-width
    int corrhist_weight = 128;    // Global correction history scale (128 = 1.0x)
    int pawn_corr_weight = 29;    // Pawn corrhist sub-weight
    int nonpawn_corr_weight = 18; // Non-pawn W/B corrhist sub-weight
    int minor_corr_weight = 12;   // Minor corrhist sub-weight
    int major_corr_weight = 12;   // Major corrhist sub-weight
    int cont1_corr_weight = 8;    // 1-ply continuation corrhist sub-weight
    int cont2_corr_weight = 6;    // 2-ply continuation corrhist sub-weight
    int cont1_hist_weight = 128;  // 1-ply continuation history weight (128 = 1.0x)
    int cont2_hist_weight = 124;  // 2-ply continuation history weight (128 = 1.0x)
    int cont4_hist_weight = 64;   // 4-ply continuation history weight (128 = 1.0x)
    int hist_bonus_quad = 16;     // History bonus quadratic coeff
    int hist_bonus_lin = 33;      // History bonus linear coeff
    int hist_bonus_max = 2033;    // History bonus cap
    int tt_cutoff_quad = 9;       // Quiet TT-cutoff history bonus quad coeff
    int tt_cutoff_max = 993;      // Quiet TT-cutoff history bonus cap
    int caphist_div = 8;          // Capture history ordering divisor
    int corr_update_max = 127;    // Corrhist update weight cap
    int syzygy_probe_depth = 1;   // Minimum depth for interior Syzygy WDL probing
    int syzygy_probe_limit = 5;   // Maximum piece count for Syzygy probing
    int contempt = 0;             // Draw-avoidance bias in centipawns (-100..+100; 0 = neutral)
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
    bool ponder = false;
};

struct SearchResult {
    Move best_move = MOVE_NONE;
    Move ponder_move = MOVE_NONE;
    std::vector<Move> pv;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t tb_hits = 0;
    int64_t elapsed_ms = 0;
};

struct SearchStackEntry {
    int static_eval = TT_EVAL_NONE;
    Move move = MOVE_NONE;
    Piece moved_piece = NO_PIECE;
    Move excluded_move = MOVE_NONE;
    int double_extensions = 0;
    int reduction = 0;
};

struct SearchWorker {
    static constexpr size_t CORRHIST_SIZE = 16384;
    static constexpr size_t CORRHIST_MASK = CORRHIST_SIZE - 1;

    explicit SearchWorker(int tid = 0);
    void clear_heuristics();
    void prepare_for_search();

    int thread_id = 0;
    NNUEStack nnue_stack;
    std::array<SearchStackEntry, MAX_PLY + 4> ss{};
    std::array<std::array<Move, 2>, MAX_PLY> killers{};
    std::array<std::array<Move, 64>, 12> countermove{};
    std::array<std::array<std::array<int16_t, 64>, 64>, 2> history{};
    std::array<std::array<std::array<int16_t, 6>, 64>, 12> cap_history{};
    std::vector<int16_t> cont_history;       // [12 * 64 * 12 * 64] (1/2/4-ply)
    std::vector<int16_t> corrhist;           // [2 * CORRHIST_SIZE] (pawn)
    std::vector<int16_t> non_pawn_corrhist;  // [2 * 2 * CORRHIST_SIZE] (stm x piece_color)
    std::vector<int16_t> minor_corrhist;     // [2 * CORRHIST_SIZE] (knight/bishop/king)
    std::vector<int16_t> major_corrhist;     // [2 * CORRHIST_SIZE] (rook/queen/king)
    std::array<std::array<std::array<int16_t, 64>, 12>, 2> cont_corrhist{};
    std::array<std::array<std::array<int16_t, 64>, 12>, 2> cont2_corrhist{};
    std::array<std::array<uint64_t, 64>, 64> root_nodes{};
    std::vector<Move> pv_table;              // [MAX_PLY * MAX_PLY] triangular PV
    std::array<int, MAX_PLY + 4> pv_len{};
    std::array<MovePickerScratch, MAX_PLY + 4> main_mp_scratch{};
    std::array<MovePickerScratch, MAX_PLY + 4> aux_mp_scratch{};

    uint64_t local_nodes = 0;
    std::atomic<uint64_t> nodes{0};
    uint64_t local_tb_hits = 0;
    std::atomic<uint64_t> tb_hits{0};
    bool time_up = false;
};

class Searcher {
public:
    static constexpr size_t CORRHIST_SIZE = SearchWorker::CORRHIST_SIZE;
    static constexpr size_t CORRHIST_MASK = SearchWorker::CORRHIST_MASK;
    static constexpr int MAX_THREADS = 64;

    Searcher();

    void set_hash_mb(size_t mb) { tt_.resize_mb(mb); }
    void set_threads(int n);
    int threads() const { return num_threads_; }
    void clear_tt();
    void prepare_go(bool ponder);
    void request_stop() {
        stop_flag_.store(true, std::memory_order_release);
        pondering_.store(false, std::memory_order_release);
    }
    void ponderhit();

    SearchParams& params() { return params_; }
    const SearchParams& params() const { return params_; }

    static bool see_ge(const Position& pos, Move m, int threshold);

    SearchResult search(Position& pos, const NNUENetwork& net, const SearchLimits& limits,
                        bool print_uci_info = true, std::ostream* out = nullptr,
                        std::mutex* out_mtx = nullptr, bool flags_prepared = false);

private:
    int alphabeta(SearchWorker& w, Position& pos, const NNUENetwork& net, int depth, int ply,
                  int alpha, int beta, bool allow_null, bool cut_node);
    int qsearch(SearchWorker& w, Position& pos, const NNUENetwork& net, int ply, int alpha, int beta);
    int score_capture(const SearchWorker& w, const Position& pos, Move m) const;
    int quiet_history_score(const SearchWorker& w, Color us, Piece moved_piece, Move m, int ply) const;
    void update_quiet_histories(SearchWorker& w, Color us, Piece moved_piece, Move m, int ply, int bonus);
    void update_capture_history(SearchWorker& w, Piece moved_piece, Square to, PieceType captured_pt, int bonus);
    int apply_corrhist(const SearchWorker& w, const Position& pos, int raw_eval, int ply) const;
    void update_corrhist(SearchWorker& w, const Position& pos, int diff, int depth, int ply);
    void check_limits(SearchWorker& w);
    int draw_score(Color stm) const {
        if (params_.contempt == 0) return 0;
        return (stm == root_color_) ? -params_.contempt : params_.contempt;
    }
    int64_t elapsed_ms() const;
    uint64_t total_nodes() const;
    uint64_t total_tb_hits() const;
    void helper_loop(SearchWorker& w, Position pos, const NNUENetwork& net, int max_d);
    void init_lmr_table();

    TranspositionTable tt_;
    std::vector<std::unique_ptr<SearchWorker>> workers_;
    int num_threads_ = 1;
    SearchParams params_{};
    Color root_color_ = WHITE;
    std::array<std::array<int, MAX_MOVES>, MAX_PLY> lmr_table_{};

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> pondering_{false};
    std::atomic<int64_t> start_time_ns_{0};
    int tb_max_pieces_ = 0;
    uint64_t max_nodes_ = 0;
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
};

}  // namespace nnue_chess
