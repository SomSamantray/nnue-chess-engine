#include "uci.hpp"
#include "datagen.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "syzygy.hpp"

#include <algorithm>
#include <charconv>
#include <sstream>

namespace nnue_chess {

namespace {

struct SearchSpinOpt {
    const char* name;
    int SearchParams::* field;
    int def_val;
    int min_val;
    int max_val;
};

static constexpr SearchSpinOpt SEARCH_SPIN_OPTS[] = {
    {"RFPMargin", &SearchParams::rfp_margin, 83, 30, 250},
    {"RFPTtPvBonus", &SearchParams::rfp_ttpv_bonus, 35, 0, 120},
    {"RFPMaxDepth", &SearchParams::rfp_max_depth, 6, 3, 10},
    {"RazoringMargin", &SearchParams::razoring_margin, 277, 100, 600},
    {"NMPBaseRed", &SearchParams::nmp_base_red, 3, 1, 5},
    {"NMPDepthDiv", &SearchParams::nmp_depth_div, 4, 2, 8},
    {"NMPEvalDiv", &SearchParams::nmp_eval_div, 200, 80, 400},
    {"ProbCutMargin", &SearchParams::probcut_margin, 201, 80, 450},
    {"ProbCutMinDepth", &SearchParams::probcut_min_depth, 5, 3, 8},
    {"DeltaMargin", &SearchParams::delta_margin, 205, 50, 500},
    {"FutilityMargin", &SearchParams::futility_margin, 122, 40, 300},
    {"FutilityMaxDepth", &SearchParams::futility_max_depth, 6, 3, 10},
    {"LMPBase", &SearchParams::lmp_base, 3, 1, 10},
    {"LMPMaxDepth", &SearchParams::lmp_max_depth, 4, 2, 8},
    {"QuietSEEMargin", &SearchParams::quiet_see_margin, 50, 15, 120},
    {"CapSEEMargin", &SearchParams::cap_see_margin, 86, 30, 200},
    {"IIRMinDepth", &SearchParams::iir_min_depth, 4, 2, 8},
    {"LMRBase", &SearchParams::lmr_base, 75, 0, 200},
    {"LMRDiv", &SearchParams::lmr_div, 226, 100, 400},
    {"LMRPvRed", &SearchParams::lmr_pv_red, 1024, 256, 2048},
    {"LMRTtPvRed", &SearchParams::lmr_ttpv_red, 498, 0, 1536},
    {"LMRNonImprov", &SearchParams::lmr_non_improv, 1030, 256, 2048},
    {"LMRCutNode", &SearchParams::lmr_cutnode, 2056, 512, 3072},
    {"LMRTtCap", &SearchParams::lmr_tt_cap, 1000, 0, 2048},
    {"LMRHistDiv", &SearchParams::lmr_hist_div, 4136, 1500, 12000},
    {"LMRDeeperBase", &SearchParams::lmr_deeper_base, 62, 15, 150},
    {"LMRDeeperMult", &SearchParams::lmr_deeper_mult, 2, 0, 8},
    {"HindsightSwing", &SearchParams::hindsight_swing, 121, 40, 300},
    {"HindsightMinRed", &SearchParams::hindsight_min_red, 3, 2, 6},
    {"SEMinDepth", &SearchParams::se_min_depth, 8, 5, 12},
    {"SEDepthMult", &SearchParams::se_depth_mult, 2, 1, 4},
    {"SEDoubleMargin", &SearchParams::se_double_margin, 20, 5, 80},
    {"AspWindow", &SearchParams::asp_window, 35, 10, 150},
    {"CorrHistWeight", &SearchParams::corrhist_weight, 128, 32, 256},
    {"PawnCorrWeight", &SearchParams::pawn_corr_weight, 29, 5, 64},
    {"NonPawnCorrWeight", &SearchParams::nonpawn_corr_weight, 18, 4, 48},
    {"MinorCorrWeight", &SearchParams::minor_corr_weight, 12, 0, 40},
    {"MajorCorrWeight", &SearchParams::major_corr_weight, 12, 0, 40},
    {"Cont1CorrWeight", &SearchParams::cont1_corr_weight, 8, 0, 32},
    {"Cont2CorrWeight", &SearchParams::cont2_corr_weight, 6, 0, 32},
    {"Cont1HistWeight", &SearchParams::cont1_hist_weight, 128, 32, 256},
    {"Cont2HistWeight", &SearchParams::cont2_hist_weight, 124, 32, 256},
    {"Cont4HistWeight", &SearchParams::cont4_hist_weight, 64, 0, 192},
    {"HistBonusQuad", &SearchParams::hist_bonus_quad, 16, 4, 40},
    {"HistBonusLin", &SearchParams::hist_bonus_lin, 33, 0, 100},
    {"HistBonusMax", &SearchParams::hist_bonus_max, 2033, 600, 4000},
    {"TTCutoffQuad", &SearchParams::tt_cutoff_quad, 9, 2, 24},
    {"TTCutoffMax", &SearchParams::tt_cutoff_max, 993, 300, 2500},
    {"CapHistDiv", &SearchParams::caphist_div, 8, 2, 32},
    {"CorrUpdateMax", &SearchParams::corr_update_max, 127, 32, 200},
};

std::vector<std::string> tokenize(const std::string& line) {
    std::vector<std::string> tokens;
    std::istringstream iss(line);
    std::string tok;
    while (iss >> tok) {
        if (tokens.size() >= 4096) break;
        tokens.push_back(tok);
    }
    return tokens;
}

bool parse_i64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    int64_t val = 0;
    const char* b = s.data();
    const char* e = s.data() + s.size();
    auto res = std::from_chars(b, e, val);
    if (res.ec != std::errc{} || res.ptr != e) return false;
    out = val;
    return true;
}

}  // namespace

UCIEngine::UCIEngine() {
    bb::init();
    Position::init_zobrist();
}

UCIEngine::~UCIEngine() {
    stop_and_join();
}

void UCIEngine::stop_and_join() {
    searcher_.request_stop();
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

void UCIEngine::wait_for_search() {
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

void UCIEngine::cmd_position(const std::vector<std::string>& tokens) {
    if (tokens.size() < 2) return;
    size_t idx = 1;
    Position next_pos;

    if (tokens[idx] == "startpos") {
        next_pos.set_fen(Position::STARTPOS_FEN);
        ++idx;
    } else if (tokens[idx] == "fen") {
        ++idx;
        std::string fen;
        int parts = 0;
        while (idx < tokens.size() && tokens[idx] != "moves" && parts < 6) {
            if (!fen.empty()) fen.push_back(' ');
            fen += tokens[idx++];
            ++parts;
        }
        if (!next_pos.set_fen(fen)) {
            return;
        }
    } else {
        return;
    }

    if (idx < tokens.size() && tokens[idx] == "moves") {
        ++idx;
        while (idx < tokens.size()) {
            Move m = parse_uci_move(next_pos, tokens[idx]);
            if (m == MOVE_NONE) break;
            next_pos.make_move(m);
            ++idx;
        }
    }

    pos_ = std::move(next_pos);
}

void UCIEngine::cmd_setoption(const std::vector<std::string>& tokens, std::ostream& out) {
    std::string name;
    std::string value;
    bool in_name = false;
    bool in_value = false;

    for (size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "name") {
            in_name = true;
            in_value = false;
        } else if (tokens[i] == "value") {
            in_name = false;
            in_value = true;
        } else if (in_name) {
            if (!name.empty()) name.push_back(' ');
            name += tokens[i];
        } else if (in_value) {
            if (!value.empty()) value.push_back(' ');
            value += tokens[i];
        }
    }

    int64_t ival = 0;
    if (name == "Hash") {
        if (parse_i64(value, ival)) {
            int64_t clamped = std::clamp<int64_t>(ival, 1, static_cast<int64_t>(TranspositionTable::MAX_HASH_MB));
            searcher_.set_hash_mb(static_cast<size_t>(clamped));
        }
    } else if (name == "Threads") {
        if (parse_i64(value, ival)) {
            int clamped = static_cast<int>(std::clamp<int64_t>(ival, 1, Searcher::MAX_THREADS));
            searcher_.set_threads(clamped);
        }
    } else if (name == "EvalFile") {
        if (value.empty() || value == "<empty>") {
            net_.unload();
        } else {
            std::string err;
            std::lock_guard<std::mutex> lock(out_mtx_);
            if (!net_.load_from_file(value, &err)) {
                out << "info string EvalFile load failed: " << err << "\n" << std::flush;
            } else {
                out << "info string Loaded NNUE EvalFile: " << value << "\n" << std::flush;
            }
        }
    } else if (name == "SyzygyPath") {
        bool ok = syzygy::init(value);
        std::lock_guard<std::mutex> lock(out_mtx_);
        if (value.empty() || value == "<empty>") {
            out << "info string Cleared SyzygyPath\n" << std::flush;
        } else if (ok && syzygy::max_pieces() > 0) {
            out << "info string Loaded SyzygyPath (" << syzygy::max_pieces() << "-piece): " << value << "\n" << std::flush;
        } else {
            out << "info string SyzygyPath initialized with 0 tables: " << value << "\n" << std::flush;
        }
    } else if (name == "EvalFileSmall") {
        if (value.empty() || value == "<empty>") {
            net_.unload_small();
            std::lock_guard<std::mutex> lock(out_mtx_);
            out << "info string Cleared EvalFileSmall\n" << std::flush;
        } else {
            std::string err;
            bool ok = net_.load_small_from_file(value, &err);
            std::lock_guard<std::mutex> lock(out_mtx_);
            if (ok) {
                out << "info string Loaded NNUE EvalFileSmall: " << value << "\n" << std::flush;
            } else {
                out << "info string EvalFileSmall load failed: " << err << "\n" << std::flush;
            }
        }
    } else if (name == "DualNetThreshold" && parse_i64(value, ival)) {
        net_.set_dual_threshold(static_cast<int>(std::clamp<int64_t>(ival, 0, 4000)));
    } else if (name == "Ponder") {
        ponder_enabled_ = (value == "true" || value == "1");
    } else if (name == "SyzygyProbeDepth" && parse_i64(value, ival)) {
        searcher_.params().syzygy_probe_depth = static_cast<int>(std::clamp<int64_t>(ival, 1, 100));
    } else if (name == "SyzygyProbeLimit" && parse_i64(value, ival)) {
        searcher_.params().syzygy_probe_limit = static_cast<int>(std::clamp<int64_t>(ival, 0, 7));
    } else if (name == "Contempt" && parse_i64(value, ival)) {
        int clamped = static_cast<int>(std::clamp<int64_t>(ival, -100, 100));
        if (searcher_.params().contempt != clamped) {
            searcher_.params().contempt = clamped;
            searcher_.clear_tt();
        }
    } else if (parse_i64(value, ival)) {
        for (const auto& opt : SEARCH_SPIN_OPTS) {
            if (name == opt.name) {
                searcher_.params().*(opt.field) =
                    static_cast<int>(std::clamp<int64_t>(ival, opt.min_val, opt.max_val));
                break;
            }
        }
    }
}

void UCIEngine::cmd_go(const std::vector<std::string>& tokens, std::ostream& out) {
    stop_and_join();

    SearchLimits limits;
    int64_t wtime = 0, btime = 0, winc = 0, binc = 0, ival = 0;

    for (size_t i = 1; i < tokens.size(); ++i) {
        const std::string& tok = tokens[i];
        if (tok == "depth" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            limits.max_depth = static_cast<int>(std::clamp<int64_t>(ival, 1, MAX_PLY - 2));
            ++i;
        } else if (tok == "nodes" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            limits.max_nodes = static_cast<uint64_t>(std::max<int64_t>(1, ival));
            ++i;
        } else if (tok == "movetime" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            limits.move_time_ms = std::max<int64_t>(1, ival);
            ++i;
        } else if (tok == "wtime" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            wtime = std::max<int64_t>(0, ival);
            limits.has_clock = true;
            ++i;
        } else if (tok == "btime" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            btime = std::max<int64_t>(0, ival);
            limits.has_clock = true;
            ++i;
        } else if (tok == "winc" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            winc = std::max<int64_t>(0, ival);
            limits.has_clock = true;
            ++i;
        } else if (tok == "binc" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            binc = std::max<int64_t>(0, ival);
            limits.has_clock = true;
            ++i;
        } else if (tok == "movestogo" && i + 1 < tokens.size() && parse_i64(tokens[i + 1], ival)) {
            limits.moves_to_go = static_cast<int>(std::clamp<int64_t>(ival, 1, 200));
            ++i;
        } else if (tok == "infinite") {
            limits.infinite = true;
        } else if (tok == "ponder") {
            limits.ponder = true;
        }
    }

    if (pos_.side_to_move() == WHITE) {
        limits.time_ms = wtime;
        limits.inc_ms = winc;
    } else {
        limits.time_ms = btime;
        limits.inc_ms = binc;
    }

    if (!limits.infinite && !limits.ponder && !limits.has_clock && limits.move_time_ms == 0 &&
        limits.max_nodes == 0 && limits.max_depth == MAX_PLY - 1) {
        limits.max_depth = 8;
    }

    // Initialize stop/ponder flags synchronously BEFORE launching search_thread_ so an immediate
    // `stop` or `ponderhit` on the next stdin line can never race ahead of thread startup.
    searcher_.prepare_go(limits.ponder);
    Position search_pos = pos_;
    search_thread_ = std::thread([this, search_pos = std::move(search_pos), limits, &out]() mutable {
        SearchResult res = searcher_.search(search_pos, net_, limits, true, &out, &out_mtx_, true);
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "bestmove " << move_to_uci(res.best_move);
        if (res.ponder_move != MOVE_NONE) {
            out << " ponder " << move_to_uci(res.ponder_move);
        }
        out << "\n" << std::flush;
    });
}

bool UCIEngine::process_command(const std::string& line, std::ostream& out) {
    auto tokens = tokenize(line);
    if (tokens.empty()) return !quit_;

    const std::string& cmd = tokens[0];
    if (cmd == "stop") {
        searcher_.request_stop();
    } else if (cmd == "ponderhit") {
        searcher_.ponderhit();
    } else if (cmd == "isready") {
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "readyok\n" << std::flush;
    } else if (cmd == "uci") {
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "id name NNUE-Chess 1.0\n"
            << "id author SomSamantray\n"
            << "option name Hash type spin default 64 min 1 max " << TranspositionTable::MAX_HASH_MB << "\n"
            << "option name Threads type spin default 1 min 1 max 64\n"
            << "option name Ponder type check default false\n"
            << "option name EvalFile type string default <empty>\n"
            << "option name EvalFileSmall type string default <empty>\n"
            << "option name DualNetThreshold type spin default " << NNUE_DEFAULT_DUAL_THRESHOLD << " min 0 max 4000\n"
            << "option name SyzygyPath type string default <empty>\n"
            << "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n"
            << "option name SyzygyProbeLimit type spin default 5 min 0 max 7\n"
            << "option name Contempt type spin default 0 min -100 max 100\n";
        for (const auto& opt : SEARCH_SPIN_OPTS) {
            out << "option name " << opt.name << " type spin default " << opt.def_val
                << " min " << opt.min_val << " max " << opt.max_val << "\n";
        }
        out << "uciok\n"
            << std::flush;
    } else if (cmd == "ucinewgame") {
        stop_and_join();
        searcher_.clear_tt();
        pos_.set_fen(Position::STARTPOS_FEN);
    } else if (cmd == "position") {
        stop_and_join();
        cmd_position(tokens);
    } else if (cmd == "setoption") {
        stop_and_join();
        cmd_setoption(tokens, out);
    } else if (cmd == "go") {
        cmd_go(tokens, out);
    } else if (cmd == "eval") {
        stop_and_join();
        int cp = net_.is_loaded() ? net_.evaluate_position(pos_) : evaluate_hce(pos_);
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "eval " << (net_.is_loaded() ? "nnue " : "hce ") << cp << "\n" << std::flush;
    } else if (cmd == "perft" && tokens.size() >= 2) {
        stop_and_join();
        int64_t d = 1;
        if (parse_i64(tokens[1], d)) {
            int depth = static_cast<int>(std::clamp<int64_t>(d, 0, 7));
            uint64_t nodes = perft(pos_, depth);
            std::lock_guard<std::mutex> lock(out_mtx_);
            out << "perft " << depth << " " << nodes << "\n" << std::flush;
        }
    } else if (cmd == "bench") {
        stop_and_join();
        int depth = 11;
        if (tokens.size() >= 2) {
            int64_t d = 11;
            if (parse_i64(tokens[1], d)) {
                depth = static_cast<int>(std::clamp<int64_t>(d, 1, 20));
            }
        }
        static constexpr const char* BENCH_FENS[12] = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r2q1rk1/1b2bppp/p2p1n2/1ppPp3/4P3/2P1BN2/PPB2PPP/RN1Q1RK1 w - - 0 11",
            "2r2rk1/1p2qppp/p1n1pn2/3p4/3P4/2NBPN2/PP2QPPP/2RR2K1 w - - 0 14",
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
            "6k1/5ppp/4p3/3pP3/2pP4/2P3P1/5P1P/4R1K1 w - - 0 32",
            "r1b2rk1/pp1nqppp/2p1p3/3pP3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 11",
            "3r2k1/pp3ppp/2n1b3/2p1p3/4P3/2P2N2/PP1N1PPP/3R2K1 w - - 0 18",
        };
        searcher_.clear_tt();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t total_nodes = 0;
        SearchLimits lim;
        lim.max_depth = depth;
        for (const char* fen : BENCH_FENS) {
            Position bp;
            bp.set_fen(fen);
            SearchResult res = searcher_.search(bp, net_, lim, false, nullptr, nullptr);
            total_nodes += res.nodes;
        }
        auto t1 = std::chrono::steady_clock::now();
        int64_t ms = std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
        uint64_t nps = (total_nodes * 1000ULL) / static_cast<uint64_t>(ms);
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "bench " << total_nodes << " nodes " << nps << " nps " << ms << " ms\n" << std::flush;
    } else if (cmd == "nnuestats") {
        stop_and_join();
        std::lock_guard<std::mutex> lock(out_mtx_);
        if (!net_.is_loaded() || net_.version() < NNUE_V4_VERSION) {
            out << "nnuestats version " << (net_.is_loaded() ? net_.version() : 0) << " (NNUEV4/V5 not loaded)\n" << std::flush;
        } else {
            static constexpr const char* STATS_FENS[12] = {
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                "r2q1rk1/1b2bppp/p2p1n2/1ppPp3/4P3/2P1BN2/PPB2PPP/RN1Q1RK1 w - - 0 11",
                "2r2rk1/1p2qppp/p1n1pn2/3p4/3P4/2NBPN2/PP2QPPP/2RR2K1 w - - 0 14",
                "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
                "6k1/5ppp/4p3/3pP3/2pP4/2P3P1/5P1P/4R1K1 w - - 0 32",
                "r1b2rk1/pp1nqppp/2p1p3/3pP3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 11",
                "3r2k1/pp3ppp/2n1b3/2p1p3/4P3/2P2N2/PP1N1PPP/3R2K1 w - - 0 18",
            };
            int sum_nnz = 0;
            int sum_tot = 0;
            int small_routed = 0;
            for (const char* fen : STATS_FENS) {
                Position bp;
                bp.set_fen(fen);
                int nnz = 0, tot = 0;
                net_.measure_v4_nnz_stats(bp, nnz, tot);
                sum_nnz += nnz;
                sum_tot += tot;
                if (net_.has_small() && nnue_simple_material_diff(bp) >= net_.dual_threshold()) {
                    ++small_routed;
                }
            }
            double pct = sum_tot > 0 ? (100.0 * static_cast<double>(sum_nnz) / static_cast<double>(sum_tot)) : 0.0;
            out << "nnuestats version " << net_.version()
                << " king_buckets " << net_.king_buckets()
                << " hidden " << net_.hidden_size()
                << " l2 " << net_.l2_size() << " l3 " << net_.l3_size()
                << " nnz_chunks " << sum_nnz << "/" << sum_tot
                << " density_pct " << pct;
            if (net_.has_small()) {
                out << " dual_small_hidden " << net_.small().hidden_size()
                    << " dual_threshold " << net_.dual_threshold()
                    << " dual_small_routed " << small_routed << "/12";
            }
            out << "\n" << std::flush;
        }
    } else if (cmd == "datagen") {
        stop_and_join();
        DatagenConfig dcfg;
        int64_t ival = 0;
        for (size_t i = 1; i + 1 < tokens.size(); ++i) {
            if (tokens[i] == "positions" && parse_i64(tokens[i + 1], ival)) {
                dcfg.target_positions = static_cast<uint64_t>(std::max<int64_t>(1, ival));
                ++i;
            } else if (tokens[i] == "games" && parse_i64(tokens[i + 1], ival)) {
                dcfg.max_games = static_cast<uint64_t>(std::max<int64_t>(0, ival));
                ++i;
            } else if (tokens[i] == "threads" && parse_i64(tokens[i + 1], ival)) {
                dcfg.threads = static_cast<int>(std::clamp<int64_t>(ival, 1, 64));
                ++i;
            } else if (tokens[i] == "nodes" && parse_i64(tokens[i + 1], ival)) {
                dcfg.nodes_per_move = static_cast<uint64_t>(std::max<int64_t>(200, ival));
                ++i;
            } else if (tokens[i] == "hash" && parse_i64(tokens[i + 1], ival)) {
                dcfg.hash_mb = static_cast<int>(std::clamp<int64_t>(ival, 1, 256));
                ++i;
            } else if (tokens[i] == "seed" && parse_i64(tokens[i + 1], ival)) {
                dcfg.seed = static_cast<uint64_t>(ival);
                ++i;
            } else if (tokens[i] == "out") {
                dcfg.out_path = tokens[i + 1];
                ++i;
            }
        }
        auto sum = run_selfplay_datagen(net_, dcfg, out);
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "datagen done games " << sum.games
            << " positions " << sum.positions
            << " W/D/B " << sum.white_wins << "/" << sum.draws << "/" << sum.black_wins
            << " sec " << sum.elapsed_sec << "\n" << std::flush;
    } else if (cmd == "quit") {
        stop_and_join();
        quit_ = true;
    }
    return !quit_;
}

void UCIEngine::loop(std::istream& in, std::ostream& out) {
    std::string line;
    while (!quit_ && std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        process_command(line, out);
    }
    stop_and_join();
}

}  // namespace nnue_chess
