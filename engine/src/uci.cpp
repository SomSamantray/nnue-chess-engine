#include "uci.hpp"
#include "eval.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <charconv>
#include <sstream>

namespace nnue_chess {

namespace {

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
            int64_t clamped = std::clamp<int64_t>(ival, 1, 1024);
            searcher_.set_hash_mb(static_cast<size_t>(clamped));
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
    } else if (name == "RFPMargin" && parse_i64(value, ival)) {
        searcher_.params().rfp_margin = static_cast<int>(std::clamp<int64_t>(ival, 30, 250));
    } else if (name == "NMPBaseRed" && parse_i64(value, ival)) {
        searcher_.params().nmp_base_red = static_cast<int>(std::clamp<int64_t>(ival, 1, 5));
    } else if (name == "LMRBase" && parse_i64(value, ival)) {
        searcher_.params().lmr_base = static_cast<int>(std::clamp<int64_t>(ival, 0, 200));
    } else if (name == "LMRDiv" && parse_i64(value, ival)) {
        searcher_.params().lmr_div = static_cast<int>(std::clamp<int64_t>(ival, 100, 400));
    } else if (name == "AspWindow" && parse_i64(value, ival)) {
        searcher_.params().asp_window = static_cast<int>(std::clamp<int64_t>(ival, 10, 150));
    } else if (name == "DeltaMargin" && parse_i64(value, ival)) {
        searcher_.params().delta_margin = static_cast<int>(std::clamp<int64_t>(ival, 50, 500));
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
        }
    }

    if (pos_.side_to_move() == WHITE) {
        limits.time_ms = wtime;
        limits.inc_ms = winc;
    } else {
        limits.time_ms = btime;
        limits.inc_ms = binc;
    }

    if (!limits.infinite && !limits.has_clock && limits.move_time_ms == 0 &&
        limits.max_nodes == 0 && limits.max_depth == MAX_PLY - 1) {
        limits.max_depth = 8;
    }

    // Run single-threaded search on a dedicated worker thread so `stop`/`quit`/`isready` stay responsive.
    Position search_pos = pos_;
    search_thread_ = std::thread([this, search_pos = std::move(search_pos), limits, &out]() mutable {
        SearchResult res = searcher_.search(search_pos, net_, limits, true, &out, &out_mtx_);
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "bestmove " << move_to_uci(res.best_move) << "\n" << std::flush;
    });
}

bool UCIEngine::process_command(const std::string& line, std::ostream& out) {
    auto tokens = tokenize(line);
    if (tokens.empty()) return !quit_;

    const std::string& cmd = tokens[0];
    if (cmd == "stop") {
        searcher_.request_stop();
    } else if (cmd == "isready") {
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "readyok\n" << std::flush;
    } else if (cmd == "uci") {
        std::lock_guard<std::mutex> lock(out_mtx_);
        out << "id name NNUE-Chess 1.0\n"
            << "id author SomSamantray\n"
            << "option name Hash type spin default 64 min 1 max 1024\n"
            << "option name EvalFile type string default <empty>\n"
            << "option name RFPMargin type spin default 90 min 30 max 250\n"
            << "option name NMPBaseRed type spin default 3 min 1 max 5\n"
            << "option name LMRBase type spin default 75 min 0 max 200\n"
            << "option name LMRDiv type spin default 225 min 100 max 400\n"
            << "option name AspWindow type spin default 35 min 10 max 150\n"
            << "option name DeltaMargin type spin default 200 min 50 max 500\n"
            << "uciok\n"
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
