#pragma once

#include "nnue.hpp"
#include "position.hpp"
#include "search.hpp"

#include <istream>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>

namespace nnue_chess {

class UCIEngine {
public:
    UCIEngine();
    ~UCIEngine();

    UCIEngine(const UCIEngine&) = delete;
    UCIEngine& operator=(const UCIEngine&) = delete;

    void loop(std::istream& in, std::ostream& out);
    bool process_command(const std::string& line, std::ostream& out);
    void wait_for_search();

    Position& position() { return pos_; }
    NNUENetwork& network() { return net_; }
    Searcher& searcher() { return searcher_; }

private:
    void stop_and_join();
    void cmd_position(const std::vector<std::string>& tokens);
    void cmd_setoption(const std::vector<std::string>& tokens, std::ostream& out);
    void cmd_go(const std::vector<std::string>& tokens, std::ostream& out);

    Position pos_;
    NNUENetwork net_;
    Searcher searcher_;
    std::thread search_thread_;
    std::mutex out_mtx_;
    bool ponder_enabled_ = false;
    bool quit_ = false;
};

}  // namespace nnue_chess
