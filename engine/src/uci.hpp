#pragma once

#include "nnue.hpp"
#include "position.hpp"
#include "search.hpp"

#include <istream>
#include <ostream>
#include <string>

namespace nnue_chess {

class UCIEngine {
public:
    UCIEngine();

    void loop(std::istream& in, std::ostream& out);
    bool process_command(const std::string& line, std::ostream& out);

    Position& position() { return pos_; }
    NNUENetwork& network() { return net_; }
    Searcher& searcher() { return searcher_; }

private:
    void cmd_position(const std::vector<std::string>& tokens);
    void cmd_setoption(const std::vector<std::string>& tokens, std::ostream& out);
    void cmd_go(const std::vector<std::string>& tokens, std::ostream& out);

    Position pos_;
    NNUENetwork net_;
    Searcher searcher_;
    bool quit_ = false;
};

}  // namespace nnue_chess
