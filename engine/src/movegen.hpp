#pragma once

#include "position.hpp"
#include "types.hpp"

#include <cstdint>
#include <string_view>

namespace nnue_chess {

int generate_pseudo_legal(const Position& pos, Move* list, bool captures_only = false);
int generate_captures(const Position& pos, Move* list, bool include_underpromos = true);
int generate_quiets(const Position& pos, Move* list);
int generate_legal(Position& pos, Move* list, bool captures_only = false);
Move parse_uci_move(Position& pos, std::string_view uci);
uint64_t perft(Position& pos, int depth);

}  // namespace nnue_chess
