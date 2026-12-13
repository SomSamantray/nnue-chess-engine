#pragma once

#include "position.hpp"
#include "types.hpp"

#include <string>

namespace nnue_chess {

enum class SyzygyWDL : uint8_t {
    LOSS = 0,
    BLESSED_LOSS = 1,
    DRAW = 2,
    CURSED_WIN = 3,
    WIN = 4,
    FAILED = 255
};

namespace syzygy {

// Thread-safe initialization/re-initialization of Fathom Syzygy tables.
// Passing empty string or "<empty>" unloads tables (max_pieces() -> 0).
bool init(const std::string& path);
void free_tables();

// Lock-free query of maximum piece count available across loaded tables (0 if none).
int max_pieces();

// Thread-safe interior WDL probe (requires castling_rights == 0 && halfmove_clock == 0).
SyzygyWDL probe_wdl(const Position& pos);

// Single-threaded root DTZ/WDL probe called before iterative deepening.
// Populates best_move (skipping moves walking into 3-fold repetition on wins) and wdl_score.
bool probe_root(Position& pos, Move& best_move, int& wdl_score);

}  // namespace syzygy

}  // namespace nnue_chess
