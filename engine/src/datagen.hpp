#pragma once

#include "nnue.hpp"
#include "position.hpp"

#include <cstdint>
#include <ostream>
#include <string>

namespace nnue_chess {

// Exact 32-byte jw1912/bulletformat::ChessBoard binary layout.
struct BulletChessBoard {
    uint64_t occ = 0;
    uint8_t pcs[16]{};
    int16_t score = 0;
    uint8_t result = 1;  // 0 = STM loss, 1 = draw, 2 = STM win
    uint8_t ksq = 0;     // STM king square (oriented to STM rank 0)
    uint8_t opp_ksq = 0; // NTM king square (oriented to NTM rank 0)
    uint8_t extra[3]{};
};

static_assert(sizeof(BulletChessBoard) == 32, "BulletChessBoard must be exactly 32 bytes");

// Encode a chess position into a bit-exact bulletformat::ChessBoard record.
// `stm_score` is centipawns from the side-to-move perspective.
// `stm_result` is 0 (STM loss), 1 (draw), or 2 (STM win).
BulletChessBoard pack_bullet_board(const Position& pos, int16_t stm_score, uint8_t stm_result);

struct DatagenConfig {
    uint64_t target_positions = 100000;
    uint64_t max_games = 0;       // 0 = unlimited until target_positions reached
    uint64_t nodes_per_move = 5000;
    int threads = 4;
    int hash_mb = 16;
    int random_plies = 8;
    uint64_t seed = 20261213ULL;
    std::string out_path;
};

struct DatagenSummary {
    uint64_t games = 0;
    uint64_t positions = 0;
    uint64_t white_wins = 0;
    uint64_t draws = 0;
    uint64_t black_wins = 0;
    double elapsed_sec = 0.0;
};

DatagenSummary run_selfplay_datagen(const NNUENetwork& net, const DatagenConfig& cfg,
                                    std::ostream& out);

}  // namespace nnue_chess
