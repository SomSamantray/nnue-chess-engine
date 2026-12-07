#pragma once

#include "types.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace nnue_chess {

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = FILE_A << 1;
constexpr Bitboard FILE_G = FILE_A << 6;
constexpr Bitboard FILE_H = FILE_A << 7;
constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8;
constexpr Bitboard RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;

constexpr Bitboard sq_bb(Square s) { return 1ULL << s; }

inline int popcount(Bitboard b) {
    return std::popcount(b);
}

inline Square lsb(Bitboard b) {
    return static_cast<Square>(std::countr_zero(b));
}

inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

struct MagicEntry {
    Bitboard mask = 0;
    Bitboard magic = 0;
    uint32_t offset = 0;
    uint8_t shift = 0;
};

namespace bb {

extern std::array<std::array<Bitboard, 64>, 2> PAWN_ATTACKS;
extern std::array<Bitboard, 64> KNIGHT_ATTACKS;
extern std::array<Bitboard, 64> KING_ATTACKS;
extern std::array<MagicEntry, 64> BISHOP_MAGICS;
extern std::array<MagicEntry, 64> ROOK_MAGICS;
extern std::vector<Bitboard> BISHOP_TABLE;
extern std::vector<Bitboard> ROOK_TABLE;

void init();

inline Bitboard pawn_attacks(Color c, Square s) {
    return PAWN_ATTACKS[static_cast<uint8_t>(c)][s];
}

inline Bitboard knight_attacks(Square s) {
    return KNIGHT_ATTACKS[s];
}

inline Bitboard king_attacks(Square s) {
    return KING_ATTACKS[s];
}

inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    const auto& m = BISHOP_MAGICS[s];
    uint32_t idx = static_cast<uint32_t>(((occ & m.mask) * m.magic) >> m.shift);
    return BISHOP_TABLE[m.offset + idx];
}

inline Bitboard rook_attacks(Square s, Bitboard occ) {
    const auto& m = ROOK_MAGICS[s];
    uint32_t idx = static_cast<uint32_t>(((occ & m.mask) * m.magic) >> m.shift);
    return ROOK_TABLE[m.offset + idx];
}

inline Bitboard queen_attacks(Square s, Bitboard occ) {
    return bishop_attacks(s, occ) | rook_attacks(s, occ);
}

}  // namespace bb

}  // namespace nnue_chess
