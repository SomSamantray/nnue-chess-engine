#include "bitboard.hpp"

#include <cstdlib>
#include <iostream>

namespace nnue_chess::bb {

std::array<std::array<Bitboard, 64>, 2> PAWN_ATTACKS{};
std::array<Bitboard, 64> KNIGHT_ATTACKS{};
std::array<Bitboard, 64> KING_ATTACKS{};
std::array<MagicEntry, 64> BISHOP_MAGICS{};
std::array<MagicEntry, 64> ROOK_MAGICS{};
std::vector<Bitboard> BISHOP_TABLE;
std::vector<Bitboard> ROOK_TABLE;

namespace {

bool g_initialized = false;

uint64_t next_u64(uint64_t& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 2685821657736338717ULL;
}

uint64_t random_sparse_u64(uint64_t& state) {
    return next_u64(state) & next_u64(state) & next_u64(state);
}

Bitboard bishop_mask(Square s) {
    Bitboard mask = 0;
    int r = rank_of(s), f = file_of(s);
    for (int rr = r + 1, ff = f + 1; rr <= 6 && ff <= 6; ++rr, ++ff) mask |= sq_bb(make_square(ff, rr));
    for (int rr = r + 1, ff = f - 1; rr <= 6 && ff >= 1; ++rr, --ff) mask |= sq_bb(make_square(ff, rr));
    for (int rr = r - 1, ff = f + 1; rr >= 1 && ff <= 6; --rr, ++ff) mask |= sq_bb(make_square(ff, rr));
    for (int rr = r - 1, ff = f - 1; rr >= 1 && ff >= 1; --rr, --ff) mask |= sq_bb(make_square(ff, rr));
    return mask;
}

Bitboard rook_mask(Square s) {
    Bitboard mask = 0;
    int r = rank_of(s), f = file_of(s);
    for (int rr = r + 1; rr <= 6; ++rr) mask |= sq_bb(make_square(f, rr));
    for (int rr = r - 1; rr >= 1; --rr) mask |= sq_bb(make_square(f, rr));
    for (int ff = f + 1; ff <= 6; ++ff) mask |= sq_bb(make_square(ff, r));
    for (int ff = f - 1; ff >= 1; --ff) mask |= sq_bb(make_square(ff, r));
    return mask;
}

Bitboard bishop_attacks_slow(Square s, Bitboard occ) {
    Bitboard attacks = 0;
    int r = rank_of(s), f = file_of(s);
    for (int rr = r + 1, ff = f + 1; rr <= 7 && ff <= 7; ++rr, ++ff) {
        Bitboard b = sq_bb(make_square(ff, rr));
        attacks |= b;
        if (occ & b) break;
    }
    for (int rr = r + 1, ff = f - 1; rr <= 7 && ff >= 0; ++rr, --ff) {
        Bitboard b = sq_bb(make_square(ff, rr));
        attacks |= b;
        if (occ & b) break;
    }
    for (int rr = r - 1, ff = f + 1; rr >= 0 && ff <= 7; --rr, ++ff) {
        Bitboard b = sq_bb(make_square(ff, rr));
        attacks |= b;
        if (occ & b) break;
    }
    for (int rr = r - 1, ff = f - 1; rr >= 0 && ff >= 0; --rr, --ff) {
        Bitboard b = sq_bb(make_square(ff, rr));
        attacks |= b;
        if (occ & b) break;
    }
    return attacks;
}

Bitboard rook_attacks_slow(Square s, Bitboard occ) {
    Bitboard attacks = 0;
    int r = rank_of(s), f = file_of(s);
    for (int rr = r + 1; rr <= 7; ++rr) {
        Bitboard b = sq_bb(make_square(f, rr));
        attacks |= b;
        if (occ & b) break;
    }
    for (int rr = r - 1; rr >= 0; --rr) {
        Bitboard b = sq_bb(make_square(f, rr));
        attacks |= b;
        if (occ & b) break;
    }
    for (int ff = f + 1; ff <= 7; ++ff) {
        Bitboard b = sq_bb(make_square(ff, r));
        attacks |= b;
        if (occ & b) break;
    }
    for (int ff = f - 1; ff >= 0; --ff) {
        Bitboard b = sq_bb(make_square(ff, r));
        attacks |= b;
        if (occ & b) break;
    }
    return attacks;
}

void init_slider(bool is_rook, std::array<MagicEntry, 64>& magics, std::vector<Bitboard>& table) {
    uint64_t rng = is_rook ? 0x9E3779B97F4A7C15ULL : 0xD1B54A32D192ED03ULL;
    table.clear();
    table.reserve(is_rook ? 102400 : 5248);

    std::vector<Bitboard> occupancies(4096);
    std::vector<Bitboard> attacks(4096);
    std::vector<Bitboard> used(4096);
    std::vector<uint32_t> stamp(4096, 0);
    uint32_t epoch = 0;

    for (Square sq = 0; sq < 64; ++sq) {
        Bitboard mask = is_rook ? rook_mask(sq) : bishop_mask(sq);
        int bits = popcount(mask);
        uint32_t size = 1U << bits;

        // Carry-rippler enumeration of all occupancy subsets of mask.
        uint32_t count = 0;
        Bitboard sub = 0;
        do {
            occupancies[count] = sub;
            attacks[count] = is_rook ? rook_attacks_slow(sq, sub) : bishop_attacks_slow(sq, sub);
            ++count;
            sub = (sub - mask) & mask;
        } while (sub != 0);

        uint8_t shift = static_cast<uint8_t>(64 - bits);
        Bitboard magic = 0;
        bool found = false;
        while (!found) {
            magic = random_sparse_u64(rng);
            if (popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            ++epoch;
            if (epoch == 0) {
                std::fill(stamp.begin(), stamp.end(), 0);
                epoch = 1;
            }
            bool fail = false;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t idx = static_cast<uint32_t>((occupancies[i] * magic) >> shift);
                if (stamp[idx] != epoch) {
                    stamp[idx] = epoch;
                    used[idx] = attacks[i];
                } else if (used[idx] != attacks[i]) {
                    fail = true;
                    break;
                }
            }
            if (!fail) found = true;
        }

        uint32_t offset = static_cast<uint32_t>(table.size());
        table.resize(offset + size, 0);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = static_cast<uint32_t>((occupancies[i] * magic) >> shift);
            table[offset + idx] = attacks[i];
        }

        magics[sq] = MagicEntry{mask, magic, offset, shift};
    }
}

}  // namespace

void init() {
    if (g_initialized) return;

    for (Square s = 0; s < 64; ++s) {
        Bitboard b = sq_bb(s);
        PAWN_ATTACKS[WHITE][s] = ((b & ~FILE_A) << 7) | ((b & ~FILE_H) << 9);
        PAWN_ATTACKS[BLACK][s] = ((b & ~FILE_H) >> 7) | ((b & ~FILE_A) >> 9);

        Bitboard k = 0;
        int r = rank_of(s), f = file_of(s);
        static constexpr int K_DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        static constexpr int K_DF[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        for (int i = 0; i < 8; ++i) {
            int rr = r + K_DR[i], ff = f + K_DF[i];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
                k |= sq_bb(make_square(ff, rr));
            }
        }
        KING_ATTACKS[s] = k;

        Bitboard n = 0;
        static constexpr int N_DR[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
        static constexpr int N_DF[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
        for (int i = 0; i < 8; ++i) {
            int rr = r + N_DR[i], ff = f + N_DF[i];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
                n |= sq_bb(make_square(ff, rr));
            }
        }
        KNIGHT_ATTACKS[s] = n;
    }

    init_slider(false, BISHOP_MAGICS, BISHOP_TABLE);
    init_slider(true, ROOK_MAGICS, ROOK_TABLE);

    g_initialized = true;
}

}  // namespace nnue_chess::bb
