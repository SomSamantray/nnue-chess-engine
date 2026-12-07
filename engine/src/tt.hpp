#pragma once

#include "types.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nnue_chess {

enum TTBound : uint8_t {
    BOUND_NONE = 0,
    BOUND_EXACT = 1,
    BOUND_LOWER = 2,
    BOUND_UPPER = 3
};

struct TTEntry {
    uint32_t key32 = 0;
    Move move = MOVE_NONE;
    int16_t score = 0;
    int8_t depth = 0;
    uint8_t bound = BOUND_NONE;
    uint8_t age = 0;
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 64) { resize_mb(mb); }

    void resize_mb(size_t mb) {
        mb = std::clamp<size_t>(mb, 1, 1024);
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t raw_entries = bytes / sizeof(TTEntry);
        size_t count = 1;
        while ((count << 1) <= raw_entries) count <<= 1;
        entries_.assign(count, TTEntry{});
        mask_ = count - 1;
        age_ = 0;
    }

    void clear() {
        std::fill(entries_.begin(), entries_.end(), TTEntry{});
        age_ = 0;
    }

    void new_search() { ++age_; }

    bool probe(uint64_t hash, TTEntry& out) const {
        const TTEntry& e = entries_[hash & mask_];
        if (e.bound != BOUND_NONE && e.key32 == static_cast<uint32_t>(hash >> 32)) {
            out = e;
            return true;
        }
        return false;
    }

    void store(uint64_t hash, Move move, int score, int depth, TTBound bound) {
        TTEntry& e = entries_[hash & mask_];
        uint32_t k32 = static_cast<uint32_t>(hash >> 32);
        if (e.bound == BOUND_NONE || e.age != age_ || depth >= e.depth || bound == BOUND_EXACT) {
            if (move != MOVE_NONE || e.key32 != k32) {
                e.move = move;
            }
            e.key32 = k32;
            e.score = static_cast<int16_t>(score);
            e.depth = static_cast<int8_t>(depth);
            e.bound = static_cast<uint8_t>(bound);
            e.age = age_;
        }
    }

private:
    std::vector<TTEntry> entries_;
    size_t mask_ = 0;
    uint8_t age_ = 0;
};

}  // namespace nnue_chess
