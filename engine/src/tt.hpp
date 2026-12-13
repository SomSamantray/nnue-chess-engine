#pragma once

#include "types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>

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

// Lockless XOR-verified atomic transposition table entry (16 bytes, TSan-clean).
struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor_data{0};
    std::atomic<uint64_t> data{0};
};

class TranspositionTable {
public:
    static constexpr size_t MAX_HASH_MB = 16384;

    explicit TranspositionTable(size_t mb = 64) { resize_mb(mb); }

    void resize_mb(size_t mb) {
        mb = std::clamp<size_t>(mb, 1, MAX_HASH_MB);
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t raw_entries = std::max<size_t>(1, bytes / sizeof(AtomicTTEntry));
        size_t count = 1;
        while ((count << 1) <= raw_entries) count <<= 1;
        entries_ = std::make_unique<AtomicTTEntry[]>(count);
        count_ = count;
        mask_ = count - 1;
        age_.store(0, std::memory_order_relaxed);
    }

    void clear() {
        for (size_t i = 0; i < count_; ++i) {
            entries_[i].key_xor_data.store(0, std::memory_order_relaxed);
            entries_[i].data.store(0, std::memory_order_relaxed);
        }
        age_.store(0, std::memory_order_relaxed);
    }

    void new_search() { age_.fetch_add(1, std::memory_order_relaxed); }

    bool probe(uint64_t hash, TTEntry& out) const {
        const AtomicTTEntry& slot = entries_[hash & mask_];
        uint64_t d = slot.data.load(std::memory_order_relaxed);
        uint64_t k = slot.key_xor_data.load(std::memory_order_relaxed);
        if ((k ^ d) != hash) {
            return false;
        }
        uint8_t bound = static_cast<uint8_t>((d >> 40U) & 0xFFULL);
        if (bound == BOUND_NONE) {
            return false;
        }
        out.key32 = static_cast<uint32_t>(hash >> 32U);
        out.move = static_cast<Move>(d & 0xFFFFULL);
        out.score = static_cast<int16_t>((d >> 16U) & 0xFFFFULL);
        out.depth = static_cast<int8_t>((d >> 32U) & 0xFFULL);
        out.bound = bound;
        out.age = static_cast<uint8_t>((d >> 48U) & 0xFFULL);
        return true;
    }

    void store(uint64_t hash, Move move, int score, int depth, TTBound bound) {
        AtomicTTEntry& slot = entries_[hash & mask_];
        uint64_t old_d = slot.data.load(std::memory_order_relaxed);
        uint64_t old_k = slot.key_xor_data.load(std::memory_order_relaxed);
        uint8_t old_bound = static_cast<uint8_t>((old_d >> 40U) & 0xFFULL);
        int8_t old_depth = static_cast<int8_t>((old_d >> 32U) & 0xFFULL);
        uint8_t old_age = static_cast<uint8_t>((old_d >> 48U) & 0xFFULL);
        uint8_t cur_age = age_.load(std::memory_order_relaxed);
        bool same_pos = (old_bound != BOUND_NONE) && ((old_k ^ old_d) == hash);

        if (old_bound == BOUND_NONE || old_age != cur_age || depth >= old_depth || bound == BOUND_EXACT) {
            Move final_move = move;
            if (final_move == MOVE_NONE && same_pos) {
                final_move = static_cast<Move>(old_d & 0xFFFFULL);
            }
            uint64_t new_d = pack(final_move, static_cast<int16_t>(score),
                                  static_cast<int8_t>(depth), static_cast<uint8_t>(bound), cur_age);
            slot.data.store(new_d, std::memory_order_relaxed);
            slot.key_xor_data.store(hash ^ new_d, std::memory_order_relaxed);
        }
    }

private:
    static constexpr uint64_t pack(Move move, int16_t score, int8_t depth, uint8_t bound, uint8_t age) {
        return static_cast<uint64_t>(move) |
               (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16U) |
               (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 32U) |
               (static_cast<uint64_t>(bound) << 40U) |
               (static_cast<uint64_t>(age) << 48U);
    }

    std::unique_ptr<AtomicTTEntry[]> entries_;
    size_t count_ = 0;
    size_t mask_ = 0;
    std::atomic<uint8_t> age_{0};
};

}  // namespace nnue_chess
