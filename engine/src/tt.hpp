#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace nnue_chess {

constexpr int16_t TT_EVAL_NONE = -32001;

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
    int16_t raw_eval = TT_EVAL_NONE;
    int8_t depth = 0;
    uint8_t bound = BOUND_NONE;
    bool tt_pv = false;
    uint8_t age = 0;
};

// Lockless XOR-verified atomic transposition table entry (16 bytes, TSan-clean).
// Bit layout of `data`:
//   [0..15]  move      (16 bits)
//   [16..31] score     (16 bits, int16_t)
//   [32..47] raw_eval  (16 bits, int16_t, TT_EVAL_NONE sentinel)
//   [48..54] depth     (7 bits, 0..127)
//   [55..56] bound     (2 bits, TTBound)
//   [57]     tt_pv     (1 bit)
//   [58..63] age       (6 bits, wrapping 0..63)
struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor_data{0};
    std::atomic<uint64_t> data{0};
};

static_assert(sizeof(AtomicTTEntry) == 16, "AtomicTTEntry must be 16 bytes");

struct alignas(64) TTCluster {
    static constexpr size_t WAYS = 4;
    std::array<AtomicTTEntry, WAYS> slots;
};

static_assert(sizeof(TTCluster) == 64, "TTCluster must match one 64-byte cache line");

class TranspositionTable {
public:
    static constexpr size_t MAX_HASH_MB = 4096;

    explicit TranspositionTable(size_t mb = 64) { resize_mb(mb); }
    ~TranspositionTable() { free_storage(); }

    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize_mb(size_t mb) {
        mb = std::clamp<size_t>(mb, 1, MAX_HASH_MB);
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t raw_clusters = std::max<size_t>(1, bytes / sizeof(TTCluster));
        size_t count = 1;
        while ((count << 1) <= raw_clusters) count <<= 1;

        size_t alloc_bytes = count * sizeof(TTCluster);
        size_t align = 64;
#if defined(__linux__)
        if (alloc_bytes >= 2ULL * 1024ULL * 1024ULL) {
            align = 2ULL * 1024ULL * 1024ULL;
        }
#endif
        void* raw = nullptr;
        if (posix_memalign(&raw, align, alloc_bytes) != 0 || raw == nullptr) {
            if (posix_memalign(&raw, 64, alloc_bytes) != 0 || raw == nullptr) {
                throw std::bad_alloc();
            }
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (alloc_bytes >= 2ULL * 1024ULL * 1024ULL) {
            (void)madvise(raw, alloc_bytes, MADV_HUGEPAGE);
        }
#endif
        TTCluster* new_clusters = static_cast<TTCluster*>(raw);
        for (size_t i = 0; i < count; ++i) {
            new (&new_clusters[i]) TTCluster();
        }

        free_storage();
        clusters_ = new_clusters;
        count_ = count;
        mask_ = count - 1;
        age_.store(0, std::memory_order_relaxed);
    }

    void clear() {
        for (size_t i = 0; i < count_; ++i) {
            for (size_t s = 0; s < TTCluster::WAYS; ++s) {
                clusters_[i].slots[s].key_xor_data.store(0, std::memory_order_relaxed);
                clusters_[i].slots[s].data.store(0, std::memory_order_relaxed);
            }
        }
        age_.store(0, std::memory_order_relaxed);
    }

    void new_search() { age_.fetch_add(1, std::memory_order_relaxed); }

    inline void prefetch(uint64_t hash) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&clusters_[hash & mask_], 0, 1);
#else
        (void)hash;
#endif
    }

    bool probe(uint64_t hash, TTEntry& out) const {
        const TTCluster& cluster = clusters_[hash & mask_];
        for (size_t s = 0; s < TTCluster::WAYS; ++s) {
            const AtomicTTEntry& slot = cluster.slots[s];
            uint64_t d = slot.data.load(std::memory_order_relaxed);
            uint64_t k = slot.key_xor_data.load(std::memory_order_relaxed);
            if ((k ^ d) != hash) {
                continue;
            }
            uint8_t bound = static_cast<uint8_t>((d >> 55U) & 0x3ULL);
            if (bound == BOUND_NONE) {
                continue;
            }
            out.key32 = static_cast<uint32_t>(hash >> 32U);
            out.move = static_cast<Move>(d & 0xFFFFULL);
            out.score = static_cast<int16_t>((d >> 16U) & 0xFFFFULL);
            out.raw_eval = static_cast<int16_t>((d >> 32U) & 0xFFFFULL);
            out.depth = static_cast<int8_t>((d >> 48U) & 0x7FULL);
            out.bound = bound;
            out.tt_pv = ((d >> 57U) & 0x1ULL) != 0ULL;
            out.age = static_cast<uint8_t>((d >> 58U) & 0x3FULL);
            return true;
        }
        return false;
    }

    void store(uint64_t hash, Move move, int score, int depth, TTBound bound,
               int raw_eval = TT_EVAL_NONE, bool tt_pv = false) {
        TTCluster& cluster = clusters_[hash & mask_];
        uint8_t cur_age = static_cast<uint8_t>(age_.load(std::memory_order_relaxed) & 0x3FU);
        int clamped_depth = std::clamp(depth, 0, 127);

        size_t replace_idx = 0;
        size_t empty_idx = TTCluster::WAYS;
        int lowest_quality = 1000000;

        for (size_t s = 0; s < TTCluster::WAYS; ++s) {
            AtomicTTEntry& slot = cluster.slots[s];
            uint64_t old_d = slot.data.load(std::memory_order_relaxed);
            uint64_t old_k = slot.key_xor_data.load(std::memory_order_relaxed);
            uint8_t old_bound = static_cast<uint8_t>((old_d >> 55U) & 0x3ULL);

            if (old_bound == BOUND_NONE) {
                if (empty_idx == TTCluster::WAYS) {
                    empty_idx = s;
                }
                continue;
            }

            if ((old_k ^ old_d) == hash) {
                int old_depth = static_cast<int>((old_d >> 48U) & 0x7FULL);
                uint8_t old_age = static_cast<uint8_t>((old_d >> 58U) & 0x3FULL);
                bool old_pv = ((old_d >> 57U) & 0x1ULL) != 0ULL;
                uint8_t age_diff = static_cast<uint8_t>((cur_age - old_age) & 0x3FU);

                Move final_move = move;
                if (final_move == MOVE_NONE) {
                    final_move = static_cast<Move>(old_d & 0xFFFFULL);
                }
                int16_t final_raw = static_cast<int16_t>(raw_eval);
                if (final_raw == TT_EVAL_NONE) {
                    final_raw = static_cast<int16_t>((old_d >> 32U) & 0xFFFFULL);
                }
                bool final_pv = tt_pv || old_pv;

                if ((bound == BOUND_EXACT && clamped_depth > 0) || age_diff != 0 ||
                    clamped_depth >= old_depth) {
                    uint64_t new_d = pack(final_move, static_cast<int16_t>(score), final_raw,
                                          static_cast<int8_t>(clamped_depth),
                                          static_cast<uint8_t>(bound), final_pv, cur_age);
                    slot.data.store(new_d, std::memory_order_relaxed);
                    slot.key_xor_data.store(hash ^ new_d, std::memory_order_relaxed);
                }
                return;
            }

            int old_depth = static_cast<int>((old_d >> 48U) & 0x7FULL);
            uint8_t old_age = static_cast<uint8_t>((old_d >> 58U) & 0x3FULL);
            uint8_t age_diff = static_cast<uint8_t>((cur_age - old_age) & 0x3FU);
            int quality = old_depth - 8 * static_cast<int>(age_diff);
            if (quality < lowest_quality) {
                lowest_quality = quality;
                replace_idx = s;
            }
        }

        if (empty_idx < TTCluster::WAYS) {
            replace_idx = empty_idx;
        }

        AtomicTTEntry& dst = cluster.slots[replace_idx];
        uint64_t new_d = pack(move, static_cast<int16_t>(score), static_cast<int16_t>(raw_eval),
                              static_cast<int8_t>(clamped_depth), static_cast<uint8_t>(bound),
                              tt_pv, cur_age);
        dst.data.store(new_d, std::memory_order_relaxed);
        dst.key_xor_data.store(hash ^ new_d, std::memory_order_relaxed);
    }

private:
    void free_storage() {
        if (clusters_ != nullptr) {
            for (size_t i = 0; i < count_; ++i) {
                clusters_[i].~TTCluster();
            }
            std::free(clusters_);
            clusters_ = nullptr;
            count_ = 0;
            mask_ = 0;
        }
    }

    static constexpr uint64_t pack(Move move, int16_t score, int16_t raw_eval, int8_t depth,
                                   uint8_t bound, bool tt_pv, uint8_t age) {
        return static_cast<uint64_t>(move) |
               (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16U) |
               (static_cast<uint64_t>(static_cast<uint16_t>(raw_eval)) << 32U) |
               ((static_cast<uint64_t>(static_cast<uint8_t>(depth)) & 0x7FULL) << 48U) |
               ((static_cast<uint64_t>(bound) & 0x3ULL) << 55U) |
               ((tt_pv ? 1ULL : 0ULL) << 57U) |
               ((static_cast<uint64_t>(age) & 0x3FULL) << 58U);
    }

    TTCluster* clusters_ = nullptr;
    size_t count_ = 0;
    size_t mask_ = 0;
    std::atomic<uint8_t> age_{0};
};

}  // namespace nnue_chess
