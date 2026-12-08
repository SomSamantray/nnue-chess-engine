#include "nnue.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace nnue_chess {

namespace {

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int16_t read_i16_le(const uint8_t* p) {
    uint16_t v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    int16_t out = 0;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

int32_t read_i32_le(const uint8_t* p) {
    uint32_t v = read_u32_le(p);
    int32_t out = 0;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

}  // namespace

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t mask = -(crc & 1U);
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void NNUENetwork::unload() {
    loaded_ = false;
    version_ = NNUE_VERSION;
    hidden_size_ = NNUE_HIDDEN_SIZE;
    king_buckets_ = 1;
    output_buckets_ = 1;
    loaded_path_.clear();
    ft_weights_.clear();
    ft_bias_.fill(0);
    out_weights_.clear();
    out_bias_.clear();
}

bool NNUENetwork::load_from_file(const std::string& path, std::string* error_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Cannot open NNUE file: " + path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(NNUEHeader)) || sz > 64 * 1024 * 1024) {
        if (error_out) *error_out = "NNUE file size out of valid bounds";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (error_out) *error_out = "Failed reading NNUE file bytes";
        return false;
    }
    if (!load_from_bytes(buf.data(), buf.size(), error_out)) {
        return false;
    }
    loaded_path_ = path;
    return true;
}

bool NNUENetwork::load_from_bytes(const uint8_t* data, size_t size, std::string* error_out) {
    if (!data || size < sizeof(NNUEHeader)) {
        if (error_out) *error_out = "NNUE buffer too small for header";
        return false;
    }

    static constexpr char MAGIC_V1[8] = {'N', 'N', 'U', 'E', 'V', '1', '\0', '\0'};
    static constexpr char MAGIC_V2[8] = {'N', 'N', 'U', 'E', 'V', '2', '\0', '\0'};

    bool is_v1 = (std::memcmp(data, MAGIC_V1, 8) == 0);
    bool is_v2 = (std::memcmp(data, MAGIC_V2, 8) == 0);
    if (!is_v1 && !is_v2) {
        if (error_out) *error_out = "Invalid NNUE magic header";
        return false;
    }

    size_t header_bytes = 0;
    uint32_t version = 0;
    uint32_t input_size = 0;
    uint32_t king_buckets = 1;
    uint32_t hidden_size = 0;
    uint32_t output_buckets = 1;
    uint32_t qa = 0;
    uint32_t qb = 0;
    uint32_t scale = 0;
    uint32_t expected_crc = 0;

    if (is_v1) {
        header_bytes = sizeof(NNUEHeader);
        version = read_u32_le(data + 8);
        input_size = read_u32_le(data + 12);
        hidden_size = read_u32_le(data + 16);
        qa = read_u32_le(data + 20);
        qb = read_u32_le(data + 24);
        scale = read_u32_le(data + 28);
        expected_crc = read_u32_le(data + 32);

        if (version != NNUE_VERSION) {
            if (error_out) *error_out = "Unsupported NNUEV1 format version: " + std::to_string(version);
            return false;
        }
        if (input_size != static_cast<uint32_t>(NNUE_INPUT_SIZE) ||
            hidden_size != static_cast<uint32_t>(NNUE_HIDDEN_SIZE)) {
            if (error_out) *error_out = "Incompatible NNUEV1 architecture dimensions";
            return false;
        }
    } else {
        header_bytes = sizeof(NNUEHeaderV2);
        if (size < header_bytes) {
            if (error_out) *error_out = "NNUEV2 buffer too small for header";
            return false;
        }
        version = read_u32_le(data + 8);
        input_size = read_u32_le(data + 12);
        king_buckets = read_u32_le(data + 16);
        hidden_size = read_u32_le(data + 20);
        output_buckets = read_u32_le(data + 24);
        qa = read_u32_le(data + 28);
        qb = read_u32_le(data + 32);
        scale = read_u32_le(data + 36);
        expected_crc = read_u32_le(data + 40);

        if (version != NNUE_V2_VERSION) {
            if (error_out) *error_out = "Unsupported NNUEV2 format version: " + std::to_string(version);
            return false;
        }
        if (input_size != static_cast<uint32_t>(NNUE_INPUT_SIZE) ||
            king_buckets != static_cast<uint32_t>(NNUE_V2_KING_BUCKETS) ||
            output_buckets != static_cast<uint32_t>(NNUE_V2_OUTPUT_BUCKETS) ||
            hidden_size == 0 || hidden_size > static_cast<uint32_t>(NNUE_MAX_HIDDEN_SIZE) ||
            (hidden_size % 16) != 0) {
            if (error_out) *error_out = "Incompatible NNUEV2 architecture dimensions";
            return false;
        }
    }

    if (qa != static_cast<uint32_t>(NNUE_QA) ||
        qb != static_cast<uint32_t>(NNUE_QB) ||
        scale != static_cast<uint32_t>(NNUE_SCALE)) {
        if (error_out) *error_out = "Incompatible NNUE quantization constants";
        return false;
    }

    const size_t ft_w_count = static_cast<size_t>(king_buckets) * input_size * hidden_size;
    const size_t ft_b_count = static_cast<size_t>(hidden_size);
    const size_t out_w_count = static_cast<size_t>(output_buckets) * 2 * hidden_size;
    const size_t out_b_count = static_cast<size_t>(output_buckets);
    const size_t payload_bytes =
        (ft_w_count + ft_b_count + out_w_count) * sizeof(int16_t) +
        out_b_count * sizeof(int32_t);
    const size_t expected_total = header_bytes + payload_bytes;

    if (size != expected_total) {
        if (error_out) {
            *error_out = "Invalid NNUE byte size (expected " + std::to_string(expected_total) +
                         ", got " + std::to_string(size) + ")";
        }
        return false;
    }

    const uint8_t* payload = data + header_bytes;
    uint32_t actual_crc = compute_crc32(payload, payload_bytes);
    if (actual_crc != expected_crc) {
        if (error_out) *error_out = "NNUE payload CRC32 mismatch";
        return false;
    }

    std::vector<int16_t> new_ft_w(ft_w_count);
    std::array<int16_t, NNUE_MAX_HIDDEN_SIZE> new_ft_b{};
    std::vector<int16_t> new_out_w(out_w_count);
    std::vector<int32_t> new_out_b(out_b_count);

    size_t off = 0;
    for (size_t i = 0; i < ft_w_count; ++i, off += 2) {
        new_ft_w[i] = read_i16_le(payload + off);
    }
    for (size_t i = 0; i < ft_b_count; ++i, off += 2) {
        new_ft_b[i] = read_i16_le(payload + off);
    }
    for (size_t i = 0; i < out_w_count; ++i, off += 2) {
        new_out_w[i] = read_i16_le(payload + off);
    }
    for (size_t i = 0; i < out_b_count; ++i, off += 4) {
        new_out_b[i] = read_i32_le(payload + off);
    }

    ft_weights_ = std::move(new_ft_w);
    ft_bias_ = new_ft_b;
    out_weights_ = std::move(new_out_w);
    out_bias_ = std::move(new_out_b);
    version_ = version;
    hidden_size_ = static_cast<int>(hidden_size);
    king_buckets_ = static_cast<int>(king_buckets);
    output_buckets_ = static_cast<int>(output_buckets);
    loaded_ = true;
    loaded_path_.clear();
    return true;
}

void NNUENetwork::add_feature(int16_t* acc, int feature_idx) const {
    const int H = hidden_size_;
    const int16_t* w = ft_weights_.data() + static_cast<size_t>(feature_idx) * static_cast<size_t>(H);
    int i = 0;
#if defined(__AVX2__)
    for (; i + 16 <= H; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
    }
#elif defined(__ARM_NEON)
    for (; i + 8 <= H; i += 8) {
        int16x8_t a = vld1q_s16(acc + i);
        int16x8_t b = vld1q_s16(w + i);
        vst1q_s16(acc + i, vaddq_s16(a, b));
    }
#endif
    for (; i < H; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
}

void NNUENetwork::sub_feature(int16_t* acc, int feature_idx) const {
    const int H = hidden_size_;
    const int16_t* w = ft_weights_.data() + static_cast<size_t>(feature_idx) * static_cast<size_t>(H);
    int i = 0;
#if defined(__AVX2__)
    for (; i + 16 <= H; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, b));
    }
#elif defined(__ARM_NEON)
    for (; i + 8 <= H; i += 8) {
        int16x8_t a = vld1q_s16(acc + i);
        int16x8_t b = vld1q_s16(w + i);
        vst1q_s16(acc + i, vsubq_s16(a, b));
    }
#endif
    for (; i < H; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - w[i]);
    }
}

void NNUENetwork::refresh_perspective(const Position& pos, Color perspective, int16_t* acc_out,
                                      int king_bucket, bool h_mirror) const {
    std::memcpy(acc_out, ft_bias_.data(), static_cast<size_t>(hidden_size_) * sizeof(int16_t));
    Bitboard occ = pos.pieces();
    if (version_ == NNUE_V2_VERSION) {
        while (occ) {
            Square sq = pop_lsb(occ);
            Piece p = pos.piece_on(sq);
            add_feature(acc_out, nnue_v2_feature_index(perspective, p, sq, king_bucket, h_mirror));
        }
    } else {
        while (occ) {
            Square sq = pop_lsb(occ);
            Piece p = pos.piece_on(sq);
            add_feature(acc_out, nnue_feature_index(perspective, p, sq));
        }
    }
}

void NNUENetwork::refresh_accumulator(const Position& pos, NNUEAccumulator& acc) const {
    if (version_ == NNUE_V2_VERSION) {
        Square wk = pos.king_sq(WHITE);
        Square bk = pos.king_sq(BLACK);
        acc.white_bucket = nnue_v2_king_bucket(WHITE, wk);
        acc.black_bucket = nnue_v2_king_bucket(BLACK, bk);
        acc.white_mirror = nnue_v2_king_mirror(wk);
        acc.black_mirror = nnue_v2_king_mirror(bk);
    } else {
        acc.white_bucket = 0;
        acc.black_bucket = 0;
        acc.white_mirror = false;
        acc.black_mirror = false;
    }
    acc.piece_count = popcount(pos.pieces());
    refresh_perspective(pos, WHITE, acc.white.data(), acc.white_bucket, acc.white_mirror);
    refresh_perspective(pos, BLACK, acc.black.data(), acc.black_bucket, acc.black_mirror);
}

void NNUENetwork::update_accumulator(const NNUEAccumulator& prev, NNUEAccumulator& next,
                                     const Position& pos, const DirtyList& dirty) const {
    const size_t copy_bytes = static_cast<size_t>(hidden_size_) * sizeof(int16_t);
    next.piece_count = popcount(pos.pieces());

    if (version_ == NNUE_V2_VERSION) {
        Square wk = pos.king_sq(WHITE);
        Square bk = pos.king_sq(BLACK);
        int wb = nnue_v2_king_bucket(WHITE, wk);
        int bb = nnue_v2_king_bucket(BLACK, bk);
        bool wm = nnue_v2_king_mirror(wk);
        bool bm = nnue_v2_king_mirror(bk);
        next.white_bucket = wb;
        next.black_bucket = bb;
        next.white_mirror = wm;
        next.black_mirror = bm;

        bool refresh_w = (wb != prev.white_bucket || wm != prev.white_mirror);
        bool refresh_b = (bb != prev.black_bucket || bm != prev.black_mirror);

        if (refresh_w) {
            refresh_perspective(pos, WHITE, next.white.data(), wb, wm);
        } else {
            std::memcpy(next.white.data(), prev.white.data(), copy_bytes);
            for (int i = 0; i < dirty.count; ++i) {
                const auto& c = dirty.changes[i];
                int wf = nnue_v2_feature_index(WHITE, c.piece, c.sq, wb, wm);
                if (c.added) add_feature(next.white.data(), wf);
                else sub_feature(next.white.data(), wf);
            }
        }

        if (refresh_b) {
            refresh_perspective(pos, BLACK, next.black.data(), bb, bm);
        } else {
            std::memcpy(next.black.data(), prev.black.data(), copy_bytes);
            for (int i = 0; i < dirty.count; ++i) {
                const auto& c = dirty.changes[i];
                int bf = nnue_v2_feature_index(BLACK, c.piece, c.sq, bb, bm);
                if (c.added) add_feature(next.black.data(), bf);
                else sub_feature(next.black.data(), bf);
            }
        }
        return;
    }

    next.white_bucket = 0;
    next.black_bucket = 0;
    next.white_mirror = false;
    next.black_mirror = false;
    std::memcpy(next.white.data(), prev.white.data(), copy_bytes);
    std::memcpy(next.black.data(), prev.black.data(), copy_bytes);
    for (int i = 0; i < dirty.count; ++i) {
        const auto& c = dirty.changes[i];
        int wf = nnue_feature_index(WHITE, c.piece, c.sq);
        int bf = nnue_feature_index(BLACK, c.piece, c.sq);
        if (c.added) {
            add_feature(next.white.data(), wf);
            add_feature(next.black.data(), bf);
        } else {
            sub_feature(next.white.data(), wf);
            sub_feature(next.black.data(), bf);
        }
    }
}

int NNUENetwork::evaluate_accumulator(const NNUEAccumulator& acc, Color stm) const {
    const int H = hidden_size_;
    const int bucket = nnue_output_bucket(acc.piece_count, output_buckets_);
    const int16_t* us = (stm == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* them = (stm == WHITE) ? acc.black.data() : acc.white.data();
    const int16_t* w_us = out_weights_.data() + static_cast<size_t>(bucket) * 2 * static_cast<size_t>(H);
    const int16_t* w_th = w_us + H;

    int64_t sum = 0;
    int i = 0;
#if defined(__AVX2__)
    const __m128i zero128 = _mm_setzero_si128();
    const __m128i qa128 = _mm_set1_epi16(static_cast<int16_t>(NNUE_QA));
    __m256i acc64 = _mm256_setzero_si256();
    auto accum_block = [&](const int16_t* a_ptr, const int16_t* w_ptr) {
        __m128i v16 = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_ptr)), zero128), qa128);
        __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_ptr));
        __m256i v32 = _mm256_cvtepi16_epi32(v16);
        __m256i w32 = _mm256_cvtepi16_epi32(w16);
        __m256i prod = _mm256_mullo_epi32(_mm256_mullo_epi32(v32, v32), w32);
        __m256i lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
        __m256i hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
        acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(lo64, hi64));
    };
    for (; i + 8 <= H; i += 8) {
        accum_block(us + i, w_us + i);
        accum_block(them + i, w_th + i);
    }
    alignas(32) int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc64);
    sum += lanes[0] + lanes[1] + lanes[2] + lanes[3];
#elif defined(__ARM_NEON)
    const int16x8_t zero16 = vdupq_n_s16(0);
    const int16x8_t qa16 = vdupq_n_s16(static_cast<int16_t>(NNUE_QA));
    int64x2_t acc64 = vdupq_n_s64(0);
    auto accum_block = [&](const int16_t* a_ptr, const int16_t* w_ptr) {
        int16x8_t v = vminq_s16(vmaxq_s16(vld1q_s16(a_ptr), zero16), qa16);
        int16x8_t w = vld1q_s16(w_ptr);
        int16x4_t vlo = vget_low_s16(v);
        int16x4_t vhi = vget_high_s16(v);
        int32x4_t prod_lo = vmulq_s32(vmull_s16(vlo, vlo), vmovl_s16(vget_low_s16(w)));
        int32x4_t prod_hi = vmulq_s32(vmull_s16(vhi, vhi), vmovl_s16(vget_high_s16(w)));
        acc64 = vpadalq_s32(acc64, prod_lo);
        acc64 = vpadalq_s32(acc64, prod_hi);
    };
    for (; i + 8 <= H; i += 8) {
        accum_block(us + i, w_us + i);
        accum_block(them + i, w_th + i);
    }
    sum += vgetq_lane_s64(acc64, 0) + vgetq_lane_s64(acc64, 1);
#endif
    for (; i < H; ++i) {
        int32_t v_us = std::clamp<int32_t>(us[i], 0, NNUE_QA);
        int32_t v_th = std::clamp<int32_t>(them[i], 0, NNUE_QA);
        sum += static_cast<int64_t>(v_us * v_us) * static_cast<int64_t>(w_us[i]);
        sum += static_cast<int64_t>(v_th * v_th) * static_cast<int64_t>(w_th[i]);
    }

    int64_t total = sum + static_cast<int64_t>(out_bias_[static_cast<size_t>(bucket)]) *
                              static_cast<int64_t>(NNUE_QA);
    constexpr int64_t DENOM =
        static_cast<int64_t>(NNUE_QA) * static_cast<int64_t>(NNUE_QA) * static_cast<int64_t>(NNUE_QB);
    return static_cast<int>((total * static_cast<int64_t>(NNUE_SCALE)) / DENOM);
}

int NNUENetwork::evaluate_position(const Position& pos) const {
    NNUEAccumulator acc;
    refresh_accumulator(pos, acc);
    return evaluate_accumulator(acc, pos.side_to_move());
}

NNUEStack::NNUEStack() {
    stack_.resize(MAX_PLY + 8);
}

void NNUEStack::reset(const NNUENetwork& net, const Position& pos) {
    top_idx_ = 0;
    if (stack_.empty()) stack_.resize(MAX_PLY + 8);
    net.refresh_accumulator(pos, stack_[0]);
}

void NNUEStack::push_apply(const NNUENetwork& net, const Position& pos, const DirtyList& dirty) {
    if (top_idx_ + 1 >= stack_.size()) {
        stack_.resize(stack_.size() * 2);
    }
    net.update_accumulator(stack_[top_idx_], stack_[top_idx_ + 1], pos, dirty);
    ++top_idx_;
}

void NNUEStack::pop() {
    if (top_idx_ > 0) --top_idx_;
}

}  // namespace nnue_chess
