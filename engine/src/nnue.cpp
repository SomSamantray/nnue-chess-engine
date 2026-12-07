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
    loaded_path_.clear();
    ft_weights_.clear();
    ft_bias_.fill(0);
    out_weights_.fill(0);
    out_bias_ = 0;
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
    constexpr size_t HEADER_BYTES = sizeof(NNUEHeader);
    constexpr size_t FT_W_COUNT = static_cast<size_t>(NNUE_INPUT_SIZE) * NNUE_HIDDEN_SIZE;
    constexpr size_t FT_B_COUNT = static_cast<size_t>(NNUE_HIDDEN_SIZE);
    constexpr size_t OUT_W_COUNT = static_cast<size_t>(2 * NNUE_HIDDEN_SIZE);
    constexpr size_t PAYLOAD_BYTES =
        (FT_W_COUNT + FT_B_COUNT + OUT_W_COUNT) * sizeof(int16_t) + sizeof(int32_t);
    constexpr size_t EXPECTED_TOTAL = HEADER_BYTES + PAYLOAD_BYTES;

    if (!data || size != EXPECTED_TOTAL) {
        if (error_out) {
            *error_out = "Invalid NNUE byte size (expected " + std::to_string(EXPECTED_TOTAL) +
                         ", got " + std::to_string(size) + ")";
        }
        return false;
    }

    static constexpr char EXPECTED_MAGIC[8] = {'N', 'N', 'U', 'E', 'V', '1', '\0', '\0'};
    if (std::memcmp(data, EXPECTED_MAGIC, 8) != 0) {
        if (error_out) *error_out = "Invalid NNUE magic header";
        return false;
    }

    uint32_t version = read_u32_le(data + 8);
    uint32_t input_size = read_u32_le(data + 12);
    uint32_t hidden_size = read_u32_le(data + 16);
    uint32_t qa = read_u32_le(data + 20);
    uint32_t qb = read_u32_le(data + 24);
    uint32_t scale = read_u32_le(data + 28);
    uint32_t expected_crc = read_u32_le(data + 32);

    if (version != NNUE_VERSION) {
        if (error_out) *error_out = "Unsupported NNUE format version: " + std::to_string(version);
        return false;
    }
    if (input_size != static_cast<uint32_t>(NNUE_INPUT_SIZE) ||
        hidden_size != static_cast<uint32_t>(NNUE_HIDDEN_SIZE)) {
        if (error_out) *error_out = "Incompatible NNUE architecture dimensions";
        return false;
    }
    if (qa != static_cast<uint32_t>(NNUE_QA) ||
        qb != static_cast<uint32_t>(NNUE_QB) ||
        scale != static_cast<uint32_t>(NNUE_SCALE)) {
        if (error_out) *error_out = "Incompatible NNUE quantization constants";
        return false;
    }

    const uint8_t* payload = data + HEADER_BYTES;
    uint32_t actual_crc = compute_crc32(payload, PAYLOAD_BYTES);
    if (actual_crc != expected_crc) {
        if (error_out) *error_out = "NNUE payload CRC32 mismatch";
        return false;
    }

    std::vector<int16_t> new_ft_w(FT_W_COUNT);
    std::array<int16_t, NNUE_HIDDEN_SIZE> new_ft_b{};
    std::array<int16_t, 2 * NNUE_HIDDEN_SIZE> new_out_w{};

    size_t off = 0;
    for (size_t i = 0; i < FT_W_COUNT; ++i, off += 2) {
        new_ft_w[i] = read_i16_le(payload + off);
    }
    for (size_t i = 0; i < FT_B_COUNT; ++i, off += 2) {
        new_ft_b[i] = read_i16_le(payload + off);
    }
    for (size_t i = 0; i < OUT_W_COUNT; ++i, off += 2) {
        new_out_w[i] = read_i16_le(payload + off);
    }
    int32_t new_out_b = read_i32_le(payload + off);

    ft_weights_ = std::move(new_ft_w);
    ft_bias_ = new_ft_b;
    out_weights_ = new_out_w;
    out_bias_ = new_out_b;
    loaded_ = true;
    loaded_path_.clear();
    return true;
}

void NNUENetwork::add_feature(int16_t* acc, int feature_idx) const {
    const int16_t* w = ft_weights_.data() + static_cast<size_t>(feature_idx) * NNUE_HIDDEN_SIZE;
    int i = 0;
#if defined(__AVX2__)
    for (; i + 16 <= NNUE_HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
    }
#elif defined(__ARM_NEON)
    for (; i + 8 <= NNUE_HIDDEN_SIZE; i += 8) {
        int16x8_t a = vld1q_s16(acc + i);
        int16x8_t b = vld1q_s16(w + i);
        vst1q_s16(acc + i, vaddq_s16(a, b));
    }
#endif
    for (; i < NNUE_HIDDEN_SIZE; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
}

void NNUENetwork::sub_feature(int16_t* acc, int feature_idx) const {
    const int16_t* w = ft_weights_.data() + static_cast<size_t>(feature_idx) * NNUE_HIDDEN_SIZE;
    int i = 0;
#if defined(__AVX2__)
    for (; i + 16 <= NNUE_HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, b));
    }
#elif defined(__ARM_NEON)
    for (; i + 8 <= NNUE_HIDDEN_SIZE; i += 8) {
        int16x8_t a = vld1q_s16(acc + i);
        int16x8_t b = vld1q_s16(w + i);
        vst1q_s16(acc + i, vsubq_s16(a, b));
    }
#endif
    for (; i < NNUE_HIDDEN_SIZE; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - w[i]);
    }
}

void NNUENetwork::refresh_accumulator(const Position& pos, NNUEAccumulator& acc) const {
    acc.white = ft_bias_;
    acc.black = ft_bias_;
    Bitboard occ = pos.pieces();
    while (occ) {
        Square sq = pop_lsb(occ);
        Piece p = pos.piece_on(sq);
        add_feature(acc.white.data(), nnue_feature_index(WHITE, p, sq));
        add_feature(acc.black.data(), nnue_feature_index(BLACK, p, sq));
    }
}

void NNUENetwork::update_accumulator(const NNUEAccumulator& prev, NNUEAccumulator& next,
                                     const DirtyList& dirty) const {
    next = prev;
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
    const int16_t* us = (stm == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* them = (stm == WHITE) ? acc.black.data() : acc.white.data();

    int64_t sum = 0;
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        int32_t v_us = std::clamp<int32_t>(us[i], 0, NNUE_QA);
        int32_t v_th = std::clamp<int32_t>(them[i], 0, NNUE_QA);
        sum += static_cast<int64_t>(v_us * v_us) * static_cast<int64_t>(out_weights_[i]);
        sum += static_cast<int64_t>(v_th * v_th) *
               static_cast<int64_t>(out_weights_[NNUE_HIDDEN_SIZE + i]);
    }

    int64_t total = sum + static_cast<int64_t>(out_bias_) * static_cast<int64_t>(NNUE_QA);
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

void NNUEStack::push_apply(const NNUENetwork& net, const DirtyList& dirty) {
    if (top_idx_ + 1 >= stack_.size()) {
        stack_.resize(stack_.size() * 2);
    }
    net.update_accumulator(stack_[top_idx_], stack_[top_idx_ + 1], dirty);
    ++top_idx_;
}

void NNUEStack::pop() {
    if (top_idx_ > 0) --top_idx_;
}

}  // namespace nnue_chess
