#include "nnue.hpp"

#include <algorithm>
#include <cstdlib>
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
    fast_i16_out_ = false;
    version_ = NNUE_VERSION;
    hidden_size_ = NNUE_HIDDEN_SIZE;
    l2_size_ = 0;
    l3_size_ = 0;
    king_buckets_ = 1;
    output_buckets_ = 1;
    loaded_path_.clear();
    ft_weights_.clear();
    ft_bias_.fill(0);
    out_weights_.clear();
    out_bias_.clear();
    v4_l1_packed_.clear();
    v4_l1_bias_.clear();
    v4_l2_packed_.clear();
    v4_l2_bias_.clear();
    v4_l3_weights_.clear();
    v4_l3_bias_.clear();
}

bool NNUENetwork::load_small_from_file(const std::string& path, std::string* error_out) {
    auto candidate = std::make_unique<NNUENetwork>();
    if (!candidate->load_from_file(path, error_out)) {
        return false;
    }
    small_net_ = std::move(candidate);
    return true;
}

bool NNUENetwork::load_small_from_bytes(const uint8_t* data, size_t size, std::string* error_out) {
    auto candidate = std::make_unique<NNUENetwork>();
    if (!candidate->load_from_bytes(data, size, error_out)) {
        return false;
    }
    small_net_ = std::move(candidate);
    return true;
}

void NNUENetwork::unload_small() {
    small_net_.reset();
}

bool NNUENetwork::load_from_file(const std::string& path, std::string* error_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Cannot open NNUE file: " + path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(NNUEHeader)) || sz > 256 * 1024 * 1024) {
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
    static constexpr char MAGIC_V3[8] = {'N', 'N', 'U', 'E', 'V', '3', '\0', '\0'};
    static constexpr char MAGIC_V4[8] = {'N', 'N', 'U', 'E', 'V', '4', '\0', '\0'};
    static constexpr char MAGIC_V5[8] = {'N', 'N', 'U', 'E', 'V', '5', '\0', '\0'};

    bool is_v1 = (std::memcmp(data, MAGIC_V1, 8) == 0);
    bool is_v2 = (std::memcmp(data, MAGIC_V2, 8) == 0);
    bool is_v3 = (std::memcmp(data, MAGIC_V3, 8) == 0);
    bool is_v4 = (std::memcmp(data, MAGIC_V4, 8) == 0);
    bool is_v5 = (std::memcmp(data, MAGIC_V5, 8) == 0);
    if (!is_v1 && !is_v2 && !is_v3 && !is_v4 && !is_v5) {
        if (error_out) *error_out = "Invalid NNUE magic header";
        return false;
    }

    if (is_v4 || is_v5) {
        const size_t header_bytes = sizeof(NNUEHeaderV4);
        if (size < header_bytes) {
            if (error_out) *error_out = is_v5 ? "NNUEV5 buffer too small for header" : "NNUEV4 buffer too small for header";
            return false;
        }
        uint32_t version = read_u32_le(data + 8);
        uint32_t input_size = read_u32_le(data + 12);
        uint32_t king_buckets = read_u32_le(data + 16);
        uint32_t hidden_size = read_u32_le(data + 20);
        uint32_t l2_size = read_u32_le(data + 24);
        uint32_t l3_size = read_u32_le(data + 28);
        uint32_t output_buckets = read_u32_le(data + 32);
        uint32_t qa = read_u32_le(data + 36);
        uint32_t q1 = read_u32_le(data + 40);
        uint32_t q2 = read_u32_le(data + 44);
        uint32_t q3 = read_u32_le(data + 48);
        uint32_t scale = read_u32_le(data + 52);
        uint32_t expected_crc = read_u32_le(data + 56);

        const uint32_t expected_ver = is_v5 ? NNUE_V5_VERSION : NNUE_V4_VERSION;
        const uint32_t expected_kb = static_cast<uint32_t>(is_v5 ? NNUE_V5_KING_BUCKETS : NNUE_V4_KING_BUCKETS);
        if (version != expected_ver) {
            if (error_out) *error_out = "Unsupported NNUEV4/V5 format version: " + std::to_string(version);
            return false;
        }
        if (input_size != static_cast<uint32_t>(NNUE_INPUT_SIZE) ||
            king_buckets != expected_kb ||
            output_buckets != static_cast<uint32_t>(NNUE_V4_OUTPUT_BUCKETS) ||
            hidden_size == 0 || hidden_size > static_cast<uint32_t>(NNUE_MAX_HIDDEN_SIZE) ||
            (hidden_size % 128) != 0 ||
            l2_size == 0 || l2_size > static_cast<uint32_t>(NNUE_V4_MAX_L2_SIZE) ||
            (l2_size % 16) != 0 ||
            l3_size == 0 || l3_size > static_cast<uint32_t>(NNUE_V4_MAX_L3_SIZE) ||
            (l3_size % 16) != 0) {
            if (error_out) *error_out = "Incompatible NNUEV4/V5 architecture dimensions";
            return false;
        }
        if (qa != static_cast<uint32_t>(NNUE_QA) ||
            q1 != static_cast<uint32_t>(NNUE_V4_Q1) ||
            q2 != static_cast<uint32_t>(NNUE_V4_Q2) ||
            q3 != static_cast<uint32_t>(NNUE_V4_Q3) ||
            scale != static_cast<uint32_t>(NNUE_SCALE)) {
            if (error_out) *error_out = "Incompatible NNUEV4 quantization constants";
            return false;
        }

        const size_t ft_w_count = static_cast<size_t>(king_buckets) * input_size * hidden_size;
        const size_t ft_b_count = static_cast<size_t>(hidden_size);
        const size_t l1_w_count = static_cast<size_t>(output_buckets) * hidden_size * l2_size;
        const size_t l1_b_count = static_cast<size_t>(output_buckets) * l2_size;
        const size_t l2_w_count = static_cast<size_t>(output_buckets) * l2_size * l3_size;
        const size_t l2_b_count = static_cast<size_t>(output_buckets) * l3_size;
        const size_t l3_w_count = static_cast<size_t>(output_buckets) * l3_size;
        const size_t l3_b_count = static_cast<size_t>(output_buckets);
        const size_t payload_bytes =
            (ft_w_count + ft_b_count) * sizeof(int16_t) +
            (l1_w_count + l2_w_count + l3_w_count) * sizeof(int8_t) +
            (l1_b_count + l2_b_count + l3_b_count) * sizeof(int32_t);
        const size_t expected_total = header_bytes + payload_bytes;

        if (size != expected_total) {
            if (error_out) {
                *error_out = "Invalid NNUEV4 byte size (expected " + std::to_string(expected_total) +
                             ", got " + std::to_string(size) + ")";
            }
            return false;
        }

        const uint8_t* payload = data + header_bytes;
        uint32_t actual_crc = compute_crc32(payload, payload_bytes);
        if (actual_crc != expected_crc) {
            if (error_out) *error_out = "NNUEV4 payload CRC32 mismatch";
            return false;
        }

        std::vector<int16_t> new_ft_w(ft_w_count);
        std::array<int16_t, NNUE_MAX_HIDDEN_SIZE> new_ft_b{};
        std::vector<int8_t> new_l1_packed(l1_w_count);
        std::vector<int32_t> new_l1_b(l1_b_count);
        std::vector<int8_t> new_l2_packed(l2_w_count);
        std::vector<int32_t> new_l2_b(l2_b_count);
        std::vector<int8_t> new_l3_w(l3_w_count);
        std::vector<int32_t> new_l3_b(l3_b_count);

        size_t off = 0;
        for (size_t i = 0; i < ft_w_count; ++i, off += 2) {
            new_ft_w[i] = read_i16_le(payload + off);
        }
        for (size_t i = 0; i < ft_b_count; ++i, off += 2) {
            new_ft_b[i] = read_i16_le(payload + off);
        }

        // Unpack [bucket][in_i][out_j] -> SDOT layout [bucket][chunk_c = in_i/4][out_j][k = in_i%4]
        const size_t H = hidden_size;
        const size_t L2 = l2_size;
        const size_t L3 = l3_size;
        const size_t H_chunks = H / 4;
        for (size_t b = 0; b < output_buckets; ++b) {
            const size_t dst_b = b * H_chunks * L2 * 4;
            for (size_t i = 0; i < H; ++i) {
                const size_t c = i >> 2;
                const size_t k = i & 3;
                for (size_t j = 0; j < L2; ++j) {
                    int8_t w = static_cast<int8_t>(payload[off++]);
                    new_l1_packed[dst_b + (c * L2 + j) * 4 + k] = w;
                }
            }
        }
        for (size_t i = 0; i < l1_b_count; ++i, off += 4) {
            new_l1_b[i] = read_i32_le(payload + off);
        }

        const size_t L2_chunks = L2 / 4;
        for (size_t b = 0; b < output_buckets; ++b) {
            const size_t dst_b = b * L2_chunks * L3 * 4;
            for (size_t j = 0; j < L2; ++j) {
                const size_t c = j >> 2;
                const size_t m = j & 3;
                for (size_t k = 0; k < L3; ++k) {
                    int8_t w = static_cast<int8_t>(payload[off++]);
                    new_l2_packed[dst_b + (c * L3 + k) * 4 + m] = w;
                }
            }
        }
        for (size_t i = 0; i < l2_b_count; ++i, off += 4) {
            new_l2_b[i] = read_i32_le(payload + off);
        }

        for (size_t i = 0; i < l3_w_count; ++i) {
            new_l3_w[i] = static_cast<int8_t>(payload[off++]);
        }
        for (size_t i = 0; i < l3_b_count; ++i, off += 4) {
            new_l3_b[i] = read_i32_le(payload + off);
        }

        ft_weights_ = std::move(new_ft_w);
        ft_bias_ = new_ft_b;
        out_weights_.clear();
        out_bias_.clear();
        v4_l1_packed_ = std::move(new_l1_packed);
        v4_l1_bias_ = std::move(new_l1_b);
        v4_l2_packed_ = std::move(new_l2_packed);
        v4_l2_bias_ = std::move(new_l2_b);
        v4_l3_weights_ = std::move(new_l3_w);
        v4_l3_bias_ = std::move(new_l3_b);
        version_ = version;
        hidden_size_ = static_cast<int>(hidden_size);
        l2_size_ = static_cast<int>(l2_size);
        l3_size_ = static_cast<int>(l3_size);
        king_buckets_ = static_cast<int>(king_buckets);
        output_buckets_ = static_cast<int>(output_buckets);
        fast_i16_out_ = false;
        loaded_ = true;
        loaded_path_.clear();
        return true;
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
            if (error_out) *error_out = "NNUE buffer too small for header";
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

        if (is_v2) {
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
        } else {
            if (version != NNUE_V3_VERSION) {
                if (error_out) *error_out = "Unsupported NNUEV3 format version: " + std::to_string(version);
                return false;
            }
            if (input_size != static_cast<uint32_t>(NNUE_INPUT_SIZE) ||
                king_buckets != static_cast<uint32_t>(NNUE_V3_KING_BUCKETS) ||
                output_buckets != static_cast<uint32_t>(NNUE_V3_OUTPUT_BUCKETS) ||
                hidden_size == 0 || hidden_size > static_cast<uint32_t>(NNUE_MAX_HIDDEN_SIZE) ||
                (hidden_size % 32) != 0) {
                if (error_out) *error_out = "Incompatible NNUEV3 architecture dimensions";
                return false;
            }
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
    const size_t out_w_per_bucket = is_v3 ? static_cast<size_t>(hidden_size)
                                          : static_cast<size_t>(2) * hidden_size;
    const size_t out_w_count = static_cast<size_t>(output_buckets) * out_w_per_bucket;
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
    int max_abs_w = 0;
    for (size_t i = 0; i < out_w_count; ++i, off += 2) {
        int16_t v = read_i16_le(payload + off);
        new_out_w[i] = v;
        int av = std::abs(static_cast<int>(v));
        if (av > max_abs_w) max_abs_w = av;
    }
    for (size_t i = 0; i < out_b_count; ++i, off += 4) {
        new_out_b[i] = read_i32_le(payload + off);
    }

    ft_weights_ = std::move(new_ft_w);
    ft_bias_ = new_ft_b;
    out_weights_ = std::move(new_out_w);
    out_bias_ = std::move(new_out_b);
    v4_l1_packed_.clear();
    v4_l1_bias_.clear();
    v4_l2_packed_.clear();
    v4_l2_bias_.clear();
    v4_l3_weights_.clear();
    v4_l3_bias_.clear();
    version_ = version;
    hidden_size_ = static_cast<int>(hidden_size);
    l2_size_ = 0;
    l3_size_ = 0;
    king_buckets_ = static_cast<int>(king_buckets);
    output_buckets_ = static_cast<int>(output_buckets);
    // Proven overflow-free in int16/int32 SIMD for H<=1024: 256 * 255^2 * 127 = 2.114B < INT32_MAX.
    fast_i16_out_ = (max_abs_w <= 127);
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
    for (; i + 32 <= H; i += 32) {
        int16x8_t a0 = vld1q_s16(acc + i + 0);
        int16x8_t a1 = vld1q_s16(acc + i + 8);
        int16x8_t a2 = vld1q_s16(acc + i + 16);
        int16x8_t a3 = vld1q_s16(acc + i + 24);
        vst1q_s16(acc + i + 0, vaddq_s16(a0, vld1q_s16(w + i + 0)));
        vst1q_s16(acc + i + 8, vaddq_s16(a1, vld1q_s16(w + i + 8)));
        vst1q_s16(acc + i + 16, vaddq_s16(a2, vld1q_s16(w + i + 16)));
        vst1q_s16(acc + i + 24, vaddq_s16(a3, vld1q_s16(w + i + 24)));
    }
    for (; i + 8 <= H; i += 8) {
        vst1q_s16(acc + i, vaddq_s16(vld1q_s16(acc + i), vld1q_s16(w + i)));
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
    for (; i + 32 <= H; i += 32) {
        int16x8_t a0 = vld1q_s16(acc + i + 0);
        int16x8_t a1 = vld1q_s16(acc + i + 8);
        int16x8_t a2 = vld1q_s16(acc + i + 16);
        int16x8_t a3 = vld1q_s16(acc + i + 24);
        vst1q_s16(acc + i + 0, vsubq_s16(a0, vld1q_s16(w + i + 0)));
        vst1q_s16(acc + i + 8, vsubq_s16(a1, vld1q_s16(w + i + 8)));
        vst1q_s16(acc + i + 16, vsubq_s16(a2, vld1q_s16(w + i + 16)));
        vst1q_s16(acc + i + 24, vsubq_s16(a3, vld1q_s16(w + i + 24)));
    }
    for (; i + 8 <= H; i += 8) {
        vst1q_s16(acc + i, vsubq_s16(vld1q_s16(acc + i), vld1q_s16(w + i)));
    }
#endif
    for (; i < H; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - w[i]);
    }
}

void NNUENetwork::sub_add_feature(const int16_t* prev, int16_t* next, int sub_idx, int add_idx) const {
    const int H = hidden_size_;
    const int16_t* ws = ft_weights_.data() + static_cast<size_t>(sub_idx) * static_cast<size_t>(H);
    const int16_t* wa = ft_weights_.data() + static_cast<size_t>(add_idx) * static_cast<size_t>(H);
    int i = 0;
#if defined(__AVX2__)
    for (; i + 16 <= H; i += 16) {
        __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev + i));
        __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws + i));
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(next + i), _mm256_add_epi16(_mm256_sub_epi16(p, s), a));
    }
#elif defined(__ARM_NEON)
    for (; i + 32 <= H; i += 32) {
        int16x8_t p0 = vsubq_s16(vld1q_s16(prev + i + 0), vld1q_s16(ws + i + 0));
        int16x8_t p1 = vsubq_s16(vld1q_s16(prev + i + 8), vld1q_s16(ws + i + 8));
        int16x8_t p2 = vsubq_s16(vld1q_s16(prev + i + 16), vld1q_s16(ws + i + 16));
        int16x8_t p3 = vsubq_s16(vld1q_s16(prev + i + 24), vld1q_s16(ws + i + 24));
        vst1q_s16(next + i + 0, vaddq_s16(p0, vld1q_s16(wa + i + 0)));
        vst1q_s16(next + i + 8, vaddq_s16(p1, vld1q_s16(wa + i + 8)));
        vst1q_s16(next + i + 16, vaddq_s16(p2, vld1q_s16(wa + i + 16)));
        vst1q_s16(next + i + 24, vaddq_s16(p3, vld1q_s16(wa + i + 24)));
    }
    for (; i + 8 <= H; i += 8) {
        vst1q_s16(next + i, vaddq_s16(vsubq_s16(vld1q_s16(prev + i), vld1q_s16(ws + i)), vld1q_s16(wa + i)));
    }
#endif
    for (; i < H; ++i) {
        next[i] = static_cast<int16_t>(prev[i] - ws[i] + wa[i]);
    }
}

void NNUENetwork::sub_sub_add_feature(const int16_t* prev, int16_t* next,
                                      int sub1, int sub2, int add1) const {
    const int H = hidden_size_;
    const int16_t* ws1 = ft_weights_.data() + static_cast<size_t>(sub1) * static_cast<size_t>(H);
    const int16_t* ws2 = ft_weights_.data() + static_cast<size_t>(sub2) * static_cast<size_t>(H);
    const int16_t* wa1 = ft_weights_.data() + static_cast<size_t>(add1) * static_cast<size_t>(H);
    int i = 0;
#if defined(__AVX2__)
    for (; i + 16 <= H; i += 16) {
        __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + i));
        __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws2 + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa1 + i));
        __m256i r = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, s1), s2), a1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(next + i), r);
    }
#elif defined(__ARM_NEON)
    for (; i + 32 <= H; i += 32) {
        int16x8_t p0 = vsubq_s16(vsubq_s16(vld1q_s16(prev + i + 0), vld1q_s16(ws1 + i + 0)), vld1q_s16(ws2 + i + 0));
        int16x8_t p1 = vsubq_s16(vsubq_s16(vld1q_s16(prev + i + 8), vld1q_s16(ws1 + i + 8)), vld1q_s16(ws2 + i + 8));
        int16x8_t p2 = vsubq_s16(vsubq_s16(vld1q_s16(prev + i + 16), vld1q_s16(ws1 + i + 16)), vld1q_s16(ws2 + i + 16));
        int16x8_t p3 = vsubq_s16(vsubq_s16(vld1q_s16(prev + i + 24), vld1q_s16(ws1 + i + 24)), vld1q_s16(ws2 + i + 24));
        vst1q_s16(next + i + 0, vaddq_s16(p0, vld1q_s16(wa1 + i + 0)));
        vst1q_s16(next + i + 8, vaddq_s16(p1, vld1q_s16(wa1 + i + 8)));
        vst1q_s16(next + i + 16, vaddq_s16(p2, vld1q_s16(wa1 + i + 16)));
        vst1q_s16(next + i + 24, vaddq_s16(p3, vld1q_s16(wa1 + i + 24)));
    }
    for (; i + 8 <= H; i += 8) {
        vst1q_s16(next + i, vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(prev + i), vld1q_s16(ws1 + i)), vld1q_s16(ws2 + i)), vld1q_s16(wa1 + i)));
    }
#endif
    for (; i < H; ++i) {
        next[i] = static_cast<int16_t>(prev[i] - ws1[i] - ws2[i] + wa1[i]);
    }
}

void NNUENetwork::refresh_perspective(const Position& pos, Color perspective, int16_t* acc_out,
                                      int king_bucket, bool h_mirror) const {
    std::memcpy(acc_out, ft_bias_.data(), static_cast<size_t>(hidden_size_) * sizeof(int16_t));
    Bitboard occ = pos.pieces();
    if (version_ >= NNUE_V2_VERSION) {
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

void NNUENetwork::refresh_perspective_finny_raw(const Position& pos, Color perspective, int16_t* acc_out,
                                                int16_t* finny_acc, std::array<Bitboard, 6>& finny_by_type,
                                                std::array<Bitboard, 2>& finny_by_color, bool& finny_init,
                                                int king_bucket, bool h_mirror) const {
    if (!finny_init) {
        std::memcpy(finny_acc, ft_bias_.data(), static_cast<size_t>(hidden_size_) * sizeof(int16_t));
        finny_by_type.fill(0);
        finny_by_color.fill(0);
        finny_init = true;
    }

    int removed[32];
    int added[32];
    int n_rem = 0;
    int n_add = 0;

    for (int c = 0; c < 2; ++c) {
        Color col = static_cast<Color>(c);
        for (int pt = 0; pt < 6; ++pt) {
            PieceType ptype = static_cast<PieceType>(pt);
            Bitboard prev_bb = finny_by_color[c] & finny_by_type[pt];
            Bitboard curr_bb = pos.pieces(col, ptype);
            Bitboard rem = prev_bb & ~curr_bb;
            Bitboard add = curr_bb & ~prev_bb;
            Piece p = make_piece(col, ptype);
            while (rem) {
                Square sq = pop_lsb(rem);
                removed[n_rem++] = nnue_v2_feature_index(perspective, p, sq, king_bucket, h_mirror);
            }
            while (add) {
                Square sq = pop_lsb(add);
                added[n_add++] = nnue_v2_feature_index(perspective, p, sq, king_bucket, h_mirror);
            }
        }
    }

    int k = 0;
    for (; k < n_rem && k < n_add; ++k) {
        sub_add_feature(finny_acc, finny_acc, removed[k], added[k]);
    }
    for (int r = k; r < n_rem; ++r) {
        sub_feature(finny_acc, removed[r]);
    }
    for (int a = k; a < n_add; ++a) {
        add_feature(finny_acc, added[a]);
    }

    for (int pt = 0; pt < 6; ++pt) {
        finny_by_type[pt] = pos.pieces(static_cast<PieceType>(pt));
    }
    finny_by_color[0] = pos.pieces(WHITE);
    finny_by_color[1] = pos.pieces(BLACK);
    std::memcpy(acc_out, finny_acc, static_cast<size_t>(hidden_size_) * sizeof(int16_t));
}

void NNUENetwork::refresh_perspective_finny(const Position& pos, Color perspective, int16_t* acc_out,
                                            FinnyEntry& finny, int king_bucket, bool h_mirror) const {
    refresh_perspective_finny_raw(pos, perspective, acc_out, finny.acc.data(), finny.by_type,
                                  finny.by_color, finny.initialized, king_bucket, h_mirror);
}

void NNUENetwork::apply_dirty_perspective(const int16_t* prev, int16_t* next, Color perspective,
                                          const DirtyList& dirty, int king_bucket, bool h_mirror) const {
    auto feat = [&](Piece p, Square sq) -> int {
        return (version_ >= NNUE_V2_VERSION)
                   ? nnue_v2_feature_index(perspective, p, sq, king_bucket, h_mirror)
                   : nnue_feature_index(perspective, p, sq);
    };

    // Fast fused paths for the 2 overwhelming move shapes: quiet (1 sub + 1 add) & capture (2 sub + 1 add)
    if (dirty.count == 2 && !dirty.changes[0].added && dirty.changes[1].added) {
        sub_add_feature(prev, next,
                        feat(dirty.changes[0].piece, dirty.changes[0].sq),
                        feat(dirty.changes[1].piece, dirty.changes[1].sq));
        return;
    }
    if (dirty.count == 3 && !dirty.changes[0].added && !dirty.changes[1].added && dirty.changes[2].added) {
        sub_sub_add_feature(prev, next,
                            feat(dirty.changes[0].piece, dirty.changes[0].sq),
                            feat(dirty.changes[1].piece, dirty.changes[1].sq),
                            feat(dirty.changes[2].piece, dirty.changes[2].sq));
        return;
    }

    if (next != prev) {
        std::memcpy(next, prev, static_cast<size_t>(hidden_size_) * sizeof(int16_t));
    }
    for (int i = 0; i < dirty.count; ++i) {
        const auto& c = dirty.changes[i];
        int f = feat(c.piece, c.sq);
        if (c.added) add_feature(next, f);
        else sub_feature(next, f);
    }
}

void NNUENetwork::refresh_accumulator(const Position& pos, NNUEAccumulator& acc) const {
    if (version_ >= NNUE_V2_VERSION) {
        Square wk = pos.king_sq(WHITE);
        Square bk = pos.king_sq(BLACK);
        acc.white_bucket = nnue_king_bucket(version_, WHITE, wk);
        acc.black_bucket = nnue_king_bucket(version_, BLACK, bk);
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
    next.piece_count = popcount(pos.pieces());
    if (version_ >= NNUE_V2_VERSION) {
        Square wk = pos.king_sq(WHITE);
        Square bk = pos.king_sq(BLACK);
        int wb = nnue_king_bucket(version_, WHITE, wk);
        int bb = nnue_king_bucket(version_, BLACK, bk);
        bool wm = nnue_v2_king_mirror(wk);
        bool bm = nnue_v2_king_mirror(bk);
        next.white_bucket = wb;
        next.black_bucket = bb;
        next.white_mirror = wm;
        next.black_mirror = bm;

        if (wb != prev.white_bucket || wm != prev.white_mirror) {
            refresh_perspective(pos, WHITE, next.white.data(), wb, wm);
        } else {
            apply_dirty_perspective(prev.white.data(), next.white.data(), WHITE, dirty, wb, wm);
        }
        if (bb != prev.black_bucket || bm != prev.black_mirror) {
            refresh_perspective(pos, BLACK, next.black.data(), bb, bm);
        } else {
            apply_dirty_perspective(prev.black.data(), next.black.data(), BLACK, dirty, bb, bm);
        }
        return;
    }

    next.white_bucket = 0;
    next.black_bucket = 0;
    next.white_mirror = false;
    next.black_mirror = false;
    apply_dirty_perspective(prev.white.data(), next.white.data(), WHITE, dirty, 0, false);
    apply_dirty_perspective(prev.black.data(), next.black.data(), BLACK, dirty, 0, false);
}

int NNUENetwork::evaluate_v4_scalar_reference(const NNUEAccumulator& acc, Color stm) const {
    const int H = hidden_size_;
    const int half = H / 2;
    const int L2 = l2_size_;
    const int L3 = l3_size_;
    const int bucket = nnue_output_bucket(acc.piece_count, output_buckets_);
    const int16_t* us = (stm == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* them = (stm == WHITE) ? acc.black.data() : acc.white.data();

    alignas(64) int8_t hl1[NNUE_MAX_HIDDEN_SIZE];
    for (int i = 0; i < half; ++i) {
        int32_t a_us = std::clamp<int32_t>(us[i], 0, NNUE_QA);
        int32_t b_us = std::clamp<int32_t>(us[i + half], 0, NNUE_QA);
        hl1[i] = static_cast<int8_t>((a_us * b_us) >> 9);

        int32_t a_th = std::clamp<int32_t>(them[i], 0, NNUE_QA);
        int32_t b_th = std::clamp<int32_t>(them[i + half], 0, NNUE_QA);
        hl1[i + half] = static_cast<int8_t>((a_th * b_th) >> 9);
    }

    const int num_chunks = H / 4;
    const int8_t* l1_w = v4_l1_packed_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(H) * static_cast<size_t>(L2);
    const int32_t* l1_b = v4_l1_bias_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L2);

    alignas(64) int32_t acc_l1[NNUE_V4_MAX_L2_SIZE]{};
    for (int j = 0; j < L2; ++j) acc_l1[j] = l1_b[j];
    for (int c = 0; c < num_chunks; ++c) {
        const int base = c * 4;
        if ((hl1[base] | hl1[base + 1] | hl1[base + 2] | hl1[base + 3]) == 0) continue;
        const int8_t* w = l1_w + static_cast<size_t>(c) * static_cast<size_t>(L2) * 4;
        for (int j = 0; j < L2; ++j) {
            const int8_t* wj = w + static_cast<size_t>(j) * 4;
            acc_l1[j] += static_cast<int32_t>(hl1[base + 0]) * static_cast<int32_t>(wj[0]) +
                         static_cast<int32_t>(hl1[base + 1]) * static_cast<int32_t>(wj[1]) +
                         static_cast<int32_t>(hl1[base + 2]) * static_cast<int32_t>(wj[2]) +
                         static_cast<int32_t>(hl1[base + 3]) * static_cast<int32_t>(wj[3]);
        }
    }

    const int32_t skip_raw = acc_l1[0];

    alignas(64) int8_t hl2[NNUE_V4_MAX_L2_SIZE]{};
    for (int j = 0; j < L2; ++j) {
        int32_t v = std::clamp<int32_t>(acc_l1[j] >> 6, 0, 127);
        hl2[j] = static_cast<int8_t>((v * v) >> 7);
    }

    const int l2_chunks = L2 / 4;
    const int8_t* l2_w = v4_l2_packed_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L2) * static_cast<size_t>(L3);
    const int32_t* l2_b = v4_l2_bias_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L3);

    alignas(64) int32_t acc_l2[NNUE_V4_MAX_L3_SIZE]{};
    for (int k = 0; k < L3; ++k) acc_l2[k] = l2_b[k];
    for (int c = 0; c < l2_chunks; ++c) {
        const int base = c * 4;
        const int8_t* w = l2_w + static_cast<size_t>(c) * static_cast<size_t>(L3) * 4;
        for (int k = 0; k < L3; ++k) {
            const int8_t* wk = w + static_cast<size_t>(k) * 4;
            acc_l2[k] += static_cast<int32_t>(hl2[base + 0]) * static_cast<int32_t>(wk[0]) +
                         static_cast<int32_t>(hl2[base + 1]) * static_cast<int32_t>(wk[1]) +
                         static_cast<int32_t>(hl2[base + 2]) * static_cast<int32_t>(wk[2]) +
                         static_cast<int32_t>(hl2[base + 3]) * static_cast<int32_t>(wk[3]);
        }
    }

    const int8_t* l3_w = v4_l3_weights_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L3);
    int32_t acc_l3 = v4_l3_bias_[static_cast<size_t>(bucket)];
    for (int k = 0; k < L3; ++k) {
        int32_t v = std::clamp<int32_t>(acc_l2[k] >> 6, 0, 126);
        int32_t act = (v * v) >> 7;
        acc_l3 += act * static_cast<int32_t>(l3_w[k]);
    }

    const int64_t out_cp = (static_cast<int64_t>(acc_l3) * static_cast<int64_t>(NNUE_SCALE)) / NNUE_V4_L3_SCALE;
    const int64_t skip_cp = (static_cast<int64_t>(skip_raw) * static_cast<int64_t>(NNUE_SCALE)) / NNUE_V4_L1_SCALE;
    return static_cast<int>(out_cp + skip_cp);
}

int NNUENetwork::evaluate_v4_accumulator(const NNUEAccumulator& acc, Color stm) const {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
    const int H = hidden_size_;
    const int half = H / 2;
    const int L2 = l2_size_;
    const int L3 = l3_size_;
    const int bucket = nnue_output_bucket(acc.piece_count, output_buckets_);
    const int16_t* us = (stm == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* them = (stm == WHITE) ? acc.black.data() : acc.white.data();

    static constexpr uint16_t NNZ_LUT[16][4] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0},
        {2, 0, 0, 0}, {0, 2, 0, 0}, {1, 2, 0, 0}, {0, 1, 2, 0},
        {3, 0, 0, 0}, {0, 3, 0, 0}, {1, 3, 0, 0}, {0, 1, 3, 0},
        {2, 3, 0, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3},
    };
    static constexpr uint8_t NNZ_CNT[16] = {
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    };
    static constexpr uint32_t BIT_MASK_INIT[4] = {1U, 2U, 4U, 8U};
    const uint32x4_t bit_mask = vld1q_u32(BIT_MASK_INIT);

    alignas(64) uint32_t chunks[NNUE_MAX_HIDDEN_SIZE / 4];
    alignas(64) uint16_t nnz[NNUE_MAX_HIDDEN_SIZE / 4 + 4];
    int nnz_count = 0;

    const int16x8_t zero16 = vdupq_n_s16(0);
    const int16x8_t qa16 = vdupq_n_s16(static_cast<int16_t>(NNUE_QA));

    auto pack_half = [&](const int16_t* src, int chunk_offset) {
        for (int i = 0; i < half; i += 16) {
            uint16x8_t a0 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + i), zero16), qa16));
            uint16x8_t b0 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + half + i), zero16), qa16));
            uint8x8_t p0 = vshr_n_u8(vshrn_n_u16(vmulq_u16(a0, b0), 8), 1);

            uint16x8_t a1 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + i + 8), zero16), qa16));
            uint16x8_t b1 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(src + half + i + 8), zero16), qa16));
            uint8x8_t p1 = vshr_n_u8(vshrn_n_u16(vmulq_u16(a1, b1), 8), 1);

            uint32x4_t v32 = vreinterpretq_u32_u8(vcombine_u8(p0, p1));
            const int c = chunk_offset + (i >> 2);
            vst1q_u32(chunks + c, v32);

            uint32x4_t nz = vtstq_u32(v32, v32);
            uint32_t mask = vaddvq_u32(vandq_u32(nz, bit_mask));
            uint16x4_t idxs = vadd_u16(vld1_u16(NNZ_LUT[mask]), vdup_n_u16(static_cast<uint16_t>(c)));
            vst1_u16(nnz + nnz_count, idxs);
            nnz_count += NNZ_CNT[mask];
        }
    };

    pack_half(us, 0);
    pack_half(them, half >> 2);

    const int8_t* l1_w = v4_l1_packed_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(H) * static_cast<size_t>(L2);
    const int32_t* l1_b = v4_l1_bias_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L2);
    alignas(64) int32_t acc_l1[NNUE_V4_MAX_L2_SIZE];

    if (L2 == 16) {
        int32x4_t acc0 = vld1q_s32(l1_b + 0);
        int32x4_t acc1 = vld1q_s32(l1_b + 4);
        int32x4_t acc2 = vld1q_s32(l1_b + 8);
        int32x4_t acc3 = vld1q_s32(l1_b + 12);
        int32x4_t acc4 = vdupq_n_s32(0);
        int32x4_t acc5 = vdupq_n_s32(0);
        int32x4_t acc6 = vdupq_n_s32(0);
        int32x4_t acc7 = vdupq_n_s32(0);

        int idx = 0;
        for (; idx + 1 < nnz_count; idx += 2) {
            const int c0 = nnz[idx];
            const int c1 = nnz[idx + 1];
            const int8x16_t vin0 = vreinterpretq_s8_u32(vdupq_n_u32(chunks[c0]));
            const int8x16_t vin1 = vreinterpretq_s8_u32(vdupq_n_u32(chunks[c1]));
            const int8_t* w0 = l1_w + static_cast<size_t>(c0) * 64;
            const int8_t* w1 = l1_w + static_cast<size_t>(c1) * 64;
            acc0 = vdotq_s32(acc0, vin0, vld1q_s8(w0 + 0));
            acc1 = vdotq_s32(acc1, vin0, vld1q_s8(w0 + 16));
            acc2 = vdotq_s32(acc2, vin0, vld1q_s8(w0 + 32));
            acc3 = vdotq_s32(acc3, vin0, vld1q_s8(w0 + 48));
            acc4 = vdotq_s32(acc4, vin1, vld1q_s8(w1 + 0));
            acc5 = vdotq_s32(acc5, vin1, vld1q_s8(w1 + 16));
            acc6 = vdotq_s32(acc6, vin1, vld1q_s8(w1 + 32));
            acc7 = vdotq_s32(acc7, vin1, vld1q_s8(w1 + 48));
        }
        acc0 = vaddq_s32(acc0, acc4);
        acc1 = vaddq_s32(acc1, acc5);
        acc2 = vaddq_s32(acc2, acc6);
        acc3 = vaddq_s32(acc3, acc7);
        if (idx < nnz_count) {
            const int c = nnz[idx];
            const int8x16_t vin = vreinterpretq_s8_u32(vdupq_n_u32(chunks[c]));
            const int8_t* w = l1_w + static_cast<size_t>(c) * 64;
            acc0 = vdotq_s32(acc0, vin, vld1q_s8(w + 0));
            acc1 = vdotq_s32(acc1, vin, vld1q_s8(w + 16));
            acc2 = vdotq_s32(acc2, vin, vld1q_s8(w + 32));
            acc3 = vdotq_s32(acc3, vin, vld1q_s8(w + 48));
        }

        const int32_t skip_raw = vgetq_lane_s32(acc0, 0);

        // Vectorized SCReLU directly from registers acc0..acc3 -> hl2 (16 bytes)
        const int32x4_t zero32 = vdupq_n_s32(0);
        const int32x4_t max127 = vdupq_n_s32(127);
        auto screlu4 = [&](int32x4_t x) -> int16x4_t {
            int32x4_t v = vminq_s32(vmaxq_s32(vshrq_n_s32(x, 6), zero32), max127);
            return vmovn_s32(vshrq_n_s32(vmulq_s32(v, v), 7));
        };
        int8x16_t hl2_vec = vcombine_s8(
            vmovn_s16(vcombine_s16(screlu4(acc0), screlu4(acc1))),
            vmovn_s16(vcombine_s16(screlu4(acc2), screlu4(acc3))));

        if (L3 == 32) {
            const uint32x4_t hl2_u32 = vreinterpretq_u32_s8(hl2_vec);
            const int8_t* l2_w = v4_l2_packed_.data() + static_cast<size_t>(bucket) * 512;
            const int32_t* l2_b = v4_l2_bias_.data() + static_cast<size_t>(bucket) * 32;
            int32x4_t b0 = vld1q_s32(l2_b + 0);
            int32x4_t b1 = vld1q_s32(l2_b + 4);
            int32x4_t b2 = vld1q_s32(l2_b + 8);
            int32x4_t b3 = vld1q_s32(l2_b + 12);
            int32x4_t b4 = vld1q_s32(l2_b + 16);
            int32x4_t b5 = vld1q_s32(l2_b + 20);
            int32x4_t b6 = vld1q_s32(l2_b + 24);
            int32x4_t b7 = vld1q_s32(l2_b + 28);

            auto l2_step = [&](uint32_t chunk_val, const int8_t* w) {
                const int8x16_t vin = vreinterpretq_s8_u32(vdupq_n_u32(chunk_val));
                b0 = vdotq_s32(b0, vin, vld1q_s8(w + 0));
                b1 = vdotq_s32(b1, vin, vld1q_s8(w + 16));
                b2 = vdotq_s32(b2, vin, vld1q_s8(w + 32));
                b3 = vdotq_s32(b3, vin, vld1q_s8(w + 48));
                b4 = vdotq_s32(b4, vin, vld1q_s8(w + 64));
                b5 = vdotq_s32(b5, vin, vld1q_s8(w + 80));
                b6 = vdotq_s32(b6, vin, vld1q_s8(w + 96));
                b7 = vdotq_s32(b7, vin, vld1q_s8(w + 112));
            };
            l2_step(vgetq_lane_u32(hl2_u32, 0), l2_w + 0);
            l2_step(vgetq_lane_u32(hl2_u32, 1), l2_w + 128);
            l2_step(vgetq_lane_u32(hl2_u32, 2), l2_w + 256);
            l2_step(vgetq_lane_u32(hl2_u32, 3), l2_w + 384);

            const int32x4_t max126 = vdupq_n_s32(126);
            auto screlu4_l2 = [&](int32x4_t x) -> int16x4_t {
                int32x4_t v = vminq_s32(vmaxq_s32(vshrq_n_s32(x, 6), zero32), max126);
                return vmovn_s32(vshrq_n_s32(vmulq_s32(v, v), 7));
            };
            int8x16_t hl3_lo = vcombine_s8(
                vmovn_s16(vcombine_s16(screlu4_l2(b0), screlu4_l2(b1))),
                vmovn_s16(vcombine_s16(screlu4_l2(b2), screlu4_l2(b3))));
            int8x16_t hl3_hi = vcombine_s8(
                vmovn_s16(vcombine_s16(screlu4_l2(b4), screlu4_l2(b5))),
                vmovn_s16(vcombine_s16(screlu4_l2(b6), screlu4_l2(b7))));

            const int8_t* l3_w = v4_l3_weights_.data() + static_cast<size_t>(bucket) * 32;
            int32x4_t sum32 = vdotq_s32(vdupq_n_s32(0), hl3_lo, vld1q_s8(l3_w + 0));
            sum32 = vdotq_s32(sum32, hl3_hi, vld1q_s8(l3_w + 16));
            const int32_t acc_l3 = v4_l3_bias_[static_cast<size_t>(bucket)] + vaddvq_s32(sum32);

            const int64_t out_cp = (static_cast<int64_t>(acc_l3) * static_cast<int64_t>(NNUE_SCALE)) / NNUE_V4_L3_SCALE;
            const int64_t skip_cp = (static_cast<int64_t>(skip_raw) * static_cast<int64_t>(NNUE_SCALE)) / NNUE_V4_L1_SCALE;
            return static_cast<int>(out_cp + skip_cp);
        }

        vst1q_s32(acc_l1 + 0, acc0);
        vst1q_s32(acc_l1 + 4, acc1);
        vst1q_s32(acc_l1 + 8, acc2);
        vst1q_s32(acc_l1 + 12, acc3);
    } else {
        for (int j = 0; j < L2; j += 4) {
            vst1q_s32(acc_l1 + j, vld1q_s32(l1_b + j));
        }
        const size_t stride = static_cast<size_t>(L2) * 4;
        for (int idx = 0; idx < nnz_count; ++idx) {
            const int c = nnz[idx];
            const int8x16_t vin = vreinterpretq_s8_u32(vdupq_n_u32(chunks[c]));
            const int8_t* w = l1_w + static_cast<size_t>(c) * stride;
            for (int j = 0; j < L2; j += 4) {
                int32x4_t a = vld1q_s32(acc_l1 + j);
                a = vdotq_s32(a, vin, vld1q_s8(w + static_cast<size_t>(j) * 4));
                vst1q_s32(acc_l1 + j, a);
            }
        }
    }

    const int32_t skip_raw = acc_l1[0];

    alignas(64) int8_t hl2[NNUE_V4_MAX_L2_SIZE];
    const int32x4_t zero32 = vdupq_n_s32(0);
    const int32x4_t max127 = vdupq_n_s32(127);
    for (int j = 0; j < L2; j += 4) {
        int32x4_t v = vminq_s32(vmaxq_s32(vshrq_n_s32(vld1q_s32(acc_l1 + j), 6), zero32), max127);
        int32x4_t sq = vshrq_n_s32(vmulq_s32(v, v), 7);
        hl2[j + 0] = static_cast<int8_t>(vgetq_lane_s32(sq, 0));
        hl2[j + 1] = static_cast<int8_t>(vgetq_lane_s32(sq, 1));
        hl2[j + 2] = static_cast<int8_t>(vgetq_lane_s32(sq, 2));
        hl2[j + 3] = static_cast<int8_t>(vgetq_lane_s32(sq, 3));
    }

    const int l2_chunks = L2 / 4;
    alignas(64) uint32_t hl2_chunks[NNUE_V4_MAX_L2_SIZE / 4];
    std::memcpy(hl2_chunks, hl2, static_cast<size_t>(L2));

    const int8_t* l2_w = v4_l2_packed_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L2) * static_cast<size_t>(L3);
    const int32_t* l2_b = v4_l2_bias_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L3);
    alignas(64) int32_t acc_l2[NNUE_V4_MAX_L3_SIZE];

    for (int k = 0; k < L3; k += 4) {
        vst1q_s32(acc_l2 + k, vld1q_s32(l2_b + k));
    }
    const size_t l2_stride = static_cast<size_t>(L3) * 4;
    for (int c = 0; c < l2_chunks; ++c) {
        if (hl2_chunks[c] == 0U) continue;
        const int8x16_t vin = vreinterpretq_s8_u32(vdupq_n_u32(hl2_chunks[c]));
        const int8_t* w = l2_w + static_cast<size_t>(c) * l2_stride;
        for (int k = 0; k < L3; k += 4) {
            int32x4_t a = vld1q_s32(acc_l2 + k);
            a = vdotq_s32(a, vin, vld1q_s8(w + static_cast<size_t>(k) * 4));
            vst1q_s32(acc_l2 + k, a);
        }
    }

    alignas(64) int8_t hl3[NNUE_V4_MAX_L3_SIZE];
    const int32x4_t max126 = vdupq_n_s32(126);
    for (int k = 0; k < L3; k += 4) {
        int32x4_t v = vminq_s32(vmaxq_s32(vshrq_n_s32(vld1q_s32(acc_l2 + k), 6), zero32), max126);
        int32x4_t sq = vshrq_n_s32(vmulq_s32(v, v), 7);
        hl3[k + 0] = static_cast<int8_t>(vgetq_lane_s32(sq, 0));
        hl3[k + 1] = static_cast<int8_t>(vgetq_lane_s32(sq, 1));
        hl3[k + 2] = static_cast<int8_t>(vgetq_lane_s32(sq, 2));
        hl3[k + 3] = static_cast<int8_t>(vgetq_lane_s32(sq, 3));
    }

    const int8_t* l3_w = v4_l3_weights_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(L3);
    int32x4_t sum32 = vdupq_n_s32(0);
    for (int k = 0; k < L3; k += 16) {
        sum32 = vdotq_s32(sum32, vld1q_s8(hl3 + k), vld1q_s8(l3_w + k));
    }
    const int32_t acc_l3 = v4_l3_bias_[static_cast<size_t>(bucket)] + vaddvq_s32(sum32);

    const int64_t out_cp = (static_cast<int64_t>(acc_l3) * static_cast<int64_t>(NNUE_SCALE)) / NNUE_V4_L3_SCALE;
    const int64_t skip_cp = (static_cast<int64_t>(skip_raw) * static_cast<int64_t>(NNUE_SCALE)) / NNUE_V4_L1_SCALE;
    return static_cast<int>(out_cp + skip_cp);
#else
    return evaluate_v4_scalar_reference(acc, stm);
#endif
}

void NNUENetwork::measure_v4_nnz_stats(const Position& pos, int& nnz_chunks, int& total_chunks) const {
    NNUEAccumulator acc;
    refresh_accumulator(pos, acc);
    const int H = hidden_size_;
    const int half = H / 2;
    const Color stm = pos.side_to_move();
    const int16_t* us = (stm == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* them = (stm == WHITE) ? acc.black.data() : acc.white.data();

    int8_t hl1[NNUE_MAX_HIDDEN_SIZE];
    for (int i = 0; i < half; ++i) {
        int32_t a_us = std::clamp<int32_t>(us[i], 0, NNUE_QA);
        int32_t b_us = std::clamp<int32_t>(us[i + half], 0, NNUE_QA);
        hl1[i] = static_cast<int8_t>((a_us * b_us) >> 9);
        int32_t a_th = std::clamp<int32_t>(them[i], 0, NNUE_QA);
        int32_t b_th = std::clamp<int32_t>(them[i + half], 0, NNUE_QA);
        hl1[i + half] = static_cast<int8_t>((a_th * b_th) >> 9);
    }

    total_chunks = H / 4;
    nnz_chunks = 0;
    for (int c = 0; c < total_chunks; ++c) {
        int base = c * 4;
        if ((hl1[base] | hl1[base + 1] | hl1[base + 2] | hl1[base + 3]) != 0) {
            ++nnz_chunks;
        }
    }
}

int NNUENetwork::evaluate_v3_raw(const int16_t* white, const int16_t* black, int piece_count, Color stm) const {
    const int H = hidden_size_;
    const int half = H / 2;
    const int bucket = nnue_output_bucket(piece_count, output_buckets_);
    const int16_t* us = (stm == WHITE) ? white : black;
    const int16_t* them = (stm == WHITE) ? black : white;
    const int16_t* w_us = out_weights_.data() + static_cast<size_t>(bucket) * static_cast<size_t>(H);
    const int16_t* w_th = w_us + half;
    int64_t sum = 0;
    int i = 0;
#if defined(__AVX2__)
    if (fast_i16_out_) {
        const __m256i zero256 = _mm256_setzero_si256();
        const __m256i qa256 = _mm256_set1_epi16(static_cast<int16_t>(NNUE_QA));
        __m256i acc32 = _mm256_setzero_si256();
        auto accum_pw = [&](const int16_t* a_ptr, const int16_t* b_ptr, const int16_t* w_ptr) {
            __m256i a = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(a_ptr)), zero256), qa256);
            __m256i b = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(b_ptr)), zero256), qa256);
            __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr));
            __m256i aw = _mm256_mullo_epi16(a, w);
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(aw, b));
        };
        for (; i + 16 <= half; i += 16) {
            accum_pw(us + i, us + half + i, w_us + i);
            accum_pw(them + i, them + half + i, w_th + i);
        }
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc32);
        for (int k = 0; k < 8; ++k) sum += lanes[k];
    } else {
        const __m128i zero128 = _mm_setzero_si128();
        const __m128i qa128 = _mm_set1_epi16(static_cast<int16_t>(NNUE_QA));
        __m256i acc64 = _mm256_setzero_si256();
        auto accum_pw_i32 = [&](const int16_t* a_ptr, const int16_t* b_ptr, const int16_t* w_ptr) {
            __m128i a16 = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_ptr)), zero128), qa128);
            __m128i b16 = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_ptr)), zero128), qa128);
            __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_ptr));
            __m256i a32 = _mm256_cvtepi16_epi32(a16);
            __m256i b32 = _mm256_cvtepi16_epi32(b16);
            __m256i w32 = _mm256_cvtepi16_epi32(w16);
            __m256i prod = _mm256_mullo_epi32(_mm256_mullo_epi32(a32, b32), w32);
            __m256i lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
            __m256i hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
            acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(lo64, hi64));
        };
        for (; i + 8 <= half; i += 8) {
            accum_pw_i32(us + i, us + half + i, w_us + i);
            accum_pw_i32(them + i, them + half + i, w_th + i);
        }
        alignas(32) int64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc64);
        sum += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
#elif defined(__ARM_NEON)
    const int16x8_t zero16 = vdupq_n_s16(0);
    const int16x8_t qa16 = vdupq_n_s16(static_cast<int16_t>(NNUE_QA));
    if (fast_i16_out_) {
        int32x4_t acc32_0 = vdupq_n_s32(0);
        int32x4_t acc32_1 = vdupq_n_s32(0);
        auto accum_pw = [&](const int16_t* a_ptr, const int16_t* b_ptr, const int16_t* w_ptr) {
            int16x8_t a = vminq_s16(vmaxq_s16(vld1q_s16(a_ptr), zero16), qa16);
            int16x8_t b = vminq_s16(vmaxq_s16(vld1q_s16(b_ptr), zero16), qa16);
            int16x8_t aw = vmulq_s16(a, vld1q_s16(w_ptr));
            acc32_0 = vmlal_s16(acc32_0, vget_low_s16(aw), vget_low_s16(b));
            acc32_1 = vmlal_s16(acc32_1, vget_high_s16(aw), vget_high_s16(b));
        };
        for (; i + 8 <= half; i += 8) {
            accum_pw(us + i, us + half + i, w_us + i);
            accum_pw(them + i, them + half + i, w_th + i);
        }
        sum += static_cast<int64_t>(vaddlvq_s32(acc32_0)) + static_cast<int64_t>(vaddlvq_s32(acc32_1));
    } else {
        int64x2_t acc64 = vdupq_n_s64(0);
        auto accum_pw_i32 = [&](const int16_t* a_ptr, const int16_t* b_ptr, const int16_t* w_ptr) {
            int16x8_t a = vminq_s16(vmaxq_s16(vld1q_s16(a_ptr), zero16), qa16);
            int16x8_t b = vminq_s16(vmaxq_s16(vld1q_s16(b_ptr), zero16), qa16);
            int16x8_t w = vld1q_s16(w_ptr);
            int32x4_t prod_lo = vmulq_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), vmovl_s16(vget_low_s16(w)));
            int32x4_t prod_hi = vmulq_s32(vmull_s16(vget_high_s16(a), vget_high_s16(b)), vmovl_s16(vget_high_s16(w)));
            acc64 = vpadalq_s32(acc64, prod_lo);
            acc64 = vpadalq_s32(acc64, prod_hi);
        };
        for (; i + 8 <= half; i += 8) {
            accum_pw_i32(us + i, us + half + i, w_us + i);
            accum_pw_i32(them + i, them + half + i, w_th + i);
        }
        sum += vgetq_lane_s64(acc64, 0) + vgetq_lane_s64(acc64, 1);
    }
#endif
    for (; i < half; ++i) {
        int32_t a_us = std::clamp<int32_t>(us[i], 0, NNUE_QA);
        int32_t b_us = std::clamp<int32_t>(us[i + half], 0, NNUE_QA);
        int32_t a_th = std::clamp<int32_t>(them[i], 0, NNUE_QA);
        int32_t b_th = std::clamp<int32_t>(them[i + half], 0, NNUE_QA);
        sum += static_cast<int64_t>(a_us * b_us) * static_cast<int64_t>(w_us[i]);
        sum += static_cast<int64_t>(a_th * b_th) * static_cast<int64_t>(w_th[i]);
    }

    int64_t total = sum + static_cast<int64_t>(out_bias_[static_cast<size_t>(bucket)]) *
                              static_cast<int64_t>(NNUE_QA);
    constexpr int64_t DENOM =
        static_cast<int64_t>(NNUE_QA) * static_cast<int64_t>(NNUE_QA) * static_cast<int64_t>(NNUE_QB);
    return static_cast<int>((total * static_cast<int64_t>(NNUE_SCALE)) / DENOM);
}

int NNUENetwork::evaluate_accumulator(const NNUEAccumulator& acc, Color stm) const {
    if (version_ >= NNUE_V4_VERSION) {
        return evaluate_v4_accumulator(acc, stm);
    }
    if (version_ == NNUE_V3_VERSION) {
        return evaluate_v3_raw(acc.white.data(), acc.black.data(), acc.piece_count, stm);
    }

    const int H = hidden_size_;
    const int bucket = nnue_output_bucket(acc.piece_count, output_buckets_);
    const int16_t* us = (stm == WHITE) ? acc.white.data() : acc.black.data();
    const int16_t* them = (stm == WHITE) ? acc.black.data() : acc.white.data();

    int64_t sum = 0;

    const int16_t* w_us = out_weights_.data() + static_cast<size_t>(bucket) * 2 * static_cast<size_t>(H);
    const int16_t* w_th = w_us + H;
    int i = 0;
#if defined(__AVX2__)
    if (fast_i16_out_) {
        const __m256i zero256 = _mm256_setzero_si256();
        const __m256i qa256 = _mm256_set1_epi16(static_cast<int16_t>(NNUE_QA));
        __m256i acc32 = _mm256_setzero_si256();
        auto accum16 = [&](const int16_t* a_ptr, const int16_t* w_ptr) {
            __m256i v = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(a_ptr)), zero256), qa256);
            __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr));
            __m256i vw = _mm256_mullo_epi16(v, w);
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(vw, v));
        };
        for (; i + 16 <= H; i += 16) {
            accum16(us + i, w_us + i);
            accum16(them + i, w_th + i);
        }
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc32);
        for (int k = 0; k < 8; ++k) sum += lanes[k];
    } else {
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
    }
#elif defined(__ARM_NEON)
    const int16x8_t zero16 = vdupq_n_s16(0);
    const int16x8_t qa16 = vdupq_n_s16(static_cast<int16_t>(NNUE_QA));
    if (fast_i16_out_) {
        int32x4_t acc32_0 = vdupq_n_s32(0);
        int32x4_t acc32_1 = vdupq_n_s32(0);
        auto accum16 = [&](const int16_t* a_ptr, const int16_t* w_ptr) {
            int16x8_t v = vminq_s16(vmaxq_s16(vld1q_s16(a_ptr), zero16), qa16);
            int16x8_t vw = vmulq_s16(v, vld1q_s16(w_ptr));
            acc32_0 = vmlal_s16(acc32_0, vget_low_s16(vw), vget_low_s16(v));
            acc32_1 = vmlal_s16(acc32_1, vget_high_s16(vw), vget_high_s16(v));
        };
        for (; i + 8 <= H; i += 8) {
            accum16(us + i, w_us + i);
            accum16(them + i, w_th + i);
        }
        sum += static_cast<int64_t>(vaddlvq_s32(acc32_0)) + static_cast<int64_t>(vaddlvq_s32(acc32_1));
    } else {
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
    }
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
    if (has_small()) {
        int se = small_net_->evaluate_position(pos);
        if (std::abs(se) >= dual_threshold_) {
            return se;
        }
    }
    NNUEAccumulator acc;
    refresh_accumulator(pos, acc);
    return evaluate_accumulator(acc, pos.side_to_move());
}

NNUEStack::NNUEStack() {
    stack_.resize(MAX_PLY + 8);
    finny_.resize(2ULL * static_cast<size_t>(NNUE_MAX_KING_BUCKETS) * 2ULL);
}

void NNUEStack::reset(const NNUENetwork& net, const Position& pos) {
    top_idx_ = 0;
    if (stack_.empty()) stack_.resize(MAX_PLY + 8);
    if (finny_.size() < 2ULL * static_cast<size_t>(NNUE_MAX_KING_BUCKETS) * 2ULL) {
        finny_.resize(2ULL * static_cast<size_t>(NNUE_MAX_KING_BUCKETS) * 2ULL);
    }
    for (auto& f : finny_) {
        f.initialized = false;
    }
    if (net.has_small()) {
        const auto& snet = net.small();
        if (snet.version() == NNUE_V3_VERSION && snet.hidden_size() <= NNUE_SMALL_MAX_HIDDEN) {
            small_stack_.reset();
            if (!small_cache_) small_cache_ = std::make_unique<SmallAccCache>();
            if (small_cache_->entries.size() < stack_.size()) {
                small_cache_->entries.resize(stack_.size());
            }
            constexpr size_t kFinnyN = 2ULL * static_cast<size_t>(NNUE_MAX_KING_BUCKETS) * 2ULL;
            if (small_cache_->finny.size() < kFinnyN) {
                small_cache_->finny.resize(kFinnyN);
            }
            for (auto& f : small_cache_->finny) f.initialized = false;
            auto& s0 = small_cache_->entries[0];
            Square wk = pos.king_sq(WHITE);
            Square bk = pos.king_sq(BLACK);
            s0.white_bucket = nnue_king_bucket(snet.version(), WHITE, wk);
            s0.black_bucket = nnue_king_bucket(snet.version(), BLACK, bk);
            s0.white_mirror = nnue_v2_king_mirror(wk);
            s0.black_mirror = nnue_v2_king_mirror(bk);
            snet.refresh_perspective(pos, WHITE, s0.white.data(), s0.white_bucket, s0.white_mirror);
            snet.refresh_perspective(pos, BLACK, s0.black.data(), s0.black_bucket, s0.black_mirror);
            s0.computed = true;

            auto& sfw = small_cache_->finny_slot(WHITE, s0.white_bucket, s0.white_mirror);
            std::memcpy(sfw.acc.data(), s0.white.data(), static_cast<size_t>(snet.hidden_size()) * sizeof(int16_t));
            for (int pt = 0; pt < 6; ++pt) sfw.by_type[pt] = pos.pieces(static_cast<PieceType>(pt));
            sfw.by_color[0] = pos.pieces(WHITE);
            sfw.by_color[1] = pos.pieces(BLACK);
            sfw.initialized = true;

            auto& sfb = small_cache_->finny_slot(BLACK, s0.black_bucket, s0.black_mirror);
            std::memcpy(sfb.acc.data(), s0.black.data(), static_cast<size_t>(snet.hidden_size()) * sizeof(int16_t));
            for (int pt = 0; pt < 6; ++pt) sfb.by_type[pt] = pos.pieces(static_cast<PieceType>(pt));
            sfb.by_color[0] = pos.pieces(WHITE);
            sfb.by_color[1] = pos.pieces(BLACK);
            sfb.initialized = true;
        } else {
            small_cache_.reset();
            if (!small_stack_) small_stack_ = std::make_unique<NNUEStack>();
            small_stack_->reset(snet, pos);
        }
    } else {
        small_cache_.reset();
        small_stack_.reset();
    }
    net.refresh_accumulator(pos, stack_[0].acc);
    stack_[0].wk = pos.king_sq(WHITE);
    stack_[0].bk = pos.king_sq(BLACK);
    stack_[0].piece_count = popcount(pos.pieces());
    stack_[0].computed = true;

    if (net.version() >= NNUE_V2_VERSION) {
        const auto& a = stack_[0].acc;
        auto& fw = finny_slot(WHITE, a.white_bucket, a.white_mirror);
        std::memcpy(fw.acc.data(), a.white.data(), static_cast<size_t>(net.hidden_size()) * sizeof(int16_t));
        for (int pt = 0; pt < 6; ++pt) fw.by_type[pt] = pos.pieces(static_cast<PieceType>(pt));
        fw.by_color[0] = pos.pieces(WHITE);
        fw.by_color[1] = pos.pieces(BLACK);
        fw.initialized = true;

        auto& fb = finny_slot(BLACK, a.black_bucket, a.black_mirror);
        std::memcpy(fb.acc.data(), a.black.data(), static_cast<size_t>(net.hidden_size()) * sizeof(int16_t));
        for (int pt = 0; pt < 6; ++pt) fb.by_type[pt] = pos.pieces(static_cast<PieceType>(pt));
        fb.by_color[0] = pos.pieces(WHITE);
        fb.by_color[1] = pos.pieces(BLACK);
        fb.initialized = true;
    }
}

void NNUEStack::push_apply(const NNUENetwork& net, const Position& pos, const DirtyList& dirty) {
    if (small_stack_ && net.has_small()) {
        small_stack_->push_apply(net.small(), pos, dirty);
    }
    if (top_idx_ + 1 >= stack_.size()) {
        stack_.resize(stack_.size() * 2);
        if (small_cache_) small_cache_->entries.resize(stack_.size());
    }
    ++top_idx_;
    auto& e = stack_[top_idx_];
    e.dirty = dirty;
    e.wk = pos.king_sq(WHITE);
    e.bk = pos.king_sq(BLACK);
    e.piece_count = popcount(pos.pieces());
    e.computed = false;
    if (small_cache_) {
        small_cache_->entries[top_idx_].computed = false;
    }
}

void NNUEStack::pop() {
    if (small_stack_) small_stack_->pop();
    if (top_idx_ > 0) --top_idx_;
}

void NNUEStack::materialize_small(const NNUENetwork& snet, const Position& pos) {
    auto& entries = small_cache_->entries;
    if (entries[top_idx_].computed) return;

    size_t base = top_idx_;
    while (base > 0 && !entries[base].computed) --base;

    auto& dst = entries[top_idx_];
    const auto& src = entries[base];
    const auto& st_dst = stack_[top_idx_];
    const size_t steps = top_idx_ - base;
    const uint32_t ver = snet.version();

    int wb = nnue_king_bucket(ver, WHITE, st_dst.wk);
    int bb = nnue_king_bucket(ver, BLACK, st_dst.bk);
    bool wm = nnue_v2_king_mirror(st_dst.wk);
    bool bm = nnue_v2_king_mirror(st_dst.bk);
    dst.white_bucket = wb;
    dst.black_bucket = bb;
    dst.white_mirror = wm;
    dst.black_mirror = bm;

    bool can_inc_w = (wb == src.white_bucket && wm == src.white_mirror && steps <= 4);
    bool can_inc_b = (bb == src.black_bucket && bm == src.black_mirror && steps <= 4);
    bool all_same = can_inc_w && can_inc_b;
    if (all_same && steps > 1) {
        for (size_t k = base + 1; k < top_idx_; ++k) {
            if (nnue_king_bucket(ver, WHITE, stack_[k].wk) != wb ||
                nnue_v2_king_mirror(stack_[k].wk) != wm ||
                nnue_king_bucket(ver, BLACK, stack_[k].bk) != bb ||
                nnue_v2_king_mirror(stack_[k].bk) != bm) {
                all_same = false;
                break;
            }
        }
    }

    if (all_same) {
        for (size_t k = base + 1; k <= top_idx_; ++k) {
            auto& cur = entries[k];
            const auto& prev = entries[k - 1];
            cur.white_bucket = wb;
            cur.black_bucket = bb;
            cur.white_mirror = wm;
            cur.black_mirror = bm;
            snet.apply_dirty_perspective(prev.white.data(), cur.white.data(), WHITE, stack_[k].dirty, wb, wm);
            snet.apply_dirty_perspective(prev.black.data(), cur.black.data(), BLACK, stack_[k].dirty, bb, bm);
            cur.computed = true;
        }
        return;
    }

    if (can_inc_w) {
        const int16_t* cur_w = src.white.data();
        for (size_t k = base + 1; k <= top_idx_; ++k) {
            snet.apply_dirty_perspective(cur_w, dst.white.data(), WHITE, stack_[k].dirty, wb, wm);
            cur_w = dst.white.data();
        }
    } else {
        auto& fw = small_cache_->finny_slot(WHITE, wb, wm);
        snet.refresh_perspective_finny_raw(pos, WHITE, dst.white.data(), fw.acc.data(),
                                           fw.by_type, fw.by_color, fw.initialized, wb, wm);
    }

    if (can_inc_b) {
        const int16_t* cur_b = src.black.data();
        for (size_t k = base + 1; k <= top_idx_; ++k) {
            snet.apply_dirty_perspective(cur_b, dst.black.data(), BLACK, stack_[k].dirty, bb, bm);
            cur_b = dst.black.data();
        }
    } else {
        auto& fb = small_cache_->finny_slot(BLACK, bb, bm);
        snet.refresh_perspective_finny_raw(pos, BLACK, dst.black.data(), fb.acc.data(),
                                           fb.by_type, fb.by_color, fb.initialized, bb, bm);
    }
    dst.computed = true;
}

void NNUEStack::materialize(const NNUENetwork& net, const Position& pos) {
    if (stack_[top_idx_].computed) return;

    // Walk back to the nearest already-computed ancestor
    size_t base = top_idx_;
    while (base > 0 && !stack_[base].computed) {
        --base;
    }

    auto& dst = stack_[top_idx_];
    const auto& src = stack_[base];
    const size_t steps = top_idx_ - base;

    dst.acc.piece_count = dst.piece_count;

    if (net.version() >= NNUE_V2_VERSION) {
        const uint32_t ver = net.version();
        int wb = nnue_king_bucket(ver, WHITE, dst.wk);
        int bb = nnue_king_bucket(ver, BLACK, dst.bk);
        bool wm = nnue_v2_king_mirror(dst.wk);
        bool bm = nnue_v2_king_mirror(dst.bk);
        dst.acc.white_bucket = wb;
        dst.acc.black_bucket = bb;
        dst.acc.white_mirror = wm;
        dst.acc.black_mirror = bm;

        bool can_inc_w = (wb == src.acc.white_bucket && wm == src.acc.white_mirror && steps <= 4);
        bool can_inc_b = (bb == src.acc.black_bucket && bm == src.acc.black_mirror && steps <= 4);
        bool all_same_bucket = can_inc_w && can_inc_b;
        if (all_same_bucket && steps > 1) {
            for (size_t k = base + 1; k < top_idx_; ++k) {
                if (nnue_king_bucket(ver, WHITE, stack_[k].wk) != wb ||
                    nnue_v2_king_mirror(stack_[k].wk) != wm ||
                    nnue_king_bucket(ver, BLACK, stack_[k].bk) != bb ||
                    nnue_v2_king_mirror(stack_[k].bk) != bm) {
                    all_same_bucket = false;
                    break;
                }
            }
        }

        if (all_same_bucket) {
            for (size_t k = base + 1; k <= top_idx_; ++k) {
                auto& cur = stack_[k];
                const auto& prev = stack_[k - 1];
                cur.acc.white_bucket = wb;
                cur.acc.black_bucket = bb;
                cur.acc.white_mirror = wm;
                cur.acc.black_mirror = bm;
                cur.acc.piece_count = cur.piece_count;
                net.apply_dirty_perspective(prev.acc.white.data(), cur.acc.white.data(), WHITE, cur.dirty, wb, wm);
                net.apply_dirty_perspective(prev.acc.black.data(), cur.acc.black.data(), BLACK, cur.dirty, bb, bm);
                cur.computed = true;
            }
            return;
        }

        if (can_inc_w) {
            const int16_t* cur_w = src.acc.white.data();
            for (size_t k = base + 1; k <= top_idx_; ++k) {
                net.apply_dirty_perspective(cur_w, dst.acc.white.data(), WHITE, stack_[k].dirty, wb, wm);
                cur_w = dst.acc.white.data();
            }
        } else {
            net.refresh_perspective_finny(pos, WHITE, dst.acc.white.data(),
                                          finny_slot(WHITE, wb, wm), wb, wm);
        }

        if (can_inc_b) {
            const int16_t* cur_b = src.acc.black.data();
            for (size_t k = base + 1; k <= top_idx_; ++k) {
                net.apply_dirty_perspective(cur_b, dst.acc.black.data(), BLACK, stack_[k].dirty, bb, bm);
                cur_b = dst.acc.black.data();
            }
        } else {
            net.refresh_perspective_finny(pos, BLACK, dst.acc.black.data(),
                                          finny_slot(BLACK, bb, bm), bb, bm);
        }
        dst.computed = true;
        return;
    }

    // NNUEV1: no king buckets — always step-by-step incremental (caching ancestors for siblings)
    if (steps <= 6) {
        for (size_t k = base + 1; k <= top_idx_; ++k) {
            auto& cur = stack_[k];
            const auto& prev = stack_[k - 1];
            cur.acc.white_bucket = 0;
            cur.acc.black_bucket = 0;
            cur.acc.white_mirror = false;
            cur.acc.black_mirror = false;
            cur.acc.piece_count = cur.piece_count;
            net.apply_dirty_perspective(prev.acc.white.data(), cur.acc.white.data(), WHITE, cur.dirty, 0, false);
            net.apply_dirty_perspective(prev.acc.black.data(), cur.acc.black.data(), BLACK, cur.dirty, 0, false);
            cur.computed = true;
        }
    } else {
        net.refresh_accumulator(pos, dst.acc);
        dst.computed = true;
    }
}

int NNUEStack::evaluate(const NNUENetwork& net, const Position& pos) {
    if (net.has_small()) {
        if (small_cache_) {
            const auto& snet = net.small();
            materialize_small(snet, pos);
            const auto& se_entry = small_cache_->entries[top_idx_];
            int se = snet.evaluate_v3_raw(se_entry.white.data(), se_entry.black.data(),
                                          stack_[top_idx_].piece_count, pos.side_to_move());
            if (std::abs(se) >= net.dual_threshold()) {
                return se;
            }
        } else if (small_stack_) {
            int se = small_stack_->evaluate(net.small(), pos);
            if (std::abs(se) >= net.dual_threshold()) {
                return se;
            }
        }
    }
    materialize(net, pos);
    return net.evaluate_accumulator(stack_[top_idx_].acc, pos.side_to_move());
}

}  // namespace nnue_chess
