#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace carbide {

// ============================================================================
// Portable IEEE 754 FP16 (half) & FP8 E4M3FN representations
// ============================================================================
struct half_t {
    uint16_t bits = 0;

    constexpr half_t() = default;
    constexpr explicit half_t(uint16_t raw_bits) : bits(raw_bits) {}

    static inline half_t from_float(float f) {
        uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        uint32_t sign = (x >> 16) & 0x8000u;
        uint32_t exp  = (x >> 23) & 0xFFu;
        uint32_t mant = x & 0x7FFFFFu;

        if (exp == 0xFFu) {
            // Inf or NaN
            if (mant == 0) return half_t(static_cast<uint16_t>(sign | 0x7C00u));
            return half_t(static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13)));
        }
        int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
        if (new_exp >= 31) {
            return half_t(static_cast<uint16_t>(sign | 0x7C00u));
        }
        if (new_exp <= 0) {
            if (new_exp < -10) return half_t(static_cast<uint16_t>(sign));
            mant = (mant | 0x800000u) >> (1 - new_exp);
            // Round to nearest even
            uint32_t round_bit = 1u << 12;
            if ((mant & round_bit) && ((mant & (round_bit - 1)) || (mant & (round_bit << 1)))) {
                mant += round_bit;
            }
            return half_t(static_cast<uint16_t>(sign | (mant >> 13)));
        }
        // Normal number, round to nearest even
        uint32_t round_bit = 1u << 12;
        if ((mant & round_bit) && ((mant & (round_bit - 1)) || (mant & (round_bit << 1)))) {
            mant += round_bit;
            if (mant & 0x800000u) {
                mant = 0;
                ++new_exp;
                if (new_exp >= 31) return half_t(static_cast<uint16_t>(sign | 0x7C00u));
            }
        }
        return half_t(static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13)));
    }

    inline float to_float() const {
        uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
        uint32_t exp  = (bits >> 10) & 0x1Fu;
        uint32_t mant = bits & 0x3FFu;
        uint32_t out  = 0;

        if (exp == 0) {
            if (mant == 0) {
                out = sign;
            } else {
                // Subnormal
                exp = 1;
                while ((mant & 0x400u) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x3FFu;
                out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            out = sign | 0x7F800000u | (mant << 13);
        } else {
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }

        float f;
        std::memcpy(&f, &out, sizeof(f));
        return f;
    }
};

struct fp8_e4m3fn_t {
    uint8_t bits = 0;

    static inline fp8_e4m3fn_t from_float(float f) {
        if (std::isnan(f)) return {0x7Fu};
        uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
        float af = std::fabs(f);
        if (af > 448.0f) af = 448.0f;
        if (af < 1.953125e-3f) { // < 2^-9
            int m = static_cast<int>(std::nearbyint(af * 512.0f));
            if (m > 7) m = 7;
            return {static_cast<uint8_t>(sign | static_cast<uint8_t>(m))};
        }
        int e = 0;
        float frac = std::frexp(af, &e); // af = frac * 2^e, frac in [0.5, 1)
        int exp_unbiased = e - 1;
        int exp_biased = exp_unbiased + 7;
        if (exp_biased <= 0) {
            int m = static_cast<int>(std::nearbyint(af * 512.0f));
            if (m > 7) m = 7;
            return {static_cast<uint8_t>(sign | static_cast<uint8_t>(m))};
        }
        if (exp_biased >= 15) {
            return {static_cast<uint8_t>(sign | 0x7Eu)}; // max finite 448.0
        }
        int m = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
        if (m >= 8) {
            m = 0;
            ++exp_biased;
            if (exp_biased >= 15) return {static_cast<uint8_t>(sign | 0x7Eu)};
        }
        return {static_cast<uint8_t>(sign | (exp_biased << 3) | (m & 0x7))};
    }

    inline float to_float() const {
        float sign = (bits & 0x80u) ? -1.0f : 1.0f;
        uint8_t exp  = (bits >> 3) & 0x0Fu;
        uint8_t mant = bits & 0x07u;
        if (exp == 0) {
            return sign * (static_cast<float>(mant) / 512.0f);
        }
        if (exp == 15 && mant == 7) {
            return NAN;
        }
        float val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
        return sign * val;
    }
};

// ============================================================================
// B60 (Xe2-HPG / BMG-G21) Hardware Constants
// ============================================================================
namespace b60 {
constexpr int SIMD_WIDTH          = 16;   // Native Xe2 SIMD16
constexpr int GRF_BYTES           = 64;   // 512-bit GRF
constexpr int MAX_LARGE_GRF       = 256;  // 16 KB/thread in Large GRF mode
constexpr int XE2_CORES           = 20;   // 20 Xe2-cores across 5 render slices
constexpr int XVE_COUNT           = 160;  // 160 Vector Engines
constexpr int XMX_COUNT           = 160;  // 160 2048-bit XMX systolic engines
constexpr int SLM_L1_KB_PER_CORE  = 192;  // 192 KB unified L1 / SLM per core
constexpr int L2_CACHE_MB         = 18;   // 18 MB L2 cache
constexpr double PEAK_BW_GBS      = 456.0; // 192-bit GDDR6 @ 19 Gbps
constexpr double PEAK_FP16_TFLOPS = 98.5;
constexpr double PEAK_INT8_TOPS   = 197.0;
constexpr uint64_t VRAM_BYTES     = 24ULL * 1024ULL * 1024ULL * 1024ULL; // 24 GB
constexpr int DPAS_SD             = 8;    // Systolic depth
constexpr int DPAS_K_STEP_FP16    = 16;   // SD(8) * VNNI-2(2)
constexpr int DPAS_K_STEP_INT8    = 32;   // SD(8) * VNNI-4(4)
constexpr size_t ALIGN_BYTES      = 256;  // Optimal cache-line / USM alignment
constexpr size_t PAGE_ALIGN_BYTES = 4096; // .b60w4 mmap alignment
} // namespace b60

// ============================================================================
// Quantization Formats (Tuned for Q4_K_M, Q4_K_L, and AutoRound W4/W8)
// ============================================================================
enum class QuantFormat : uint32_t {
    F32                    = 0,
    F16                    = 1,
    // Lossless repacked GGUF Q4_K: 8 sub-blocks of G=32 per 256-superblock,
    // stored in zero-shuffle Xe2 VNNI-2 [N/16, K/16, 8, 16] bytes + SoA FP16 scales & szps.
    W4_B60_VNNI2_G32       = 2,
    // Interleaved Gate+Up lossless Q4_K: [N_ff/16, K/16, 2, 8, 16] bytes (256B coalesced)
    W4_B60_SWIGLU_VNNI2_G32 = 3,
    // Uniform G=128 W4A16 (AutoRound / AWQ / GPTQ) in Xe2 VNNI-2
    W4_B60_VNNI2_G128      = 4,
    // Interleaved Gate+Up G=128 W4A16
    W4_B60_SWIGLU_VNNI2_G128 = 5,
    // VNNI-4 INT4 for W4A8 s8 DPAS prefill (M >= 32, 197 TOPS)
    W4A8_B60_VNNI4_G32     = 6,
    W4A8_B60_VNNI4_G128    = 7,
    // Lossless repacked GGUF Q6_K (used in Q4_K_M & Q4_K_L for v_proj, down_proj, lm_head, embd)
    // G=16 sub-blocks, signed 6-bit [-32, 31], zero-shuffle VNNI-2 micro-tiles
    Q6_K_B60_VNNI2         = 8,
    // Lossless repacked GGUF Q8_0 (used in Q4_K_L for token_embd & lm_head, and Qwen4 GDN)
    // G=32 blocks, signed int8, zero-shuffle VNNI-2 / VNNI-4
    Q8_0_B60_VNNI2         = 9,
    Q8_0_B60_VNNI4         = 10,
    // FP8 E4M3FN (N-gram PLE/Engram table & 4-branch Hyper-Connections)
    FP8_E4M3FN             = 11,
};

inline const char* quant_format_name(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:                      return "F32";
        case QuantFormat::F16:                      return "F16";
        case QuantFormat::W4_B60_VNNI2_G32:         return "W4_B60_VNNI2_G32 (Lossless Q4_K)";
        case QuantFormat::W4_B60_SWIGLU_VNNI2_G32:  return "W4_B60_SWIGLU_VNNI2_G32 (Lossless Q4_K Gate+Up)";
        case QuantFormat::W4_B60_VNNI2_G128:        return "W4_B60_VNNI2_G128";
        case QuantFormat::W4_B60_SWIGLU_VNNI2_G128: return "W4_B60_SWIGLU_VNNI2_G128";
        case QuantFormat::W4A8_B60_VNNI4_G32:       return "W4A8_B60_VNNI4_G32";
        case QuantFormat::W4A8_B60_VNNI4_G128:      return "W4A8_B60_VNNI4_G128";
        case QuantFormat::Q6_K_B60_VNNI2:           return "Q6_K_B60_VNNI2 (Lossless Q6_K)";
        case QuantFormat::Q8_0_B60_VNNI2:           return "Q8_0_B60_VNNI2 (Lossless Q8_0)";
        case QuantFormat::Q8_0_B60_VNNI4:           return "Q8_0_B60_VNNI4 (Lossless Q8_0 INT8 DPAS)";
        case QuantFormat::FP8_E4M3FN:               return "FP8_E4M3FN";
    }
    return "UNKNOWN";
}

// ============================================================================
// Packed Matrix Descriptor (Unified for Q4_K_G32, W4_G128, Q6_K, Q8_0, F16)
// ============================================================================
struct PackedWeightMatrix {
    QuantFormat format = QuantFormat::W4_B60_VNNI2_G32;
    int N = 0;            // Output dimension (padded to multiple of 16)
    int K = 0;            // Input dimension (padded to multiple of group_size)
    int orig_N = 0;       // Unpadded logical N
    int orig_K = 0;       // Unpadded logical K
    int group_size = 32;  // 32 for Q4_K / Q8_0, 16 for Q6_K, 128 for W4_G128

    // Device or host pointers (owned by StaticArena or WeightStorage)
    const uint8_t* data     = nullptr; // Packed nibbles (W4/Q6_K lo) or int8 (Q8_0)
    const uint8_t* data_hi  = nullptr; // For Q6_K: high 2-bit plane [N/16, K/16, 4, 16] bytes (64B/tile)
    const half_t*  scales   = nullptr; // SoA FP16 scales [N/16, K/G, 16] (or *2 for SwiGLU)
    const half_t*  szps     = nullptr; // SoA FP16 (-zp * scale) [N/16, K/G, 16] (nullptr for symmetric Q6_K/Q8_0)
    const half_t*  bias     = nullptr; // Optional [N] bias (Qwen2.5 QKV)

    size_t data_bytes    = 0;
    size_t data_hi_bytes = 0;
    size_t scales_bytes  = 0;
    size_t szps_bytes    = 0;

    size_t total_bytes() const {
        return data_bytes + data_hi_bytes + scales_bytes + szps_bytes;
    }
};

// ============================================================================
// Execution Regime & Dispatch Policy (Section 5.1)
// ============================================================================
enum class DispatchRegime {
    DECODE_SPLIT_K,      // M == 1: Split-K + SLM tree reduction, factored group dequant
    SMALL_BATCH_DPAS,    // 2 <= M <= 7: Split-K + xmx::dpas<8, RC=M>
    PREFILL_W4A16_DPAS,  // 8 <= M <= 31: W4A16 xmx::dpas<8, 8> 16x32 tile
    PREFILL_W4A8_DPAS,   // M >= 32: W4A8 s8 xmx::dpas<8, 8, int32_t> (197 TOPS)
};

inline DispatchRegime select_dispatch_regime(int M, bool allow_w4a8 = true) {
    if (M <= 1) return DispatchRegime::DECODE_SPLIT_K;
    if (M < 8)  return DispatchRegime::SMALL_BATCH_DPAS;
    if (M < 32 || !allow_w4a8) return DispatchRegime::PREFILL_W4A16_DPAS;
    return DispatchRegime::PREFILL_W4A8_DPAS;
}

inline int select_split_k(int N, int K, int group_size) {
    // Target >= 1,024 concurrent threads across 160 XVEs on Arc Pro B60
    int g_tiles = K / group_size;
    int n_tiles = N / 16;
    if (g_tiles < 2) return 1;
    // Choose power-of-2 SPLIT_K in {2, 4, 8, 16} so each thread gets >= 2 groups
    int target_sk = 8;
    if (n_tiles * 8 < 1024 && g_tiles >= 32) {
        target_sk = 16;
    } else if (n_tiles >= 512 && g_tiles <= 16) {
        target_sk = 4;
    }
    while (target_sk > 2 && g_tiles < target_sk * 2) {
        target_sk >>= 1;
    }
    if (g_tiles < target_sk) {
        target_sk = 2;
    }
    return target_sk;
}

} // namespace carbide
