// ============================================================================
// File: src/kernels/esimd/qwen_decode_esimd_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21) — Standard 128-GRF TU
//
// Compile WITHOUT -ze-opt-large-register-file to maximize thread occupancy
// (up to 8 hardware threads/XVE) for GDDR6 bandwidth-bound M=1 decode.
// Compile WITH -ze-intel-greater-than-4GB-buffer-required for >4 GB arenas.
// ============================================================================

#ifdef CARBIDE_USE_SYCL

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "carbide/kernels.hpp"

#include <cmath>
#include <cstdint>

using namespace sycl::ext::intel::esimd;

namespace carbide::kernels {

namespace {

constexpr int K_STEP_FP16 = 16;

// Streaming LSC load for single-use weights (L1 streaming, L2 uncached)
// Uses native D32 (uint32_t) LSC block_load for byte arrays to avoid D8 bus halving on Xe2!
template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_stream(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::uncached>,
        alignment<Align>
    };
    if constexpr (sizeof(T) == 1 && (N % 4 == 0)) {
        simd<uint32_t, N / 4> raw = block_load<uint32_t, N / 4>(reinterpret_cast<const uint32_t*>(ptr), props);
        return raw.template bit_cast_view<T>();
    } else {
        return block_load<T, N>(ptr, props);
    }
}

// Streaming LSC load for metadata/scales (L1 streaming, L2 cached so 32B loads reuse 64B cachelines)
template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_meta(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::cached>,
        alignment<Align>
    };
    return block_load<T, N>(ptr, props);
}

// Cached LSC load for reused activations (X, Bias, Residual)
template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_cached(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::cached>,
        cache_hint_L2<cache_hint::cached>,
        alignment<Align>
    };
    return block_load<T, N>(ptr, props);
}

// Software prefetch 256B weight chunk ahead
template <int BYTES = 256>
ESIMD_INLINE void prefetch_stream(const void* ptr) {
    static_assert(BYTES % 4 == 0 && BYTES <= 256);
    properties props{
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::uncached>
    };
    prefetch<uint32_t, BYTES / 4>(static_cast<const uint32_t*>(ptr), props);
}

ESIMD_INLINE int esimd_min(int a, int b) { return a < b ? a : b; }
ESIMD_INLINE float esimd_maxf(float a, float b) { return a > b ? a : b; }

template <int SPLIT_K>
ESIMD_INLINE void slm_reduce_f32x16(simd<float, 16>& acc, int sk, uint32_t slm_base = 0) {
    slm_block_store<float, 16>(slm_base + sk * 64, acc);
    barrier();
    #pragma unroll
    for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
        if (sk < stride) {
            acc += slm_block_load<float, 16>(slm_base + (sk + stride) * 64);
            if (stride > 1) {
                slm_block_store<float, 16>(slm_base + sk * 64, acc);
            }
        }
        if (stride > 1) barrier();
    }
}

// Compact Q4_K super-block metadata helper (Meta_u8 != nullptr: 32B uint8 [sc_q[16], m_q[16]]
// per 32-weight group + cached FP16 super-block d / -dmin per 8 groups = 0.578125 B/w).
// Falls back to legacy expanded FP16 Scales/Szps when Meta_u8 == nullptr.
inline void load_w4_group_meta(
    const sycl::half* Scales,
    const sycl::half* Szps,
    const uint8_t*    Meta_u8,
    size_t n_tile, int g_tiles, int g,
    simd<float, 16>& sc_out,
    simd<float, 16>& szp_out) SYCL_ESIMD_FUNCTION {
    if (Meta_u8 != nullptr) {
        const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
        const size_t sb_off   = (n_tile * sb_tiles + static_cast<size_t>(g >> 3)) * 16;
        simd<float, 16>   d_sb    = load_cached<sycl::half, 16, 32>(Scales + sb_off);
        simd<float, 16>   dmin_sb = load_cached<sycl::half, 16, 32>(Szps   + sb_off);
        simd<uint8_t, 32> mq      = load_stream<uint8_t, 32, 32>(Meta_u8 + (n_tile * static_cast<size_t>(g_tiles) + g) * 32);
        sc_out  = d_sb    * simd<float, 16>(mq.select<16, 1>(0));
        szp_out = dmin_sb * simd<float, 16>(mq.select<16, 1>(16));
    } else {
        const size_t off = (n_tile * static_cast<size_t>(g_tiles) + g) * 16;
        sc_out  = load_stream<sycl::half, 16, 32>(Scales + off);
        szp_out = load_stream<sycl::half, 16, 32>(Szps   + off);
    }
}

inline void load_w4_swiglu_group_meta(
    const sycl::half* Scales_gu,
    const sycl::half* Szps_gu,
    const uint8_t*    Meta_gu_u8,
    size_t n_tile, int g_tiles, int g,
    simd<float, 16>& sc_g, simd<float, 16>& sc_u,
    simd<float, 16>& szp_g, simd<float, 16>& szp_u) SYCL_ESIMD_FUNCTION {
    if (Meta_gu_u8 != nullptr) {
        const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
        const size_t sb_off   = (n_tile * sb_tiles + static_cast<size_t>(g >> 3)) * 32;
        simd<sycl::half, 32> d_pair    = load_cached<sycl::half, 32, 64>(Scales_gu + sb_off);
        simd<sycl::half, 32> dmin_pair = load_cached<sycl::half, 32, 64>(Szps_gu   + sb_off);
        simd<uint8_t, 64>    mq        = load_stream<uint8_t, 64, 64>(Meta_gu_u8 + (n_tile * static_cast<size_t>(g_tiles) + g) * 64);
        sc_g  = simd<float, 16>(d_pair.select<16, 1>(0))     * simd<float, 16>(mq.select<16, 1>(0));
        szp_g = simd<float, 16>(dmin_pair.select<16, 1>(0))  * simd<float, 16>(mq.select<16, 1>(16));
        sc_u  = simd<float, 16>(d_pair.select<16, 1>(16))    * simd<float, 16>(mq.select<16, 1>(32));
        szp_u = simd<float, 16>(dmin_pair.select<16, 1>(16)) * simd<float, 16>(mq.select<16, 1>(48));
    } else {
        const size_t off = (n_tile * static_cast<size_t>(g_tiles) + g) * 32;
        simd<sycl::half, 32> sc_pair  = load_stream<sycl::half, 32, 64>(Scales_gu + off);
        simd<sycl::half, 32> szp_pair = load_stream<sycl::half, 32, 64>(Szps_gu   + off);
        sc_g  = sc_pair.select<16, 1>(0);
        sc_u  = sc_pair.select<16, 1>(16);
        szp_g = szp_pair.select<16, 1>(0);
        szp_u = szp_pair.select<16, 1>(16);
    }
}

// Coalesced 256-weight super-block accumulator for compact W4 g32 (Meta_u8 != nullptr):
// Issues ONE 256B Meta_u8 burst + TWO 32B FP16 super-scale loads per 256 weights (8x fewer metadata loads!),
// double-buffering 256B weight bursts across all 8 groups in the super-block.
inline void accumulate_w4_g32_superblock(
    const sycl::half* X,
    const uint8_t*    W_row_base,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const uint8_t*    Meta_u8,
    size_t n_tile, int g_tiles, int sb,
    simd<float, 16>& acc_total) SYCL_ESIMD_FUNCTION {
    const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
    const size_t sb_off   = (n_tile * sb_tiles + static_cast<size_t>(sb)) * 16;
    const size_t g_base   = static_cast<size_t>(sb) * 8;
    simd<float, 16>    d_sb    = load_stream<sycl::half, 16, 32>(Scales  + sb_off);
    simd<float, 16>    dmin_sb = load_stream<sycl::half, 16, 32>(Szps    + sb_off);
    simd<uint8_t, 256> mq_sb   = load_stream<uint8_t, 256, 64>(Meta_u8 + (n_tile * static_cast<size_t>(g_tiles) + g_base) * 32);
    simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(W_row_base + g_base * 256);

    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        simd<uint8_t, 256> raw_next;
        if (sub + 1 < 8) {
            raw_next = load_stream<uint8_t, 256, 64>(W_row_base + (g_base + static_cast<size_t>(sub + 1)) * 256);
        }
        simd<float, 16> sc_g  = d_sb    * simd<float, 16>(mq_sb.select<16, 1>(sub * 32));
        simd<float, 16> szp_g = dmin_sb * simd<float, 16>(mq_sb.select<16, 1>(sub * 32 + 16));
        simd<float, 32> x_vec = load_cached<sycl::half, 32, 64>(X + (g_base + sub) * 32);
        float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});
        simd<float, 16> acc_q(0.0f);
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            simd<uint8_t, 16> packed = raw_cur.select<16, 1>(d * 16);
            float xe = x_vec[2 * d];
            float xo = x_vec[2 * d + 1];
            acc_q += xe * simd<float, 16>(packed & 0x0F);
            acc_q += xo * simd<float, 16>(packed >> 4);
        }
        acc_total += acc_q * sc_g + x_sum * szp_g;
        raw_cur = raw_next;
    }
}

} // namespace

// ============================================================================
// 1. W4A16 SPLIT-K DECODE GEMV (M = 1, 256B streaming bursts, 128-GRF)
// Layout-compatible with repacker.cpp: 2 contiguous 128B tiles = 256B
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K,
    const uint8_t*    Meta_u8) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    static_assert(GROUP_SIZE % 32 == 0);
    constexpr int PAIRS_PER_G = GROUP_SIZE / 32; // 1 for G=32, 4 for G=128

    const int num_n_tiles = N / 16;
    const int k_pairs     = K / 32;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);
    constexpr int GRF_SZ = (GROUP_SIZE >= 128) ? 256 : 128;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<GRF_SZ>};

    q.parallel_for(range, props, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = esimd_min(g_start + g_per_thr, g_tiles);

        const uint8_t* w_row_base = W_packed + static_cast<size_t>(n_tile) * k_pairs * 256;
        const int meta_base       = n_tile * g_tiles;

        simd<float, 16> acc_total(0.0f);

        if constexpr (GROUP_SIZE == 32) {
            if (Meta_u8 != nullptr && (g_start & 7) == 0 && (g_end & 7) == 0) {
                for (int sb = (g_start >> 3); sb < (g_end >> 3); ++sb) {
                    accumulate_w4_g32_superblock(X, w_row_base, Scales, Szps, Meta_u8, n_tile, g_tiles, sb, acc_total);
                }
            } else if (g_start < g_end) {
                simd<float, 16>    sc_cur, szp_cur;
                load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, g_start, sc_cur, szp_cur);
                simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(w_row_base + static_cast<size_t>(g_start) * 256);
                for (int g = g_start; g < g_end; ++g) {
                    simd<float, 16>    sc_next, szp_next;
                    simd<uint8_t, 256> raw_next;
                    if (g + 1 < g_end) {
                        load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, g + 1, sc_next, szp_next);
                        raw_next = load_stream<uint8_t, 256, 64>(w_row_base + static_cast<size_t>(g + 1) * 256);
                    }
                    simd<float, 32> x_vec = load_cached<sycl::half, 32, 64>(X + g * 32);
                    float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});
                    simd<float, 16> acc_q(0.0f);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        simd<uint8_t, 16> packed_row = raw_cur.select<16, 1>(d * 16);
                        float x_even = x_vec[2 * d];
                        float x_odd  = x_vec[2 * d + 1];
                        acc_q += x_even * simd<float, 16>(packed_row & 0x0F);
                        acc_q += x_odd  * simd<float, 16>(packed_row >> 4);
                    }
                    acc_total += acc_q * sc_cur + x_sum * szp_cur;
                    sc_cur  = sc_next;
                    szp_cur = szp_next;
                    raw_cur = raw_next;
                }
            }
        } else {
            for (int g = g_start; g < g_end; ++g) {
                if (g + 1 < g_end) {
                    prefetch_stream<256>(w_row_base + static_cast<size_t>((g + 1) * PAIRS_PER_G) * 256);
                }

                simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (meta_base + g) * 16);
                simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (meta_base + g) * 16);

                simd<float, 16> acc_q(0.0f);
                float x_sum = 0.0f;

                #pragma unroll
                for (int p = 0; p < PAIRS_PER_G; ++p) {
                    const int kp = g * PAIRS_PER_G + p;

                    simd<float, 32>    x_vec = load_cached<sycl::half, 32, 64>(X + kp * 32);
                    simd<uint8_t, 256> raw   = load_stream<uint8_t, 256, 64>(w_row_base + static_cast<size_t>(kp) * 256);

                    x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        simd<uint8_t, 16> packed_row = raw.select<16, 1>(d * 16);
                        float x_even = x_vec[2 * d];
                        float x_odd  = x_vec[2 * d + 1];
                        acc_q += x_even * simd<float, 16>(packed_row & 0x0F);
                        acc_q += x_odd  * simd<float, 16>(packed_row >> 4);
                    }
                }

                acc_total += acc_q * sc + x_sum * szp;
            }
        }

        slm_reduce_f32x16<SPLIT_K>(acc_total, sk);

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// Large-N (N >= 16384, e.g. 64K W4 draft_lm_head) Nosplit Decode:
// Zero SLM barriers, 256B D32 burst loads per G=32 group, 16 adjacent n_tiles per WG sharing X in L1!
template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K,
    const uint8_t*    Meta_u8) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    const int num_n_tiles = N / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;
    constexpr int WG      = 16;
    const int global_sz   = ((num_n_tiles + WG - 1) / WG) * WG;

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int n_tile = static_cast<int>(item.get_global_id(0));
        if (n_tile >= num_n_tiles) return;
        const size_t row_k_base = static_cast<size_t>(n_tile) * k_tiles;
        const size_t row_g_base = static_cast<size_t>(n_tile) * g_tiles;

        simd<float, 16> acc_total(0.0f);

        if constexpr (GROUP_SIZE == 32) {
            if (Meta_u8 != nullptr && (g_tiles & 7) == 0) {
                const uint8_t* w_row_base = W_packed + row_k_base * 128;
                for (int sb = 0; sb < (g_tiles >> 3); ++sb) {
                    accumulate_w4_g32_superblock(X, w_row_base, Scales, Szps, Meta_u8, n_tile, g_tiles, sb, acc_total);
                }
            } else if (g_tiles > 0) {
                simd<float, 16>    sc_cur, szp_cur;
                load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, 0, sc_cur, szp_cur);
                simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(W_packed + row_k_base * 128);
                for (int g = 0; g < g_tiles; ++g) {
                    simd<float, 16>    sc_next, szp_next;
                    simd<uint8_t, 256> raw_next;
                    if (g + 1 < g_tiles) {
                        load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, g + 1, sc_next, szp_next);
                        raw_next = load_stream<uint8_t, 256, 64>(W_packed + (row_k_base + (g + 1) * 2) * 128);
                    }
                    simd<float, 32> x_pair = load_cached<sycl::half, 32, 64>(X + g * 32);
                    float x_sum = sycl::ext::intel::esimd::reduce<float>(x_pair, std::plus<>{});

                    simd<float, 16> acc_q(0.0f);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        float xe = x_pair[2 * d];
                        float xo = x_pair[2 * d + 1];
                        simd<uint8_t, 16> packed = raw_cur.select<16, 1>(d * 16);
                        acc_q += xe * simd<float, 16>(packed & 0x0F);
                        acc_q += xo * simd<float, 16>(packed >> 4);
                    }
                    acc_total += acc_q * sc_cur + x_sum * szp_cur;
                    sc_cur  = sc_next;
                    szp_cur = szp_next;
                    raw_cur = raw_next;
                }
            }
        } else {
            for (int g = 0; g < g_tiles; ++g) {
                simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (row_g_base + g) * 16);
                simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (row_g_base + g) * 16);
                simd<float, 16> acc_q(0.0f);
                float x_sum = 0.0f;
                #pragma unroll
                for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                    const int kt = g * TILES_PER_G + kt_in_g;
                    simd<float, 16> x_vec = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                    x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});
                    simd<uint8_t, 128> raw = load_stream<uint8_t, 128, 64>(W_packed + (row_k_base + kt) * 128);
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        float xe = x_vec[2 * d], xo = x_vec[2 * d + 1];
                        simd<uint8_t, 16> packed = raw.select<16, 1>(d * 16);
                        acc_q += xe * simd<float, 16>(packed & 0x0F);
                        acc_q += xo * simd<float, 16>(packed >> 4);
                    }
                }
                acc_total += acc_q * sc + x_sum * szp;
            }
        }

        if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
        if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
        block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
    });
}

// Fused W4A16 Nosplit Decode + Stage-1/Stage-2 Argmax (+ optional online-softmax max_prob)
template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_argmax_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    int N, int K, int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_id,
    float*   partial_sums,
    float*   out_max_prob,
    const uint8_t* Meta_u8) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    const int num_n_tiles = N / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;
    constexpr int WG      = 16;
    const int num_wgs     = (num_n_tiles + WG - 1) / WG;
    const int global_sz   = num_wgs * WG;
    const bool want_prob  = (partial_sums != nullptr && out_max_prob != nullptr);

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // SLM: [0..63] max vals (16 f32), [64..127] max idxs (16 i32), [128..191] sum_exp (16 f32)
        slm_init<WG * 12>();
        const int n_tile = static_cast<int>(item.get_global_id(0));
        const int lid    = static_cast<int>(item.get_local_id(0));
        const int wg     = static_cast<int>(item.get_group(0));

        float t_max   = -1e30f;
        int32_t t_idx = 0;
        float t_sum   = 0.0f;

        if (n_tile < num_n_tiles) {
            const size_t row_k_base = static_cast<size_t>(n_tile) * k_tiles;
            const size_t row_g_base = static_cast<size_t>(n_tile) * g_tiles;
            simd<float, 16> acc_total(0.0f);

            if constexpr (GROUP_SIZE == 32) {
                if (Meta_u8 != nullptr && (g_tiles & 7) == 0) {
                    const uint8_t* w_row_base = W_packed + row_k_base * 128;
                    for (int sb = 0; sb < (g_tiles >> 3); ++sb) {
                        accumulate_w4_g32_superblock(X, w_row_base, Scales, Szps, Meta_u8, n_tile, g_tiles, sb, acc_total);
                    }
                } else if (g_tiles > 0) {
                    simd<float, 16>    sc_cur, szp_cur;
                    load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, 0, sc_cur, szp_cur);
                    simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(W_packed + row_k_base * 128);
                    for (int g = 0; g < g_tiles; ++g) {
                        simd<float, 16>    sc_next, szp_next;
                        simd<uint8_t, 256> raw_next;
                        if (g + 1 < g_tiles) {
                            load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, g + 1, sc_next, szp_next);
                            raw_next = load_stream<uint8_t, 256, 64>(W_packed + (row_k_base + (g + 1) * 2) * 128);
                        }
                        simd<float, 32> x_pair = load_cached<sycl::half, 32, 64>(X + g * 32);
                        float x_sum = sycl::ext::intel::esimd::reduce<float>(x_pair, std::plus<>{});
                        simd<float, 16> acc_q(0.0f);
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            float xe = x_pair[2 * d];
                            float xo = x_pair[2 * d + 1];
                            simd<uint8_t, 16> packed = raw_cur.select<16, 1>(d * 16);
                            acc_q += xe * simd<float, 16>(packed & 0x0F);
                            acc_q += xo * simd<float, 16>(packed >> 4);
                        }
                        acc_total += acc_q * sc_cur + x_sum * szp_cur;
                        sc_cur  = sc_next;
                        szp_cur = szp_next;
                        raw_cur = raw_next;
                    }
                }
            } else {
                for (int g = 0; g < g_tiles; ++g) {
                    simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (row_g_base + g) * 16);
                    simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (row_g_base + g) * 16);
                    simd<float, 16> acc_q(0.0f);
                    float x_sum = 0.0f;
                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt = g * TILES_PER_G + kt_in_g;
                        simd<float, 16> x_vec = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                        x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});
                        simd<uint8_t, 128> raw = load_stream<uint8_t, 128, 64>(W_packed + (row_k_base + kt) * 128);
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            float xe = x_vec[2 * d], xo = x_vec[2 * d + 1];
                            simd<uint8_t, 16> packed = raw.select<16, 1>(d * 16);
                            acc_q += xe * simd<float, 16>(packed & 0x0F);
                            acc_q += xo * simd<float, 16>(packed >> 4);
                        }
                    }
                    acc_total += acc_q * sc + x_sum * szp;
                }
            }

            if (Bias != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            const int base_idx = n_tile * 16;
            #pragma unroll
            for (int lane = 0; lane < 16; ++lane) {
                int idx = base_idx + lane;
                if (idx < vocab_size) {
                    float v = acc_total[lane];
                    if (v > t_max) { t_max = v; t_idx = idx; }
                }
            }
            if (want_prob && t_max > -1e29f) {
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    int idx = base_idx + lane;
                    if (idx < vocab_size) {
                        t_sum += sycl::exp(static_cast<float>(acc_total[lane]) - t_max);
                    }
                }
            }
        }

        slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(lid) * 4u), simd<float, 1>(t_max));
        slm_scatter<int32_t, 1>(simd<uint32_t, 1>(64u + static_cast<uint32_t>(lid) * 4u), simd<int32_t, 1>(t_idx));
        if (want_prob) {
            slm_scatter<float, 1>(simd<uint32_t, 1>(128u + static_cast<uint32_t>(lid) * 4u), simd<float, 1>(t_sum));
        }
        fence<fence_mask::local_barrier>();
        barrier();

        if (lid == 0) {
            simd<float, 16>   vals = slm_block_load<float, 16>(0u);
            simd<int32_t, 16> idxs = slm_block_load<int32_t, 16>(64u);
            float wg_max = -1e30f;
            int32_t wg_idx = 0;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                float v = vals[t];
                if (v > wg_max) { wg_max = v; wg_idx = idxs[t]; }
            }
            partial_vals[wg] = wg_max;
            partial_idxs[wg] = wg_idx;
            if (want_prob) {
                simd<float, 16> sums = slm_block_load<float, 16>(128u);
                float wg_sum = 0.0f;
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    float v = vals[t];
                    if (v > -1e29f) {
                        wg_sum += static_cast<float>(sums[t]) * sycl::exp(v - wg_max);
                    }
                }
                partial_sums[wg] = wg_sum;
            }
        }
    });

    // Stage 2: 1 thread reduces num_wgs partials -> winning token id (+ max_prob)
    q.single_task([=]() SYCL_ESIMD_KERNEL {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int w = 0; w < num_wgs; ++w) {
            float v = partial_vals[w];
            if (v > best_v) { best_v = v; best_i = partial_idxs[w]; }
        }
        out_id[0] = best_i;
        if (want_prob) {
            float total_sum = 0.0f;
            for (int w = 0; w < num_wgs; ++w) {
                float v = partial_vals[w];
                if (v > -1e29f) {
                    total_sum += partial_sums[w] * sycl::exp(v - best_v);
                }
            }
            out_max_prob[0] = (total_sum > 0.0f) ? (1.0f / total_sum) : 1.0f;
        }
    });
}

// 128-GRF multi-row (2 <= M <= 6) W4A16 nosplit for large-N (lm_head / draft_lm_head) verify:
// Streams 256B W_packed + Scales + Szps ONCE for all M tokens with double-buffering!
template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_batch_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int M, int N, int K,
    const uint8_t*    Meta_u8) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    const int num_n_tiles = N / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;
    constexpr int WG      = 16;
    const int global_sz   = ((num_n_tiles + WG - 1) / WG) * WG;

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int n_tile = static_cast<int>(item.get_global_id(0));
        if (n_tile >= num_n_tiles) return;
        const size_t row_k_base = static_cast<size_t>(n_tile) * k_tiles;
        const size_t row_g_base = static_cast<size_t>(n_tile) * g_tiles;

        simd<float, 16> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f), acc4(0.0f), acc5(0.0f);

        if constexpr (GROUP_SIZE == 32) {
            if (g_tiles > 0) {
                simd<float, 16>    sc_cur, szp_cur;
                load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, 0, sc_cur, szp_cur);
                simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(W_packed + row_k_base * 128);
                for (int g = 0; g < g_tiles; ++g) {
                    simd<float, 16>    sc_next, szp_next;
                    simd<uint8_t, 256> raw_next;
                    if (g + 1 < g_tiles) {
                        load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, g + 1, sc_next, szp_next);
                        raw_next = load_stream<uint8_t, 256, 64>(W_packed + (row_k_base + (g + 1) * 2) * 128);
                    }
                    simd<float, 32> xp0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                    simd<float, 32> xp1(0.0f), xp2(0.0f), xp3(0.0f), xp4(0.0f), xp5(0.0f);
                    if (M > 1) xp1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                    if (M > 2) xp2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                    if (M > 3) xp3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                    if (M > 4) xp4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                    if (M > 5) xp5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);

                    float xs0 = sycl::ext::intel::esimd::reduce<float>(xp0, std::plus<>{});
                    float xs1 = (M > 1) ? sycl::ext::intel::esimd::reduce<float>(xp1, std::plus<>{}) : 0.0f;
                    float xs2 = (M > 2) ? sycl::ext::intel::esimd::reduce<float>(xp2, std::plus<>{}) : 0.0f;
                    float xs3 = (M > 3) ? sycl::ext::intel::esimd::reduce<float>(xp3, std::plus<>{}) : 0.0f;
                    float xs4 = (M > 4) ? sycl::ext::intel::esimd::reduce<float>(xp4, std::plus<>{}) : 0.0f;
                    float xs5 = (M > 5) ? sycl::ext::intel::esimd::reduce<float>(xp5, std::plus<>{}) : 0.0f;

                    simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        simd<uint8_t, 16> packed = raw_cur.select<16, 1>(d * 16);
                        simd<float, 16> we = simd<float, 16>(packed & 0x0F);
                        simd<float, 16> wo = simd<float, 16>(packed >> 4);
                        float e0 = xp0[2 * d], o0 = xp0[2 * d + 1];
                        q0 += e0 * we + o0 * wo;
                        if (M > 1) { float e1 = xp1[2 * d], o1 = xp1[2 * d + 1]; q1 += e1 * we + o1 * wo; }
                        if (M > 2) { float e2 = xp2[2 * d], o2 = xp2[2 * d + 1]; q2 += e2 * we + o2 * wo; }
                        if (M > 3) { float e3 = xp3[2 * d], o3 = xp3[2 * d + 1]; q3 += e3 * we + o3 * wo; }
                        if (M > 4) { float e4 = xp4[2 * d], o4 = xp4[2 * d + 1]; q4 += e4 * we + o4 * wo; }
                        if (M > 5) { float e5 = xp5[2 * d], o5 = xp5[2 * d + 1]; q5 += e5 * we + o5 * wo; }
                    }
                    acc0 += q0 * sc_cur + xs0 * szp_cur;
                    if (M > 1) acc1 += q1 * sc_cur + xs1 * szp_cur;
                    if (M > 2) acc2 += q2 * sc_cur + xs2 * szp_cur;
                    if (M > 3) acc3 += q3 * sc_cur + xs3 * szp_cur;
                    if (M > 4) acc4 += q4 * sc_cur + xs4 * szp_cur;
                    if (M > 5) acc5 += q5 * sc_cur + xs5 * szp_cur;
                    sc_cur  = sc_next;
                    szp_cur = szp_next;
                    raw_cur = raw_next;
                }
            }
        } else {
            for (int g = 0; g < g_tiles; ++g) {
                simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (row_g_base + g) * 16);
                simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (row_g_base + g) * 16);
                simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                float xs0 = 0.0f, xs1 = 0.0f, xs2 = 0.0f, xs3 = 0.0f, xs4 = 0.0f, xs5 = 0.0f;
                #pragma unroll
                for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                    const int kt = g * TILES_PER_G + kt_in_g;
                    simd<float, 16> x0 = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                    simd<float, 16> x1(0.0f), x2(0.0f), x3(0.0f), x4(0.0f), x5(0.0f);
                    xs0 += sycl::ext::intel::esimd::reduce<float>(x0, std::plus<>{});
                    if (M > 1) { x1 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(1) * K + kt * K_STEP_FP16); xs1 += sycl::ext::intel::esimd::reduce<float>(x1, std::plus<>{}); }
                    if (M > 2) { x2 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(2) * K + kt * K_STEP_FP16); xs2 += sycl::ext::intel::esimd::reduce<float>(x2, std::plus<>{}); }
                    if (M > 3) { x3 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(3) * K + kt * K_STEP_FP16); xs3 += sycl::ext::intel::esimd::reduce<float>(x3, std::plus<>{}); }
                    if (M > 4) { x4 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(4) * K + kt * K_STEP_FP16); xs4 += sycl::ext::intel::esimd::reduce<float>(x4, std::plus<>{}); }
                    if (M > 5) { x5 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(5) * K + kt * K_STEP_FP16); xs5 += sycl::ext::intel::esimd::reduce<float>(x5, std::plus<>{}); }
                    simd<uint8_t, 128> raw = load_stream<uint8_t, 128, 64>(W_packed + (row_k_base + kt) * 128);
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        simd<uint8_t, 16> packed = raw.select<16, 1>(d * 16);
                        simd<float, 16> we = simd<float, 16>(packed & 0x0F);
                        simd<float, 16> wo = simd<float, 16>(packed >> 4);
                        float e0 = x0[2 * d], o0 = x0[2 * d + 1];
                        q0 += e0 * we + o0 * wo;
                        if (M > 1) { float e1 = x1[2 * d], o1 = x1[2 * d + 1]; q1 += e1 * we + o1 * wo; }
                        if (M > 2) { float e2 = x2[2 * d], o2 = x2[2 * d + 1]; q2 += e2 * we + o2 * wo; }
                        if (M > 3) { float e3 = x3[2 * d], o3 = x3[2 * d + 1]; q3 += e3 * we + o3 * wo; }
                        if (M > 4) { float e4 = x4[2 * d], o4 = x4[2 * d + 1]; q4 += e4 * we + o4 * wo; }
                        if (M > 5) { float e5 = x5[2 * d], o5 = x5[2 * d + 1]; q5 += e5 * we + o5 * wo; }
                    }
                }
                acc0 += q0 * sc + xs0 * szp;
                if (M > 1) acc1 += q1 * sc + xs1 * szp;
                if (M > 2) acc2 += q2 * sc + xs2 * szp;
                if (M > 3) acc3 += q3 * sc + xs3 * szp;
                if (M > 4) acc4 += q4 * sc + xs4 * szp;
                if (M > 5) acc5 += q5 * sc + xs5 * szp;
            }
        }

        simd<float, 16> bias_v(0.0f);
        if (Bias != nullptr) bias_v = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
        auto store_row = [&](int m_slot, const simd<float, 16>& acc) SYCL_ESIMD_FUNCTION {
            simd<float, 16> v = acc + bias_v;
            const size_t off = static_cast<size_t>(m_slot) * N + n_tile * 16;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + off));
            block_store<sycl::half, 16>(Y_out + off, simd<sycl::half, 16>(v));
        };
        store_row(0, acc0);
        if (M > 1) store_row(1, acc1);
        if (M > 2) store_row(2, acc2);
        if (M > 3) store_row(3, acc3);
        if (M > 4) store_row(4, acc4);
        if (M > 5) store_row(5, acc5);
    });
}

// Fused W4A16 Nosplit (1 <= M <= 6) + Stage-1/Stage-2 Argmax (+ optional max_prob for M=1).
// Eliminates writing & re-reading [M, vocab_size] FP16 logits for Q4_K_S lm_head & draft_lm_head.
template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_batch_argmax_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    int M, int N, int K, int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_ids,
    float*   partial_sums,
    float*   out_max_prob,
    const uint8_t* Meta_u8) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    const int num_n_tiles = N / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;
    constexpr int WG      = 16;
    const int num_wgs     = (num_n_tiles + WG - 1) / WG;
    const int global_sz   = num_wgs * WG;
    const bool want_prob  = (M == 1 && partial_sums != nullptr && out_max_prob != nullptr);

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // SLM: 6 tokens x (16 f32 max + 16 i32 idx) + 16 f32 sum_exp (M=1 only)
        slm_init<6 * WG * 8 + WG * 4>();
        const int n_tile = static_cast<int>(item.get_global_id(0));
        const int lid    = static_cast<int>(item.get_local_id(0));
        const int wg     = static_cast<int>(item.get_group(0));

        simd<float, 16> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f), acc4(0.0f), acc5(0.0f);
        if (n_tile < num_n_tiles && g_tiles > 0) {
            const size_t row_k_base = static_cast<size_t>(n_tile) * k_tiles;
            const size_t row_g_base = static_cast<size_t>(n_tile) * g_tiles;

            if constexpr (GROUP_SIZE == 32) {
                if (Meta_u8 != nullptr && (g_tiles & 7) == 0) {
                    const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
                    for (int sb = 0; sb < (g_tiles >> 3); ++sb) {
                        const size_t sb_off = (static_cast<size_t>(n_tile) * sb_tiles + static_cast<size_t>(sb)) * 16;
                        const int g_base = sb * 8;
                        simd<float, 16>    d_sb    = load_stream<sycl::half, 16, 32>(Scales  + sb_off);
                        simd<float, 16>    dmin_sb = load_stream<sycl::half, 16, 32>(Szps    + sb_off);
                        simd<uint8_t, 256> mq_sb   = load_stream<uint8_t, 256, 64>(Meta_u8 + (static_cast<size_t>(n_tile) * g_tiles + g_base) * 32);
                        simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(W_packed + (row_k_base + g_base * 2) * 128);
                        #pragma unroll
                        for (int sub = 0; sub < 8; ++sub) {
                            const int g = g_base + sub;
                            simd<uint8_t, 256> raw_next;
                            if (sub + 1 < 8) {
                                raw_next = load_stream<uint8_t, 256, 64>(W_packed + (row_k_base + (g + 1) * 2) * 128);
                            }
                            simd<float, 16> sc_cur  = d_sb    * simd<float, 16>(mq_sb.select<16, 1>(sub * 32));
                            simd<float, 16> szp_cur = dmin_sb * simd<float, 16>(mq_sb.select<16, 1>(sub * 32 + 16));
                            simd<float, 32> xp0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                            simd<float, 32> xp1(0.0f), xp2(0.0f), xp3(0.0f), xp4(0.0f), xp5(0.0f);
                            if (M > 1) xp1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                            if (M > 2) xp2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                            if (M > 3) xp3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                            if (M > 4) xp4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                            if (M > 5) xp5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);

                            float xs0 = sycl::ext::intel::esimd::reduce<float>(xp0, std::plus<>{});
                            float xs1 = (M > 1) ? sycl::ext::intel::esimd::reduce<float>(xp1, std::plus<>{}) : 0.0f;
                            float xs2 = (M > 2) ? sycl::ext::intel::esimd::reduce<float>(xp2, std::plus<>{}) : 0.0f;
                            float xs3 = (M > 3) ? sycl::ext::intel::esimd::reduce<float>(xp3, std::plus<>{}) : 0.0f;
                            float xs4 = (M > 4) ? sycl::ext::intel::esimd::reduce<float>(xp4, std::plus<>{}) : 0.0f;
                            float xs5 = (M > 5) ? sycl::ext::intel::esimd::reduce<float>(xp5, std::plus<>{}) : 0.0f;

                            simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                            #pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                simd<uint8_t, 16> packed = raw_cur.select<16, 1>(d * 16);
                                simd<float, 16> we = simd<float, 16>(packed & 0x0F);
                                simd<float, 16> wo = simd<float, 16>(packed >> 4);
                                float e0 = xp0[2 * d], o0 = xp0[2 * d + 1];
                                q0 += e0 * we + o0 * wo;
                                if (M > 1) { float e1 = xp1[2 * d], o1 = xp1[2 * d + 1]; q1 += e1 * we + o1 * wo; }
                                if (M > 2) { float e2 = xp2[2 * d], o2 = xp2[2 * d + 1]; q2 += e2 * we + o2 * wo; }
                                if (M > 3) { float e3 = xp3[2 * d], o3 = xp3[2 * d + 1]; q3 += e3 * we + o3 * wo; }
                                if (M > 4) { float e4 = xp4[2 * d], o4 = xp4[2 * d + 1]; q4 += e4 * we + o4 * wo; }
                                if (M > 5) { float e5 = xp5[2 * d], o5 = xp5[2 * d + 1]; q5 += e5 * we + o5 * wo; }
                            }
                            acc0 += q0 * sc_cur + xs0 * szp_cur;
                            if (M > 1) acc1 += q1 * sc_cur + xs1 * szp_cur;
                            if (M > 2) acc2 += q2 * sc_cur + xs2 * szp_cur;
                            if (M > 3) acc3 += q3 * sc_cur + xs3 * szp_cur;
                            if (M > 4) acc4 += q4 * sc_cur + xs4 * szp_cur;
                            if (M > 5) acc5 += q5 * sc_cur + xs5 * szp_cur;
                            raw_cur = raw_next;
                        }
                    }
                } else {
                    simd<float, 16>    sc_cur, szp_cur;
                    load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, 0, sc_cur, szp_cur);
                    simd<uint8_t, 256> raw_cur = load_stream<uint8_t, 256, 64>(W_packed + row_k_base * 128);
                    for (int g = 0; g < g_tiles; ++g) {
                        simd<float, 16>    sc_next, szp_next;
                        simd<uint8_t, 256> raw_next;
                        if (g + 1 < g_tiles) {
                            load_w4_group_meta(Scales, Szps, Meta_u8, n_tile, g_tiles, g + 1, sc_next, szp_next);
                            raw_next = load_stream<uint8_t, 256, 64>(W_packed + (row_k_base + (g + 1) * 2) * 128);
                        }
                        simd<float, 32> xp0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                        simd<float, 32> xp1(0.0f), xp2(0.0f), xp3(0.0f), xp4(0.0f), xp5(0.0f);
                        if (M > 1) xp1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                        if (M > 2) xp2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                        if (M > 3) xp3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                        if (M > 4) xp4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                        if (M > 5) xp5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);

                        float xs0 = sycl::ext::intel::esimd::reduce<float>(xp0, std::plus<>{});
                        float xs1 = (M > 1) ? sycl::ext::intel::esimd::reduce<float>(xp1, std::plus<>{}) : 0.0f;
                        float xs2 = (M > 2) ? sycl::ext::intel::esimd::reduce<float>(xp2, std::plus<>{}) : 0.0f;
                        float xs3 = (M > 3) ? sycl::ext::intel::esimd::reduce<float>(xp3, std::plus<>{}) : 0.0f;
                        float xs4 = (M > 4) ? sycl::ext::intel::esimd::reduce<float>(xp4, std::plus<>{}) : 0.0f;
                        float xs5 = (M > 5) ? sycl::ext::intel::esimd::reduce<float>(xp5, std::plus<>{}) : 0.0f;

                        simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            simd<uint8_t, 16> packed = raw_cur.select<16, 1>(d * 16);
                            simd<float, 16> we = simd<float, 16>(packed & 0x0F);
                            simd<float, 16> wo = simd<float, 16>(packed >> 4);
                            float e0 = xp0[2 * d], o0 = xp0[2 * d + 1];
                            q0 += e0 * we + o0 * wo;
                            if (M > 1) { float e1 = xp1[2 * d], o1 = xp1[2 * d + 1]; q1 += e1 * we + o1 * wo; }
                            if (M > 2) { float e2 = xp2[2 * d], o2 = xp2[2 * d + 1]; q2 += e2 * we + o2 * wo; }
                            if (M > 3) { float e3 = xp3[2 * d], o3 = xp3[2 * d + 1]; q3 += e3 * we + o3 * wo; }
                            if (M > 4) { float e4 = xp4[2 * d], o4 = xp4[2 * d + 1]; q4 += e4 * we + o4 * wo; }
                            if (M > 5) { float e5 = xp5[2 * d], o5 = xp5[2 * d + 1]; q5 += e5 * we + o5 * wo; }
                        }
                        acc0 += q0 * sc_cur + xs0 * szp_cur;
                        if (M > 1) acc1 += q1 * sc_cur + xs1 * szp_cur;
                        if (M > 2) acc2 += q2 * sc_cur + xs2 * szp_cur;
                        if (M > 3) acc3 += q3 * sc_cur + xs3 * szp_cur;
                        if (M > 4) acc4 += q4 * sc_cur + xs4 * szp_cur;
                        if (M > 5) acc5 += q5 * sc_cur + xs5 * szp_cur;
                        sc_cur  = sc_next;
                        szp_cur = szp_next;
                        raw_cur = raw_next;
                    }
                }
            } else {
                for (int g = 0; g < g_tiles; ++g) {
                    simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (row_g_base + g) * 16);
                    simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (row_g_base + g) * 16);
                    simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                    float xs0 = 0.0f, xs1 = 0.0f, xs2 = 0.0f, xs3 = 0.0f, xs4 = 0.0f, xs5 = 0.0f;
                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt = g * TILES_PER_G + kt_in_g;
                        simd<float, 16> x0 = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                        simd<float, 16> x1(0.0f), x2(0.0f), x3(0.0f), x4(0.0f), x5(0.0f);
                        xs0 += sycl::ext::intel::esimd::reduce<float>(x0, std::plus<>{});
                        if (M > 1) { x1 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(1) * K + kt * K_STEP_FP16); xs1 += sycl::ext::intel::esimd::reduce<float>(x1, std::plus<>{}); }
                        if (M > 2) { x2 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(2) * K + kt * K_STEP_FP16); xs2 += sycl::ext::intel::esimd::reduce<float>(x2, std::plus<>{}); }
                        if (M > 3) { x3 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(3) * K + kt * K_STEP_FP16); xs3 += sycl::ext::intel::esimd::reduce<float>(x3, std::plus<>{}); }
                        if (M > 4) { x4 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(4) * K + kt * K_STEP_FP16); xs4 += sycl::ext::intel::esimd::reduce<float>(x4, std::plus<>{}); }
                        if (M > 5) { x5 = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(5) * K + kt * K_STEP_FP16); xs5 += sycl::ext::intel::esimd::reduce<float>(x5, std::plus<>{}); }
                        simd<uint8_t, 128> raw = load_stream<uint8_t, 128, 64>(W_packed + (row_k_base + kt) * 128);
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            simd<uint8_t, 16> packed = raw.select<16, 1>(d * 16);
                            simd<float, 16> we = simd<float, 16>(packed & 0x0F);
                            simd<float, 16> wo = simd<float, 16>(packed >> 4);
                            float e0 = x0[2 * d], o0 = x0[2 * d + 1];
                            q0 += e0 * we + o0 * wo;
                            if (M > 1) { float e1 = x1[2 * d], o1 = x1[2 * d + 1]; q1 += e1 * we + o1 * wo; }
                            if (M > 2) { float e2 = x2[2 * d], o2 = x2[2 * d + 1]; q2 += e2 * we + o2 * wo; }
                            if (M > 3) { float e3 = x3[2 * d], o3 = x3[2 * d + 1]; q3 += e3 * we + o3 * wo; }
                            if (M > 4) { float e4 = x4[2 * d], o4 = x4[2 * d + 1]; q4 += e4 * we + o4 * wo; }
                            if (M > 5) { float e5 = x5[2 * d], o5 = x5[2 * d + 1]; q5 += e5 * we + o5 * wo; }
                        }
                    }
                    acc0 += q0 * sc + xs0 * szp;
                    if (M > 1) acc1 += q1 * sc + xs1 * szp;
                    if (M > 2) acc2 += q2 * sc + xs2 * szp;
                    if (M > 3) acc3 += q3 * sc + xs3 * szp;
                    if (M > 4) acc4 += q4 * sc + xs4 * szp;
                    if (M > 5) acc5 += q5 * sc + xs5 * szp;
                }
            }

            if (Bias != nullptr) {
                simd<float, 16> bias_v = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
                acc0 += bias_v;
                if (M > 1) acc1 += bias_v;
                if (M > 2) acc2 += bias_v;
                if (M > 3) acc3 += bias_v;
                if (M > 4) acc4 += bias_v;
                if (M > 5) acc5 += bias_v;
            }
        }

        const int base_idx = n_tile * 16;
        auto store_tok_slm = [&](int m_slot, const simd<float, 16>& acc) SYCL_ESIMD_FUNCTION {
            float t_max = -1e30f;
            int32_t t_idx = 0;
            if (n_tile < num_n_tiles) {
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    int idx = base_idx + lane;
                    if (idx < vocab_size) {
                        float v = acc[lane];
                        if (v > t_max) { t_max = v; t_idx = idx; }
                    }
                }
            }
            const uint32_t m_off = static_cast<uint32_t>(m_slot * WG * 8);
            slm_scatter<float, 1>(simd<uint32_t, 1>(m_off + static_cast<uint32_t>(lid) * 4u), simd<float, 1>(t_max));
            slm_scatter<int32_t, 1>(simd<uint32_t, 1>(m_off + 64u + static_cast<uint32_t>(lid) * 4u), simd<int32_t, 1>(t_idx));
            if (want_prob && m_slot == 0) {
                float t_sum = 0.0f;
                if (n_tile < num_n_tiles && t_max > -1e29f) {
                    #pragma unroll
                    for (int lane = 0; lane < 16; ++lane) {
                        int idx = base_idx + lane;
                        if (idx < vocab_size) t_sum += sycl::exp(static_cast<float>(acc[lane]) - t_max);
                    }
                }
                slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(6 * WG * 8) + static_cast<uint32_t>(lid) * 4u), simd<float, 1>(t_sum));
            }
        };

        store_tok_slm(0, acc0);
        if (M > 1) store_tok_slm(1, acc1);
        if (M > 2) store_tok_slm(2, acc2);
        if (M > 3) store_tok_slm(3, acc3);
        if (M > 4) store_tok_slm(4, acc4);
        if (M > 5) store_tok_slm(5, acc5);

        fence<fence_mask::local_barrier>();
        barrier();

        if (lid == 0) {
            for (int m_slot = 0; m_slot < M; ++m_slot) {
                const uint32_t m_off = static_cast<uint32_t>(m_slot * WG * 8);
                simd<float, 16>   vals = slm_block_load<float, 16>(m_off);
                simd<int32_t, 16> idxs = slm_block_load<int32_t, 16>(m_off + 64u);
                float wg_max = -1e30f;
                int32_t wg_idx = 0;
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    float v = vals[t];
                    if (v > wg_max) { wg_max = v; wg_idx = idxs[t]; }
                }
                partial_vals[static_cast<size_t>(m_slot) * num_wgs + wg] = wg_max;
                partial_idxs[static_cast<size_t>(m_slot) * num_wgs + wg] = wg_idx;
                if (want_prob && m_slot == 0) {
                    simd<float, 16> sums = slm_block_load<float, 16>(static_cast<uint32_t>(6 * WG * 8));
                    float wg_sum = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        float v = vals[t];
                        if (v > -1e29f) wg_sum += static_cast<float>(sums[t]) * sycl::exp(v - wg_max);
                    }
                    partial_sums[wg] = wg_sum;
                }
            }
        }
    });

    // Stage 2: M threads reduce num_wgs partials -> winning token IDs (+ max_prob for M=1)
    q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> item) SYCL_ESIMD_KERNEL {
        const int m = static_cast<int>(item.get_id(0));
        const float*   pv = partial_vals + static_cast<size_t>(m) * num_wgs;
        const int32_t* pi = partial_idxs + static_cast<size_t>(m) * num_wgs;
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int w = 0; w < num_wgs; ++w) {
            float v = pv[w];
            if (v > best_v) { best_v = v; best_i = pi[w]; }
        }
        out_ids[m] = best_i;
        if (want_prob && m == 0) {
            float total_sum = 0.0f;
            for (int w = 0; w < num_wgs; ++w) {
                float v = pv[w];
                if (v > -1e29f) total_sum += partial_sums[w] * sycl::exp(v - best_v);
            }
            out_max_prob[0] = (total_sum > 0.0f) ? (1.0f / total_sum) : 1.0f;
        }
    });
}

// ============================================================================
// 2. SINGLE-EXPERT / DENSE FUSED GATE+UP+SwiGLU DECODE (M = 1, 256B burst)
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_gu_packed,
    const sycl::half* Scales_gu,
    const sycl::half* Szps_gu,
    sycl::half*       Y_out,
    int N_ff, int K,
    const uint8_t*    Meta_gu_u8) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;

    const int num_n_tiles = N_ff / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);
    constexpr int GRF_SZ = (GROUP_SIZE >= 128) ? 256 : 128;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<GRF_SZ>};

    q.parallel_for(range, props, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t UP_SLM_BASE = SPLIT_K * 64;
        slm_init<2 * SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = esimd_min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_gate(0.0f);
        simd<float, 16> acc_up(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            if (g + 1 < g_end) {
                const int next_kt = (g + 1) * TILES_PER_G;
                prefetch_stream<256>(W_gu_packed + static_cast<size_t>(n_tile * k_tiles + next_kt) * 256);
            }

            simd<float, 16> sc_g, sc_u, szp_g, szp_u;
            load_w4_swiglu_group_meta(Scales_gu, Szps_gu, Meta_gu_u8, n_tile, g_tiles, g, sc_g, sc_u, szp_g, szp_u);

            simd<float, 16> acc_qg(0.0f), acc_qu(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt = g * TILES_PER_G + kt_in_g;

                simd<float, 16> x_vec = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                    W_gu_packed + static_cast<size_t>(n_tile * k_tiles + kt) * 256);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    simd<uint8_t, 16> pg = raw_gu.select<16, 1>(d * 16);
                    acc_qg += x_even * simd<float, 16>(pg & 0x0F);
                    acc_qg += x_odd  * simd<float, 16>(pg >> 4);

                    simd<uint8_t, 16> pu = raw_gu.select<16, 1>(128 + d * 16);
                    acc_qu += x_even * simd<float, 16>(pu & 0x0F);
                    acc_qu += x_odd  * simd<float, 16>(pu >> 4);
                }
            }

            acc_gate += acc_qg * sc_g + x_sum * szp_g;
            acc_up   += acc_qu * sc_u + x_sum * szp_u;
        }

        slm_block_store<float, 16>(sk * 64, acc_gate);
        slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_gate += slm_block_load<float, 16>((sk + stride) * 64);
                acc_up   += slm_block_load<float, 16>(UP_SLM_BASE + (sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(sk * 64, acc_gate);
                    slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
                }
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            simd<float, 16> silu_gate = acc_gate / (1.0f + exp(-acc_gate));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(silu_gate * acc_up));
        }
    });
}

// ============================================================================
// 3. GROUPED MoE FUSED GATE+UP+SwiGLU DECODE (M = 1, Zero Host Sync)
// Launches ALL top_k routed experts (+ optional shared expert if N_ff matches)
// in ONE kernel. Output layout: Y_mid[slot, N_ff].
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_moe_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half*        X,
    const uint8_t* const*    Gu_data_ptrs,
    const sycl::half* const* Gu_sc_ptrs,
    const sycl::half* const* Gu_szp_ptrs,
    const int32_t*           Topk_ids,
    sycl::half*              Y_mid,
    int num_experts,
    int top_k,
    bool include_shared,
    int N_ff,
    int K,
    const uint8_t* const*    Gu_hi_ptrs) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;

    const int num_active  = top_k + (include_shared ? 1 : 0);
    const int num_n_tiles = N_ff / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<2> range(
        sycl::range<2>(num_n_tiles * SPLIT_K, num_active),
        sycl::range<2>(SPLIT_K, 1));
    constexpr int GRF_SZ = (GROUP_SIZE >= 128) ? 256 : 128;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<GRF_SZ>};

    q.parallel_for(range, props, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t UP_SLM_BASE = SPLIT_K * 64;
        slm_init<2 * SPLIT_K * 64>();

        const int n_tile = item.get_group(0);
        const int slot   = item.get_group(1);
        const int sk     = item.get_local_id(0);

        const int expert_id = (slot < top_k) ? Topk_ids[slot] : num_experts;
        const uint8_t*    W_gu   = Gu_data_ptrs[expert_id];
        const uint8_t*    Hi_gu  = Gu_hi_ptrs ? Gu_hi_ptrs[expert_id] : nullptr;
        const sycl::half* Sc_gu  = Gu_sc_ptrs[expert_id];
        const sycl::half* Szp_gu = Gu_szp_ptrs[expert_id];

        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = esimd_min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_gate(0.0f);
        simd<float, 16> acc_up(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            if (g + 1 < g_end) {
                const int next_kt = (g + 1) * TILES_PER_G;
                prefetch_stream<256>(W_gu + static_cast<size_t>(n_tile * k_tiles + next_kt) * 256);
            }

            simd<float, 16> sc_g, sc_u, szp_g, szp_u;
            load_w4_swiglu_group_meta(Sc_gu, Szp_gu, Hi_gu, n_tile, g_tiles, g, sc_g, sc_u, szp_g, szp_u);

            simd<float, 16> acc_qg(0.0f), acc_qu(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt = g * TILES_PER_G + kt_in_g;

                simd<float, 16> x_vec = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                    W_gu + static_cast<size_t>(n_tile * k_tiles + kt) * 256);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    simd<uint8_t, 16> pg = raw_gu.select<16, 1>(d * 16);
                    acc_qg += x_even * simd<float, 16>(pg & 0x0F);
                    acc_qg += x_odd  * simd<float, 16>(pg >> 4);

                    simd<uint8_t, 16> pu = raw_gu.select<16, 1>(128 + d * 16);
                    acc_qu += x_even * simd<float, 16>(pu & 0x0F);
                    acc_qu += x_odd  * simd<float, 16>(pu >> 4);
                }
            }

            acc_gate += acc_qg * sc_g + x_sum * szp_g;
            acc_up   += acc_qu * sc_u + x_sum * szp_u;
        }

        slm_block_store<float, 16>(sk * 64, acc_gate);
        slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_gate += slm_block_load<float, 16>((sk + stride) * 64);
                acc_up   += slm_block_load<float, 16>(UP_SLM_BASE + (sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(sk * 64, acc_gate);
                    slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
                }
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            simd<float, 16> silu_gate = acc_gate / (1.0f + exp(-acc_gate));
            block_store<sycl::half, 16>(
                Y_mid + static_cast<size_t>(slot) * N_ff + n_tile * 16,
                simd<sycl::half, 16>(silu_gate * acc_up));
        }
    });
}

// ============================================================================
// 4. GROUPED MoE DOWN-PROJ + WEIGHTED SUM + RESIDUAL (W4, M = 1)
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_moe_down_reduce_w4_b60(
    sycl::queue& q,
    const sycl::half*        Y_mid,
    const uint8_t* const*    Dn_data_ptrs,
    const sycl::half* const* Dn_sc_ptrs,
    const sycl::half* const* Dn_szp_ptrs,
    const int32_t*           Topk_ids,
    const float*             Topk_weights,
    const sycl::half*        Residual,
    sycl::half*              Y_out,
    int num_experts,
    int top_k,
    bool include_shared,
    bool shared_gated,
    int H,
    int K,
    const uint8_t* const*    Dn_hi_ptrs) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    static_assert(GROUP_SIZE % 32 == 0);
    constexpr int PAIRS_PER_G = GROUP_SIZE / 32;

    const int num_active  = top_k + (include_shared ? 1 : 0);
    const int num_n_tiles = H / 16;
    const int k_pairs     = K / 32;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);
    constexpr int GRF_SZ = (GROUP_SIZE >= 128) ? 256 : 128;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<GRF_SZ>};

    q.parallel_for(range, props, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = esimd_min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_final(0.0f);

        for (int slot = 0; slot < num_active; ++slot) {
            const bool  is_shared = (slot >= top_k);
            const int   expert_id = is_shared ? num_experts : Topk_ids[slot];
            const float route_w   = is_shared ? (shared_gated ? Topk_weights[top_k] : 1.0f) : Topk_weights[slot];

            const sycl::half* X_slot     = Y_mid + static_cast<size_t>(slot) * K;
            const uint8_t*    w_row_base = Dn_data_ptrs[expert_id] + static_cast<size_t>(n_tile) * k_pairs * 256;
            const uint8_t*    Hi_dn      = Dn_hi_ptrs ? Dn_hi_ptrs[expert_id] : nullptr;
            const sycl::half* Sc_dn      = Dn_sc_ptrs[expert_id];
            const sycl::half* Szp_dn     = Dn_szp_ptrs[expert_id];

            simd<float, 16> acc_exp(0.0f);

            for (int g = g_start; g < g_end; ++g) {
                if (g + 1 < g_end) {
                    prefetch_stream<256>(w_row_base + static_cast<size_t>((g + 1) * PAIRS_PER_G) * 256);
                }

                simd<float, 16> sc, szp;
                load_w4_group_meta(Sc_dn, Szp_dn, Hi_dn, n_tile, g_tiles, g, sc, szp);

                simd<float, 16> acc_q(0.0f);
                float x_sum = 0.0f;

                #pragma unroll
                for (int p = 0; p < PAIRS_PER_G; ++p) {
                    const int kp = g * PAIRS_PER_G + p;
                    simd<float, 32>    x_vec = load_cached<sycl::half, 32, 64>(X_slot + kp * 32);
                    simd<uint8_t, 256> raw   = load_stream<uint8_t, 256, 64>(w_row_base + static_cast<size_t>(kp) * 256);

                    x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        simd<uint8_t, 16> packed_row = raw.select<16, 1>(d * 16);
                        float x_even = x_vec[2 * d];
                        float x_odd  = x_vec[2 * d + 1];
                        acc_q += x_even * simd<float, 16>(packed_row & 0x0F);
                        acc_q += x_odd  * simd<float, 16>(packed_row >> 4);
                    }
                }

                acc_exp += acc_q * sc + x_sum * szp;
            }

            acc_final += route_w * acc_exp;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_final, sk);

        if (sk == 0) {
            if (Residual != nullptr) {
                acc_final += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            }
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_final));
        }
    });
}

// ============================================================================
// 5. GROUPED MoE DOWN-PROJ + WEIGHTED SUM + RESIDUAL (Q6_K for Q4_K_M/L Layers)
// ============================================================================
template <int SPLIT_K>
void launch_qwen_moe_down_reduce_q6k_b60(
    sycl::queue& q,
    const sycl::half*        Y_mid,
    const uint8_t* const*    Dn_lo_ptrs,
    const uint8_t* const*    Dn_hi_ptrs,
    const sycl::half* const* Dn_sc_ptrs,
    const int32_t*           Topk_ids,
    const float*             Topk_weights,
    const sycl::half*        Residual,
    sycl::half*              Y_out,
    int num_experts,
    int top_k,
    bool include_shared,
    bool shared_gated,
    int H,
    int K) {

    const int num_active  = top_k + (include_shared ? 1 : 0);
    const int num_n_tiles = H / 16;
    const int k_tiles     = K / 16;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile     = item.get_group(0);
        const int sk         = item.get_local_id(0);
        const int kt_per_thr = (k_tiles + SPLIT_K - 1) / SPLIT_K;
        const int kt_start   = sk * kt_per_thr;
        const int kt_end     = esimd_min(kt_start + kt_per_thr, k_tiles);

        simd<float, 16> acc_final(0.0f);

        for (int slot = 0; slot < num_active; ++slot) {
            const bool  is_shared = (slot >= top_k);
            const int   expert_id = is_shared ? num_experts : Topk_ids[slot];
            const float route_w   = is_shared ? (shared_gated ? Topk_weights[top_k] : 1.0f) : Topk_weights[slot];

            const sycl::half* X_slot = Y_mid + static_cast<size_t>(slot) * K;
            const uint8_t*    W_lo   = Dn_lo_ptrs[expert_id];
            const uint8_t*    W_hi   = Dn_hi_ptrs[expert_id];
            const sycl::half* Sc     = Dn_sc_ptrs[expert_id];

            simd<float, 16> acc_exp(0.0f);

            for (int kt = kt_start; kt < kt_end; ++kt) {
                const size_t tile_idx = static_cast<size_t>(n_tile) * k_tiles + kt;
                simd<float, 16>    sc     = load_stream<sycl::half, 16, 32>(Sc + tile_idx * 16);
                simd<float, 16>    x_vec  = load_cached<sycl::half, 16, 32>(X_slot + kt * 16);
                simd<uint8_t, 128> raw_lo = load_stream<uint8_t, 128, 64>(W_lo + tile_idx * 128);
                simd<uint8_t, 64>  raw_hi = load_stream<uint8_t, 64, 64>(W_hi + tile_idx * 64);

                simd<float, 16> acc_q(0.0f);
                float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                #pragma unroll
                for (int qs = 0; qs < 4; ++qs) {
                    simd<uint8_t, 16> hi  = raw_hi.select<16, 1>(qs * 16);
                    simd<uint8_t, 16> lo0 = raw_lo.select<16, 1>((2 * qs + 0) * 16);
                    simd<uint8_t, 16> lo1 = raw_lo.select<16, 1>((2 * qs + 1) * 16);

                    float x0 = x_vec[4 * qs + 0];
                    float x1 = x_vec[4 * qs + 1];
                    float x2 = x_vec[4 * qs + 2];
                    float x3 = x_vec[4 * qs + 3];
                    acc_q += x0 * simd<float, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                    acc_q += x1 * simd<float, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4));
                    acc_q += x2 * simd<float, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                    acc_q += x3 * simd<float, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4));
                }
                acc_exp += (acc_q - 32.0f * x_sum) * sc;
            }
            acc_final += route_w * acc_exp;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_final, sk);

        if (sk == 0) {
            if (Residual != nullptr) {
                acc_final += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            }
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_final));
        }
    });
}

// ============================================================================
// 6. VECTORIZED F16 SPLIT-K DECODE GEMV (Replaces scalar fallback for w_router)
// ============================================================================
template <int SPLIT_K>
void launch_qwen_f16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* W_f16,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int k_chunks = K / 16;
    sycl::nd_range<1> range(N * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * sizeof(float)>();

        const int row = item.get_group(0);
        const int sk  = item.get_local_id(0);
        const int c_per_thr = (k_chunks + SPLIT_K - 1) / SPLIT_K;
        const int c_start   = sk * c_per_thr;
        const int c_end     = esimd_min(c_start + c_per_thr, k_chunks);

        const sycl::half* w_row = W_f16 + static_cast<size_t>(row) * K;
        simd<float, 16> acc(0.0f);

        for (int c = c_start; c < c_end; ++c) {
            simd<float, 16> xv = load_cached<sycl::half, 16, 32>(X + c * 16);
            simd<float, 16> wv = load_stream<sycl::half, 16, 32>(w_row + c * 16);
            acc += xv * wv;
        }

        float partial = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
        slm_scatter<float, 1>(simd<uint32_t, 1>(sk * sizeof(float)), simd<float, 1>(partial));
        barrier();

        if (sk == 0) {
            simd<float, SPLIT_K> parts = slm_block_load<float, SPLIT_K>(0);
            float total = sycl::ext::intel::esimd::reduce<float>(parts, std::plus<>{});
            if (Bias != nullptr)     total += static_cast<float>(Bias[row]);
            if (Residual != nullptr) total += static_cast<float>(Residual[row]);
            Y_out[row] = static_cast<sycl::half>(total);
        }
    });
}

// 128-GRF Split-K F16 Small-M (2 <= M <= 8) kernel:
// Streams W_f16 ONCE for all M tokens with SPLIT_K threads per output row (saturates 160 XVEs for narrow N)!
template <int SPLIT_K>
void launch_qwen_f16_smallm_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* W_f16,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int M, int N, int K) {

    // Fast 4-row-per-WG path (N%4==0, K%64==0, M<=4): 64 WGs x 16 SK = 1024 threads across 20 Xe-cores,
    // 128B streaming weight bursts, and 4x X reuse in L1 (cuts router GEMV from 4096 to 1024 threads!).
    if ((N % 4 == 0) && (K % 64 == 0) && M <= 4) {
        const int n_blks   = N / 4;
        const int k_chunks = K / 64;
        sycl::nd_range<1> range(static_cast<size_t>(n_blks) * SPLIT_K, SPLIT_K);
        q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<SPLIT_K * 16 * sizeof(float)>();
            const int row0  = static_cast<int>(item.get_group(0)) * 4;
            const int sk    = static_cast<int>(item.get_local_id(0));
            const int c_per = (k_chunks + SPLIT_K - 1) / SPLIT_K;
            const int c_beg = sk * c_per;
            const int c_end = esimd_min(k_chunks, c_beg + c_per);

            const sycl::half* wr0 = W_f16 + static_cast<size_t>(row0 + 0) * K;
            const sycl::half* wr1 = W_f16 + static_cast<size_t>(row0 + 1) * K;
            const sycl::half* wr2 = W_f16 + static_cast<size_t>(row0 + 2) * K;
            const sycl::half* wr3 = W_f16 + static_cast<size_t>(row0 + 3) * K;

            simd<float, 16> s_acc(0.0f); // [m * 4 + r_sub]
            for (int c = c_beg; c < c_end; ++c) {
                const int k = c * 64;
                simd<float, 64> w0 = load_stream<sycl::half, 64, 64>(wr0 + k);
                simd<float, 64> w1 = load_stream<sycl::half, 64, 64>(wr1 + k);
                simd<float, 64> w2 = load_stream<sycl::half, 64, 64>(wr2 + k);
                simd<float, 64> w3 = load_stream<sycl::half, 64, 64>(wr3 + k);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        simd<float, 64> xv = load_cached<sycl::half, 64, 64>(X + static_cast<size_t>(m) * K + k);
                        s_acc[m * 4 + 0] += sycl::ext::intel::esimd::reduce<float>(xv * w0, std::plus<>{});
                        s_acc[m * 4 + 1] += sycl::ext::intel::esimd::reduce<float>(xv * w1, std::plus<>{});
                        s_acc[m * 4 + 2] += sycl::ext::intel::esimd::reduce<float>(xv * w2, std::plus<>{});
                        s_acc[m * 4 + 3] += sycl::ext::intel::esimd::reduce<float>(xv * w3, std::plus<>{});
                    }
                }
            }

            slm_block_store<float, 16>(static_cast<uint32_t>(sk * 16) * sizeof(float), s_acc);
            barrier();

            if (sk == 0) {
                simd<float, 16> tot = s_acc;
                #pragma unroll
                for (int s = 1; s < SPLIT_K; ++s) {
                    tot += slm_block_load<float, 16>(static_cast<uint32_t>(s * 16) * sizeof(float));
                }
                simd<float, 4> bv(0.0f);
                if (Bias != nullptr) bv = load_cached<sycl::half, 4, 8>(Bias + row0);
                for (int m = 0; m < M; ++m) {
                    simd<float, 4> v = tot.select<4, 1>(m * 4) + bv;
                    if (Residual != nullptr) v += simd<float, 4>(load_cached<sycl::half, 4, 8>(Residual + static_cast<size_t>(m) * N + row0));
                    block_store<sycl::half, 4>(Y_out + static_cast<size_t>(m) * N + row0, simd<sycl::half, 4>(v));
                }
            }
        });
        return;
    }

    const int k_chunks = K / 32;
    sycl::nd_range<1> range(static_cast<size_t>(N) * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t MAX_M = 8;
        slm_init<MAX_M * SPLIT_K * sizeof(float)>();
        const int row   = static_cast<int>(item.get_group(0));
        const int sk    = static_cast<int>(item.get_local_id(0));
        const int c_per = (k_chunks + SPLIT_K - 1) / SPLIT_K;
        const int c_beg = sk * c_per;
        const int c_end = esimd_min(k_chunks, c_beg + c_per);

        const sycl::half* w_row = W_f16 + static_cast<size_t>(row) * K;
        simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        simd<float, 32> acc4(0.0f), acc5(0.0f), acc6(0.0f), acc7(0.0f);

        for (int c = c_beg; c < c_end; ++c) {
            const int k = c * 32;
            simd<float, 32> wv = load_stream<sycl::half, 32, 64>(w_row + k);
            acc0 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + k)) * wv;
            if (M > 1) acc1 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + k)) * wv;
            if (M > 2) acc2 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + k)) * wv;
            if (M > 3) acc3 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + k)) * wv;
            if (M > 4) acc4 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + k)) * wv;
            if (M > 5) acc5 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + k)) * wv;
            if (M > 6) acc6 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(6) * K + k)) * wv;
            if (M > 7) acc7 += simd<float, 32>(load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(7) * K + k)) * wv;
        }

        simd<float, 8> local_s(0.0f);
        local_s[0] = sycl::ext::intel::esimd::reduce<float>(acc0, std::plus<>{});
        if (M > 1) local_s[1] = sycl::ext::intel::esimd::reduce<float>(acc1, std::plus<>{});
        if (M > 2) local_s[2] = sycl::ext::intel::esimd::reduce<float>(acc2, std::plus<>{});
        if (M > 3) local_s[3] = sycl::ext::intel::esimd::reduce<float>(acc3, std::plus<>{});
        if (M > 4) local_s[4] = sycl::ext::intel::esimd::reduce<float>(acc4, std::plus<>{});
        if (M > 5) local_s[5] = sycl::ext::intel::esimd::reduce<float>(acc5, std::plus<>{});
        if (M > 6) local_s[6] = sycl::ext::intel::esimd::reduce<float>(acc6, std::plus<>{});
        if (M > 7) local_s[7] = sycl::ext::intel::esimd::reduce<float>(acc7, std::plus<>{});

        slm_block_store<float, 8>(static_cast<uint32_t>(sk * 8) * sizeof(float), local_s);
        barrier();

        if (sk == 0) {
            simd<float, 8> tot = local_s;
            #pragma unroll
            for (int s = 1; s < SPLIT_K; ++s) {
                tot += slm_block_load<float, 8>(static_cast<uint32_t>(s * 8) * sizeof(float));
            }
            float bv = (Bias != nullptr) ? static_cast<float>(Bias[row]) : 0.0f;
            for (int m = 0; m < M; ++m) {
                float v = tot[m] + bv;
                if (Residual != nullptr) v += static_cast<float>(Residual[static_cast<size_t>(m) * N + row]);
                Y_out[static_cast<size_t>(m) * N + row] = static_cast<sycl::half>(v);
            }
        }
    });
}

// ============================================================================
// 7. DEVICE-SIDE PARALLEL ESIMD MoE ROUTER SOFTMAX + TOP-K + SHARED GATE
// 16 threads/token: loads logits ONCE into registers, parallel shared-gate dot,
// parallel 16-way SLM top-k selection (~2 us/layer vs 700 us scalar!).
// ============================================================================
// ============================================================================
// Fused F16 MoE Router GEMV + Softmax + Top-K + Shared-Expert Gate (1 launch!)
// For M <= 8, num_experts in {128, 256}, H % 32 == 0:
// WG = 64 threads per token (4 experts/thread for E=256, 2 for E=128).
// Vectorized 32-wide FP16 K-loop + SLM max/sum/top-k + shared-gate sigmoid.
// ============================================================================
void launch_qwen_moe_router_fused_f16_b60(
    sycl::queue& q,
    const sycl::half* X_norm,
    const sycl::half* W_router_f16,
    int32_t*          Topk_ids,
    float*            Topk_weights,
    int M, int num_experts, int top_k, bool norm_topk_prob,
    const sycl::half* Shared_gate_inp,
    int H) {

    const bool has_sh_gate = (Shared_gate_inp != nullptr && H > 0);
    const int  w_stride    = has_sh_gate ? (top_k + 1) : top_k;
    const int  e_per_t     = num_experts / 64; // 4 for E=256, 2 for E=128
    constexpr int WG       = 64;
    sycl::nd_range<1> ndr(static_cast<size_t>(M) * WG, WG);

    q.parallel_for(ndr, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // SLM: [0..255] float[64] vals, [256..511] int32[64] idxs, [512..515] win_id
        slm_init<576>();
        const int m   = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        const sycl::half* x_row = X_norm       + static_cast<size_t>(m) * H;
        int32_t* ids_out        = Topk_ids     + static_cast<size_t>(m) * top_k;
        float*   w_out          = Topk_weights + static_cast<size_t>(m) * w_stride;
        const int e_base        = tid * e_per_t;

        simd<float, 32> p0(0.0f), p1(0.0f), p2(0.0f), p3(0.0f);
        simd<float, 32> p_sh(0.0f);
        const sycl::half* w0 = W_router_f16 + static_cast<size_t>(e_base + 0) * H;
        const sycl::half* w1 = W_router_f16 + static_cast<size_t>(e_base + 1) * H;
        const sycl::half* w2 = (e_per_t > 2) ? (W_router_f16 + static_cast<size_t>(e_base + 2) * H) : w0;
        const sycl::half* w3 = (e_per_t > 3) ? (W_router_f16 + static_cast<size_t>(e_base + 3) * H) : w0;

        for (int k = 0; k < H; k += 32) {
            simd<float, 32> xv = load_cached<sycl::half, 32, 64>(x_row + k);
            p0 += xv * simd<float, 32>(load_stream<sycl::half, 32, 64>(w0 + k));
            p1 += xv * simd<float, 32>(load_stream<sycl::half, 32, 64>(w1 + k));
            if (e_per_t > 2) {
                p2 += xv * simd<float, 32>(load_stream<sycl::half, 32, 64>(w2 + k));
                p3 += xv * simd<float, 32>(load_stream<sycl::half, 32, 64>(w3 + k));
            }
            if (has_sh_gate && tid == 0) {
                p_sh += xv * simd<float, 32>(load_cached<sycl::half, 32, 64>(Shared_gate_inp + k));
            }
        }

        float v[4];
        v[0] = sycl::ext::intel::esimd::reduce<float>(p0, std::plus<>{});
        v[1] = sycl::ext::intel::esimd::reduce<float>(p1, std::plus<>{});
        v[2] = (e_per_t > 2) ? sycl::ext::intel::esimd::reduce<float>(p2, std::plus<>{}) : -1e30f;
        v[3] = (e_per_t > 3) ? sycl::ext::intel::esimd::reduce<float>(p3, std::plus<>{}) : -1e30f;

        // 1. Parallel max across 64 threads
        float lmax = v[0];
        if (v[1] > lmax) lmax = v[1];
        if (e_per_t > 2 && v[2] > lmax) lmax = v[2];
        if (e_per_t > 3 && v[3] > lmax) lmax = v[3];
        slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(tid) * 4), simd<float, 1>(lmax));
        barrier();
        simd<float, 64> all_max = slm_block_load<float, 64>(0);
        float max_l = hmax<float>(all_max);

        // 2. Parallel exp & sum across 64 threads
        float lsum = sycl::exp(v[0] - max_l) + sycl::exp(v[1] - max_l);
        if (e_per_t > 2) lsum += sycl::exp(v[2] - max_l);
        if (e_per_t > 3) lsum += sycl::exp(v[3] - max_l);
        slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(tid) * 4), simd<float, 1>(lsum));
        barrier();
        float inv_sum = 1.0f / sycl::ext::intel::esimd::reduce<float>(slm_block_load<float, 64>(0), std::plus<>{});

        // 3. Parallel top-k selection in registers + SLM
        float cur_v[4] = {v[0], v[1], v[2], v[3]};
        float topk_sum = 0.0f;
        float picked_probs[16];
        for (int k = 0; k < top_k; ++k) {
            float my_best = cur_v[0];
            int32_t my_idx = e_base;
            if (cur_v[1] > my_best) { my_best = cur_v[1]; my_idx = e_base + 1; }
            if (e_per_t > 2 && cur_v[2] > my_best) { my_best = cur_v[2]; my_idx = e_base + 2; }
            if (e_per_t > 3 && cur_v[3] > my_best) { my_best = cur_v[3]; my_idx = e_base + 3; }

            slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(tid) * 4), simd<float, 1>(my_best));
            slm_scatter<int32_t, 1>(simd<uint32_t, 1>(256u + static_cast<uint32_t>(tid) * 4), simd<int32_t, 1>(my_idx));
            barrier();

            if (tid == 0) {
                simd<float, 64>   vals = slm_block_load<float, 64>(0);
                simd<int32_t, 64> idxs = slm_block_load<int32_t, 64>(256);
                float g_best = -1e30f;
                int32_t g_id = 0;
                for (int t = 0; t < 64; ++t) {
                    float vt = vals[t];
                    if (vt > g_best) { g_best = vt; g_id = idxs[t]; }
                }
                ids_out[k] = g_id;
                float prob = sycl::exp(g_best - max_l) * inv_sum;
                picked_probs[k] = prob;
                topk_sum += prob;
                slm_scatter<int32_t, 1>(simd<uint32_t, 1>(512u), simd<int32_t, 1>(g_id));
            }
            barrier();
            int32_t win_id = slm_gather<int32_t, 1>(simd<uint32_t, 1>(512u))[0];
            if (win_id >= e_base && win_id < e_base + e_per_t) {
                cur_v[win_id - e_base] = -1e30f;
            }
        }

        if (tid == 0) {
            float inv_topk = (norm_topk_prob && topk_sum > 0.0f) ? (1.0f / topk_sum) : 1.0f;
            for (int k = 0; k < top_k; ++k) {
                w_out[k] = picked_probs[k] * inv_topk;
            }
            if (has_sh_gate) {
                float sh_dot = sycl::ext::intel::esimd::reduce<float>(p_sh, std::plus<>{});
                w_out[top_k] = 1.0f / (1.0f + sycl::exp(-sh_dot));
            }
        }
    });
}

void launch_qwen_moe_router_topk_b60(
    sycl::queue& q,
    const sycl::half* Router_logits,
    int32_t*          Topk_ids,
    float*            Topk_weights,
    int M, int num_experts, int top_k, bool norm_topk_prob,
    const sycl::half* X_norm,
    const sycl::half* Shared_gate_inp,
    int H) {

    const bool has_sh_gate = (X_norm != nullptr && Shared_gate_inp != nullptr && H > 0);
    const int w_stride = has_sh_gate ? (top_k + 1) : top_k;

    // Fast path for num_experts <= 256 and multiple of 16 (Qwen3-MoE 128, Qwen4-A3B 256)
    if (num_experts <= 256 && (num_experts % 16 == 0)) {
        constexpr int WG = 16;
        sycl::nd_range<1> ndr(static_cast<size_t>(M) * WG, WG);
        q.parallel_for(ndr, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            // SLM layout: [0..63] float[16] scratch, [64..127] int32[16] scratch, [128..131] best_id
            slm_init<256>();
            const int m   = item.get_group(0);
            const int tid = item.get_local_id(0);
            const sycl::half* row = Router_logits + static_cast<size_t>(m) * num_experts;
            int32_t* ids_out      = Topk_ids      + static_cast<size_t>(m) * top_k;
            float*   w_out        = Topk_weights  + static_cast<size_t>(m) * w_stride;

            // 1. Load 16 logits per thread ONCE into registers
            const int e_base = tid * 16;
            const bool active = (e_base < num_experts);
            simd<float, 16> v(-1e30f);
            if (active) {
                v = load_cached<sycl::half, 16, 32>(row + e_base);
            }

            // 2. Parallel max reduction across 16 threads
            float lmax = hmax<float>(v);
            slm_scatter<float, 1>(simd<uint32_t, 1>(tid * 4), simd<float, 1>(lmax));
            barrier();
            float max_l = hmax<float>(slm_block_load<float, 16>(0));

            // 3. Parallel exp & sum reduction
            simd<float, 16> ex = active ? exp(v - max_l) : simd<float, 16>(0.0f);
            float lsum = sycl::ext::intel::esimd::reduce<float>(ex, std::plus<>{});
            slm_scatter<float, 1>(simd<uint32_t, 1>(tid * 4), simd<float, 1>(lsum));
            barrier();
            float inv_sum = 1.0f / sycl::ext::intel::esimd::reduce<float>(slm_block_load<float, 16>(0), std::plus<>{});

            // 4. Parallel top-k selection in registers (zero global re-reads!)
            simd<float, 16> cur_v = v;
            float topk_sum = 0.0f;
            float picked_probs[16]; // supports top_k <= 16
            for (int k = 0; k < top_k; ++k) {
                float my_best = hmax<float>(cur_v);
                int32_t my_idx = e_base;
                if (active) {
                    #pragma unroll
                    for (int lane = 0; lane < 16; ++lane) {
                        if (cur_v[lane] == my_best) { my_idx = e_base + lane; break; }
                    }
                }
                slm_scatter<float, 1>(simd<uint32_t, 1>(tid * 4), simd<float, 1>(my_best));
                slm_scatter<int32_t, 1>(simd<uint32_t, 1>(64 + tid * 4), simd<int32_t, 1>(my_idx));
                barrier();

                if (tid == 0) {
                    simd<float, 16>   vals = slm_block_load<float, 16>(0);
                    simd<int32_t, 16> idxs = slm_block_load<int32_t, 16>(64);
                    float g_best = -1e30f;
                    int32_t g_id = 0;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        if (vals[t] > g_best) { g_best = vals[t]; g_id = idxs[t]; }
                    }
                    ids_out[k] = g_id;
                    float prob = sycl::exp(g_best - max_l) * inv_sum;
                    picked_probs[k] = prob;
                    topk_sum += prob;
                    slm_scatter<int32_t, 1>(simd<uint32_t, 1>(128), simd<int32_t, 1>(g_id));
                }
                barrier();
                int32_t win_id = slm_gather<int32_t, 1>(simd<uint32_t, 1>(128))[0];
                if (win_id >= e_base && win_id < e_base + 16) {
                    cur_v[win_id - e_base] = -1e30f;
                }
            }

            if (tid == 0) {
                float scale = (norm_topk_prob && topk_sum > 1e-8f) ? (1.0f / topk_sum) : 1.0f;
                for (int k = 0; k < top_k; ++k) {
                    w_out[k] = picked_probs[k] * scale;
                }
            }

            // 5. Parallel Qwen4 shared-expert scalar sigmoid gate across all 16 threads
            if (has_sh_gate) {
                const sycl::half* xm = X_norm + static_cast<size_t>(m) * H;
                const int chunks = H / 16;
                simd<float, 16> acc(0.0f);
                for (int c = tid; c < chunks; c += WG) {
                    simd<float, 16> xv = load_cached<sycl::half, 16, 32>(xm + c * 16);
                    simd<float, 16> gv = load_cached<sycl::half, 16, 32>(Shared_gate_inp + c * 16);
                    acc += xv * gv;
                }
                float ldot = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
                slm_scatter<float, 1>(simd<uint32_t, 1>(tid * 4), simd<float, 1>(ldot));
                barrier();
                if (tid == 0) {
                    float dot = sycl::ext::intel::esimd::reduce<float>(slm_block_load<float, 16>(0), std::plus<>{});
                    w_out[top_k] = 1.0f / (1.0f + sycl::exp(-dot));
                }
            }
        });
        return;
    }

    q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
        const int m = idx.get_id(0);
        const sycl::half* row = Router_logits + static_cast<size_t>(m) * num_experts;
        int32_t* ids_out      = Topk_ids      + static_cast<size_t>(m) * top_k;
        float*   w_out        = Topk_weights  + static_cast<size_t>(m) * w_stride;

        float max_l = -1e30f;
        for (int e = 0; e < num_experts; e += 16) {
            if (e + 16 <= num_experts) {
                simd<float, 16> v = load_cached<sycl::half, 16, 32>(row + e);
                max_l = esimd_maxf(max_l, hmax<float>(v));
            } else {
                for (int r = e; r < num_experts; ++r) max_l = esimd_maxf(max_l, static_cast<float>(row[r]));
            }
        }

        float sum_exp = 0.0f;
        for (int e = 0; e < num_experts; e += 16) {
            if (e + 16 <= num_experts) {
                simd<float, 16> v = load_cached<sycl::half, 16, 32>(row + e);
                sum_exp += sycl::ext::intel::esimd::reduce<float>(exp(v - max_l), std::plus<>{});
            } else {
                for (int r = e; r < num_experts; ++r) sum_exp += sycl::exp(static_cast<float>(row[r]) - max_l);
            }
        }
        const float inv_sum = 1.0f / sum_exp;

        float topk_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_val = -1e30f;
            int   best_id  = 0;

            for (int e = 0; e < num_experts; ++e) {
                float v = static_cast<float>(row[e]);
                bool already_picked = false;
                for (int p = 0; p < k; ++p) {
                    if (ids_out[p] == e) { already_picked = true; break; }
                }
                if (!already_picked && v > best_val) {
                    best_val = v;
                    best_id  = e;
                }
            }
            ids_out[k] = best_id;
            float prob = sycl::exp(best_val - max_l) * inv_sum;
            w_out[k]   = prob;
            topk_sum  += prob;
        }

        if (norm_topk_prob && topk_sum > 1e-8f) {
            const float inv_topk = 1.0f / topk_sum;
            for (int k = 0; k < top_k; ++k) w_out[k] *= inv_topk;
        }

        // Fused Qwen4 shared-expert scalar sigmoid gate: w_out[top_k] = sigmoid(dot(x_norm, shared_gate_inp))
        if (has_sh_gate) {
            const sycl::half* xm = X_norm + static_cast<size_t>(m) * H;
            simd<float, 16> acc(0.0f);
            for (int d = 0; d < H; d += 16) {
                simd<float, 16> xv = load_cached<sycl::half, 16, 32>(xm + d);
                simd<float, 16> gv = load_cached<sycl::half, 16, 32>(Shared_gate_inp + d);
                acc += xv * gv;
            }
            float dot = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
            w_out[top_k] = 1.0f / (1.0f + sycl::exp(-dot));
        }
    });
}

// ============================================================================
// 8. UPGRADED Q6_K & Q8_0 SPLIT-K DECODE KERNELS (256B streaming bursts)
// Fixes the 16x 16-byte LSC load penalty in Q8_0.
// ============================================================================
template <int SPLIT_K>
void launch_qwen_q6k_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_lo,
    const uint8_t*    W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile     = item.get_group(0);
        const int sk         = item.get_local_id(0);
        const int kt_per_thr = (k_tiles + SPLIT_K - 1) / SPLIT_K;
        const int kt_start   = sk * kt_per_thr;
        const int kt_end     = esimd_min(kt_start + kt_per_thr, k_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int kt = kt_start; kt < kt_end; ++kt) {
            const size_t tile_idx = static_cast<size_t>(n_tile) * k_tiles + kt;
            if (kt + 1 < kt_end) {
                prefetch_stream<128>(W_lo + (tile_idx + 1) * 128);
            }

            simd<float, 16>    sc     = load_stream<sycl::half, 16, 32>(Scales + tile_idx * 16);
            simd<float, 16>    x_vec  = load_cached<sycl::half, 16, 32>(X + kt * 16);
            simd<uint8_t, 128> raw_lo = load_stream<uint8_t, 128, 64>(W_lo + tile_idx * 128);
            simd<uint8_t, 64>  raw_hi = load_stream<uint8_t, 64, 64>(W_hi + tile_idx * 64);

            simd<float, 16> acc_q(0.0f);
            float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                simd<uint8_t, 16> hi  = raw_hi.select<16, 1>(qs * 16);
                simd<uint8_t, 16> lo0 = raw_lo.select<16, 1>((2 * qs + 0) * 16);
                simd<uint8_t, 16> lo1 = raw_lo.select<16, 1>((2 * qs + 1) * 16);

                float x0 = x_vec[4 * qs + 0];
                float x1 = x_vec[4 * qs + 1];
                float x2 = x_vec[4 * qs + 2];
                float x3 = x_vec[4 * qs + 3];
                acc_q += x0 * simd<float, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                acc_q += x1 * simd<float, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4));
                acc_q += x2 * simd<float, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                acc_q += x3 * simd<float, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4));
            }
            acc_total += (acc_q - 32.0f * x_sum) * sc;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_total, sk);

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}


template <int SPLIT_K>
void launch_qwen_q8_0_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const int8_t*     W_i8,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = K / 32;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = esimd_min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            if (g + 1 < g_end) {
                prefetch_stream<256>(W_i8 + (static_cast<size_t>(n_tile) * k_tiles + (g + 1) * 2) * 256);
            }
            simd<float, 16> sc    = load_meta<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
            simd<float, 32> x_vec = load_cached<sycl::half, 32, 64>(X + g * 32);
            simd<float, 16> acc_q(0.0f);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = g * 2 + sub;
                // Single 256B streaming burst replaces 16x 16B loads
                simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                    W_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);

                #pragma unroll
                for (int k_in = 0; k_in < 16; ++k_in) {
                    float xv = x_vec[sub * 16 + k_in];
                    acc_q += xv * simd<float, 16>(w_tile.select<16, 1>(k_in * 16));
                }
            }
            acc_total += acc_q * sc;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_total, sk);

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}


// ============================================================================
// 9. DEDICATED HIGH-OCCUPANCY LM_HEAD GEMV (SPLIT_K = 1, Zero SLM/Barrier)
// Used when N >= 16384 (e.g. Qwen4 248K vocab = 15,520 threads = 97 thr/XVE).
// ============================================================================
void launch_qwen_q6k_decode_nosplit_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_lo,
    const uint8_t*    W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = k_tiles / 2; // 2x K-unrolled (32 K-elems -> 256B W_lo + 128B W_hi + 64B Scales)
    constexpr int WG      = 16;
    const int global_sz   = ((num_n_tiles + WG - 1) / WG) * WG;

    // Explicit WG=16 co-schedules 16 adjacent n_tiles per Xe-core so all 16 threads share X in L1!
    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int n_tile = item.get_global_id(0);
        if (n_tile >= num_n_tiles) return;
        const size_t row_base = static_cast<size_t>(n_tile) * k_tiles;
        simd<float, 16> acc_total(0.0f);

        if (g_tiles > 0) {
            simd<sycl::half, 32> sc_cur = load_stream<sycl::half, 32, 64>(Scales + row_base * 16);
            simd<uint8_t, 256>   lo_cur = load_stream<uint8_t, 256, 64>(W_lo + row_base * 128);
            simd<uint8_t, 128>   hi_cur = load_stream<uint8_t, 128, 64>(W_hi + row_base * 64);

            for (int g = 0; g < g_tiles; ++g) {
                simd<sycl::half, 32> sc_next;
                simd<uint8_t, 256>   lo_next;
                simd<uint8_t, 128>   hi_next;
                if (g + 1 < g_tiles) {
                    const size_t next_idx = row_base + (g + 1) * 2;
                    sc_next = load_stream<sycl::half, 32, 64>(Scales + next_idx * 16);
                    lo_next = load_stream<uint8_t, 256, 64>(W_lo + next_idx * 128);
                    hi_next = load_stream<uint8_t, 128, 64>(W_hi + next_idx * 64);
                }

                simd<float, 32> x_pair = load_cached<sycl::half, 32, 64>(X + g * 32);

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    simd<float, 16> sc    = sc_cur.select<16, 1>(sub * 16);
                    simd<float, 16> x_vec = x_pair.select<16, 1>(sub * 16);
                    simd<float, 16> acc_q(0.0f);
                    float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                    const int lo_base = sub * 128;
                    const int hi_base = sub * 64;
                    #pragma unroll
                    for (int qs = 0; qs < 4; ++qs) {
                        simd<uint8_t, 16> hi  = hi_cur.select<16, 1>(hi_base + qs * 16);
                        simd<uint8_t, 16> lo0 = lo_cur.select<16, 1>(lo_base + (2 * qs + 0) * 16);
                        simd<uint8_t, 16> lo1 = lo_cur.select<16, 1>(lo_base + (2 * qs + 1) * 16);

                        simd<uint8_t, 16> q0 = (lo0 & 0x0F) | ((hi & 0x03) << 4);
                        simd<uint8_t, 16> q1 = (lo0 >> 4)   | (((hi >> 2) & 0x03) << 4);
                        simd<uint8_t, 16> q2 = (lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4);
                        simd<uint8_t, 16> q3 = (lo1 >> 4)   | (((hi >> 6) & 0x03) << 4);

                        float xv0 = x_vec[4 * qs + 0];
                        float xv1 = x_vec[4 * qs + 1];
                        float xv2 = x_vec[4 * qs + 2];
                        float xv3 = x_vec[4 * qs + 3];
                        acc_q += xv0 * simd<float, 16>(q0);
                        acc_q += xv1 * simd<float, 16>(q1);
                        acc_q += xv2 * simd<float, 16>(q2);
                        acc_q += xv3 * simd<float, 16>(q3);
                    }
                    acc_total += (acc_q - 32.0f * x_sum) * sc;
                }
                sc_cur = sc_next;
                lo_cur = lo_next;
                hi_cur = hi_next;
            }
        }

        if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
        if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
        block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
    });
}

// 128-GRF multi-row (2 <= M <= 6) Q6_K nosplit for large-N (lm_head) verify:
// Streams 256B W_lo + 128B W_hi + 64B Scales ONCE for all M tokens!
void launch_qwen_q6k_decode_nosplit_batch_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_lo,
    const uint8_t*    W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int M, int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = k_tiles / 2;
    constexpr int WG      = 16;
    const int global_sz   = ((num_n_tiles + WG - 1) / WG) * WG;

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int n_tile = static_cast<int>(item.get_global_id(0));
        if (n_tile >= num_n_tiles) return;
        const size_t row_base = static_cast<size_t>(n_tile) * k_tiles;

        simd<float, 16> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f), acc4(0.0f), acc5(0.0f);

        if (g_tiles > 0) {
            simd<sycl::half, 32> sc_cur = load_stream<sycl::half, 32, 64>(Scales + row_base * 16);
            simd<uint8_t, 256>   lo_cur = load_stream<uint8_t, 256, 64>(W_lo + row_base * 128);
            simd<uint8_t, 128>   hi_cur = load_stream<uint8_t, 128, 64>(W_hi + row_base * 64);

            for (int g = 0; g < g_tiles; ++g) {
                simd<sycl::half, 32> sc_next;
                simd<uint8_t, 256>   lo_next;
                simd<uint8_t, 128>   hi_next;
                if (g + 1 < g_tiles) {
                    const size_t next_idx = row_base + (g + 1) * 2;
                    sc_next = load_stream<sycl::half, 32, 64>(Scales + next_idx * 16);
                    lo_next = load_stream<uint8_t, 256, 64>(W_lo + next_idx * 128);
                    hi_next = load_stream<uint8_t, 128, 64>(W_hi + next_idx * 64);
                }

                simd<float, 32> xp0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                simd<float, 32> xp1(0.0f), xp2(0.0f), xp3(0.0f), xp4(0.0f), xp5(0.0f);
                if (M > 1) xp1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                if (M > 2) xp2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                if (M > 3) xp3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                if (M > 4) xp4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                if (M > 5) xp5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    simd<float, 16> sc = sc_cur.select<16, 1>(sub * 16);
                    simd<float, 16> x0 = xp0.select<16, 1>(sub * 16);
                    simd<float, 16> x1 = xp1.select<16, 1>(sub * 16);
                    simd<float, 16> x2 = xp2.select<16, 1>(sub * 16);
                    simd<float, 16> x3 = xp3.select<16, 1>(sub * 16);
                    simd<float, 16> x4 = xp4.select<16, 1>(sub * 16);
                    simd<float, 16> x5 = xp5.select<16, 1>(sub * 16);

                    float xs0 = sycl::ext::intel::esimd::reduce<float>(x0, std::plus<>{});
                    float xs1 = (M > 1) ? sycl::ext::intel::esimd::reduce<float>(x1, std::plus<>{}) : 0.0f;
                    float xs2 = (M > 2) ? sycl::ext::intel::esimd::reduce<float>(x2, std::plus<>{}) : 0.0f;
                    float xs3 = (M > 3) ? sycl::ext::intel::esimd::reduce<float>(x3, std::plus<>{}) : 0.0f;
                    float xs4 = (M > 4) ? sycl::ext::intel::esimd::reduce<float>(x4, std::plus<>{}) : 0.0f;
                    float xs5 = (M > 5) ? sycl::ext::intel::esimd::reduce<float>(x5, std::plus<>{}) : 0.0f;

                    simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                    const int lo_base = sub * 128;
                    const int hi_base = sub * 64;
                    #pragma unroll
                    for (int qs = 0; qs < 4; ++qs) {
                        simd<uint8_t, 16> hi  = hi_cur.select<16, 1>(hi_base + qs * 16);
                        simd<uint8_t, 16> lo0 = lo_cur.select<16, 1>(lo_base + (2 * qs + 0) * 16);
                        simd<uint8_t, 16> lo1 = lo_cur.select<16, 1>(lo_base + (2 * qs + 1) * 16);

                        simd<float, 16> w0 = simd<uint8_t, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                        simd<float, 16> w1 = simd<uint8_t, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4));
                        simd<float, 16> w2 = simd<uint8_t, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                        simd<float, 16> w3 = simd<uint8_t, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4));

                        float a0 = x0[4 * qs + 0], a1 = x0[4 * qs + 1], a2 = x0[4 * qs + 2], a3 = x0[4 * qs + 3];
                        q0 += a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3;
                        if (M > 1) {
                            float b0 = x1[4 * qs + 0], b1 = x1[4 * qs + 1], b2 = x1[4 * qs + 2], b3 = x1[4 * qs + 3];
                            q1 += b0 * w0 + b1 * w1 + b2 * w2 + b3 * w3;
                        }
                        if (M > 2) {
                            float c0 = x2[4 * qs + 0], c1 = x2[4 * qs + 1], c2 = x2[4 * qs + 2], c3 = x2[4 * qs + 3];
                            q2 += c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3;
                        }
                        if (M > 3) {
                            float d0 = x3[4 * qs + 0], d1 = x3[4 * qs + 1], d2 = x3[4 * qs + 2], d3 = x3[4 * qs + 3];
                            q3 += d0 * w0 + d1 * w1 + d2 * w2 + d3 * w3;
                        }
                        if (M > 4) {
                            float e0 = x4[4 * qs + 0], e1 = x4[4 * qs + 1], e2 = x4[4 * qs + 2], e3 = x4[4 * qs + 3];
                            q4 += e0 * w0 + e1 * w1 + e2 * w2 + e3 * w3;
                        }
                        if (M > 5) {
                            float f0 = x5[4 * qs + 0], f1 = x5[4 * qs + 1], f2 = x5[4 * qs + 2], f3 = x5[4 * qs + 3];
                            q5 += f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3;
                        }
                    }
                    acc0 += (q0 - 32.0f * xs0) * sc;
                    if (M > 1) acc1 += (q1 - 32.0f * xs1) * sc;
                    if (M > 2) acc2 += (q2 - 32.0f * xs2) * sc;
                    if (M > 3) acc3 += (q3 - 32.0f * xs3) * sc;
                    if (M > 4) acc4 += (q4 - 32.0f * xs4) * sc;
                    if (M > 5) acc5 += (q5 - 32.0f * xs5) * sc;
                }
                sc_cur = sc_next;
                lo_cur = lo_next;
                hi_cur = hi_next;
            }
        }

        simd<float, 16> bias_v(0.0f);
        if (Bias != nullptr) bias_v = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
        {
            simd<float, 16> v = acc0 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 1) {
            simd<float, 16> v = acc1 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(1) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(1) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 2) {
            simd<float, 16> v = acc2 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(2) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(2) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 3) {
            simd<float, 16> v = acc3 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(3) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(3) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 4) {
            simd<float, 16> v = acc4 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(4) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(4) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 5) {
            simd<float, 16> v = acc5 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(5) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(5) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
    });
}

// Fused Q6_K Nosplit (1 <= M <= 8) + Stage-1/Stage-2 Argmax (+ optional max_prob for M=1).
// Eliminates writing & re-reading [M, vocab_size] FP16 logits (~2.5 MB/verify step on 248K vocab).
void launch_qwen_q6k_decode_nosplit_batch_argmax_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_lo,
    const uint8_t*    W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    int M, int N, int K, int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_ids,
    float*   partial_sums,
    float*   out_max_prob) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = k_tiles / 2;
    constexpr int WG      = 16;
    const int num_wgs     = (num_n_tiles + WG - 1) / WG;
    const int global_sz   = num_wgs * WG;
    const bool want_prob  = (M == 1 && partial_sums != nullptr && out_max_prob != nullptr);

    auto run_q6k_batch = [&](auto max_m_tag) {
        constexpr int MAX_M = decltype(max_m_tag)::value;
        auto kernel_body = [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<8 * WG * 8 + WG * 4>();
            const int n_tile = static_cast<int>(item.get_global_id(0));
            const int lid    = static_cast<int>(item.get_local_id(0));
            const int wg     = static_cast<int>(item.get_group(0));

            simd<float, 16> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
            simd<float, 16> acc4(0.0f), acc5(0.0f), acc6(0.0f), acc7(0.0f);
            if (n_tile < num_n_tiles && g_tiles > 0) {
                const size_t row_base = static_cast<size_t>(n_tile) * k_tiles;
                simd<sycl::half, 32> sc_cur = load_stream<sycl::half, 32, 64>(Scales + row_base * 16);
                simd<uint8_t, 256>   lo_cur = load_stream<uint8_t, 256, 64>(W_lo + row_base * 128);
                simd<uint8_t, 128>   hi_cur = load_stream<uint8_t, 128, 64>(W_hi + row_base * 64);

                for (int g = 0; g < g_tiles; ++g) {
                    simd<sycl::half, 32> sc_next;
                    simd<uint8_t, 256>   lo_next;
                    simd<uint8_t, 128>   hi_next;
                    if (g + 1 < g_tiles) {
                        const size_t next_idx = row_base + static_cast<size_t>(g + 1) * 2;
                        sc_next = load_stream<sycl::half, 32, 64>(Scales + next_idx * 16);
                        lo_next = load_stream<uint8_t, 256, 64>(W_lo + next_idx * 128);
                        hi_next = load_stream<uint8_t, 128, 64>(W_hi + next_idx * 64);
                    }

                    simd<float, 32> xp0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                    simd<float, 32> xp1(0.0f), xp2(0.0f), xp3(0.0f), xp4(0.0f);
                    simd<float, 32> xp5(0.0f), xp6(0.0f), xp7(0.0f);
                    if (M > 1) xp1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                    if (M > 2) xp2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                    if (M > 3) xp3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                    if constexpr (MAX_M > 4) {
                        if (M > 4) xp4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                        if (M > 5) xp5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);
                    }
                    if constexpr (MAX_M > 6) {
                        if (M > 6) xp6 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(6) * K + g * 32);
                        if (M > 7) xp7 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(7) * K + g * 32);
                    }

                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        simd<float, 16> sc = sc_cur.select<16, 1>(sub * 16);
                        simd<float, 16> x0 = xp0.select<16, 1>(sub * 16);
                        simd<float, 16> x1 = xp1.select<16, 1>(sub * 16);
                        simd<float, 16> x2 = xp2.select<16, 1>(sub * 16);
                        simd<float, 16> x3 = xp3.select<16, 1>(sub * 16);

                        float xs0 = sycl::ext::intel::esimd::reduce<float>(x0, std::plus<>{});
                        float xs1 = (M > 1) ? sycl::ext::intel::esimd::reduce<float>(x1, std::plus<>{}) : 0.0f;
                        float xs2 = (M > 2) ? sycl::ext::intel::esimd::reduce<float>(x2, std::plus<>{}) : 0.0f;
                        float xs3 = (M > 3) ? sycl::ext::intel::esimd::reduce<float>(x3, std::plus<>{}) : 0.0f;
                        simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f);
                        simd<float, 16> q4(0.0f), q5(0.0f), q6(0.0f), q7(0.0f);
                        float xs4 = 0.0f, xs5 = 0.0f, xs6 = 0.0f, xs7 = 0.0f;
                        simd<float, 16> x4(0.0f), x5(0.0f), x6(0.0f), x7(0.0f);
                        if constexpr (MAX_M > 4) {
                            x4 = xp4.select<16, 1>(sub * 16); x5 = xp5.select<16, 1>(sub * 16);
                            xs4 = (M > 4) ? sycl::ext::intel::esimd::reduce<float>(x4, std::plus<>{}) : 0.0f;
                            xs5 = (M > 5) ? sycl::ext::intel::esimd::reduce<float>(x5, std::plus<>{}) : 0.0f;
                        }
                        if constexpr (MAX_M > 6) {
                            x6 = xp6.select<16, 1>(sub * 16); x7 = xp7.select<16, 1>(sub * 16);
                            xs6 = (M > 6) ? sycl::ext::intel::esimd::reduce<float>(x6, std::plus<>{}) : 0.0f;
                            xs7 = (M > 7) ? sycl::ext::intel::esimd::reduce<float>(x7, std::plus<>{}) : 0.0f;
                        }

                        const int lo_base = sub * 128;
                        const int hi_base = sub * 64;
                        #pragma unroll
                        for (int qs = 0; qs < 4; ++qs) {
                            simd<uint8_t, 16> hi  = hi_cur.select<16, 1>(hi_base + qs * 16);
                            simd<uint8_t, 16> lo0 = lo_cur.select<16, 1>(lo_base + (2 * qs + 0) * 16);
                            simd<uint8_t, 16> lo1 = lo_cur.select<16, 1>(lo_base + (2 * qs + 1) * 16);

                            simd<float, 16> w0 = simd<uint8_t, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                            simd<float, 16> w1 = simd<uint8_t, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4));
                            simd<float, 16> w2 = simd<uint8_t, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                            simd<float, 16> w3 = simd<uint8_t, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4));

                            float a0 = x0[4 * qs + 0], a1 = x0[4 * qs + 1], a2 = x0[4 * qs + 2], a3 = x0[4 * qs + 3];
                            q0 += a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3;
                            if (M > 1) { float b0 = x1[4 * qs + 0], b1 = x1[4 * qs + 1], b2 = x1[4 * qs + 2], b3 = x1[4 * qs + 3]; q1 += b0 * w0 + b1 * w1 + b2 * w2 + b3 * w3; }
                            if (M > 2) { float c0 = x2[4 * qs + 0], c1 = x2[4 * qs + 1], c2 = x2[4 * qs + 2], c3 = x2[4 * qs + 3]; q2 += c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3; }
                            if (M > 3) { float d0 = x3[4 * qs + 0], d1 = x3[4 * qs + 1], d2 = x3[4 * qs + 2], d3 = x3[4 * qs + 3]; q3 += d0 * w0 + d1 * w1 + d2 * w2 + d3 * w3; }
                            if constexpr (MAX_M > 4) {
                                if (M > 4) { float e0 = x4[4 * qs + 0], e1 = x4[4 * qs + 1], e2 = x4[4 * qs + 2], e3 = x4[4 * qs + 3]; q4 += e0 * w0 + e1 * w1 + e2 * w2 + e3 * w3; }
                                if (M > 5) { float f0 = x5[4 * qs + 0], f1 = x5[4 * qs + 1], f2 = x5[4 * qs + 2], f3 = x5[4 * qs + 3]; q5 += f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3; }
                            }
                            if constexpr (MAX_M > 6) {
                                if (M > 6) { float g0 = x6[4 * qs + 0], g1 = x6[4 * qs + 1], g2 = x6[4 * qs + 2], g3 = x6[4 * qs + 3]; q6 += g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3; }
                                if (M > 7) { float h0 = x7[4 * qs + 0], h1 = x7[4 * qs + 1], h2 = x7[4 * qs + 2], h3 = x7[4 * qs + 3]; q7 += h0 * w0 + h1 * w1 + h2 * w2 + h3 * w3; }
                            }
                        }
                        acc0 += (q0 - 32.0f * xs0) * sc;
                        if (M > 1) acc1 += (q1 - 32.0f * xs1) * sc;
                        if (M > 2) acc2 += (q2 - 32.0f * xs2) * sc;
                        if (M > 3) acc3 += (q3 - 32.0f * xs3) * sc;
                        if constexpr (MAX_M > 4) {
                            if (M > 4) acc4 += (q4 - 32.0f * xs4) * sc;
                            if (M > 5) acc5 += (q5 - 32.0f * xs5) * sc;
                        }
                        if constexpr (MAX_M > 6) {
                            if (M > 6) acc6 += (q6 - 32.0f * xs6) * sc;
                            if (M > 7) acc7 += (q7 - 32.0f * xs7) * sc;
                        }
                    }
                    sc_cur = sc_next;
                    lo_cur = lo_next;
                    hi_cur = hi_next;
                }

                if (Bias != nullptr) {
                    simd<float, 16> bias_v = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
                    acc0 += bias_v;
                    if (M > 1) acc1 += bias_v;
                    if (M > 2) acc2 += bias_v;
                    if (M > 3) acc3 += bias_v;
                    if constexpr (MAX_M > 4) {
                        if (M > 4) acc4 += bias_v;
                        if (M > 5) acc5 += bias_v;
                    }
                    if constexpr (MAX_M > 6) {
                        if (M > 6) acc6 += bias_v;
                        if (M > 7) acc7 += bias_v;
                    }
                }
            }

            const int base_idx = n_tile * 16;
            auto store_tok_slm = [&](int m_slot, const simd<float, 16>& acc) SYCL_ESIMD_FUNCTION {
                float t_max = -1e30f;
                int32_t t_idx = 0;
                if (n_tile < num_n_tiles) {
                    #pragma unroll
                    for (int lane = 0; lane < 16; ++lane) {
                        int idx = base_idx + lane;
                        if (idx < vocab_size) {
                            float v = acc[lane];
                            if (v > t_max) { t_max = v; t_idx = idx; }
                        }
                    }
                }
                const uint32_t m_off = static_cast<uint32_t>(m_slot * WG * 8);
                slm_scatter<float, 1>(simd<uint32_t, 1>(m_off + static_cast<uint32_t>(lid) * 4u), simd<float, 1>(t_max));
                slm_scatter<int32_t, 1>(simd<uint32_t, 1>(m_off + 64u + static_cast<uint32_t>(lid) * 4u), simd<int32_t, 1>(t_idx));
                if (want_prob && m_slot == 0) {
                    float t_sum = 0.0f;
                    if (n_tile < num_n_tiles && t_max > -1e29f) {
                        #pragma unroll
                        for (int lane = 0; lane < 16; ++lane) {
                            int idx = base_idx + lane;
                            if (idx < vocab_size) t_sum += sycl::exp(static_cast<float>(acc[lane]) - t_max);
                        }
                    }
                    slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(8 * WG * 8) + static_cast<uint32_t>(lid) * 4u), simd<float, 1>(t_sum));
                }
            };

            store_tok_slm(0, acc0);
            if (M > 1) store_tok_slm(1, acc1);
            if (M > 2) store_tok_slm(2, acc2);
            if (M > 3) store_tok_slm(3, acc3);
            if constexpr (MAX_M > 4) {
                if (M > 4) store_tok_slm(4, acc4);
                if (M > 5) store_tok_slm(5, acc5);
            }
            if constexpr (MAX_M > 6) {
                if (M > 6) store_tok_slm(6, acc6);
                if (M > 7) store_tok_slm(7, acc7);
            }

            fence<fence_mask::local_barrier>();
            barrier();

            if (lid == 0) {
                for (int m_slot = 0; m_slot < M; ++m_slot) {
                    const uint32_t m_off = static_cast<uint32_t>(m_slot * WG * 8);
                    simd<float, 16>   vals = slm_block_load<float, 16>(m_off);
                    simd<int32_t, 16> idxs = slm_block_load<int32_t, 16>(m_off + 64u);
                    float wg_max = -1e30f;
                    int32_t wg_idx = 0;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        float v = vals[t];
                        if (v > wg_max) { wg_max = v; wg_idx = idxs[t]; }
                    }
                    partial_vals[static_cast<size_t>(m_slot) * num_wgs + wg] = wg_max;
                    partial_idxs[static_cast<size_t>(m_slot) * num_wgs + wg] = wg_idx;
                    if (want_prob && m_slot == 0) {
                        simd<float, 16> sums = slm_block_load<float, 16>(static_cast<uint32_t>(8 * WG * 8));
                        float wg_sum = 0.0f;
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) {
                            float v = vals[t];
                            if (v > -1e29f) wg_sum += static_cast<float>(sums[t]) * sycl::exp(v - wg_max);
                        }
                        partial_sums[wg] = wg_sum;
                    }
                }
            }
        };
        const sycl::nd_range<1> ndr(global_sz, WG);
        if constexpr (MAX_M > 6) {
            sycl::ext::oneapi::experimental::properties props{
                sycl::ext::intel::experimental::grf_size<256>};
            q.parallel_for(ndr, props, kernel_body);
        } else {
            q.parallel_for(ndr, kernel_body);
        }
    };

    if (M <= 4) run_q6k_batch(std::integral_constant<int, 4>{});
    else if (M <= 6) run_q6k_batch(std::integral_constant<int, 6>{});
    else run_q6k_batch(std::integral_constant<int, 8>{});

    // Stage 2: M threads reduce num_wgs partials -> winning token IDs (+ max_prob for M=1)
    q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> item) SYCL_ESIMD_KERNEL {
        const int m = static_cast<int>(item.get_id(0));
        const float*   pv = partial_vals + static_cast<size_t>(m) * num_wgs;
        const int32_t* pi = partial_idxs + static_cast<size_t>(m) * num_wgs;
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int w = 0; w < num_wgs; ++w) {
            float v = pv[w];
            if (v > best_v) { best_v = v; best_i = pi[w]; }
        }
        out_ids[m] = best_i;
        if (want_prob && m == 0) {
            float total_sum = 0.0f;
            for (int w = 0; w < num_wgs; ++w) {
                float v = pv[w];
                if (v > -1e29f) total_sum += partial_sums[w] * sycl::exp(v - best_v);
            }
            out_max_prob[0] = (total_sum > 0.0f) ? (1.0f / total_sum) : 1.0f;
        }
    });
}

// Fused Q6_K nosplit batch top-16 for DFlash2 draft lm_head.
void launch_qwen_q6k_decode_nosplit_batch_topk16_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t* W_lo,
    const uint8_t* W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    int M, int N, int K, int vocab_size,
    float* partial_vals,
    int32_t* partial_idxs,
    int32_t* out_ids,
    float* out_vals) {

    const int num_n_tiles = (N + 15) / 16;
    const int k_tiles = K / 16;
    const int g_tiles = k_tiles / 2;
    constexpr int WG = 16;
    const int num_wgs = (num_n_tiles + WG - 1) / WG;
    const int global_sz = num_wgs * WG;
    sycl::ext::oneapi::experimental::properties props{
        sycl::ext::intel::experimental::grf_size<256>};

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), props,
                   [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<8 * 16 * 16 * 4>();
        const int n_tile = static_cast<int>(item.get_global_id(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int wg = static_cast<int>(item.get_group(0));
        const int base_idx = n_tile * 16;

        simd<float, 16> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        simd<float, 16> acc4(0.0f), acc5(0.0f), acc6(0.0f), acc7(0.0f);
        if (n_tile < num_n_tiles && g_tiles > 0) {
            const size_t row_base = static_cast<size_t>(n_tile) * k_tiles;
            simd<sycl::half, 32> sc_cur = load_stream<sycl::half, 32, 64>(Scales + row_base * 16);
            simd<uint8_t, 256> lo_cur = load_stream<uint8_t, 256, 64>(W_lo + row_base * 128);
            simd<uint8_t, 128> hi_cur = load_stream<uint8_t, 128, 64>(W_hi + row_base * 64);

            for (int g = 0; g < g_tiles; ++g) {
                simd<sycl::half, 32> sc_next;
                simd<uint8_t, 256> lo_next;
                simd<uint8_t, 128> hi_next;
                if (g + 1 < g_tiles) {
                    const size_t next_idx = row_base + static_cast<size_t>(g + 1) * 2;
                    sc_next = load_stream<sycl::half, 32, 64>(Scales + next_idx * 16);
                    lo_next = load_stream<uint8_t, 256, 64>(W_lo + next_idx * 128);
                    hi_next = load_stream<uint8_t, 128, 64>(W_hi + next_idx * 64);
                }

                simd<float, 32> xp0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                simd<float, 32> xp1(0.0f), xp2(0.0f), xp3(0.0f), xp4(0.0f);
                simd<float, 32> xp5(0.0f), xp6(0.0f), xp7(0.0f);
                if (M > 1) xp1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                if (M > 2) xp2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                if (M > 3) xp3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                if (M > 4) xp4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                if (M > 5) xp5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);
                if (M > 6) xp6 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(6) * K + g * 32);
                if (M > 7) xp7 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(7) * K + g * 32);

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    simd<float, 16> sc = sc_cur.select<16, 1>(sub * 16);
                    simd<float, 16> x0 = xp0.select<16, 1>(sub * 16);
                    simd<float, 16> x1 = xp1.select<16, 1>(sub * 16);
                    simd<float, 16> x2 = xp2.select<16, 1>(sub * 16);
                    simd<float, 16> x3 = xp3.select<16, 1>(sub * 16);
                    simd<float, 16> x4 = xp4.select<16, 1>(sub * 16);
                    simd<float, 16> x5 = xp5.select<16, 1>(sub * 16);
                    simd<float, 16> x6 = xp6.select<16, 1>(sub * 16);
                    simd<float, 16> x7 = xp7.select<16, 1>(sub * 16);
                    const float xs0 = sycl::ext::intel::esimd::reduce<float>(x0, std::plus<>{});
                    const float xs1 = sycl::ext::intel::esimd::reduce<float>(x1, std::plus<>{});
                    const float xs2 = sycl::ext::intel::esimd::reduce<float>(x2, std::plus<>{});
                    const float xs3 = sycl::ext::intel::esimd::reduce<float>(x3, std::plus<>{});
                    const float xs4 = sycl::ext::intel::esimd::reduce<float>(x4, std::plus<>{});
                    const float xs5 = sycl::ext::intel::esimd::reduce<float>(x5, std::plus<>{});
                    const float xs6 = sycl::ext::intel::esimd::reduce<float>(x6, std::plus<>{});
                    const float xs7 = sycl::ext::intel::esimd::reduce<float>(x7, std::plus<>{});
                    simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f);
                    simd<float, 16> q4(0.0f), q5(0.0f), q6(0.0f), q7(0.0f);
                    const int lo_base = sub * 128;
                    const int hi_base = sub * 64;
                    #pragma unroll
                    for (int qs = 0; qs < 4; ++qs) {
                        simd<uint8_t, 16> hi = hi_cur.select<16, 1>(hi_base + qs * 16);
                        simd<uint8_t, 16> lo0 = lo_cur.select<16, 1>(lo_base + (2 * qs + 0) * 16);
                        simd<uint8_t, 16> lo1 = lo_cur.select<16, 1>(lo_base + (2 * qs + 1) * 16);
                        simd<float, 16> w0 = simd<uint8_t, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                        simd<float, 16> w1 = simd<uint8_t, 16>((lo0 >> 4) | (((hi >> 2) & 0x03) << 4));
                        simd<float, 16> w2 = simd<uint8_t, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                        simd<float, 16> w3 = simd<uint8_t, 16>((lo1 >> 4) | (((hi >> 6) & 0x03) << 4));

                        float a0 = x0[4 * qs + 0], a1 = x0[4 * qs + 1], a2 = x0[4 * qs + 2], a3 = x0[4 * qs + 3];
                        q0 += a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3;
                        float b0 = x1[4 * qs + 0], b1 = x1[4 * qs + 1], b2 = x1[4 * qs + 2], b3 = x1[4 * qs + 3];
                        q1 += b0 * w0 + b1 * w1 + b2 * w2 + b3 * w3;
                        float c0 = x2[4 * qs + 0], c1 = x2[4 * qs + 1], c2 = x2[4 * qs + 2], c3 = x2[4 * qs + 3];
                        q2 += c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3;
                        float d0 = x3[4 * qs + 0], d1 = x3[4 * qs + 1], d2 = x3[4 * qs + 2], d3 = x3[4 * qs + 3];
                        q3 += d0 * w0 + d1 * w1 + d2 * w2 + d3 * w3;
                        float e0 = x4[4 * qs + 0], e1 = x4[4 * qs + 1], e2 = x4[4 * qs + 2], e3 = x4[4 * qs + 3];
                        q4 += e0 * w0 + e1 * w1 + e2 * w2 + e3 * w3;
                        float f0 = x5[4 * qs + 0], f1 = x5[4 * qs + 1], f2 = x5[4 * qs + 2], f3 = x5[4 * qs + 3];
                        q5 += f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3;
                        float g0 = x6[4 * qs + 0], g1 = x6[4 * qs + 1], g2 = x6[4 * qs + 2], g3 = x6[4 * qs + 3];
                        q6 += g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3;
                        float h0 = x7[4 * qs + 0], h1 = x7[4 * qs + 1], h2 = x7[4 * qs + 2], h3 = x7[4 * qs + 3];
                        q7 += h0 * w0 + h1 * w1 + h2 * w2 + h3 * w3;
                    }
                    acc0 += (q0 - 32.0f * xs0) * sc;
                    acc1 += (q1 - 32.0f * xs1) * sc;
                    acc2 += (q2 - 32.0f * xs2) * sc;
                    acc3 += (q3 - 32.0f * xs3) * sc;
                    acc4 += (q4 - 32.0f * xs4) * sc;
                    acc5 += (q5 - 32.0f * xs5) * sc;
                    acc6 += (q6 - 32.0f * xs6) * sc;
                    acc7 += (q7 - 32.0f * xs7) * sc;
                }
                sc_cur = sc_next;
                lo_cur = lo_next;
                hi_cur = hi_next;
            }
            if (Bias != nullptr) {
                simd<float, 16> bias_v = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
                acc0 += bias_v; acc1 += bias_v; acc2 += bias_v; acc3 += bias_v;
                acc4 += bias_v; acc5 += bias_v; acc6 += bias_v; acc7 += bias_v;
            }
        }

        auto store_row = [&](int m_slot, const simd<float, 16>& values) SYCL_ESIMD_FUNCTION {
            simd<float, 16> out = values;
            if (n_tile >= num_n_tiles) {
                out = simd<float, 16>(-1e30f);
            } else {
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    if (base_idx + lane >= vocab_size) out[lane] = -1e30f;
                }
            }
            const uint32_t offset = static_cast<uint32_t>(
                (m_slot * WG * 16 + lid * 16) * static_cast<int>(sizeof(float)));
            slm_block_store<float, 16>(offset, out);
        };
        if (M > 0) store_row(0, acc0);
        if (M > 1) store_row(1, acc1);
        if (M > 2) store_row(2, acc2);
        if (M > 3) store_row(3, acc3);
        if (M > 4) store_row(4, acc4);
        if (M > 5) store_row(5, acc5);
        if (M > 6) store_row(6, acc6);
        if (M > 7) store_row(7, acc7);
        fence<fence_mask::local_barrier>();
        barrier();

        if (lid < M) {
            float best_vals[16];
            int32_t best_idxs[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                best_vals[k] = -1e30f;
                best_idxs[k] = 0;
            }
            for (int tile = 0; tile < WG; ++tile) {
                const uint32_t offset = static_cast<uint32_t>(
                    (lid * WG * 16 + tile * 16) * static_cast<int>(sizeof(float)));
                simd<float, 16> values = slm_block_load<float, 16>(offset);
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    const int idx = wg * WG * 16 + tile * 16 + lane;
                    const float value = values[lane];
                    if (idx < vocab_size && value > best_vals[15]) {
                        best_vals[15] = value;
                        best_idxs[15] = idx;
                        for (int j = 15; j > 0 && best_vals[j] > best_vals[j - 1]; --j) {
                            float tv = best_vals[j]; best_vals[j] = best_vals[j - 1]; best_vals[j - 1] = tv;
                            int32_t ti = best_idxs[j]; best_idxs[j] = best_idxs[j - 1]; best_idxs[j - 1] = ti;
                        }
                    }
                }
            }
            const size_t out_base = (static_cast<size_t>(lid) * num_wgs + wg) * 16;
            for (int k = 0; k < 16; ++k) {
                partial_vals[out_base + k] = best_vals[k];
                partial_idxs[out_base + k] = best_idxs[k];
            }
        }
    });

    constexpr int MERGE_WG = 64;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * MERGE_WG, MERGE_WG),
                   [=](sycl::nd_item<1> item) {
        auto slm_vals = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MERGE_WG * 16]>(item.get_group());
        auto slm_idxs = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[MERGE_WG * 16]>(item.get_group());
        const int m = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        float local_vals[16];
        int32_t local_idxs[16];
        for (int k = 0; k < 16; ++k) { local_vals[k] = -1e30f; local_idxs[k] = 0; }
        const int candidates = num_wgs * 16;
        for (int c = tid; c < candidates; c += MERGE_WG) {
            const size_t src = (static_cast<size_t>(m) * num_wgs * 16) + c;
            const float value = partial_vals[src];
            if (value > local_vals[15]) {
                local_vals[15] = value;
                local_idxs[15] = partial_idxs[src];
                for (int j = 15; j > 0 && local_vals[j] > local_vals[j - 1]; --j) {
                    float tv = local_vals[j]; local_vals[j] = local_vals[j - 1]; local_vals[j - 1] = tv;
                    int32_t ti = local_idxs[j]; local_idxs[j] = local_idxs[j - 1]; local_idxs[j - 1] = ti;
                }
            }
        }
        for (int k = 0; k < 16; ++k) {
            slm_vals[tid * 16 + k] = local_vals[k];
            slm_idxs[tid * 16 + k] = local_idxs[k];
        }
        sycl::group_barrier(item.get_group());
        if (tid == 0) {
            float best_vals[16];
            int32_t best_idxs[16];
            for (int k = 0; k < 16; ++k) { best_vals[k] = -1e30f; best_idxs[k] = 0; }
            for (int t = 0; t < MERGE_WG; ++t) {
                for (int k = 0; k < 16; ++k) {
                    const float value = slm_vals[t * 16 + k];
                    const int32_t id = slm_idxs[t * 16 + k];
                    if (value > best_vals[15]) {
                        best_vals[15] = value;
                        best_idxs[15] = id;
                        for (int j = 15; j > 0 && best_vals[j] > best_vals[j - 1]; --j) {
                            float tv = best_vals[j]; best_vals[j] = best_vals[j - 1]; best_vals[j - 1] = tv;
                            int32_t ti = best_idxs[j]; best_idxs[j] = best_idxs[j - 1]; best_idxs[j - 1] = ti;
                        }
                    } else {
                        break;
                    }
                }
            }
            for (int k = 0; k < 16; ++k) {
                const size_t out = static_cast<size_t>(m) * 16 + k;
                out_ids[out] = best_idxs[k];
                out_vals[out] = best_vals[k];
            }
        }
    });
}

// Batched narrow-N (N < 32, e.g. hc_inject N=4) Q8_0 Split-K kernel:
// For M <= 6: streams W_i8 ONCE for all M tokens with SK=32 (4x-6x less weight traffic!)
// For M > 6:  processes ALL M tokens in ONE launch!
void launch_qwen_q8_0_narrow_batch_b60(
    sycl::queue& q,
    const sycl::half* X,
    const int8_t*     W_i8,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int M, int N, int K) {

    const int num_n_tiles = (N + 15) / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = K / 32;

    if (M <= 6 && g_tiles >= 32) {
        constexpr int SK = 32;
        sycl::nd_range<2> ndr(
            sycl::range<2>(static_cast<size_t>(num_n_tiles), SK),
            sycl::range<2>(1, SK));
        q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            constexpr uint32_t MAX_M = 6;
            slm_init<SK * MAX_M * 64>(); // 32 * 6 * 64 = 12288 B
            const int n_tile = static_cast<int>(item.get_group(0));
            const int sk     = static_cast<int>(item.get_local_id(1));
            const int g_per  = (g_tiles + SK - 1) / SK;
            const int g_beg  = sk * g_per;
            const int g_end  = esimd_min(g_tiles, g_beg + g_per);

            simd<float, 16> a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f), a4(0.0f), a5(0.0f);
            for (int g = g_beg; g < g_end; ++g) {
                if (g + 1 < g_end) {
                    prefetch_stream<256>(W_i8 + (static_cast<size_t>(n_tile) * k_tiles + (g + 1) * 2) * 256);
                }
                simd<float, 16> sc = load_meta<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
                simd<float, 32> x0 = load_cached<sycl::half, 32, 64>(X + g * 32);
                simd<float, 32> x1(0.0f), x2(0.0f), x3(0.0f), x4(0.0f), x5(0.0f);
                if (M > 1) x1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
                if (M > 2) x2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
                if (M > 3) x3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);
                if (M > 4) x4 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(4) * K + g * 32);
                if (M > 5) x5 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(5) * K + g * 32);

                simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f), q4(0.0f), q5(0.0f);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int kt = g * 2 + sub;
                    simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                        W_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);
                    #pragma unroll
                    for (int k_in = 0; k_in < 16; ++k_in) {
                        simd<float, 16> wf = w_tile.select<16, 1>(k_in * 16);
                        int xi = sub * 16 + k_in;
                        float s0 = x0[xi]; q0 += s0 * wf;
                        if (M > 1) { float s1 = x1[xi]; q1 += s1 * wf; }
                        if (M > 2) { float s2 = x2[xi]; q2 += s2 * wf; }
                        if (M > 3) { float s3 = x3[xi]; q3 += s3 * wf; }
                        if (M > 4) { float s4 = x4[xi]; q4 += s4 * wf; }
                        if (M > 5) { float s5 = x5[xi]; q5 += s5 * wf; }
                    }
                }
                a0 += q0 * sc;
                if (M > 1) a1 += q1 * sc;
                if (M > 2) a2 += q2 * sc;
                if (M > 3) a3 += q3 * sc;
                if (M > 4) a4 += q4 * sc;
                if (M > 5) a5 += q5 * sc;
            }

            uint32_t base = static_cast<uint32_t>(sk * MAX_M) * 64;
            slm_block_store<float, 16>(base + 0 * 64, a0);
            if (M > 1) slm_block_store<float, 16>(base + 1 * 64, a1);
            if (M > 2) slm_block_store<float, 16>(base + 2 * 64, a2);
            if (M > 3) slm_block_store<float, 16>(base + 3 * 64, a3);
            if (M > 4) slm_block_store<float, 16>(base + 4 * 64, a4);
            if (M > 5) slm_block_store<float, 16>(base + 5 * 64, a5);
            barrier();

            if (sk < M) {
                simd<float, 16> acc(0.0f);
                #pragma unroll
                for (int s = 0; s < SK; ++s) {
                    acc += slm_block_load<float, 16>(static_cast<uint32_t>(s * MAX_M + sk) * 64);
                }
                if (Bias != nullptr)     acc += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
                if (Residual != nullptr) acc += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(sk) * N + n_tile * 16));
                sycl::half* dst = Y_out + static_cast<size_t>(sk) * N + n_tile * 16;
                const int rem = N - n_tile * 16;
                if (rem >= 16) {
                    block_store<sycl::half, 16>(dst, simd<sycl::half, 16>(acc));
                } else {
                    for (int i = 0; i < rem; ++i) { float v = acc[i]; dst[i] = static_cast<sycl::half>(v); }
                }
            }
        });
        return;
    }

    constexpr int SK = 16;

    sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(M) * num_n_tiles, SK),
        sycl::range<2>(1, SK));

    q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        slm_init<SK * 64>();
        const int mn     = static_cast<int>(item.get_group(0));
        const int sk     = static_cast<int>(item.get_local_id(1));
        const int m      = mn / num_n_tiles;
        const int n_tile = mn % num_n_tiles;

        const int g_per = (g_tiles + SK - 1) / SK;
        const int g_beg = sk * g_per;
        const int g_end = esimd_min(g_tiles, g_beg + g_per);

        const sycl::half* x_row = X + static_cast<size_t>(m) * K;
        simd<float, 16> acc(0.0f);

        for (int g = g_beg; g < g_end; ++g) {
            if (g + 1 < g_end) {
                prefetch_stream<256>(W_i8 + (static_cast<size_t>(n_tile) * k_tiles + (g + 1) * 2) * 256);
            }
            simd<float, 16> sc    = load_meta<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
            simd<float, 32> x_vec = load_cached<sycl::half, 32, 64>(x_row + g * 32);
            simd<float, 16> acc_q(0.0f);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = g * 2 + sub;
                simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                    W_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);
                #pragma unroll
                for (int k_in = 0; k_in < 16; ++k_in) {
                    float xv = x_vec[sub * 16 + k_in];
                    acc_q += xv * simd<float, 16>(w_tile.select<16, 1>(k_in * 16));
                }
            }
            acc += acc_q * sc;
        }

        slm_block_store<float, 16>(sk * 64, acc);
        barrier();

        #pragma unroll
        for (int stride = SK / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc += slm_block_load<float, 16>((sk + stride) * 64);
                if (stride > 1) slm_block_store<float, 16>(sk * 64, acc);
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            if (Bias != nullptr)     acc += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(m) * N + n_tile * 16));
            sycl::half* dst = Y_out + static_cast<size_t>(m) * N + n_tile * 16;
            const int rem = N - n_tile * 16;
            if (rem >= 16) {
                block_store<sycl::half, 16>(dst, simd<sycl::half, 16>(acc));
            } else {
                for (int i = 0; i < rem; ++i) {
                    float v = acc[i];
                    dst[i] = static_cast<sycl::half>(v);
                }
            }
        }
    });
}

void launch_qwen_q8_0_decode_nosplit_batch_b60(
    sycl::queue& q,
    const sycl::half* X,
    const int8_t*     W_i8,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int M, int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = K / 32;
    constexpr int WG      = 16;
    const int global_sz   = ((num_n_tiles + WG - 1) / WG) * WG;

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int n_tile = static_cast<int>(item.get_global_id(0));
        if (n_tile >= num_n_tiles) return;
        simd<float, 16> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            simd<float, 16> sc = load_meta<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
            simd<float, 32> x0 = load_cached<sycl::half, 32, 64>(X + g * 32);
            simd<float, 32> x1(0.0f), x2(0.0f), x3(0.0f);
            if (M > 1) x1 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(1) * K + g * 32);
            if (M > 2) x2 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(2) * K + g * 32);
            if (M > 3) x3 = load_cached<sycl::half, 32, 64>(X + static_cast<size_t>(3) * K + g * 32);

            simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = g * 2 + sub;
                simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                    W_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);
                #pragma unroll
                for (int k_in = 0; k_in < 16; ++k_in) {
                    simd<float, 16> wf = w_tile.select<16, 1>(k_in * 16);
                    int xi = sub * 16 + k_in;
                    float s0 = x0[xi]; q0 += s0 * wf;
                    if (M > 1) { float s1 = x1[xi]; q1 += s1 * wf; }
                    if (M > 2) { float s2 = x2[xi]; q2 += s2 * wf; }
                    if (M > 3) { float s3 = x3[xi]; q3 += s3 * wf; }
                }
            }
            acc0 += q0 * sc;
            if (M > 1) acc1 += q1 * sc;
            if (M > 2) acc2 += q2 * sc;
            if (M > 3) acc3 += q3 * sc;
        }

        simd<float, 16> bias_v(0.0f);
        if (Bias != nullptr) bias_v = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
        {
            simd<float, 16> v = acc0 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 1) {
            simd<float, 16> v = acc1 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(1) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(1) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 2) {
            simd<float, 16> v = acc2 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(2) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(2) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
        if (M > 3) {
            simd<float, 16> v = acc3 + bias_v;
            if (Residual != nullptr) v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(3) * N + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + static_cast<size_t>(3) * N + n_tile * 16, simd<sycl::half, 16>(v));
        }
    });
}

void launch_qwen_q8_0_decode_nosplit_b60(
    sycl::queue& q,
    const sycl::half* X,
    const int8_t*     W_i8,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = K / 32;

    q.parallel_for(sycl::range<1>(num_n_tiles), [=](sycl::item<1> item) SYCL_ESIMD_KERNEL {
        const int n_tile = item.get_id(0);
        simd<float, 16> acc_total(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            simd<float, 16> sc    = load_stream<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
            simd<float, 32> x_vec = load_cached<sycl::half, 32, 64>(X + g * 32);
            simd<float, 16> acc_q(0.0f);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = g * 2 + sub;
                simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                    W_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);
                #pragma unroll
                for (int k_in = 0; k_in < 16; ++k_in) {
                    float xv = x_vec[sub * 16 + k_in];
                    acc_q += xv * simd<float, 16>(w_tile.select<16, 1>(k_in * 16));
                }
            }
            acc_total += acc_q * sc;
        }

        if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
        if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
        block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
    });
}

// ============================================================================
// 10. FUSED QWEN4 HC: silu(lo / hc) -> Q8_0 hc_up -> sigmoid * xn -> sum / hc
// Parallelizes across both H/16 and hc branches (512 threads for H=2048, hc=4)!
// ============================================================================
void launch_qwen4_hc_silu_up_mix_q8_b60(
    sycl::queue& q,
    const sycl::half* Xn,
    const sycl::half* Lo,
    const int8_t*     W_up_i8,
    const sycl::half* W_up_scales,
    sycl::half*       Mixed_out,
    int H, int hc, int hc_lr, int M, int lo_stride) {

    const int h_tiles = H / 16;
    const int k_tiles = hc_lr / 16;
    const int g_tiles = hc_lr / 32;
    const int eff_lo_stride = (lo_stride > 0) ? lo_stride : hc_lr;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    // Fast batched M >= 1 path for hc == 4: processes 4 tokens per WG, reading W_up ONCE per 4 tokens!
    // Covers M=1 decode, M=4 verify, AND M=256 prefill in ONE fused kernel (no 3-kernel fallback!).
    if (hc == 4 && M >= 1) {
        const size_t hc_dim = static_cast<size_t>(4) * H;
        const int num_m_blks = (M + 3) / 4;
        sycl::nd_range<2> ndr(
            sycl::range<2>(static_cast<size_t>(num_m_blks), static_cast<size_t>(h_tiles) * 4),
            sycl::range<2>(1, 4));
        q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            slm_init<4 * 4 * 64>(); // 4 tokens x 4 streams x 64B = 1024B
            const int m_base = static_cast<int>(item.get_group(0)) * 4;
            const int ht     = static_cast<int>(item.get_group(1));
            const int c      = static_cast<int>(item.get_local_id(1));
            const int n_tile = c * h_tiles + ht;
            const int m_rem  = esimd_min(4, M - m_base);

            simd<float, 16> gate_acc0(0.0f), gate_acc1(0.0f), gate_acc2(0.0f), gate_acc3(0.0f);
            for (int g = 0; g < g_tiles; ++g) {
                if (g + 1 < g_tiles) {
                    prefetch_stream<256>(W_up_i8 + (static_cast<size_t>(n_tile) * k_tiles + (g + 1) * 2) * 256);
                }
                simd<float, 16> sc = load_meta<sycl::half, 16, 32>(
                    W_up_scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);

                simd<float, 32> x0_raw = simd<float, 32>(load_cached<sycl::half, 32, 32>(Lo + static_cast<size_t>(m_base) * eff_lo_stride + g * 32)) * inv_hc;
                simd<float, 32> x0 = x0_raw / (1.0f + exp(-x0_raw));
                simd<float, 32> x1(0.0f), x2(0.0f), x3(0.0f);
                if (m_rem > 1) {
                    simd<float, 32> xr = simd<float, 32>(load_cached<sycl::half, 32, 32>(Lo + static_cast<size_t>(m_base + 1) * eff_lo_stride + g * 32)) * inv_hc;
                    x1 = xr / (1.0f + exp(-xr));
                }
                if (m_rem > 2) {
                    simd<float, 32> xr = simd<float, 32>(load_cached<sycl::half, 32, 32>(Lo + static_cast<size_t>(m_base + 2) * eff_lo_stride + g * 32)) * inv_hc;
                    x2 = xr / (1.0f + exp(-xr));
                }
                if (m_rem > 3) {
                    simd<float, 32> xr = simd<float, 32>(load_cached<sycl::half, 32, 32>(Lo + static_cast<size_t>(m_base + 3) * eff_lo_stride + g * 32)) * inv_hc;
                    x3 = xr / (1.0f + exp(-xr));
                }

                simd<float, 16> q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int kt = g * 2 + sub;
                    simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                        W_up_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);
                    #pragma unroll
                    for (int k_in = 0; k_in < 16; ++k_in) {
                        simd<float, 16> wf = w_tile.select<16, 1>(k_in * 16);
                        const int xi = sub * 16 + k_in;
                        float s0 = x0[xi];
                        q0 += s0 * wf;
                        if (m_rem > 1) { float s1 = x1[xi]; q1 += s1 * wf; }
                        if (m_rem > 2) { float s2 = x2[xi]; q2 += s2 * wf; }
                        if (m_rem > 3) { float s3 = x3[xi]; q3 += s3 * wf; }
                    }
                }
                gate_acc0 += q0 * sc;
                if (m_rem > 1) gate_acc1 += q1 * sc;
                if (m_rem > 2) gate_acc2 += q2 * sc;
                if (m_rem > 3) gate_acc3 += q3 * sc;
            }

            {
                simd<float, 16> xv  = load_cached<sycl::half, 16, 32>(Xn + static_cast<size_t>(m_base) * hc_dim + static_cast<size_t>(c) * H + ht * 16);
                simd<float, 16> sig = 1.0f / (1.0f + exp(-gate_acc0));
                slm_block_store<float, 16>(c * 64, xv * sig);
            }
            if (m_rem > 1) {
                simd<float, 16> xv  = load_cached<sycl::half, 16, 32>(Xn + static_cast<size_t>(m_base + 1) * hc_dim + static_cast<size_t>(c) * H + ht * 16);
                simd<float, 16> sig = 1.0f / (1.0f + exp(-gate_acc1));
                slm_block_store<float, 16>((4 + c) * 64, xv * sig);
            }
            if (m_rem > 2) {
                simd<float, 16> xv  = load_cached<sycl::half, 16, 32>(Xn + static_cast<size_t>(m_base + 2) * hc_dim + static_cast<size_t>(c) * H + ht * 16);
                simd<float, 16> sig = 1.0f / (1.0f + exp(-gate_acc2));
                slm_block_store<float, 16>((8 + c) * 64, xv * sig);
            }
            if (m_rem > 3) {
                simd<float, 16> xv  = load_cached<sycl::half, 16, 32>(Xn + static_cast<size_t>(m_base + 3) * hc_dim + static_cast<size_t>(c) * H + ht * 16);
                simd<float, 16> sig = 1.0f / (1.0f + exp(-gate_acc3));
                slm_block_store<float, 16>((12 + c) * 64, xv * sig);
            }
            barrier();

            if (c == 0) {
                for (int m_idx = 0; m_idx < m_rem; ++m_idx) {
                    uint32_t base = static_cast<uint32_t>(m_idx * 4) * 64;
                    simd<float, 16> s0 = slm_block_load<float, 16>(base + 0);
                    simd<float, 16> s1 = slm_block_load<float, 16>(base + 64);
                    simd<float, 16> s2 = slm_block_load<float, 16>(base + 128);
                    simd<float, 16> s3 = slm_block_load<float, 16>(base + 192);
                    block_store<sycl::half, 16>(Mixed_out + static_cast<size_t>(m_base + m_idx) * H + ht * 16,
                                                simd<sycl::half, 16>((s0 + s1 + s2 + s3) * inv_hc));
                }
            }
        });
        return;
    }

    q.parallel_for(sycl::range<1>(h_tiles), [=](sycl::item<1> item) SYCL_ESIMD_KERNEL {
        const int ht = item.get_id(0);

        simd<float, 16> mix_sum(0.0f);
        for (int c = 0; c < hc; ++c) {
            const int n_tile = c * h_tiles + ht;
            simd<float, 16> gate_acc(0.0f);

            for (int g = 0; g < g_tiles; ++g) {
                simd<float, 16> sc = load_meta<sycl::half, 16, 32>(
                    W_up_scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
                simd<float, 32> x_raw = simd<float, 32>(load_cached<sycl::half, 32, 64>(Lo + g * 32)) * inv_hc;
                simd<float, 32> x_act = x_raw / (1.0f + exp(-x_raw));

                simd<float, 16> acc_q(0.0f);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int kt = g * 2 + sub;
                    simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                        W_up_i8 + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);
                    #pragma unroll
                    for (int k_in = 0; k_in < 16; ++k_in) {
                        float xv = x_act[sub * 16 + k_in];
                        acc_q += xv * simd<float, 16>(w_tile.select<16, 1>(k_in * 16));
                    }
                }
                gate_acc += acc_q * sc;
            }

            simd<float, 16> xv  = load_cached<sycl::half, 16, 32>(Xn + static_cast<size_t>(c) * H + ht * 16);
            simd<float, 16> sig = 1.0f / (1.0f + exp(-gate_acc));
            mix_sum += xv * sig;
        }

        block_store<sycl::half, 16>(Mixed_out + ht * 16, simd<sycl::half, 16>(mix_sum * inv_hc));
    });
}

void launch_b60_raw_stream_bw_probe(
    sycl::queue& q,
    const uint32_t* src,
    uint32_t* sink,
    size_t num_u32) {
    // Each thread streams 16 x 256B = 4 KiB using D32 (uint32_t) L1:streaming L2:uncached
    constexpr size_t CHUNKS_PER_THR = 16;
    constexpr size_t U32_PER_CHUNK  = 64; // 256B
    constexpr size_t U32_PER_THR    = CHUNKS_PER_THR * U32_PER_CHUNK;
    const size_t num_threads = num_u32 / U32_PER_THR;
    constexpr size_t WG = 16;
    const size_t global_sz = ((num_threads + WG - 1) / WG) * WG;

    q.parallel_for(sycl::nd_range<1>(global_sz, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const size_t tid = item.get_global_id(0);
        if (tid >= num_threads) return;
        const size_t base = tid * U32_PER_THR;
        simd<uint32_t, 64> acc(0);
        #pragma unroll
        for (size_t c = 0; c < CHUNKS_PER_THR; ++c) {
            acc ^= load_stream<uint32_t, 64, 64>(src + base + c * U32_PER_CHUNK);
        }
        uint32_t v = sycl::ext::intel::esimd::reduce<uint32_t>(acc, std::plus<>{});
        if (v == 0xDEADBEEFu) {
            sink[tid & 15u] = v;
        }
    });
}

// Explicit template instantiations
template void launch_qwen_w4a16_decode_splitk_b60<2, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_splitk_b60<4, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_splitk_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_splitk_b60<16, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_splitk_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_argmax_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, int, int, int, float*, int32_t*, int32_t*, float*, float*, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_argmax_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, int, int, int, float*, int32_t*, int32_t*, float*, float*, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_batch_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_batch_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_batch_argmax_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, int, int, int, int, float*, int32_t*, int32_t*, float*, float*, const uint8_t*);
template void launch_qwen_w4a16_decode_nosplit_batch_argmax_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, int, int, int, int, float*, int32_t*, int32_t*, float*, float*, const uint8_t*);
template void launch_qwen_w4a16_fused_swiglu_decode_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_w4a16_fused_swiglu_decode_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int, const uint8_t*);
template void launch_qwen_moe_swiglu_decode_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, sycl::half*, int, int, bool, int, int, const uint8_t* const*);
template void launch_qwen_moe_swiglu_decode_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, sycl::half*, int, int, bool, int, int, const uint8_t* const*);
template void launch_qwen_moe_down_reduce_w4_b60<2, 32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, bool, int, int, const uint8_t* const*);
template void launch_qwen_moe_down_reduce_w4_b60<4, 32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, bool, int, int, const uint8_t* const*);
template void launch_qwen_moe_down_reduce_w4_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, bool, int, int, const uint8_t* const*);
template void launch_qwen_moe_down_reduce_w4_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, bool, int, int, const uint8_t* const*);
template void launch_qwen_moe_down_reduce_q6k_b60<8>(sycl::queue&, const sycl::half*, const uint8_t* const*, const uint8_t* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, bool, int, int);
template void launch_qwen_f16_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_f16_decode_splitk_b60<16>(sycl::queue&, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_f16_smallm_splitk_b60<8>(sycl::queue&, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_f16_smallm_splitk_b60<16>(sycl::queue&, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_q6k_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const uint8_t*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_q8_0_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const int8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_q8_0_decode_splitk_b60<16>(sycl::queue&, const sycl::half*, const int8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_q8_0_decode_splitk_b60<32>(sycl::queue&, const sycl::half*, const int8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);

} // namespace carbide::kernels

#endif // CARBIDE_USE_SYCL
