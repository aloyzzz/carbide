// ============================================================================
// File: src/kernels/esimd/qwen_esimd_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21, native SIMD16, 2048-bit XMX)
//
// ISOLATED 256-GRF PREFILL / BATCHED XMX DPAS TRANSLATION UNIT ONLY
// Compile with Large GRF mode enabled (all M=1 decode kernels live in
// qwen_decode_esimd_b60.cpp with standard 128-GRF for 2x thread occupancy):
//   icpx -fsycl -O3 -fPIC -std=c++20 \
//     -fsycl-targets=spir64_gen \
//     -Xs "-device bmg -options -ze-opt-large-register-file -ze-intel-greater-than-4GB-buffer-required" \
//     -c qwen_esimd_b60.cpp -o qwen_esimd_b60.o
//
// Contains batched XMX DPAS prefill kernels for:
//   1. W4A16 GEMM (G=32 lossless Q4_K & G=128 AutoRound, 16x32 tile)
//   2. W4A16 Fused Gate+Up+SwiGLU GEMM (G=32 & G=128, dual DPAS accumulators)
//   3. W4A8 s8 DPAS GEMM (16x32 tile, 4 DPAS/step, 197 INT8 TOPS)
//   4. Q6_K Batched XMX DPAS GEMM (eliminates M sequential M=1 launches)
//   5. Q8_0 Batched XMX DPAS GEMM (eliminates M sequential M=1 launches)
// ============================================================================

#ifdef CARBIDE_USE_SYCL

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "carbide/kernels.hpp"

using namespace sycl::ext::intel::esimd;
namespace xmx      = sycl::ext::intel::esimd::xmx;
namespace sycl_exp = sycl::ext::oneapi::experimental;
namespace intel_exp = sycl::ext::intel::experimental;

namespace carbide::kernels {

namespace {

constexpr int K_STEP_FP16 = 16; // Xe2 FP16 DPAS: SD(8) * VNNI(2)
constexpr int K_STEP_INT8 = 32; // Xe2 INT8 DPAS: SD(8) * VNNI(4)

template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_stream(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::uncached>,
        alignment<Align>
    };
    if constexpr (sizeof(T) == 1 && (N % 4) == 0) {
        auto v32 = block_load<uint32_t, N / 4>(reinterpret_cast<const uint32_t*>(ptr), props);
        return v32.template bit_cast_view<T>();
    } else if constexpr (sizeof(T) == 2 && (N % 2) == 0) {
        auto v32 = block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t*>(ptr), props);
        return v32.template bit_cast_view<T>();
    } else {
        return block_load<T, N>(ptr, props);
    }
}

template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_cached(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::cached>,
        cache_hint_L2<cache_hint::cached>,
        alignment<Align>
    };
    return block_load<T, N>(ptr, props);
}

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

// Zero-shuffle W4 micro-tile (128B) -> 256 fp16 VNNI-2 elements (8 GRFs)
ESIMD_INLINE simd<sycl::half, 256> unpack_w4_to_vnni2(
    simd<uint8_t, 128> raw,
    const simd<sycl::half, 16>& scale,
    const simd<sycl::half, 16>& szp) {

    simd<uint8_t, 128> q_lo = raw & 0x0F;
    simd<uint8_t, 128> q_hi = raw >> 4;
    simd<sycl::half, 256> b_vnni;

    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        simd<sycl::half, 16> f_lo = q_lo.select<16, 1>(d * 16);
        simd<sycl::half, 16> f_hi = q_hi.select<16, 1>(d * 16);
        b_vnni.select<16, 2>(d * 32 + 0) = f_lo * scale + szp;
        b_vnni.select<16, 2>(d * 32 + 1) = f_hi * scale + szp;
    }
    return b_vnni;
}

// Zero-shuffle Q6_K micro-tile (128B lo + 64B hi) -> 256 fp16 VNNI-2 elements
ESIMD_INLINE simd<sycl::half, 256> unpack_q6k_to_vnni2(
    simd<uint8_t, 128> raw_lo,
    simd<uint8_t, 64> raw_hi,
    const simd<sycl::half, 16>& scale) {

    simd<sycl::half, 256> b_vnni;
    simd<sycl::half, 16> bias32(-32.0f);

    #pragma unroll
    for (int qs = 0; qs < 4; ++qs) {
        simd<uint8_t, 16> hi  = raw_hi.select<16, 1>(qs * 16);
        simd<uint8_t, 16> lo0 = raw_lo.select<16, 1>((2 * qs + 0) * 16);
        simd<uint8_t, 16> lo1 = raw_lo.select<16, 1>((2 * qs + 1) * 16);

        simd<sycl::half, 16> q0 = simd<sycl::half, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4)) + bias32;
        simd<sycl::half, 16> q1 = simd<sycl::half, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4)) + bias32;
        simd<sycl::half, 16> q2 = simd<sycl::half, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4)) + bias32;
        simd<sycl::half, 16> q3 = simd<sycl::half, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4)) + bias32;

        b_vnni.select<16, 2>((2 * qs + 0) * 32 + 0) = q0 * scale;
        b_vnni.select<16, 2>((2 * qs + 0) * 32 + 1) = q1 * scale;
        b_vnni.select<16, 2>((2 * qs + 1) * 32 + 0) = q2 * scale;
        b_vnni.select<16, 2>((2 * qs + 1) * 32 + 1) = q3 * scale;
    }
    return b_vnni;
}

// Zero-shuffle Q8_0 micro-tile (256B) -> 256 fp16 VNNI-2 elements
ESIMD_INLINE simd<sycl::half, 256> unpack_q8_0_to_vnni2(
    simd<int8_t, 256> raw,
    const simd<sycl::half, 16>& scale) {

    simd<sycl::half, 256> b_vnni;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        simd<sycl::half, 16> f_even = raw.select<16, 1>((2 * d + 0) * 16);
        simd<sycl::half, 16> f_odd  = raw.select<16, 1>((2 * d + 1) * 16);
        b_vnni.select<16, 2>(d * 32 + 0) = f_even * scale;
        b_vnni.select<16, 2>(d * 32 + 1) = f_odd  * scale;
    }
    return b_vnni;
}

// Zero-shuffle VNNI-4 INT4 (256B) -> 512 signed int8 elements
ESIMD_INLINE simd<int8_t, 512> unpack_w4_to_vnni4_i8(simd<uint8_t, 256> raw) {
    simd<int8_t, 512> b_i8;
    simd<int8_t, 256> lo = simd<int8_t, 256>(raw << 4) >> 4;
    simd<int8_t, 256> hi = simd<int8_t, 256>(raw) >> 4;
    b_i8.select<256, 2>(0) = lo;
    b_i8.select<256, 2>(1) = hi;
    return b_i8;
}

// Compact Q4_K super-block metadata helpers for XMX DPAS kernels (returns FP16 sc/szp)
inline void load_w4_group_meta_h(
    const sycl::half* Scales,
    const sycl::half* Szps,
    const uint8_t*    Meta_u8,
    size_t n_tile, int g_tiles, int g,
    simd<sycl::half, 16>& sc_out,
    simd<sycl::half, 16>& szp_out) SYCL_ESIMD_FUNCTION {
    if (Meta_u8 != nullptr) {
        const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
        const size_t sb_off   = (n_tile * sb_tiles + static_cast<size_t>(g >> 3)) * 16;
        simd<float, 16>   d_sb    = load_cached<sycl::half, 16, 32>(Scales + sb_off);
        simd<float, 16>   dmin_sb = load_cached<sycl::half, 16, 32>(Szps   + sb_off);
        simd<uint8_t, 32> mq      = load_stream<uint8_t, 32, 32>(Meta_u8 + (n_tile * static_cast<size_t>(g_tiles) + g) * 32);
        sc_out  = simd<sycl::half, 16>(d_sb    * simd<float, 16>(mq.select<16, 1>(0)));
        szp_out = simd<sycl::half, 16>(dmin_sb * simd<float, 16>(mq.select<16, 1>(16)));
    } else {
        const size_t off = (n_tile * static_cast<size_t>(g_tiles) + g) * 16;
        sc_out  = load_stream<sycl::half, 16, 32>(Scales + off);
        szp_out = load_stream<sycl::half, 16, 32>(Szps   + off);
    }
}

inline void load_w4_swiglu_group_meta_h(
    const sycl::half* Scales_gu,
    const sycl::half* Szps_gu,
    const uint8_t*    Meta_gu_u8,
    size_t n_tile, int g_tiles, int g,
    simd<sycl::half, 16>& sc_g, simd<sycl::half, 16>& sc_u,
    simd<sycl::half, 16>& szp_g, simd<sycl::half, 16>& szp_u) SYCL_ESIMD_FUNCTION {
    if (Meta_gu_u8 != nullptr) {
        const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
        const size_t sb_off   = (n_tile * sb_tiles + static_cast<size_t>(g >> 3)) * 32;
        simd<sycl::half, 32> d_pair    = load_cached<sycl::half, 32, 64>(Scales_gu + sb_off);
        simd<sycl::half, 32> dmin_pair = load_cached<sycl::half, 32, 64>(Szps_gu   + sb_off);
        simd<uint8_t, 64>    mq        = load_stream<uint8_t, 64, 64>(Meta_gu_u8 + (n_tile * static_cast<size_t>(g_tiles) + g) * 64);
        sc_g  = simd<sycl::half, 16>(simd<float, 16>(d_pair.select<16, 1>(0))     * simd<float, 16>(mq.select<16, 1>(0)));
        szp_g = simd<sycl::half, 16>(simd<float, 16>(dmin_pair.select<16, 1>(0))  * simd<float, 16>(mq.select<16, 1>(16)));
        sc_u  = simd<sycl::half, 16>(simd<float, 16>(d_pair.select<16, 1>(16))    * simd<float, 16>(mq.select<16, 1>(32)));
        szp_u = simd<sycl::half, 16>(simd<float, 16>(dmin_pair.select<16, 1>(16)) * simd<float, 16>(mq.select<16, 1>(48)));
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

// Unpack 256B W4_B60_VNNI2_G32 [16(d_pair), 16(n)] nibbles -> 512B int8 VNNI-4 [8(s), 16(n), 4(k)]
inline simd<int8_t, 512> unpack_w4_vnni2_to_vnni4_i8(simd<uint8_t, 256> raw) SYCL_ESIMD_FUNCTION {
    simd<int8_t, 512> out;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        simd<uint8_t, 16> p0 = raw.select<16, 1>((2 * s + 0) * 16);
        simd<uint8_t, 16> p1 = raw.select<16, 1>((2 * s + 1) * 16);
        out.select<16, 4>(s * 64 + 0) = simd<int8_t, 16>(p0 & 0x0F);
        out.select<16, 4>(s * 64 + 1) = simd<int8_t, 16>(p0 >> 4);
        out.select<16, 4>(s * 64 + 2) = simd<int8_t, 16>(p1 & 0x0F);
        out.select<16, 4>(s * 64 + 3) = simd<int8_t, 16>(p1 >> 4);
    }
    return out;
}

} // namespace

// ============================================================================
// 1. PREFILL / BATCHED W4A16 LINEAR GEMM (M >= 2, XMX DPAS 16x32 tile)
// ============================================================================
template <int GROUP_SIZE>
void launch_qwen_w4a16_gemm_b60(
    sycl::queue& q,
    const sycl::half* A,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       C_out,
    int M, int N, int K,
    const uint8_t*    Meta_u8) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    constexpr int N_TILE = 32;
    constexpr int M_TILE = 16;

    const int k_tiles = K / K_STEP_FP16;
    const int g_tiles = K / GROUP_SIZE;

    // Small-M (2 <= M <= 8) Split-K XMX DPAS fast path:
    // Specialized RC=4 for M<=4 (halves DPAS cycles & SLM), 256B coalesced G=32 loads,
    // and explicit register double-buffering to saturate B60's 456 GB/s GDDR6 bus!
    if (M <= 8 && g_tiles >= 4) {
        const int sk_val = (N <= 2048 && g_tiles >= 8) ? 8 : 4;
        auto run_sk = [&](auto sk_tag, auto rc_tag) {
            constexpr int SK = decltype(sk_tag)::value;
            constexpr int RC = decltype(rc_tag)::value;
            const int num_n_tiles = N / 16;
            sycl::nd_range<1> ndr(static_cast<size_t>(num_n_tiles) * SK, SK);
            sycl_exp::properties props_128grf{intel_exp::grf_size<128>};
            q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_BYTES = SK * RC * 16 * sizeof(float);
                slm_init<SLM_BYTES>();

                const int n_tile = static_cast<int>(item.get_group(0));
                const int sk     = static_cast<int>(item.get_local_id(0));
                const int g_per  = (g_tiles + SK - 1) / SK;
                const int g_beg  = sk * g_per;
                const int g_end  = esimd_min(g_tiles, g_beg + g_per);

                simd<float, RC * 16> acc(0.0f);
                if constexpr (GROUP_SIZE == 32) {
                    if (g_beg < g_end) {
                        const size_t n_w_base = static_cast<size_t>(n_tile) * k_tiles;
                        if (Meta_u8 != nullptr && (g_beg & 7) == 0 && (g_end & 7) == 0) {
                            const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
                            for (int sb = g_beg >> 3; sb < (g_end >> 3); ++sb) {
                                const size_t sb_off = (static_cast<size_t>(n_tile) * sb_tiles + static_cast<size_t>(sb)) * 16;
                                const int g_base = sb * 8;
                                simd<sycl::half, 16> d_sb    = load_stream<sycl::half, 16, 32>(Scales  + sb_off);
                                simd<sycl::half, 16> dmin_sb = load_stream<sycl::half, 16, 32>(Szps    + sb_off);
                                simd<uint8_t, 256>   mq_sb   = load_stream<uint8_t, 256, 64>(Meta_u8 + (static_cast<size_t>(n_tile) * g_tiles + g_base) * 32);
                                simd<uint8_t, 256>   raw_cur = load_stream<uint8_t, 256, 64>(W_packed + (n_w_base + g_base * 2) * 128);
                                #pragma unroll
                                for (int sub = 0; sub < 8; ++sub) {
                                    simd<uint8_t, 256> raw_next;
                                    if (sub + 1 < 8) {
                                        raw_next = load_stream<uint8_t, 256, 64>(W_packed + (n_w_base + (g_base + sub + 1) * 2) * 128);
                                    }
                                    simd<sycl::half, 16> sc_cur  = d_sb    * simd<sycl::half, 16>(mq_sb.select<16, 1>(sub * 32));
                                    simd<sycl::half, 16> szp_cur = dmin_sb * simd<sycl::half, 16>(mq_sb.select<16, 1>(sub * 32 + 16));
                                    #pragma unroll
                                    for (int kt_in_g = 0; kt_in_g < 2; ++kt_in_g) {
                                        const int k_off = ((g_base + sub) * 2 + kt_in_g) * K_STEP_FP16;
                                        simd<sycl::half, RC * 16> a0(0);
                                        #pragma unroll
                                        for (int r = 0; r < RC; ++r) {
                                            if (r < M) {
                                                a0.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(r) * K + k_off);
                                            }
                                        }
                                        auto b0 = unpack_w4_to_vnni2(raw_cur.select<128, 1>(kt_in_g * 128), sc_cur, szp_cur);
                                        acc = xmx::dpas<8, RC, float>(acc, b0, a0);
                                    }
                                    raw_cur = raw_next;
                                }
                            }
                        } else {
                            simd<sycl::half, 16> sc_cur, szp_cur;
                            load_w4_group_meta_h(Scales, Szps, Meta_u8, n_tile, g_tiles, g_beg, sc_cur, szp_cur);
                            simd<uint8_t, 256>   raw_cur = load_stream<uint8_t, 256, 64>(W_packed + (n_w_base + g_beg * 2) * 128);

                            for (int g = g_beg; g < g_end; ++g) {
                                simd<sycl::half, 16> sc_next, szp_next;
                                simd<uint8_t, 256>   raw_next;
                                if (g + 1 < g_end) {
                                    load_w4_group_meta_h(Scales, Szps, Meta_u8, n_tile, g_tiles, g + 1, sc_next, szp_next);
                                    raw_next = load_stream<uint8_t, 256, 64>(W_packed + (n_w_base + (g + 1) * 2) * 128);
                                }

                                #pragma unroll
                                for (int kt_in_g = 0; kt_in_g < 2; ++kt_in_g) {
                                    const int k_off = (g * 2 + kt_in_g) * K_STEP_FP16;
                                    simd<sycl::half, RC * 16> a0(0);
                                    #pragma unroll
                                    for (int r = 0; r < RC; ++r) {
                                        if (r < M) {
                                            a0.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(r) * K + k_off);
                                        }
                                    }
                                    auto b0 = unpack_w4_to_vnni2(raw_cur.select<128, 1>(kt_in_g * 128), sc_cur, szp_cur);
                                    acc = xmx::dpas<8, RC, float>(acc, b0, a0);
                                }

                                sc_cur  = sc_next;
                                szp_cur = szp_next;
                                raw_cur = raw_next;
                            }
                        }
                    }
                } else {
                    for (int g = g_beg; g < g_end; ++g) {
                        simd<sycl::half, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
                        simd<sycl::half, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (static_cast<size_t>(n_tile) * g_tiles + g) * 16);
                        #pragma unroll
                        for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                            const int kt    = g * TILES_PER_G + kt_in_g;
                            const int k_off = kt * K_STEP_FP16;
                            simd<sycl::half, RC * 16> a0(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    a0.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(r) * K + k_off);
                                }
                            }
                            auto raw0 = load_stream<uint8_t, 128, 64>(W_packed + (static_cast<size_t>(n_tile) * k_tiles + kt) * 128);
                            auto b0 = unpack_w4_to_vnni2(raw0, sc, szp);
                            acc = xmx::dpas<8, RC, float>(acc, b0, a0);
                        }
                    }
                }

                const uint32_t slm_base = static_cast<uint32_t>(sk * RC * 16) * sizeof(float);
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < M) {
                        slm_block_store<float, 16>(slm_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc.template select<16, 1>(r * 16));
                    }
                }
                fence<fence_mask::local_barrier>();
                barrier();

                if (sk == 0) {
                    simd<float, 16> bias0(0.0f);
                    if (Bias != nullptr) bias0 = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
                    #pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        if (r < M) {
                            simd<float, 16> v = acc.template select<16, 1>(r * 16) + bias0;
                            #pragma unroll
                            for (int s = 1; s < SK; ++s) {
                                v += slm_block_load<float, 16>(static_cast<uint32_t>((s * RC + r) * 16) * sizeof(float));
                            }
                            if (Residual != nullptr) {
                                v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(r) * N + n_tile * 16));
                            }
                            block_store<sycl::half, 16>(C_out + static_cast<size_t>(r) * N + n_tile * 16, simd<sycl::half, 16>(v));
                        }
                    }
                }
            });
        };
        if (M <= 4) {
            if (sk_val == 8) run_sk(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
            else             run_sk(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        } else {
            if (sk_val == 8) run_sk(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
            else             run_sk(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
        }
        return;
    }

    sycl::range<2> global_range(N / N_TILE, (M + M_TILE - 1) / M_TILE);
    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    q.parallel_for(global_range, props_256grf, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;
        const int k_tiles = K / K_STEP_FP16;
        const int g_tiles = K / GROUP_SIZE;

        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            simd<sycl::half, 16> sc0, szp0, sc1, szp1;
            load_w4_group_meta_h(Scales, Szps, Meta_u8, n0_tile, g_tiles, g, sc0, szp0);
            load_w4_group_meta_h(Scales, Szps, Meta_u8, n1_tile, g_tiles, g, sc1, szp1);

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_FP16;

                simd<sycl::half, 128> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row0 = esimd_min(m_blk * 16 + r,     M - 1);
                    int row1 = esimd_min(m_blk * 16 + r + 8, M - 1);
                    a0.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(row0) * K + k_off);
                    a1.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(row1) * K + k_off);
                }

                auto raw0 = load_stream<uint8_t, 128, 64>(W_packed + (static_cast<size_t>(n0_tile) * k_tiles + kt) * 128);
                auto raw1 = load_stream<uint8_t, 128, 64>(W_packed + (static_cast<size_t>(n1_tile) * k_tiles + kt) * 128);

                auto b0 = unpack_w4_to_vnni2(raw0, sc0, szp0);
                auto b1 = unpack_w4_to_vnni2(raw1, sc1, szp1);

                acc00 = xmx::dpas<8, 8, float>(acc00, b0, a0);
                acc01 = xmx::dpas<8, 8, float>(acc01, b1, a0);
                acc10 = xmx::dpas<8, 8, float>(acc10, b0, a1);
                acc11 = xmx::dpas<8, 8, float>(acc11, b1, a1);
            }
        }

        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = load_cached<sycl::half, 16, 32>(Bias + n0_tile * 16);
            bias1 = load_cached<sycl::half, 16, 32>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;

            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
        }
    });
}

// ============================================================================
// 2. BATCHED XMX DPAS FUSED GATE + UP + SwiGLU GEMM (M >= 2, 16x16 tile)
// Dual DPAS accumulator sets (Gate + Up), computes SiLU(gate)*up in registers
// before block_store — eliminates M sequential M=1 weight re-reads!
// ============================================================================
template <int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_gemm_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_gu_packed,
    const sycl::half* Scales_gu,
    const sycl::half* Szps_gu,
    sycl::half*       Y_out,
    int M, int N_ff, int K,
    const uint8_t*    Meta_gu_u8) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    constexpr int M_TILE = 16;
    const int n_tiles = N_ff / 16;
    const int k_tiles = K / K_STEP_FP16;
    const int g_tiles = K / GROUP_SIZE;

    // 128-GRF Split-K=8 fast path for small-batch M <= 8 (e.g. unbundled shared
    // experts during MTP verify where N_ff=512 -> only 32 n_tiles in 256-GRF path).
    if (M <= 8 && g_tiles >= 8) {
        auto run_swiglu_sk8 = [&](auto rc_tag) {
            constexpr int RC = decltype(rc_tag)::value;
            constexpr int SK = 8;
            sycl::nd_range<2> ndr(
                sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(SK)),
                sycl::range<2>(1, static_cast<size_t>(SK)));
            sycl_exp::properties props_128grf{intel_exp::grf_size<128>};
            q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr uint32_t HALF_SLM = SK * RC * 16 * sizeof(float);
                slm_init<2 * HALF_SLM>();

                const int n_tile = static_cast<int>(item.get_group(0));
                const int sk     = static_cast<int>(item.get_local_id(1));

                const int g_per = (g_tiles + SK - 1) / SK;
                const int g_beg = sk * g_per;
                const int g_end = esimd_min(g_tiles, g_beg + g_per);

                simd<float, RC * 16> acc_g(0.0f);
                simd<float, RC * 16> acc_u(0.0f);

                for (int g = g_beg; g < g_end; ++g) {
                    simd<sycl::half, 16> sc_g, sc_u, szp_g, szp_u;
                    load_w4_swiglu_group_meta_h(Scales_gu, Szps_gu, Meta_gu_u8, n_tile, g_tiles, g, sc_g, sc_u, szp_g, szp_u);

                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt    = g * TILES_PER_G + kt_in_g;
                        const int k_off = kt * K_STEP_FP16;

                        simd<sycl::half, RC * 16> a_tile(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < M) {
                                a_tile.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(
                                    X + static_cast<size_t>(r) * K + k_off);
                            }
                        }

                        simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                            W_gu_packed + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);

                        auto bg = unpack_w4_to_vnni2(raw_gu.select<128, 1>(0),   sc_g, szp_g);
                        auto bu = unpack_w4_to_vnni2(raw_gu.select<128, 1>(128), sc_u, szp_u);

                        acc_g = xmx::dpas<8, RC, float>(acc_g, bg, a_tile);
                        acc_u = xmx::dpas<8, RC, float>(acc_u, bu, a_tile);
                    }
                }

                const uint32_t slm_g_base = static_cast<uint32_t>(sk * RC * 16) * sizeof(float);
                const uint32_t slm_u_base = HALF_SLM + slm_g_base;
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < M) {
                        slm_block_store<float, 16>(slm_g_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc_g.template select<16, 1>(r * 16));
                        slm_block_store<float, 16>(slm_u_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc_u.template select<16, 1>(r * 16));
                    }
                }
                fence<fence_mask::local_barrier>();
                barrier();

                if (sk == 0) {
                    #pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        if (r < M) {
                            simd<float, 16> gv = acc_g.template select<16, 1>(r * 16);
                            simd<float, 16> uv = acc_u.template select<16, 1>(r * 16);
                            #pragma unroll
                            for (int s = 1; s < SK; ++s) {
                                uint32_t off = static_cast<uint32_t>((s * RC + r) * 16) * sizeof(float);
                                gv += slm_block_load<float, 16>(off);
                                uv += slm_block_load<float, 16>(HALF_SLM + off);
                            }
                            simd<float, 16> out = (gv / (1.0f + exp(-gv))) * uv;
                            block_store<sycl::half, 16>(
                                Y_out + static_cast<size_t>(r) * N_ff + n_tile * 16,
                                simd<sycl::half, 16>(out));
                        }
                    }
                }
            });
        };
        if (M <= 4) run_swiglu_sk8(std::integral_constant<int, 4>{});
        else        run_swiglu_sk8(std::integral_constant<int, 8>{});
        return;
    }

    sycl::range<2> global_range(n_tiles, (M + M_TILE - 1) / M_TILE);
    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    q.parallel_for(global_range, props_256grf, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_tile  = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int k_tiles = K / K_STEP_FP16;
        const int g_tiles = K / GROUP_SIZE;

        // Dual DPAS accumulators: Gate (g0, g1) + Up (u0, u1) = 32 GRFs
        simd<float, 128> acc_g0(0.0f), acc_g1(0.0f);
        simd<float, 128> acc_u0(0.0f), acc_u1(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            simd<sycl::half, 16> sc_g, sc_u, szp_g, szp_u;
            load_w4_swiglu_group_meta_h(Scales_gu, Szps_gu, Meta_gu_u8, n_tile, g_tiles, g, sc_g, sc_u, szp_g, szp_u);

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_FP16;

                simd<sycl::half, 128> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row0 = esimd_min(m_blk * 16 + r,     M - 1);
                    int row1 = esimd_min(m_blk * 16 + r + 8, M - 1);
                    a0.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(row0) * K + k_off);
                    a1.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(X + static_cast<size_t>(row1) * K + k_off);
                }

                simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                    W_gu_packed + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);

                auto bg = unpack_w4_to_vnni2(raw_gu.select<128, 1>(0),   sc_g, szp_g);
                auto bu = unpack_w4_to_vnni2(raw_gu.select<128, 1>(128), sc_u, szp_u);

                acc_g0 = xmx::dpas<8, 8, float>(acc_g0, bg, a0);
                acc_g1 = xmx::dpas<8, 8, float>(acc_g1, bg, a1);
                acc_u0 = xmx::dpas<8, 8, float>(acc_u0, bu, a0);
                acc_u1 = xmx::dpas<8, 8, float>(acc_u1, bu, a1);
            }
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;
            if (row0 < M) {
                simd<float, 16> gv = acc_g0.select<16, 1>(r * 16);
                simd<float, 16> uv = acc_u0.select<16, 1>(r * 16);
                simd<float, 16> out = (gv / (1.0f + exp(-gv))) * uv;
                block_store<sycl::half, 16>(Y_out + static_cast<size_t>(row0) * N_ff + n_tile * 16, simd<sycl::half, 16>(out));
            }
            if (row1 < M) {
                simd<float, 16> gv = acc_g1.select<16, 1>(r * 16);
                simd<float, 16> uv = acc_u1.select<16, 1>(r * 16);
                simd<float, 16> out = (gv / (1.0f + exp(-gv))) * uv;
                block_store<sycl::half, 16>(Y_out + static_cast<size_t>(row1) * N_ff + n_tile * 16, simd<sycl::half, 16>(out));
            }
        }
    });
}

// ============================================================================
// 3. W4A8 (s8 DPAS) LONG-CONTEXT PREFILL GEMM (16x32 tile, 4 DPAS/step, 197 TOPS)
// Expanded from 8x16 to 16x32 to match W4A16 compute-to-load ratio.
// ============================================================================
template <int GROUP_SIZE>
void launch_qwen_w4a8_gemm_b60(
    sycl::queue& q,
    const int8_t*     A_i8,
    const float*      A_scales,
    const uint8_t*    W_vnni4,
    const sycl::half* W_scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       C_out,
    int M, int N, int K) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_INT8;
    constexpr int M_TILE = 16;
    constexpr int N_TILE = 32;

    sycl::range<2> global_range(N / N_TILE, (M + M_TILE - 1) / M_TILE);
    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    q.parallel_for(global_range, props_256grf, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;
        const int k_tiles = K / K_STEP_INT8;
        const int g_tiles = K / GROUP_SIZE;

        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        simd<float, 8> a_sc0, a_sc1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            a_sc0[r] = A_scales[esimd_min(m_blk * 16 + r,     M - 1)];
            a_sc1[r] = A_scales[esimd_min(m_blk * 16 + r + 8, M - 1)];
        }

        for (int g = 0; g < g_tiles; ++g) {
            simd<float, 16> w_sc0 = load_stream<sycl::half, 16, 32>(W_scales + (n0_tile * g_tiles + g) * 16);
            simd<float, 16> w_sc1 = load_stream<sycl::half, 16, 32>(W_scales + (n1_tile * g_tiles + g) * 16);

            simd<int32_t, 128> i32_00(0), i32_01(0);
            simd<int32_t, 128> i32_10(0), i32_11(0);

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_INT8;

                simd<int8_t, 256> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row0 = esimd_min(m_blk * 16 + r,     M - 1);
                    int row1 = esimd_min(m_blk * 16 + r + 8, M - 1);
                    a0.select<32, 1>(r * 32) = load_cached<int8_t, 32, 32>(A_i8 + static_cast<size_t>(row0) * K + k_off);
                    a1.select<32, 1>(r * 32) = load_cached<int8_t, 32, 32>(A_i8 + static_cast<size_t>(row1) * K + k_off);
                }

                auto raw0 = load_stream<uint8_t, 256, 64>(W_vnni4 + (static_cast<size_t>(n0_tile) * k_tiles + kt) * 256);
                auto raw1 = load_stream<uint8_t, 256, 64>(W_vnni4 + (static_cast<size_t>(n1_tile) * k_tiles + kt) * 256);
                auto b0 = unpack_w4_to_vnni4_i8(raw0);
                auto b1 = unpack_w4_to_vnni4_i8(raw1);

                i32_00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_00, b0, a0);
                i32_01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_01, b1, a0);
                i32_10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_10, b0, a1);
                i32_11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_11, b1, a1);
            }

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float s0 = a_sc0[r];
                float s1 = a_sc1[r];
                acc00.select<16, 1>(r * 16) += simd<float, 16>(i32_00.select<16, 1>(r * 16)) * (s0 * w_sc0);
                acc01.select<16, 1>(r * 16) += simd<float, 16>(i32_01.select<16, 1>(r * 16)) * (s0 * w_sc1);
                acc10.select<16, 1>(r * 16) += simd<float, 16>(i32_10.select<16, 1>(r * 16)) * (s1 * w_sc0);
                acc11.select<16, 1>(r * 16) += simd<float, 16>(i32_11.select<16, 1>(r * 16)) * (s1 * w_sc1);
            }
        }

        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = load_cached<sycl::half, 16, 32>(Bias + n0_tile * 16);
            bias1 = load_cached<sycl::half, 16, 32>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;
            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
        }
    });
}

// On-the-fly W4_B60_VNNI2_G32 -> s8 DPAS prefill (197 INT8 TOPS, zero extra VRAM, exact asymmetric szp)
void launch_qwen_w4a16_as_w4a8_prefill_b60(
    sycl::queue& q,
    const int8_t*     A_i8,
    const float*      A_scales,
    const uint8_t*    W_vnni2,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       C_out,
    int M, int N, int K,
    const uint8_t*    Meta_u8) {

    constexpr int M_TILE = 16;
    constexpr int N_TILE = 32;
    const int g_tiles = K / 32;

    sycl::range<2> global_range(static_cast<size_t>(N / N_TILE), static_cast<size_t>((M + M_TILE - 1) / M_TILE));
    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    q.parallel_for(global_range, props_256grf, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = static_cast<int>(idx.get_id(0));
        const int m_blk   = static_cast<int>(idx.get_id(1));
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;

        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        simd<float, 8> a_sc0, a_sc1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            a_sc0[r] = A_scales[esimd_min(m_blk * 16 + r,     M - 1)];
            a_sc1[r] = A_scales[esimd_min(m_blk * 16 + r + 8, M - 1)];
        }

        for (int g = 0; g < g_tiles; ++g) {
            simd<sycl::half, 16> sc0_h, szp0_h, sc1_h, szp1_h;
            load_w4_group_meta_h(Scales, Szps, Meta_u8, n0_tile, g_tiles, g, sc0_h, szp0_h);
            load_w4_group_meta_h(Scales, Szps, Meta_u8, n1_tile, g_tiles, g, sc1_h, szp1_h);
            simd<float, 16> w_sc0 = sc0_h, w_szp0 = szp0_h;
            simd<float, 16> w_sc1 = sc1_h, w_szp1 = szp1_h;

            simd<int8_t, 256> a0, a1;
            simd<float, 8> sum0, sum1;
            const int k_off = g * 32;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row0 = esimd_min(m_blk * 16 + r,     M - 1);
                int row1 = esimd_min(m_blk * 16 + r + 8, M - 1);
                simd<int8_t, 32> ar0 = load_cached<int8_t, 32, 32>(A_i8 + static_cast<size_t>(row0) * K + k_off);
                simd<int8_t, 32> ar1 = load_cached<int8_t, 32, 32>(A_i8 + static_cast<size_t>(row1) * K + k_off);
                a0.select<32, 1>(r * 32) = ar0;
                a1.select<32, 1>(r * 32) = ar1;
                sum0[r] = static_cast<float>(sycl::ext::intel::esimd::reduce<int32_t>(simd<int32_t, 32>(ar0), std::plus<>{})) * a_sc0[r];
                sum1[r] = static_cast<float>(sycl::ext::intel::esimd::reduce<int32_t>(simd<int32_t, 32>(ar1), std::plus<>{})) * a_sc1[r];
            }

            auto raw0 = load_stream<uint8_t, 256, 64>(W_vnni2 + (static_cast<size_t>(n0_tile) * g_tiles + g) * 256);
            auto raw1 = load_stream<uint8_t, 256, 64>(W_vnni2 + (static_cast<size_t>(n1_tile) * g_tiles + g) * 256);
            auto b0 = unpack_w4_vnni2_to_vnni4_i8(raw0);
            auto b1 = unpack_w4_vnni2_to_vnni4_i8(raw1);

            simd<int32_t, 128> i32_00(0), i32_01(0), i32_10(0), i32_11(0);
            i32_00 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_00, b0, a0);
            i32_01 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_01, b1, a0);
            i32_10 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_10, b0, a1);
            i32_11 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(i32_11, b1, a1);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float s0 = a_sc0[r], s1 = a_sc1[r];
                float xs0 = sum0[r], xs1 = sum1[r];
                acc00.select<16, 1>(r * 16) += simd<float, 16>(i32_00.select<16, 1>(r * 16)) * (s0 * w_sc0) + xs0 * w_szp0;
                acc01.select<16, 1>(r * 16) += simd<float, 16>(i32_01.select<16, 1>(r * 16)) * (s0 * w_sc1) + xs0 * w_szp1;
                acc10.select<16, 1>(r * 16) += simd<float, 16>(i32_10.select<16, 1>(r * 16)) * (s1 * w_sc0) + xs1 * w_szp0;
                acc11.select<16, 1>(r * 16) += simd<float, 16>(i32_11.select<16, 1>(r * 16)) * (s1 * w_sc1) + xs1 * w_szp1;
            }
        }

        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = load_cached<sycl::half, 16, 32>(Bias + n0_tile * 16);
            bias1 = load_cached<sycl::half, 16, 32>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;
            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
        }
    });
}

// ============================================================================
// 4. BATCHED XMX DPAS Q6_K GEMM (M >= 2, 16x32 tile — Q4_K_M & Q4_K_L prefill)
// ============================================================================
void launch_qwen_q6k_gemm_b60(
    sycl::queue& q,
    const sycl::half* A,
    const uint8_t*    W_lo,
    const uint8_t*    W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       C_out,
    int M, int N, int K) {

    constexpr int N_TILE = 32;
    constexpr int M_TILE = 16;

    // Small-M (2 <= M <= 8) Q6_K XMX DPAS fast path (e.g., M=4 verify lm_head):
    // M_TILE=8 (half the A loads & half the DPAS) + 128-GRF for 2x thread occupancy!
    if (M <= 8) {
        constexpr int RC = 8;
        const int num_n_tiles = N / 16;
        const int k_tiles     = K / 16;
        constexpr int WG      = 16;
        const int global_sz   = ((num_n_tiles + WG - 1) / WG) * WG;
        sycl_exp::properties props_128grf{intel_exp::grf_size<128>};

        q.parallel_for(sycl::nd_range<1>(global_sz, WG), props_128grf, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const int n_tile = static_cast<int>(item.get_global_id(0));
            if (n_tile >= num_n_tiles) return;
            const size_t row_base = static_cast<size_t>(n_tile) * k_tiles;

            simd<float, RC * 16> acc(0.0f);
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int k_off = kt * 16;
                const size_t t0 = row_base + kt;
                if (kt + 2 < k_tiles) {
                    prefetch_stream<128>(W_lo + (t0 + 2) * 128);
                    prefetch_stream<64>(W_hi  + (t0 + 2) * 64);
                }

                simd<sycl::half, RC * 16> a0(0);
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < M) {
                        a0.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(r) * K + k_off);
                    }
                }

                auto sc0 = load_stream<sycl::half, 16, 32>(Scales + t0 * 16);
                auto b0 = unpack_q6k_to_vnni2(
                    load_stream<uint8_t, 128, 64>(W_lo + t0 * 128),
                    load_stream<uint8_t, 64, 64>(W_hi  + t0 * 64), sc0);
                acc = xmx::dpas<8, RC, float>(acc, b0, a0);
            }

            simd<float, 16> bias0(0.0f);
            if (Bias != nullptr) bias0 = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                if (r < M) {
                    simd<float, 16> v = acc.select<16, 1>(r * 16) + bias0;
                    if (Residual != nullptr) {
                        v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(r) * N + n_tile * 16));
                    }
                    block_store<sycl::half, 16>(C_out + static_cast<size_t>(r) * N + n_tile * 16, simd<sycl::half, 16>(v));
                }
            }
        });
        return;
    }

    sycl::range<2> global_range(N / N_TILE, (M + M_TILE - 1) / M_TILE);
    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    q.parallel_for(global_range, props_256grf, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;
        const int k_tiles = K / 16;

        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int k_off = kt * 16;
            simd<sycl::half, 128> a0, a1;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row0 = esimd_min(m_blk * 16 + r,     M - 1);
                int row1 = esimd_min(m_blk * 16 + r + 8, M - 1);
                a0.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(row0) * K + k_off);
                a1.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(row1) * K + k_off);
            }

            const size_t t0 = static_cast<size_t>(n0_tile) * k_tiles + kt;
            const size_t t1 = static_cast<size_t>(n1_tile) * k_tiles + kt;

            auto sc0 = load_stream<sycl::half, 16, 32>(Scales + t0 * 16);
            auto sc1 = load_stream<sycl::half, 16, 32>(Scales + t1 * 16);
            auto b0 = unpack_q6k_to_vnni2(
                load_stream<uint8_t, 128, 64>(W_lo + t0 * 128),
                load_stream<uint8_t, 64, 64>(W_hi  + t0 * 64), sc0);
            auto b1 = unpack_q6k_to_vnni2(
                load_stream<uint8_t, 128, 64>(W_lo + t1 * 128),
                load_stream<uint8_t, 64, 64>(W_hi  + t1 * 64), sc1);

            acc00 = xmx::dpas<8, 8, float>(acc00, b0, a0);
            acc01 = xmx::dpas<8, 8, float>(acc01, b1, a0);
            acc10 = xmx::dpas<8, 8, float>(acc10, b0, a1);
            acc11 = xmx::dpas<8, 8, float>(acc11, b1, a1);
        }

        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = load_cached<sycl::half, 16, 32>(Bias + n0_tile * 16);
            bias1 = load_cached<sycl::half, 16, 32>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;
            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n0_tile * 16));
                    v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
        }
    });
}

// ============================================================================
// 5. BATCHED XMX DPAS Q8_0 GEMM (M >= 2, 16x32 tile — Q4_K_L & Qwen4 GDN prefill)
// ============================================================================
void launch_qwen_q8_0_gemm_b60(
    sycl::queue& q,
    const sycl::half* A,
    const int8_t*     W_i8,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       C_out,
    int M, int N, int K,
    sycl::half*       Hc_R_inout,
    const sycl::half* Hc_inject,
    int hc_count, int hc_inj_stride) {

    constexpr int N_TILE = 32;
    constexpr int M_TILE = 16;
    const int k_tiles = K / 16;
    const int g_tiles = K / 32;

    // Small-M (2 <= M <= 8) Split-K Q8_0 XMX DPAS fast path:
    // Uses SK=32 for narrow-N high-K (hc_attn_down/hc_ffn_down: N=272, K=8192 -> 544 threads!),
    // RC=4 for M<=4, and register double-buffering of W_i8!
    if (M <= 8 && g_tiles >= 4 && (N % 16 == 0)) {
        const int sk_val = (N <= 512 && g_tiles >= 32) ? 32 : ((N <= 512 && g_tiles >= 16) ? 16 : ((N <= 2048 && g_tiles >= 8) ? 8 : 4));
        auto run_sk = [&](auto sk_tag, auto rc_tag) {
            constexpr int SK = decltype(sk_tag)::value;
            constexpr int RC = decltype(rc_tag)::value;
            const int num_n_tiles = N / 16;
            sycl::nd_range<1> ndr(static_cast<size_t>(num_n_tiles) * SK, SK);
            sycl_exp::properties props_128grf{intel_exp::grf_size<128>};
            q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_BYTES = SK * RC * 16 * sizeof(float);
                slm_init<SLM_BYTES>();

                const int n_tile = static_cast<int>(item.get_group(0));
                const int sk     = static_cast<int>(item.get_local_id(0));
                const int g_per  = (g_tiles + SK - 1) / SK;
                const int g_beg  = sk * g_per;
                const int g_end  = esimd_min(g_tiles, g_beg + g_per);

                simd<float, RC * 16> acc(0.0f);
                if (g_beg < g_end) {
                    const size_t n_w_base = static_cast<size_t>(n_tile) * k_tiles;
                    const size_t n_s_base = static_cast<size_t>(n_tile) * g_tiles;
                    simd<sycl::half, 16> sc_cur = load_stream<sycl::half, 16, 32>(Scales + (n_s_base + g_beg) * 16);
                    simd<int8_t, 256>    w0_cur = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + g_beg * 2) * 256);

                    for (int g = g_beg; g < g_end; ++g) {
                        simd<int8_t, 256> w1_cur = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + g * 2 + 1) * 256);

                        // Compute sub=0 while w1_cur is in flight
                        {
                            const int k_off = (g * 2) * 16;
                            simd<sycl::half, RC * 16> a0(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    a0.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(r) * K + k_off);
                                }
                            }
                            auto b0 = unpack_q8_0_to_vnni2(w0_cur, sc_cur);
                            acc = xmx::dpas<8, RC, float>(acc, b0, a0);
                        }

                        // Issue next group's w0 + scale before computing sub=1
                        simd<sycl::half, 16> sc_next;
                        simd<int8_t, 256>    w0_next;
                        if (g + 1 < g_end) {
                            sc_next = load_stream<sycl::half, 16, 32>(Scales + (n_s_base + g + 1) * 16);
                            w0_next = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + (g + 1) * 2) * 256);
                        }

                        // Compute sub=1 while next group is in flight
                        {
                            const int k_off = (g * 2 + 1) * 16;
                            simd<sycl::half, RC * 16> a1(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    a1.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(r) * K + k_off);
                                }
                            }
                            auto b1 = unpack_q8_0_to_vnni2(w1_cur, sc_cur);
                            acc = xmx::dpas<8, RC, float>(acc, b1, a1);
                        }

                        sc_cur = sc_next;
                        w0_cur = w0_next;
                    }
                }

                const uint32_t slm_base = static_cast<uint32_t>(sk * RC * 16) * sizeof(float);
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < M) {
                        slm_block_store<float, 16>(slm_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc.template select<16, 1>(r * 16));
                    }
                }
                fence<fence_mask::local_barrier>();
                barrier();

                if (Hc_R_inout != nullptr && Hc_inject != nullptr && hc_count > 0 && hc_count <= SK) {
                    if (sk < hc_count) {
                        const int c = sk;
                        const float inv_hc = 1.0f / static_cast<float>(hc_count);
                        const int eff_inj = (hc_inj_stride > 0) ? hc_inj_stride : hc_count;
                        simd<float, 16> bias0(0.0f);
                        if (Bias != nullptr) bias0 = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < M) {
                                simd<float, 16> v = bias0;
                                #pragma unroll
                                for (int s = 0; s < SK; ++s) {
                                    v += slm_block_load<float, 16>(static_cast<uint32_t>((s * RC + r) * 16) * sizeof(float));
                                }
                                float inj = static_cast<float>(Hc_inject[static_cast<size_t>(r) * eff_inj + c]);
                                float g = 2.0f / (1.0f + sycl::exp(-inj * inv_hc));
                                sycl::half* r_ptr = Hc_R_inout + (static_cast<size_t>(r) * hc_count + c) * N + n_tile * 16;
                                simd<float, 16> rv = load_cached<sycl::half, 16, 32>(r_ptr);
                                block_store<sycl::half, 16>(r_ptr, simd<sycl::half, 16>(rv + v * g));
                            }
                        }
                    }
                } else if (sk == 0) {
                    simd<float, 16> bias0(0.0f);
                    if (Bias != nullptr) bias0 = load_cached<sycl::half, 16, 32>(Bias + n_tile * 16);
                    #pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        if (r < M) {
                            simd<float, 16> v = acc.template select<16, 1>(r * 16) + bias0;
                            #pragma unroll
                            for (int s = 1; s < SK; ++s) {
                                v += slm_block_load<float, 16>(static_cast<uint32_t>((s * RC + r) * 16) * sizeof(float));
                            }
                            if (Hc_R_inout != nullptr && Hc_inject != nullptr && hc_count > 0) {
                                const float inv_hc = 1.0f / static_cast<float>(hc_count);
                                const int eff_inj = (hc_inj_stride > 0) ? hc_inj_stride : hc_count;
                                for (int c = 0; c < hc_count; ++c) {
                                    float inj = static_cast<float>(Hc_inject[static_cast<size_t>(r) * eff_inj + c]);
                                    float g = 2.0f / (1.0f + sycl::exp(-inj * inv_hc));
                                    sycl::half* r_ptr = Hc_R_inout + (static_cast<size_t>(r) * hc_count + c) * N + n_tile * 16;
                                    simd<float, 16> rv = load_cached<sycl::half, 16, 32>(r_ptr);
                                    block_store<sycl::half, 16>(r_ptr, simd<sycl::half, 16>(rv + v * g));
                                }
                            } else {
                                if (Residual != nullptr) {
                                    v += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(r) * N + n_tile * 16));
                                }
                                block_store<sycl::half, 16>(C_out + static_cast<size_t>(r) * N + n_tile * 16, simd<sycl::half, 16>(v));
                            }
                        }
                    }
                }
            });
        };
        if (M <= 4) {
            if (sk_val == 32)      run_sk(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{});
            else if (sk_val == 16) run_sk(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
            else if (sk_val == 8)  run_sk(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
            else                   run_sk(std::integral_constant<int, 4>{},  std::integral_constant<int, 4>{});
        } else {
            if (sk_val == 32)      run_sk(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{});
            else if (sk_val == 16) run_sk(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
            else if (sk_val == 8)  run_sk(std::integral_constant<int, 8>{},  std::integral_constant<int, 8>{});
            else                   run_sk(std::integral_constant<int, 4>{},  std::integral_constant<int, 8>{});
        }
        return;
    }

    const int n_tiles = N / 16;
    sycl::range<2> global_range((n_tiles + 1) / 2, (M + M_TILE - 1) / M_TILE);
    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    q.parallel_for(global_range, props_256grf, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;
        const bool has_n1 = (n1_tile < n_tiles);
        const int n1_safe = has_n1 ? n1_tile : n0_tile;
        const int k_tiles = K / 16;
        const int g_tiles = K / 32;

        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            auto sc0 = load_stream<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n0_tile) * g_tiles + g) * 16);
            auto sc1 = load_stream<sycl::half, 16, 32>(Scales + (static_cast<size_t>(n1_safe) * g_tiles + g) * 16);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt    = g * 2 + sub;
                const int k_off = kt * 16;

                simd<sycl::half, 128> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row0 = esimd_min(m_blk * 16 + r,     M - 1);
                    int row1 = esimd_min(m_blk * 16 + r + 8, M - 1);
                    a0.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(row0) * K + k_off);
                    a1.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(A + static_cast<size_t>(row1) * K + k_off);
                }

                auto b0 = unpack_q8_0_to_vnni2(
                    load_stream<int8_t, 256, 64>(W_i8 + (static_cast<size_t>(n0_tile) * k_tiles + kt) * 256), sc0);
                auto b1 = unpack_q8_0_to_vnni2(
                    load_stream<int8_t, 256, 64>(W_i8 + (static_cast<size_t>(n1_safe) * k_tiles + kt) * 256), sc1);

                acc00 = xmx::dpas<8, 8, float>(acc00, b0, a0);
                acc01 = xmx::dpas<8, 8, float>(acc01, b1, a0);
                acc10 = xmx::dpas<8, 8, float>(acc10, b0, a1);
                acc11 = xmx::dpas<8, 8, float>(acc11, b1, a1);
            }
        }

        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = load_cached<sycl::half, 16, 32>(Bias + n0_tile * 16);
            if (has_n1) bias1 = load_cached<sycl::half, 16, 32>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;
            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n0_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                if (has_n1) {
                    simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                    if (Residual != nullptr) {
                        v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row0) * N + n1_tile * 16));
                    }
                    block_store<sycl::half, 16>(C_out + static_cast<size_t>(row0) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
                }
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n0_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                if (has_n1) {
                    simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                    if (Residual != nullptr) {
                        v1 += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + static_cast<size_t>(row1) * N + n1_tile * 16));
                    }
                    block_store<sycl::half, 16>(C_out + static_cast<size_t>(row1) * N + n1_tile * 16, simd<sycl::half, 16>(v1));
                }
            }
        }
    });
}

// ============================================================================
// 6. EXPERT-GROUPED BATCHED MoE PIPELINE (M > 1, 256-GRF XMX DPAS)
//    6a. launch_moe_bucket_tokens_b60  : SLM histogram + prefix sum + compact
//    6b. launch_moe_grouped_swiglu_b60 : 256-GRF XMX DPAS grouped Gate/Up+SiLU
//    6c. launch_moe_grouped_down_w4_b60 / q6k : 256-GRF XMX DPAS grouped Down
//    6d. launch_moe_reduce_pairs_b60   : Coalesced deterministic K-way reduce
// ============================================================================
void launch_moe_bucket_tokens_b60(
    sycl::queue& q,
    const int32_t* topk_ids,
    int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* active_experts,
    int32_t* num_active_experts,
    int32_t* sorted_pair_idx,
    int32_t total_pairs,
    int32_t num_experts) {

    constexpr int WG_THREADS = 16;
    constexpr int LANES      = 16;
    constexpr int CHUNKS     = 4;
    constexpr int MAX_E      = WG_THREADS * LANES * CHUNKS; // 1024 experts (12 KiB of 128 KiB SLM)

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(WG_THREADS), sycl::range<1>(WG_THREADS)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_COUNTS_OFF = 0;
                constexpr uint32_t SLM_OFFSET_OFF = MAX_E * sizeof(uint32_t);
                constexpr uint32_t SLM_CURSOR_OFF = 2 * MAX_E * sizeof(uint32_t);
                constexpr uint32_t SLM_SUMS_OFF   = 3 * MAX_E * sizeof(uint32_t);
                constexpr uint32_t SLM_TOTAL_SIZE = SLM_SUMS_OFF + WG_THREADS * sizeof(uint32_t);

                slm_init<SLM_TOTAL_SIZE>();

                const int tid = static_cast<int>(item.get_local_id(0));
                const simd<int32_t, LANES> lane_idx(0, 1);

                // 1. Zero SLM histogram counts (1024 uint32 = 4 KiB)
                {
                    simd<uint32_t, LANES> zero_v(0);
                    #pragma unroll
                    for (int c = 0; c < CHUNKS; ++c) {
                        uint32_t off = SLM_COUNTS_OFF + static_cast<uint32_t>((tid * CHUNKS + c) * LANES) * sizeof(uint32_t);
                        slm_block_store<uint32_t, LANES>(off, zero_v);
                    }
                }
                barrier();

                // 2. Atomic SLM histogram over all (token, k) pairs
                const simd<uint32_t, LANES> one_v(1);
                for (int base = tid * LANES; base < total_pairs; base += WG_THREADS * LANES) {
                    simd<int32_t, LANES> idx = lane_idx + base;
                    simd_mask<LANES> valid = (idx < total_pairs);

                    simd<int32_t, LANES> eids = block_load<int32_t, LANES>(topk_ids + base);
                    valid &= (eids >= 0) & (eids < num_experts);

                    simd<uint32_t, LANES> byte_offs =
                        SLM_COUNTS_OFF + simd<uint32_t, LANES>(eids) * static_cast<uint32_t>(sizeof(uint32_t));
                    slm_atomic_update<atomic_op::add, uint32_t, LANES>(byte_offs, one_v, valid);
                }
                barrier();

                // 3. 2-level exclusive prefix sum across up to 1024 experts + active expert compaction
                simd<uint32_t, LANES> counts_c[CHUNKS];
                simd<uint32_t, LANES> excl_c[CHUNKS];
                uint32_t running = 0;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    uint32_t my_cnt_off = SLM_COUNTS_OFF + static_cast<uint32_t>((tid * CHUNKS + c) * LANES) * sizeof(uint32_t);
                    counts_c[c] = slm_block_load<uint32_t, LANES>(my_cnt_off);
                    simd<uint32_t, LANES> incl = counts_c[c];
                    {
                        simd<uint32_t, LANES> s(0);
                        s.select<15, 1>(1) = incl.select<15, 1>(0); incl += s;
                        s = 0; s.select<14, 1>(2) = incl.select<14, 1>(0); incl += s;
                        s = 0; s.select<12, 1>(4) = incl.select<12, 1>(0); incl += s;
                        s = 0; s.select<8,  1>(8) = incl.select<8,  1>(0); incl += s;
                    }
                    excl_c[c] = (incl - counts_c[c]) + running;
                    running += incl[LANES - 1];
                }

                slm_scatter<uint32_t, 1>(
                    simd<uint32_t, 1>(SLM_SUMS_OFF + static_cast<uint32_t>(tid) * sizeof(uint32_t)),
                    simd<uint32_t, 1>(running));
                barrier();

                simd<uint32_t, LANES> all_sums = slm_block_load<uint32_t, LANES>(SLM_SUMS_OFF);
                simd<uint32_t, LANES> all_incl = all_sums;
                {
                    simd<uint32_t, LANES> s(0);
                    s.select<15, 1>(1) = all_incl.select<15, 1>(0); all_incl += s;
                    s = 0; s.select<14, 1>(2) = all_incl.select<14, 1>(0); all_incl += s;
                    s = 0; s.select<12, 1>(4) = all_incl.select<12, 1>(0); all_incl += s;
                    s = 0; s.select<8,  1>(8) = all_incl.select<8,  1>(0); all_incl += s;
                }

                uint32_t thread_base = (tid == 0) ? 0u : all_incl[tid - 1];
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    int e_base = (tid * CHUNKS + c) * LANES;
                    simd<uint32_t, LANES> excl = excl_c[c] + thread_base;
                    uint32_t my_off_byte = SLM_OFFSET_OFF + static_cast<uint32_t>(e_base) * sizeof(uint32_t);
                    uint32_t my_cur_byte = SLM_CURSOR_OFF + static_cast<uint32_t>(e_base) * sizeof(uint32_t);
                    slm_block_store<uint32_t, LANES>(my_off_byte, excl);
                    slm_block_store<uint32_t, LANES>(my_cur_byte, excl);
                    if (e_base < num_experts) {
                        block_store<int32_t, LANES>(expert_counts + e_base, simd<int32_t, LANES>(counts_c[c]));
                        block_store<int32_t, LANES>(expert_offsets + e_base, simd<int32_t, LANES>(excl));
                    }
                }
                if (tid == WG_THREADS - 1) {
                    expert_offsets[num_experts] = static_cast<int32_t>(all_incl[WG_THREADS - 1]);
                }
                barrier();

                if (tid == 0) {
                    int32_t e_act = 0;
                    for (int g = 0; g < num_experts; g += LANES) {
                        simd<uint32_t, LANES> c = slm_block_load<uint32_t, LANES>(
                            SLM_COUNTS_OFF + static_cast<uint32_t>(g) * sizeof(uint32_t));
                        #pragma unroll
                        for (int i = 0; i < LANES; ++i) {
                            if ((g + i) < num_experts && c[i] > 0) {
                                active_experts[e_act++] = g + i;
                            }
                        }
                    }
                    num_active_experts[0] = e_act;
                }
                barrier();

                // 4. Scatter flattened pair indices into expert-contiguous buckets
                for (int base = tid * LANES; base < total_pairs; base += WG_THREADS * LANES) {
                    simd<int32_t, LANES> idx = lane_idx + base;
                    simd_mask<LANES> valid = (idx < total_pairs);

                    simd<int32_t, LANES> eids = block_load<int32_t, LANES>(topk_ids + base);
                    valid &= (eids >= 0) & (eids < num_experts);

                    simd<uint32_t, LANES> cur_offs =
                        SLM_CURSOR_OFF + simd<uint32_t, LANES>(eids) * static_cast<uint32_t>(sizeof(uint32_t));
                    simd<uint32_t, LANES> dst_slots =
                        slm_atomic_update<atomic_op::add, uint32_t, LANES>(cur_offs, one_v, valid);

                    scatter<int32_t, LANES>(
                        sorted_pair_idx,
                        dst_slots * static_cast<uint32_t>(sizeof(int32_t)),
                        idx,
                        valid);
                }
            });
    });
}

template <int GROUP_SIZE>
void launch_moe_grouped_swiglu_b60(
    sycl::queue& q,
    const sycl::half* x_norm,
    const uint8_t* const* gu_data_ptrs,
    const sycl::half* const* gu_sc_ptrs,
    const sycl::half* const* gu_szp_ptrs,
    const int32_t* expert_counts,
    const int32_t* expert_offsets,
    const int32_t* active_experts,
    const int32_t* num_active_experts,
    const int32_t* sorted_pair_idx,
    sycl::half* inter_buf,
    int32_t M, int32_t num_experts, int32_t top_k, bool include_shared,
    int32_t hidden_size, int32_t ffn_dim,
    const uint8_t* const* gu_hi_ptrs) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    constexpr int TILE_N = 16;
    constexpr int RC     = 8;

    const int total_pairs = M * top_k;
    const int max_act_e   = (total_pairs < num_experts) ? total_pairs : num_experts;
    const int num_e_slots = max_act_e + (include_shared ? 1 : 0);
    const int num_n_tiles = ffn_dim / TILE_N;
    const int k_tiles     = hidden_size / K_STEP_FP16;
    const int g_tiles     = hidden_size / GROUP_SIZE;

    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    // 128-GRF Split-K=4 for small-batch M <= 8 verification, specialized with RC=4
    // when M <= 4 (halves DPAS cycles, accumulators, and SLM vs RC=8).
    if (M <= 8 && g_tiles >= 4) {
        auto run_moe_gu_sk = [&](auto rc_tag) {
            constexpr int RC_SM = decltype(rc_tag)::value;
            constexpr int SK = 4;
            sycl::nd_range<2> ndr(
                sycl::range<2>(static_cast<size_t>(num_e_slots) * SK, static_cast<size_t>(num_n_tiles)),
                sycl::range<2>(SK, 1));
            sycl_exp::properties props_128grf{intel_exp::grf_size<128>};
            q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            constexpr uint32_t HALF_SLM = SK * RC_SM * TILE_N * sizeof(float);
            slm_init<2 * HALF_SLM>();

            const int wg_e   = static_cast<int>(item.get_group(0));
            const int sk     = static_cast<int>(item.get_local_id(0));
            const int n_tile = static_cast<int>(item.get_group(1));

            const bool is_shared = include_shared && (wg_e == max_act_e);
            int expert_id = num_experts;
            int start     = total_pairs;
            int count     = M;

            if (!is_shared) {
                const int e_act = num_active_experts[0];
                if (wg_e >= e_act) return;
                expert_id = active_experts[wg_e];
                start     = expert_offsets[expert_id];
                count     = expert_counts[expert_id];
                if (count <= 0) return;
            }

            const uint8_t*    W_gu = gu_data_ptrs[expert_id];
            const uint8_t*    Hi   = gu_hi_ptrs ? gu_hi_ptrs[expert_id] : nullptr;
            const sycl::half* Sc   = gu_sc_ptrs[expert_id];
            const sycl::half* Szp  = gu_szp_ptrs[expert_id];

            const int rem = esimd_min(RC_SM, count);
            const sycl::half* row_ptrs[RC_SM];
            #pragma unroll
            for (int r = 0; r < RC_SM; ++r) {
                if (r < rem) {
                    int tok_idx = is_shared ? r : (sorted_pair_idx[start + r] / top_k);
                    row_ptrs[r] = x_norm + static_cast<size_t>(tok_idx) * hidden_size;
                } else {
                    row_ptrs[r] = x_norm;
                }
            }

            const int g_per = (g_tiles + SK - 1) / SK;
            const int g_beg = sk * g_per;
            const int g_end = esimd_min(g_tiles, g_beg + g_per);

            simd<float, RC_SM * TILE_N> gate_acc(0.0f);
            simd<float, RC_SM * TILE_N> up_acc(0.0f);

            if constexpr (GROUP_SIZE == 32) {
                if (g_beg < g_end) {
                    const size_t n_w_base = static_cast<size_t>(n_tile) * k_tiles;
                    if (Hi != nullptr && (g_beg & 3) == 0 && (g_end & 3) == 0) {
                        const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
                        for (int g4 = g_beg; g4 < g_end; g4 += 4) {
                            const size_t sb_off = (static_cast<size_t>(n_tile) * sb_tiles + static_cast<size_t>(g4 >> 3)) * 32;
                            simd<sycl::half, 32> d_pair    = load_stream<sycl::half, 32, 64>(Sc  + sb_off);
                            simd<sycl::half, 32> dmin_pair = load_stream<sycl::half, 32, 64>(Szp + sb_off);
                            simd<sycl::half, 16> dg = d_pair.select<16, 1>(0),    du = d_pair.select<16, 1>(16);
                            simd<sycl::half, 16> mg = dmin_pair.select<16, 1>(0), mu = dmin_pair.select<16, 1>(16);
                            simd<uint8_t, 256> mq4 = load_stream<uint8_t, 256, 64>(Hi + (static_cast<size_t>(n_tile) * g_tiles + g4) * 64);
                            simd<uint8_t, 256> raw0_cur = load_stream<uint8_t, 256, 64>(W_gu + (n_w_base + g4 * 2) * 256);

                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int g = g4 + sub;
                                simd<uint8_t, 256> raw1_cur = load_stream<uint8_t, 256, 64>(W_gu + (n_w_base + g * 2 + 1) * 256);
                                simd<sycl::half, 16> sc_g  = dg * simd<sycl::half, 16>(mq4.select<16, 1>(sub * 64 + 0));
                                simd<sycl::half, 16> szp_g = mg * simd<sycl::half, 16>(mq4.select<16, 1>(sub * 64 + 16));
                                simd<sycl::half, 16> sc_u  = du * simd<sycl::half, 16>(mq4.select<16, 1>(sub * 64 + 32));
                                simd<sycl::half, 16> szp_u = mu * simd<sycl::half, 16>(mq4.select<16, 1>(sub * 64 + 48));

                                {
                                    const int k_off = (g * 2) * K_STEP_FP16;
                                    auto bg = unpack_w4_to_vnni2(raw0_cur.select<128, 1>(0),   sc_g, szp_g);
                                    auto bu = unpack_w4_to_vnni2(raw0_cur.select<128, 1>(128), sc_u, szp_u);
                                    if (rem == 1) {
                                        simd<sycl::half, 16> a1 = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                        gate_acc.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(gate_acc.template select<16, 1>(0)), bg, a1);
                                        up_acc.template select<16, 1>(0)   = xmx::dpas<8, 1, float>(simd<float, 16>(up_acc.template select<16, 1>(0)),   bu, a1);
                                    } else if (rem == 2) {
                                        simd<sycl::half, 32> a2;
                                        a2.select<16, 1>(0)  = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                        a2.select<16, 1>(16) = load_cached<sycl::half, 16, 32>(row_ptrs[1] + k_off);
                                        gate_acc.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(gate_acc.template select<32, 1>(0)), bg, a2);
                                        up_acc.template select<32, 1>(0)   = xmx::dpas<8, 2, float>(simd<float, 32>(up_acc.template select<32, 1>(0)),   bu, a2);
                                    } else {
                                        simd<sycl::half, RC_SM * 16> a_tile(0);
                                        #pragma unroll
                                        for (int r = 0; r < RC_SM; ++r) {
                                            if (r < rem) {
                                                a_tile.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(row_ptrs[r] + k_off);
                                            }
                                        }
                                        gate_acc = xmx::dpas<8, RC_SM, float>(gate_acc, bg, a_tile);
                                        up_acc   = xmx::dpas<8, RC_SM, float>(up_acc,   bu, a_tile);
                                    }
                                }

                                simd<uint8_t, 256> raw0_next;
                                if (sub + 1 < 4) {
                                    raw0_next = load_stream<uint8_t, 256, 64>(W_gu + (n_w_base + (g + 1) * 2) * 256);
                                }

                                {
                                    const int k_off = (g * 2 + 1) * K_STEP_FP16;
                                    auto bg = unpack_w4_to_vnni2(raw1_cur.select<128, 1>(0),   sc_g, szp_g);
                                    auto bu = unpack_w4_to_vnni2(raw1_cur.select<128, 1>(128), sc_u, szp_u);
                                    if (rem == 1) {
                                        simd<sycl::half, 16> a1 = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                        gate_acc.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(gate_acc.template select<16, 1>(0)), bg, a1);
                                        up_acc.template select<16, 1>(0)   = xmx::dpas<8, 1, float>(simd<float, 16>(up_acc.template select<16, 1>(0)),   bu, a1);
                                    } else if (rem == 2) {
                                        simd<sycl::half, 32> a2;
                                        a2.select<16, 1>(0)  = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                        a2.select<16, 1>(16) = load_cached<sycl::half, 16, 32>(row_ptrs[1] + k_off);
                                        gate_acc.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(gate_acc.template select<32, 1>(0)), bg, a2);
                                        up_acc.template select<32, 1>(0)   = xmx::dpas<8, 2, float>(simd<float, 32>(up_acc.template select<32, 1>(0)),   bu, a2);
                                    } else {
                                        simd<sycl::half, RC_SM * 16> a_tile(0);
                                        #pragma unroll
                                        for (int r = 0; r < RC_SM; ++r) {
                                            if (r < rem) {
                                                a_tile.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(row_ptrs[r] + k_off);
                                            }
                                        }
                                        gate_acc = xmx::dpas<8, RC_SM, float>(gate_acc, bg, a_tile);
                                        up_acc   = xmx::dpas<8, RC_SM, float>(up_acc,   bu, a_tile);
                                    }
                                }
                                raw0_cur = raw0_next;
                            }
                        }
                    } else {
                        simd<sycl::half, 16> sc_g_cur, sc_u_cur, szp_g_cur, szp_u_cur;
                        load_w4_swiglu_group_meta_h(Sc, Szp, Hi, n_tile, g_tiles, g_beg, sc_g_cur, sc_u_cur, szp_g_cur, szp_u_cur);
                        simd<uint8_t, 256>   raw0_cur = load_stream<uint8_t, 256, 64>(W_gu + (n_w_base + g_beg * 2) * 256);

                        for (int g = g_beg; g < g_end; ++g) {
                            simd<uint8_t, 256> raw1_cur = load_stream<uint8_t, 256, 64>(W_gu + (n_w_base + g * 2 + 1) * 256);

                            simd<sycl::half, 16> sc_g  = sc_g_cur;
                            simd<sycl::half, 16> sc_u  = sc_u_cur;
                            simd<sycl::half, 16> szp_g = szp_g_cur;
                            simd<sycl::half, 16> szp_u = szp_u_cur;

                            {
                                const int k_off = (g * 2) * K_STEP_FP16;
                                auto bg = unpack_w4_to_vnni2(raw0_cur.select<128, 1>(0),   sc_g, szp_g);
                                auto bu = unpack_w4_to_vnni2(raw0_cur.select<128, 1>(128), sc_u, szp_u);
                                if (rem == 1) {
                                    simd<sycl::half, 16> a1 = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                    gate_acc.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(gate_acc.template select<16, 1>(0)), bg, a1);
                                    up_acc.template select<16, 1>(0)   = xmx::dpas<8, 1, float>(simd<float, 16>(up_acc.template select<16, 1>(0)),   bu, a1);
                                } else if (rem == 2) {
                                    simd<sycl::half, 32> a2;
                                    a2.select<16, 1>(0)  = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                    a2.select<16, 1>(16) = load_cached<sycl::half, 16, 32>(row_ptrs[1] + k_off);
                                    gate_acc.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(gate_acc.template select<32, 1>(0)), bg, a2);
                                    up_acc.template select<32, 1>(0)   = xmx::dpas<8, 2, float>(simd<float, 32>(up_acc.template select<32, 1>(0)),   bu, a2);
                                } else {
                                    simd<sycl::half, RC_SM * 16> a_tile(0);
                                    #pragma unroll
                                    for (int r = 0; r < RC_SM; ++r) {
                                        if (r < rem) {
                                            a_tile.template select<16, 1>(r * 16) =
                                                load_cached<sycl::half, 16, 32>(row_ptrs[r] + k_off);
                                        }
                                    }
                                    gate_acc = xmx::dpas<8, RC_SM, float>(gate_acc, bg, a_tile);
                                    up_acc   = xmx::dpas<8, RC_SM, float>(up_acc,   bu, a_tile);
                                }
                            }

                            simd<sycl::half, 16> sc_g_next, sc_u_next, szp_g_next, szp_u_next;
                            simd<uint8_t, 256>   raw0_next;
                            if (g + 1 < g_end) {
                                load_w4_swiglu_group_meta_h(Sc, Szp, Hi, n_tile, g_tiles, g + 1, sc_g_next, sc_u_next, szp_g_next, szp_u_next);
                                raw0_next = load_stream<uint8_t, 256, 64>(W_gu + (n_w_base + (g + 1) * 2) * 256);
                            }

                            {
                                const int k_off = (g * 2 + 1) * K_STEP_FP16;
                                auto bg = unpack_w4_to_vnni2(raw1_cur.select<128, 1>(0),   sc_g, szp_g);
                                auto bu = unpack_w4_to_vnni2(raw1_cur.select<128, 1>(128), sc_u, szp_u);
                                if (rem == 1) {
                                    simd<sycl::half, 16> a1 = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                    gate_acc.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(gate_acc.template select<16, 1>(0)), bg, a1);
                                    up_acc.template select<16, 1>(0)   = xmx::dpas<8, 1, float>(simd<float, 16>(up_acc.template select<16, 1>(0)),   bu, a1);
                                } else if (rem == 2) {
                                    simd<sycl::half, 32> a2;
                                    a2.select<16, 1>(0)  = load_cached<sycl::half, 16, 32>(row_ptrs[0] + k_off);
                                    a2.select<16, 1>(16) = load_cached<sycl::half, 16, 32>(row_ptrs[1] + k_off);
                                    gate_acc.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(gate_acc.template select<32, 1>(0)), bg, a2);
                                    up_acc.template select<32, 1>(0)   = xmx::dpas<8, 2, float>(simd<float, 32>(up_acc.template select<32, 1>(0)),   bu, a2);
                                } else {
                                    simd<sycl::half, RC_SM * 16> a_tile(0);
                                    #pragma unroll
                                    for (int r = 0; r < RC_SM; ++r) {
                                        if (r < rem) {
                                            a_tile.template select<16, 1>(r * 16) =
                                                load_cached<sycl::half, 16, 32>(row_ptrs[r] + k_off);
                                        }
                                    }
                                    gate_acc = xmx::dpas<8, RC_SM, float>(gate_acc, bg, a_tile);
                                    up_acc   = xmx::dpas<8, RC_SM, float>(up_acc,   bu, a_tile);
                                }
                            }

                            sc_g_cur   = sc_g_next;
                            sc_u_cur   = sc_u_next;
                            szp_g_cur  = szp_g_next;
                            szp_u_cur  = szp_u_next;
                            raw0_cur   = raw0_next;
                        }
                    }
                }
            } else {
                for (int g = g_beg; g < g_end; ++g) {
                    const size_t meta_off = (static_cast<size_t>(n_tile) * g_tiles + g) * 32;
                    simd<sycl::half, 32> sc_pair  = load_stream<sycl::half, 32, 64>(Sc  + meta_off);
                    simd<sycl::half, 32> szp_pair = load_stream<sycl::half, 32, 64>(Szp + meta_off);

                    simd<sycl::half, 16> sc_g  = sc_pair.select<16, 1>(0);
                    simd<sycl::half, 16> sc_u  = sc_pair.select<16, 1>(16);
                    simd<sycl::half, 16> szp_g = szp_pair.select<16, 1>(0);
                    simd<sycl::half, 16> szp_u = szp_pair.select<16, 1>(16);

                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt    = g * TILES_PER_G + kt_in_g;
                        const int k_off = kt * K_STEP_FP16;

                        simd<sycl::half, RC_SM * 16> a_tile(0);
                        #pragma unroll
                        for (int r = 0; r < RC_SM; ++r) {
                            if (r < rem) {
                                a_tile.template select<16, 1>(r * 16) =
                                    load_cached<sycl::half, 16, 32>(row_ptrs[r] + k_off);
                            }
                        }

                        simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                            W_gu + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);

                        auto bg = unpack_w4_to_vnni2(raw_gu.select<128, 1>(0),   sc_g, szp_g);
                        auto bu = unpack_w4_to_vnni2(raw_gu.select<128, 1>(128), sc_u, szp_u);

                        gate_acc = xmx::dpas<8, RC_SM, float>(gate_acc, bg, a_tile);
                        up_acc   = xmx::dpas<8, RC_SM, float>(up_acc,   bu, a_tile);
                    }
                }
            }

            const uint32_t slm_g_base = static_cast<uint32_t>(sk * RC_SM * TILE_N) * sizeof(float);
            const uint32_t slm_u_base = HALF_SLM + slm_g_base;
            #pragma unroll
            for (int r = 0; r < RC_SM; ++r) {
                if (r < rem) {
                    slm_block_store<float, TILE_N>(slm_g_base + static_cast<uint32_t>(r * TILE_N) * sizeof(float), gate_acc.template select<TILE_N, 1>(r * TILE_N));
                    slm_block_store<float, TILE_N>(slm_u_base + static_cast<uint32_t>(r * TILE_N) * sizeof(float), up_acc.template select<TILE_N, 1>(r * TILE_N));
                }
            }
            fence<fence_mask::local_barrier>();
            barrier();

            if (sk == 0) {
                #pragma unroll
                for (int r = 0; r < RC_SM; ++r) {
                    if (r < rem) {
                        simd<float, TILE_N> gv = gate_acc.template select<TILE_N, 1>(r * TILE_N);
                        simd<float, TILE_N> uv = up_acc.template select<TILE_N, 1>(r * TILE_N);
                        #pragma unroll
                        for (int s = 1; s < SK; ++s) {
                            uint32_t off = static_cast<uint32_t>((s * RC_SM + r) * TILE_N) * sizeof(float);
                            gv += slm_block_load<float, TILE_N>(off);
                            uv += slm_block_load<float, TILE_N>(HALF_SLM + off);
                        }
                        simd<float, TILE_N> out = (gv / (1.0f + exp(-gv))) * uv;
                        sycl::half* dst = inter_buf +
                            static_cast<size_t>(start + r) * ffn_dim + n_tile * TILE_N;
                        block_store<sycl::half, TILE_N>(dst, simd<sycl::half, TILE_N>(out));
                    }
                }
            }
            });
        };
        if (M <= 4) run_moe_gu_sk(std::integral_constant<int, 4>{});
        else        run_moe_gu_sk(std::integral_constant<int, 8>{});
        return;
    }

    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(num_e_slots), static_cast<size_t>(num_n_tiles)),
        props_256grf,
        [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            const int wg_e   = static_cast<int>(idx.get_id(0));
            const int n_tile = static_cast<int>(idx.get_id(1));

            const bool is_shared = include_shared && (wg_e == max_act_e);
            int expert_id = num_experts;
            int start     = total_pairs;
            int count     = M;

            if (!is_shared) {
                const int e_act = num_active_experts[0];
                if (wg_e >= e_act) return;
                expert_id = active_experts[wg_e];
                start     = expert_offsets[expert_id];
                count     = expert_counts[expert_id];
                if (count <= 0) return;
            }

            const uint8_t*    W_gu = gu_data_ptrs[expert_id];
            const uint8_t*    Hi   = gu_hi_ptrs ? gu_hi_ptrs[expert_id] : nullptr;
            const sycl::half* Sc   = gu_sc_ptrs[expert_id];
            const sycl::half* Szp  = gu_szp_ptrs[expert_id];

            for (int m_base = 0; m_base < count; m_base += RC) {
                const int rem = esimd_min(RC, count - m_base);

                const sycl::half* row_ptrs[RC];
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < rem) {
                        int tok_idx = is_shared
                            ? (m_base + r)
                            : (sorted_pair_idx[start + m_base + r] / top_k);
                        row_ptrs[r] = x_norm + static_cast<size_t>(tok_idx) * hidden_size;
                    } else {
                        row_ptrs[r] = x_norm;
                    }
                }

                simd<float, RC * TILE_N> gate_acc(0.0f);
                simd<float, RC * TILE_N> up_acc(0.0f);

                for (int g = 0; g < g_tiles; ++g) {
                    simd<sycl::half, 16> sc_g, sc_u, szp_g, szp_u;
                    load_w4_swiglu_group_meta_h(Sc, Szp, Hi, n_tile, g_tiles, g, sc_g, sc_u, szp_g, szp_u);

                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt    = g * TILES_PER_G + kt_in_g;
                        const int k_off = kt * K_STEP_FP16;

                        simd<sycl::half, RC * 16> a_tile(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < rem) {
                                a_tile.select<16, 1>(r * 16) =
                                    load_cached<sycl::half, 16, 32>(row_ptrs[r] + k_off);
                            }
                        }

                        simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                            W_gu + (static_cast<size_t>(n_tile) * k_tiles + kt) * 256);

                        auto bg = unpack_w4_to_vnni2(raw_gu.select<128, 1>(0),   sc_g, szp_g);
                        auto bu = unpack_w4_to_vnni2(raw_gu.select<128, 1>(128), sc_u, szp_u);

                        gate_acc = xmx::dpas<8, RC, float>(gate_acc, bg, a_tile);
                        up_acc   = xmx::dpas<8, RC, float>(up_acc,   bu, a_tile);
                    }
                }

                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < rem) {
                        simd<float, TILE_N> gv = gate_acc.select<TILE_N, 1>(r * TILE_N);
                        simd<float, TILE_N> uv = up_acc.select<TILE_N, 1>(r * TILE_N);
                        simd<float, TILE_N> out = (gv / (1.0f + exp(-gv))) * uv;
                        sycl::half* dst = inter_buf +
                            static_cast<size_t>(start + m_base + r) * ffn_dim + n_tile * TILE_N;
                        block_store<sycl::half, TILE_N>(dst, simd<sycl::half, TILE_N>(out));
                    }
                }
            }
        });
}

template <int GROUP_SIZE>
void launch_moe_grouped_down_w4_b60(
    sycl::queue& q,
    const sycl::half* inter_buf,
    const uint8_t* const* dn_data_ptrs,
    const sycl::half* const* dn_sc_ptrs,
    const sycl::half* const* dn_szp_ptrs,
    const int32_t* expert_counts,
    const int32_t* expert_offsets,
    const int32_t* active_experts,
    const int32_t* num_active_experts,
    const int32_t* sorted_pair_idx,
    sycl::half* pair_out,
    int32_t M, int32_t num_experts, int32_t top_k, bool include_shared,
    int32_t hidden_size, int32_t ffn_dim,
    const uint8_t* const* dn_hi_ptrs) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;
    constexpr int N_TILE = 32;
    constexpr int RC     = 8;

    const int total_pairs = M * top_k;
    const int max_act_e   = (total_pairs < num_experts) ? total_pairs : num_experts;
    const int num_e_slots = max_act_e + (include_shared ? 1 : 0);
    const int num_n_blks  = hidden_size / N_TILE;
    const int k_tiles     = ffn_dim / K_STEP_FP16;
    const int g_tiles     = ffn_dim / GROUP_SIZE;

    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};

    // 128-GRF Split-K=4 for small-batch M <= 8 verification, specialized with RC=4
    // when M <= 4 (halves DPAS cycles, accumulators, and SLM vs RC=8).
    if (M <= 8 && g_tiles >= 4) {
        auto run_moe_dn_sk = [&](auto rc_tag) {
            constexpr int RC_SM = decltype(rc_tag)::value;
            constexpr int SK = 4;
            sycl::nd_range<2> ndr(
                sycl::range<2>(static_cast<size_t>(num_e_slots) * SK, static_cast<size_t>(num_n_blks)),
                sycl::range<2>(SK, 1));
            sycl_exp::properties props_128grf{intel_exp::grf_size<128>};
            q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            constexpr uint32_t HALF_SLM = SK * RC_SM * 16 * sizeof(float);
            slm_init<2 * HALF_SLM>();

            const int wg_e    = static_cast<int>(item.get_group(0));
            const int sk      = static_cast<int>(item.get_local_id(0));
            const int n_blk   = static_cast<int>(item.get_group(1));
            const int n0_tile = n_blk * 2;
            const int n1_tile = n_blk * 2 + 1;

            const bool is_shared = include_shared && (wg_e == max_act_e);
            int expert_id = num_experts;
            int start     = total_pairs;
            int count     = M;

            if (!is_shared) {
                const int e_act = num_active_experts[0];
                if (wg_e >= e_act) return;
                expert_id = active_experts[wg_e];
                start     = expert_offsets[expert_id];
                count     = expert_counts[expert_id];
                if (count <= 0) return;
            }

            const uint8_t*    W_dn = dn_data_ptrs[expert_id];
            const uint8_t*    Hi   = dn_hi_ptrs ? dn_hi_ptrs[expert_id] : nullptr;
            const sycl::half* Sc   = dn_sc_ptrs[expert_id];
            const sycl::half* Szp  = dn_szp_ptrs[expert_id];

            const int rem = esimd_min(RC_SM, count);
            const int g_per = (g_tiles + SK - 1) / SK;
            const int g_beg = sk * g_per;
            const int g_end = esimd_min(g_tiles, g_beg + g_per);

            simd<float, RC_SM * 16> acc0(0.0f);
            simd<float, RC_SM * 16> acc1(0.0f);

            if constexpr (GROUP_SIZE == 32) {
                if (g_beg < g_end) {
                    const size_t w0_base = static_cast<size_t>(n0_tile) * k_tiles;
                    const size_t w1_base = static_cast<size_t>(n1_tile) * k_tiles;

                    if (Hi != nullptr && (g_beg & 3) == 0 && (g_end & 3) == 0) {
                        const size_t sb_tiles = static_cast<size_t>(g_tiles >> 3);
                        for (int g4 = g_beg; g4 < g_end; g4 += 4) {
                            const size_t sb0_off = (static_cast<size_t>(n0_tile) * sb_tiles + static_cast<size_t>(g4 >> 3)) * 16;
                            const size_t sb1_off = (static_cast<size_t>(n1_tile) * sb_tiles + static_cast<size_t>(g4 >> 3)) * 16;
                            simd<sycl::half, 16> d0_sb = load_stream<sycl::half, 16, 32>(Sc  + sb0_off);
                            simd<sycl::half, 16> m0_sb = load_stream<sycl::half, 16, 32>(Szp + sb0_off);
                            simd<sycl::half, 16> d1_sb = load_stream<sycl::half, 16, 32>(Sc  + sb1_off);
                            simd<sycl::half, 16> m1_sb = load_stream<sycl::half, 16, 32>(Szp + sb1_off);
                            simd<uint8_t, 128> mq0 = load_stream<uint8_t, 128, 64>(Hi + (static_cast<size_t>(n0_tile) * g_tiles + g4) * 32);
                            simd<uint8_t, 128> mq1 = load_stream<uint8_t, 128, 64>(Hi + (static_cast<size_t>(n1_tile) * g_tiles + g4) * 32);
                            simd<uint8_t, 256> r0_cur = load_stream<uint8_t, 256, 64>(W_dn + (w0_base + g4 * 2) * 128);
                            simd<uint8_t, 256> r1_cur = load_stream<uint8_t, 256, 64>(W_dn + (w1_base + g4 * 2) * 128);

                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int g = g4 + sub;
                                simd<uint8_t, 256> r0_next, r1_next;
                                if (sub + 1 < 4) {
                                    r0_next = load_stream<uint8_t, 256, 64>(W_dn + (w0_base + (g + 1) * 2) * 128);
                                    r1_next = load_stream<uint8_t, 256, 64>(W_dn + (w1_base + (g + 1) * 2) * 128);
                                }
                                simd<sycl::half, 16> sc0_cur  = d0_sb * simd<sycl::half, 16>(mq0.select<16, 1>(sub * 32 + 0));
                                simd<sycl::half, 16> szp0_cur = m0_sb * simd<sycl::half, 16>(mq0.select<16, 1>(sub * 32 + 16));
                                simd<sycl::half, 16> sc1_cur  = d1_sb * simd<sycl::half, 16>(mq1.select<16, 1>(sub * 32 + 0));
                                simd<sycl::half, 16> szp1_cur = m1_sb * simd<sycl::half, 16>(mq1.select<16, 1>(sub * 32 + 16));

                                #pragma unroll
                                for (int kt_in_g = 0; kt_in_g < 2; ++kt_in_g) {
                                    const int k_off = (g * 2 + kt_in_g) * K_STEP_FP16;
                                    auto b0 = unpack_w4_to_vnni2(r0_cur.select<128, 1>(kt_in_g * 128), sc0_cur, szp0_cur);
                                    auto b1 = unpack_w4_to_vnni2(r1_cur.select<128, 1>(kt_in_g * 128), sc1_cur, szp1_cur);
                                    if (rem == 1) {
                                        simd<sycl::half, 16> a1 = load_cached<sycl::half, 16, 32>(
                                            inter_buf + static_cast<size_t>(start) * ffn_dim + k_off);
                                        acc0.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(acc0.template select<16, 1>(0)), b0, a1);
                                        acc1.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(acc1.template select<16, 1>(0)), b1, a1);
                                    } else if (rem == 2) {
                                        simd<sycl::half, 32> a2;
                                        a2.select<16, 1>(0)  = load_cached<sycl::half, 16, 32>(inter_buf + static_cast<size_t>(start) * ffn_dim + k_off);
                                        a2.select<16, 1>(16) = load_cached<sycl::half, 16, 32>(inter_buf + static_cast<size_t>(start + 1) * ffn_dim + k_off);
                                        acc0.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(acc0.template select<32, 1>(0)), b0, a2);
                                        acc1.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(acc1.template select<32, 1>(0)), b1, a2);
                                    } else {
                                        simd<sycl::half, RC_SM * 16> a_tile(0);
                                        #pragma unroll
                                        for (int r = 0; r < RC_SM; ++r) {
                                            if (r < rem) {
                                                a_tile.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(
                                                    inter_buf + static_cast<size_t>(start + r) * ffn_dim + k_off);
                                            }
                                        }
                                        acc0 = xmx::dpas<8, RC_SM, float>(acc0, b0, a_tile);
                                        acc1 = xmx::dpas<8, RC_SM, float>(acc1, b1, a_tile);
                                    }
                                }
                                r0_cur = r0_next;
                                r1_cur = r1_next;
                            }
                        }
                    } else {
                        simd<sycl::half, 16> sc0_cur, szp0_cur, sc1_cur, szp1_cur;
                        load_w4_group_meta_h(Sc, Szp, Hi, n0_tile, g_tiles, g_beg, sc0_cur, szp0_cur);
                        load_w4_group_meta_h(Sc, Szp, Hi, n1_tile, g_tiles, g_beg, sc1_cur, szp1_cur);
                        simd<uint8_t, 256>   r0_cur   = load_stream<uint8_t, 256, 64>(W_dn + (w0_base + g_beg * 2) * 128);
                        simd<uint8_t, 256>   r1_cur   = load_stream<uint8_t, 256, 64>(W_dn + (w1_base + g_beg * 2) * 128);

                        for (int g = g_beg; g < g_end; ++g) {
                            simd<sycl::half, 16> sc0_next, szp0_next, sc1_next, szp1_next;
                            simd<uint8_t, 256>   r0_next, r1_next;
                            if (g + 1 < g_end) {
                                load_w4_group_meta_h(Sc, Szp, Hi, n0_tile, g_tiles, g + 1, sc0_next, szp0_next);
                                load_w4_group_meta_h(Sc, Szp, Hi, n1_tile, g_tiles, g + 1, sc1_next, szp1_next);
                                r0_next   = load_stream<uint8_t, 256, 64>(W_dn + (w0_base + (g + 1) * 2) * 128);
                                r1_next   = load_stream<uint8_t, 256, 64>(W_dn + (w1_base + (g + 1) * 2) * 128);
                            }

                            #pragma unroll
                            for (int kt_in_g = 0; kt_in_g < 2; ++kt_in_g) {
                                const int k_off = (g * 2 + kt_in_g) * K_STEP_FP16;
                                auto b0 = unpack_w4_to_vnni2(r0_cur.select<128, 1>(kt_in_g * 128), sc0_cur, szp0_cur);
                                auto b1 = unpack_w4_to_vnni2(r1_cur.select<128, 1>(kt_in_g * 128), sc1_cur, szp1_cur);
                                if (rem == 1) {
                                    simd<sycl::half, 16> a1 = load_cached<sycl::half, 16, 32>(
                                        inter_buf + static_cast<size_t>(start) * ffn_dim + k_off);
                                    acc0.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(acc0.template select<16, 1>(0)), b0, a1);
                                    acc1.template select<16, 1>(0) = xmx::dpas<8, 1, float>(simd<float, 16>(acc1.template select<16, 1>(0)), b1, a1);
                                } else if (rem == 2) {
                                    simd<sycl::half, 32> a2;
                                    a2.select<16, 1>(0)  = load_cached<sycl::half, 16, 32>(inter_buf + static_cast<size_t>(start) * ffn_dim + k_off);
                                    a2.select<16, 1>(16) = load_cached<sycl::half, 16, 32>(inter_buf + static_cast<size_t>(start + 1) * ffn_dim + k_off);
                                    acc0.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(acc0.template select<32, 1>(0)), b0, a2);
                                    acc1.template select<32, 1>(0) = xmx::dpas<8, 2, float>(simd<float, 32>(acc1.template select<32, 1>(0)), b1, a2);
                                } else {
                                    simd<sycl::half, RC_SM * 16> a_tile(0);
                                    #pragma unroll
                                    for (int r = 0; r < RC_SM; ++r) {
                                        if (r < rem) {
                                            a_tile.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(
                                                inter_buf + static_cast<size_t>(start + r) * ffn_dim + k_off);
                                        }
                                    }
                                    acc0 = xmx::dpas<8, RC_SM, float>(acc0, b0, a_tile);
                                    acc1 = xmx::dpas<8, RC_SM, float>(acc1, b1, a_tile);
                                }
                            }

                            sc0_cur  = sc0_next;
                            szp0_cur = szp0_next;
                            sc1_cur  = sc1_next;
                            szp1_cur = szp1_next;
                            r0_cur   = r0_next;
                            r1_cur   = r1_next;
                        }
                    }
                }
            } else {
                for (int g = g_beg; g < g_end; ++g) {
                    const size_t m0 = (static_cast<size_t>(n0_tile) * g_tiles + g) * 16;
                    const size_t m1 = (static_cast<size_t>(n1_tile) * g_tiles + g) * 16;
                    auto sc0  = load_stream<sycl::half, 16, 32>(Sc  + m0);
                    auto szp0 = load_stream<sycl::half, 16, 32>(Szp + m0);
                    auto sc1  = load_stream<sycl::half, 16, 32>(Sc  + m1);
                    auto szp1 = load_stream<sycl::half, 16, 32>(Szp + m1);

                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt    = g * TILES_PER_G + kt_in_g;
                        const int k_off = kt * K_STEP_FP16;

                        simd<sycl::half, RC_SM * 16> a_tile(0);
                        #pragma unroll
                        for (int r = 0; r < RC_SM; ++r) {
                            if (r < rem) {
                                a_tile.template select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(
                                    inter_buf + static_cast<size_t>(start + r) * ffn_dim + k_off);
                            }
                        }

                        simd<uint8_t, 128> raw0 = load_stream<uint8_t, 128, 64>(
                            W_dn + (static_cast<size_t>(n0_tile) * k_tiles + kt) * 128);
                        simd<uint8_t, 128> raw1 = load_stream<uint8_t, 128, 64>(
                            W_dn + (static_cast<size_t>(n1_tile) * k_tiles + kt) * 128);

                        auto b0 = unpack_w4_to_vnni2(raw0, sc0, szp0);
                        auto b1 = unpack_w4_to_vnni2(raw1, sc1, szp1);

                        acc0 = xmx::dpas<8, RC_SM, float>(acc0, b0, a_tile);
                        acc1 = xmx::dpas<8, RC_SM, float>(acc1, b1, a_tile);
                    }
                }
            }

            const uint32_t slm_0_base = static_cast<uint32_t>(sk * RC_SM * 16) * sizeof(float);
            const uint32_t slm_1_base = HALF_SLM + slm_0_base;
            #pragma unroll
            for (int r = 0; r < RC_SM; ++r) {
                if (r < rem) {
                    slm_block_store<float, 16>(slm_0_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc0.template select<16, 1>(r * 16));
                    slm_block_store<float, 16>(slm_1_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc1.template select<16, 1>(r * 16));
                }
            }
            fence<fence_mask::local_barrier>();
            barrier();

            if (sk == 0) {
                #pragma unroll
                for (int r = 0; r < RC_SM; ++r) {
                    if (r < rem) {
                        simd<float, 16> v0 = acc0.template select<16, 1>(r * 16);
                        simd<float, 16> v1 = acc1.template select<16, 1>(r * 16);
                        #pragma unroll
                        for (int s = 1; s < SK; ++s) {
                            uint32_t off = static_cast<uint32_t>((s * RC_SM + r) * 16) * sizeof(float);
                            v0 += slm_block_load<float, 16>(off);
                            v1 += slm_block_load<float, 16>(HALF_SLM + off);
                        }
                        int pair_idx = is_shared ? (total_pairs + r) : sorted_pair_idx[start + r];
                        sycl::half* dst = pair_out + static_cast<size_t>(pair_idx) * hidden_size;
                        block_store<sycl::half, 16>(dst + n0_tile * 16, simd<sycl::half, 16>(v0));
                        block_store<sycl::half, 16>(dst + n1_tile * 16, simd<sycl::half, 16>(v1));
                    }
                }
            }
            });
        };
        if (M <= 4) run_moe_dn_sk(std::integral_constant<int, 4>{});
        else        run_moe_dn_sk(std::integral_constant<int, 8>{});
        return;
    }

    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(num_e_slots), static_cast<size_t>(num_n_blks)),
        props_256grf,
        [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            const int wg_e    = static_cast<int>(idx.get_id(0));
            const int n_blk   = static_cast<int>(idx.get_id(1));
            const int n0_tile = n_blk * 2;
            const int n1_tile = n_blk * 2 + 1;

            const bool is_shared = include_shared && (wg_e == max_act_e);
            int expert_id = num_experts;
            int start     = total_pairs;
            int count     = M;

            if (!is_shared) {
                const int e_act = num_active_experts[0];
                if (wg_e >= e_act) return;
                expert_id = active_experts[wg_e];
                start     = expert_offsets[expert_id];
                count     = expert_counts[expert_id];
                if (count <= 0) return;
            }

            const uint8_t*    W_dn = dn_data_ptrs[expert_id];
            const uint8_t*    Hi   = dn_hi_ptrs ? dn_hi_ptrs[expert_id] : nullptr;
            const sycl::half* Sc   = dn_sc_ptrs[expert_id];
            const sycl::half* Szp  = dn_szp_ptrs[expert_id];

            for (int m_base = 0; m_base < count; m_base += RC) {
                const int rem = esimd_min(RC, count - m_base);

                simd<float, RC * 16> acc0(0.0f);
                simd<float, RC * 16> acc1(0.0f);

                for (int g = 0; g < g_tiles; ++g) {
                    simd<sycl::half, 16> sc0, szp0, sc1, szp1;
                    load_w4_group_meta_h(Sc, Szp, Hi, n0_tile, g_tiles, g, sc0, szp0);
                    load_w4_group_meta_h(Sc, Szp, Hi, n1_tile, g_tiles, g, sc1, szp1);

                    #pragma unroll
                    for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                        const int kt    = g * TILES_PER_G + kt_in_g;
                        const int k_off = kt * K_STEP_FP16;

                        simd<sycl::half, RC * 16> a_tile(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < rem) {
                                a_tile.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(
                                    inter_buf + static_cast<size_t>(start + m_base + r) * ffn_dim + k_off);
                            }
                        }

                        auto raw0 = load_stream<uint8_t, 128, 64>(W_dn + (static_cast<size_t>(n0_tile) * k_tiles + kt) * 128);
                        auto raw1 = load_stream<uint8_t, 128, 64>(W_dn + (static_cast<size_t>(n1_tile) * k_tiles + kt) * 128);
                        auto b0 = unpack_w4_to_vnni2(raw0, sc0, szp0);
                        auto b1 = unpack_w4_to_vnni2(raw1, sc1, szp1);

                        acc0 = xmx::dpas<8, RC, float>(acc0, b0, a_tile);
                        acc1 = xmx::dpas<8, RC, float>(acc1, b1, a_tile);
                    }
                }

                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < rem) {
                        int dst_slot = is_shared ? (total_pairs + m_base + r) : sorted_pair_idx[start + m_base + r];
                        simd<float, 16> v0 = acc0.select<16, 1>(r * 16);
                        simd<float, 16> v1 = acc1.select<16, 1>(r * 16);
                        sycl::half* dst = pair_out + static_cast<size_t>(dst_slot) * hidden_size;
                        block_store<sycl::half, 16>(dst + n0_tile * 16, simd<sycl::half, 16>(v0));
                        block_store<sycl::half, 16>(dst + n1_tile * 16, simd<sycl::half, 16>(v1));
                    }
                }
            }
        });
}

void launch_moe_grouped_down_q6k_b60(
    sycl::queue& q,
    const sycl::half* inter_buf,
    const uint8_t* const* dn_lo_ptrs,
    const uint8_t* const* dn_hi_ptrs,
    const sycl::half* const* dn_sc_ptrs,
    const int32_t* expert_counts,
    const int32_t* expert_offsets,
    const int32_t* active_experts,
    const int32_t* num_active_experts,
    const int32_t* sorted_pair_idx,
    sycl::half* pair_out,
    int32_t M, int32_t num_experts, int32_t top_k, bool include_shared,
    int32_t hidden_size, int32_t ffn_dim) {

    constexpr int N_TILE = 32;
    constexpr int RC     = 8;

    const int total_pairs = M * top_k;
    const int max_act_e   = (total_pairs < num_experts) ? total_pairs : num_experts;
    const int num_e_slots = max_act_e + (include_shared ? 1 : 0);
    const int num_n_blks  = hidden_size / N_TILE;
    const int k_tiles     = ffn_dim / 16;

    sycl_exp::properties props_256grf{intel_exp::grf_size<256>};
    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(num_e_slots), static_cast<size_t>(num_n_blks)),
        props_256grf,
        [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            const int wg_e    = static_cast<int>(idx.get_id(0));
            const int n_blk   = static_cast<int>(idx.get_id(1));
            const int n0_tile = n_blk * 2;
            const int n1_tile = n_blk * 2 + 1;

            const bool is_shared = include_shared && (wg_e == max_act_e);
            int expert_id = num_experts;
            int start     = total_pairs;
            int count     = M;

            if (!is_shared) {
                const int e_act = num_active_experts[0];
                if (wg_e >= e_act) return;
                expert_id = active_experts[wg_e];
                start     = expert_offsets[expert_id];
                count     = expert_counts[expert_id];
                if (count <= 0) return;
            }

            const uint8_t*    W_lo = dn_lo_ptrs[expert_id];
            const uint8_t*    W_hi = dn_hi_ptrs[expert_id];
            const sycl::half* Sc   = dn_sc_ptrs[expert_id];

            for (int m_base = 0; m_base < count; m_base += RC) {
                const int rem = esimd_min(RC, count - m_base);

                simd<float, RC * 16> acc0(0.0f);
                simd<float, RC * 16> acc1(0.0f);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int k_off = kt * 16;

                    simd<sycl::half, RC * 16> a_tile(0);
                    #pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        if (r < rem) {
                            a_tile.select<16, 1>(r * 16) = load_cached<sycl::half, 16, 32>(
                                inter_buf + static_cast<size_t>(start + m_base + r) * ffn_dim + k_off);
                        }
                    }

                    const size_t t0 = static_cast<size_t>(n0_tile) * k_tiles + kt;
                    const size_t t1 = static_cast<size_t>(n1_tile) * k_tiles + kt;

                    auto sc0 = load_stream<sycl::half, 16, 32>(Sc + t0 * 16);
                    auto sc1 = load_stream<sycl::half, 16, 32>(Sc + t1 * 16);
                    auto b0 = unpack_q6k_to_vnni2(
                        load_stream<uint8_t, 128, 64>(W_lo + t0 * 128),
                        load_stream<uint8_t, 64, 64>(W_hi  + t0 * 64), sc0);
                    auto b1 = unpack_q6k_to_vnni2(
                        load_stream<uint8_t, 128, 64>(W_lo + t1 * 128),
                        load_stream<uint8_t, 64, 64>(W_hi  + t1 * 64), sc1);

                    acc0 = xmx::dpas<8, RC, float>(acc0, b0, a_tile);
                    acc1 = xmx::dpas<8, RC, float>(acc1, b1, a_tile);
                }

                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < rem) {
                        int dst_slot = is_shared ? (total_pairs + m_base + r) : sorted_pair_idx[start + m_base + r];
                        simd<float, 16> v0 = acc0.select<16, 1>(r * 16);
                        simd<float, 16> v1 = acc1.select<16, 1>(r * 16);
                        sycl::half* dst = pair_out + static_cast<size_t>(dst_slot) * hidden_size;
                        block_store<sycl::half, 16>(dst + n0_tile * 16, simd<sycl::half, 16>(v0));
                        block_store<sycl::half, 16>(dst + n1_tile * 16, simd<sycl::half, 16>(v1));
                    }
                }
            }
        });
}

void launch_moe_reduce_pairs_b60(
    sycl::queue& q,
    const sycl::half* pair_out,
    const float* topk_weights,
    sycl::half* x_res_inout,
    int32_t M, int32_t top_k, bool include_shared, bool shared_gated, int32_t hidden_size, bool add_residual,
    sycl::half* hc_R_inout, const sycl::half* hc_inject, int32_t hc_count, int32_t hc_inj_stride,
    sycl::half* tap_out, int32_t tap_row_stride) {

    const int chunks = hidden_size / 32;
    const int total_pairs = M * top_k;
    const int w_stride = shared_gated ? (top_k + 1) : top_k;
    sycl_exp::properties props_128grf{intel_exp::grf_size<128>};

    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(chunks)),
        props_128grf,
        [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            const int m = static_cast<int>(idx.get_id(0));
            const int c = static_cast<int>(idx.get_id(1));
            const int h_off = c * 32;

            simd<float, 32> acc(0.0f);
            for (int k = 0; k < top_k; ++k) {
                float rw = topk_weights[m * w_stride + k];
                acc += simd<float, 32>(block_load<sycl::half, 32>(
                    pair_out + static_cast<size_t>(m * top_k + k) * hidden_size + h_off)) * rw;
            }
            if (include_shared) {
                float rw = shared_gated ? topk_weights[m * w_stride + top_k] : 1.0f;
                acc += simd<float, 32>(block_load<sycl::half, 32>(
                    pair_out + static_cast<size_t>(total_pairs + m) * hidden_size + h_off)) * rw;
            }
            if (hc_R_inout != nullptr && hc_inject != nullptr && hc_count > 0) {
                const float inv_hc = 1.0f / static_cast<float>(hc_count);
                const int eff_inj = (hc_inj_stride > 0) ? hc_inj_stride : hc_count;
                simd<float, 32> tap_acc(0.0f);
                for (int s = 0; s < hc_count; ++s) {
                    float inj = static_cast<float>(hc_inject[static_cast<size_t>(m) * eff_inj + s]);
                    float g   = 2.0f / (1.0f + sycl::exp(-inj * inv_hc));
                    sycl::half* r_ptr = hc_R_inout + (static_cast<size_t>(m) * hc_count + s) * hidden_size + h_off;
                    simd<float, 32> rv = block_load<sycl::half, 32>(r_ptr);
                    simd<sycl::half, 32> nv = simd<sycl::half, 32>(rv + acc * g);
                    block_store<sycl::half, 32>(r_ptr, nv);
                    tap_acc += simd<float, 32>(nv);
                }
                if (tap_out != nullptr) {
                    block_store<sycl::half, 32>(tap_out + static_cast<size_t>(m) * tap_row_stride + h_off,
                                                simd<sycl::half, 32>(tap_acc * inv_hc));
                }
            } else {
                if (add_residual) {
                    acc += simd<float, 32>(block_load<sycl::half, 32>(
                        x_res_inout + static_cast<size_t>(m) * hidden_size + h_off));
                }
                block_store<sycl::half, 32>(
                    x_res_inout + static_cast<size_t>(m) * hidden_size + h_off,
                    simd<sycl::half, 32>(acc));
            }
        });
}

// ============================================================================
// Zero-Copy Fused HC Q8_0 XMX DPAS Kernels (M=2..8, 128-GRF, RC=4 for M<=4)
// Eliminates writing & re-reading [M, 4*H] buf_hc_xn_ 80x per verify step!
// ============================================================================
void launch_qwen4_hc_down_rmsnorm_q8_b60(
    sycl::queue& q,
    const sycl::half* R_in,
    const sycl::half* w_norm,
    const float* rrms,
    const int8_t* W_i8,
    const sycl::half* Scales,
    sycl::half* C_out,
    int M, int N, int H, int hc) {

    const int K       = hc * H;
    const int k_tiles = K / 16;
    const int g_tiles = K / 32;
    const int sk_val  = (N <= 512 && g_tiles >= 32) ? 32 : ((N <= 512 && g_tiles >= 16) ? 16 : 8);

    auto run_sk = [&](auto sk_tag, auto rc_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        constexpr int RC = decltype(rc_tag)::value;
        const int num_n_tiles = N / 16;
        sycl::nd_range<1> ndr(static_cast<size_t>(num_n_tiles) * SK, SK);
        sycl_exp::properties props_128grf{intel_exp::grf_size<128>};
        q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            constexpr uint32_t SLM_BYTES = SK * RC * 16 * sizeof(float);
            slm_init<SLM_BYTES>();

            const int n_tile = static_cast<int>(item.get_group(0));
            const int sk     = static_cast<int>(item.get_local_id(0));
            const int g_per  = (g_tiles + SK - 1) / SK;
            const int g_beg  = sk * g_per;
            const int g_end  = esimd_min(g_tiles, g_beg + g_per);

            simd<float, RC * 16> acc(0.0f);
            if (g_beg < g_end) {
                const size_t n_w_base = static_cast<size_t>(n_tile) * k_tiles;
                const size_t n_s_base = static_cast<size_t>(n_tile) * g_tiles;
                if (g_end - g_beg == 8) {
                    // Coalesced 256B burst load for all 8 Q8_0 scales in this SK slice (8x fewer scale loads!)
                    simd<sycl::half, 128> sc_all = load_stream<sycl::half, 128, 64>(Scales + (n_s_base + g_beg) * 16);
                    simd<int8_t, 256> w0_cur = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + g_beg * 2) * 256);
                    #pragma unroll
                    for (int sub_g = 0; sub_g < 8; ++sub_g) {
                        const int g = g_beg + sub_g;
                        simd<sycl::half, 16> sc_cur = sc_all.select<16, 1>(sub_g * 16);
                        simd<int8_t, 256> w1_cur = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + g * 2 + 1) * 256);
                        const int k_base = g * 32;
                        const int c      = k_base / H;

                        {
                            const int k_off = k_base;
                            simd<float, 16> wv = load_cached<sycl::half, 16, 32>(w_norm + k_off);
                            simd<sycl::half, RC * 16> a0(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    simd<float, 16> rv = load_cached<sycl::half, 16, 32>(R_in + static_cast<size_t>(r) * K + k_off);
                                    float sc_r = rrms[r * hc + c];
                                    a0.template select<16, 1>(r * 16) = simd<sycl::half, 16>(rv * sc_r * wv);
                                }
                            }
                            auto b0 = unpack_q8_0_to_vnni2(w0_cur, sc_cur);
                            acc = xmx::dpas<8, RC, float>(acc, b0, a0);
                        }

                        simd<int8_t, 256> w0_next;
                        if (sub_g + 1 < 8) {
                            w0_next = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + (g + 1) * 2) * 256);
                        }

                        {
                            const int k_off = k_base + 16;
                            simd<float, 16> wv = load_cached<sycl::half, 16, 32>(w_norm + k_off);
                            simd<sycl::half, RC * 16> a1(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    simd<float, 16> rv = load_cached<sycl::half, 16, 32>(R_in + static_cast<size_t>(r) * K + k_off);
                                    float sc_r = rrms[r * hc + c];
                                    a1.template select<16, 1>(r * 16) = simd<sycl::half, 16>(rv * sc_r * wv);
                                }
                            }
                            auto b1 = unpack_q8_0_to_vnni2(w1_cur, sc_cur);
                            acc = xmx::dpas<8, RC, float>(acc, b1, a1);
                        }
                        w0_cur = w0_next;
                    }
                } else {
                    simd<sycl::half, 16> sc_cur = load_stream<sycl::half, 16, 32>(Scales + (n_s_base + g_beg) * 16);
                    simd<int8_t, 256>    w0_cur = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + g_beg * 2) * 256);

                    for (int g = g_beg; g < g_end; ++g) {
                        simd<int8_t, 256> w1_cur = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + g * 2 + 1) * 256);
                        const int k_base = g * 32;
                        const int c      = k_base / H;

                        {
                            const int k_off = k_base;
                            simd<float, 16> wv = load_cached<sycl::half, 16, 32>(w_norm + k_off);
                            simd<sycl::half, RC * 16> a0(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    simd<float, 16> rv = load_cached<sycl::half, 16, 32>(R_in + static_cast<size_t>(r) * K + k_off);
                                    float sc_r = rrms[r * hc + c];
                                    a0.template select<16, 1>(r * 16) = simd<sycl::half, 16>(rv * sc_r * wv);
                                }
                            }
                            auto b0 = unpack_q8_0_to_vnni2(w0_cur, sc_cur);
                            acc = xmx::dpas<8, RC, float>(acc, b0, a0);
                        }

                        simd<sycl::half, 16> sc_next;
                        simd<int8_t, 256>    w0_next;
                        if (g + 1 < g_end) {
                            sc_next = load_stream<sycl::half, 16, 32>(Scales + (n_s_base + g + 1) * 16);
                            w0_next = load_stream<int8_t, 256, 64>(W_i8 + (n_w_base + (g + 1) * 2) * 256);
                        }

                        {
                            const int k_off = k_base + 16;
                            simd<float, 16> wv = load_cached<sycl::half, 16, 32>(w_norm + k_off);
                            simd<sycl::half, RC * 16> a1(0);
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) {
                                if (r < M) {
                                    simd<float, 16> rv = load_cached<sycl::half, 16, 32>(R_in + static_cast<size_t>(r) * K + k_off);
                                    float sc_r = rrms[r * hc + c];
                                    a1.template select<16, 1>(r * 16) = simd<sycl::half, 16>(rv * sc_r * wv);
                                }
                            }
                            auto b1 = unpack_q8_0_to_vnni2(w1_cur, sc_cur);
                            acc = xmx::dpas<8, RC, float>(acc, b1, a1);
                        }

                        sc_cur = sc_next;
                        w0_cur = w0_next;
                    }
                }
            }

            const uint32_t slm_base = static_cast<uint32_t>(sk * RC * 16) * sizeof(float);
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                if (r < M) {
                    slm_block_store<float, 16>(slm_base + static_cast<uint32_t>(r * 16) * sizeof(float), acc.template select<16, 1>(r * 16));
                }
            }
            fence<fence_mask::local_barrier>();
            barrier();

            if (sk == 0) {
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < M) {
                        simd<float, 16> v = acc.template select<16, 1>(r * 16);
                        #pragma unroll
                        for (int s = 1; s < SK; ++s) {
                            v += slm_block_load<float, 16>(static_cast<uint32_t>((s * RC + r) * 16) * sizeof(float));
                        }
                        block_store<sycl::half, 16>(C_out + static_cast<size_t>(r) * N + n_tile * 16, simd<sycl::half, 16>(v));
                    }
                }
            }
        });
    };

    if (M <= 4) {
        if (sk_val == 32)      run_sk(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{});
        else if (sk_val == 16) run_sk(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
        else                   run_sk(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
    } else {
        if (sk_val == 32)      run_sk(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{});
        else if (sk_val == 16) run_sk(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
        else                   run_sk(std::integral_constant<int, 8>{},  std::integral_constant<int, 8>{});
    }
}

void launch_qwen4_hc_silu_up_mix_rmsnorm_q8_b60(
    sycl::queue& q,
    const sycl::half* R_in,
    const sycl::half* w_norm,
    const float* rrms,
    const sycl::half* Lo,
    const int8_t* W_up_i8,
    const sycl::half* W_up_scales,
    sycl::half* Mixed_out,
    int M, int H, int hc, int hc_lr, int lo_stride) {

    const int h_tiles = H / 16;
    const int k_tiles = hc_lr / 16;
    const int g_tiles = hc_lr / 32;
    const int hc_dim  = hc * H;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int eff_stride = (lo_stride > 0) ? lo_stride : hc_lr;

    auto run_up = [&](auto rc_tag) {
        constexpr int RC = decltype(rc_tag)::value;
        sycl::nd_range<2> ndr(
            sycl::range<2>(static_cast<size_t>(h_tiles), static_cast<size_t>(hc)),
            sycl::range<2>(1, static_cast<size_t>(hc)));
        sycl_exp::properties props_128grf{intel_exp::grf_size<128>};

        q.parallel_for(ndr, props_128grf, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            constexpr uint32_t SLM_BYTES = RC * 4 * 16 * sizeof(float);
            slm_init<SLM_BYTES>();

            const int ht     = static_cast<int>(item.get_group(0));
            const int c      = static_cast<int>(item.get_local_id(1));
            const int n_tile = c * h_tiles + ht;

            simd<float, RC * 16> gate_acc(0.0f);
            if (g_tiles == 8) {
                // Coalesced 256B burst load for all 8 Q8_0 scales (hc_lr=256)
                const size_t n_w_base = static_cast<size_t>(n_tile) * k_tiles;
                const size_t n_s_base = static_cast<size_t>(n_tile) * g_tiles;
                simd<sycl::half, 128> sc_all = load_stream<sycl::half, 128, 64>(W_up_scales + n_s_base * 16);
                simd<int8_t, 256>     w0_cur = load_stream<int8_t, 256, 64>(W_up_i8 + n_w_base * 256);

                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    simd<sycl::half, 16> sc_cur = sc_all.select<16, 1>(g * 16);
                    simd<int8_t, 256>    w1_cur = load_stream<int8_t, 256, 64>(W_up_i8 + (n_w_base + g * 2 + 1) * 256);
                    if (g + 2 < 8) {
                        prefetch_stream<256>(W_up_i8 + (n_w_base + (g + 2) * 2) * 256);
                    }

                    {
                        const int k_off = g * 32;
                        simd<sycl::half, RC * 16> a0(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < M) {
                                simd<float, 16> lr = simd<float, 16>(load_cached<sycl::half, 16, 32>(Lo + static_cast<size_t>(r) * eff_stride + k_off)) * inv_hc;
                                a0.template select<16, 1>(r * 16) = simd<sycl::half, 16>(lr / (1.0f + exp(-lr)));
                            }
                        }
                        auto b0 = unpack_q8_0_to_vnni2(w0_cur, sc_cur);
                        gate_acc = xmx::dpas<8, RC, float>(gate_acc, b0, a0);
                    }

                    simd<int8_t, 256> w0_next;
                    if (g + 1 < 8) {
                        w0_next = load_stream<int8_t, 256, 64>(W_up_i8 + (n_w_base + (g + 1) * 2) * 256);
                    }

                    {
                        const int k_off = g * 32 + 16;
                        simd<sycl::half, RC * 16> a1(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < M) {
                                simd<float, 16> lr = simd<float, 16>(load_cached<sycl::half, 16, 32>(Lo + static_cast<size_t>(r) * eff_stride + k_off)) * inv_hc;
                                a1.template select<16, 1>(r * 16) = simd<sycl::half, 16>(lr / (1.0f + exp(-lr)));
                            }
                        }
                        auto b1 = unpack_q8_0_to_vnni2(w1_cur, sc_cur);
                        gate_acc = xmx::dpas<8, RC, float>(gate_acc, b1, a1);
                    }
                    w0_cur = w0_next;
                }
            } else if (g_tiles > 0) {
                const size_t n_w_base = static_cast<size_t>(n_tile) * k_tiles;
                const size_t n_s_base = static_cast<size_t>(n_tile) * g_tiles;
                simd<sycl::half, 16> sc_cur = load_stream<sycl::half, 16, 32>(W_up_scales + n_s_base * 16);
                simd<int8_t, 256>    w0_cur = load_stream<int8_t, 256, 64>(W_up_i8 + n_w_base * 256);

                for (int g = 0; g < g_tiles; ++g) {
                    simd<int8_t, 256> w1_cur = load_stream<int8_t, 256, 64>(W_up_i8 + (n_w_base + g * 2 + 1) * 256);

                    // sub == 0
                    {
                        const int k_off = g * 32;
                        simd<sycl::half, RC * 16> a0(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < M) {
                                simd<float, 16> lr = simd<float, 16>(load_cached<sycl::half, 16, 32>(Lo + static_cast<size_t>(r) * eff_stride + k_off)) * inv_hc;
                                a0.template select<16, 1>(r * 16) = simd<sycl::half, 16>(lr / (1.0f + exp(-lr)));
                            }
                        }
                        auto b0 = unpack_q8_0_to_vnni2(w0_cur, sc_cur);
                        gate_acc = xmx::dpas<8, RC, float>(gate_acc, b0, a0);
                    }

                    simd<sycl::half, 16> sc_next;
                    simd<int8_t, 256>    w0_next;
                    if (g + 1 < g_tiles) {
                        sc_next = load_stream<sycl::half, 16, 32>(W_up_scales + (n_s_base + g + 1) * 16);
                        w0_next = load_stream<int8_t, 256, 64>(W_up_i8 + (n_w_base + (g + 1) * 2) * 256);
                    }

                    // sub == 1
                    {
                        const int k_off = g * 32 + 16;
                        simd<sycl::half, RC * 16> a1(0);
                        #pragma unroll
                        for (int r = 0; r < RC; ++r) {
                            if (r < M) {
                                simd<float, 16> lr = simd<float, 16>(load_cached<sycl::half, 16, 32>(Lo + static_cast<size_t>(r) * eff_stride + k_off)) * inv_hc;
                                a1.template select<16, 1>(r * 16) = simd<sycl::half, 16>(lr / (1.0f + exp(-lr)));
                            }
                        }
                        auto b1 = unpack_q8_0_to_vnni2(w1_cur, sc_cur);
                        gate_acc = xmx::dpas<8, RC, float>(gate_acc, b1, a1);
                    }

                    sc_cur = sc_next;
                    w0_cur = w0_next;
                }
            }

            const size_t ch_off = static_cast<size_t>(c) * H + ht * 16;
            simd<float, 16> wv = load_cached<sycl::half, 16, 32>(w_norm + ch_off);
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                if (r < M) {
                    simd<float, 16> rv  = load_cached<sycl::half, 16, 32>(R_in + static_cast<size_t>(r) * hc_dim + ch_off);
                    simd<float, 16> xv  = rv * rrms[r * hc + c] * wv;
                    simd<float, 16> sig = 1.0f / (1.0f + exp(-gate_acc.template select<16, 1>(r * 16)));
                    slm_block_store<float, 16>(static_cast<uint32_t>((r * 4 + c) * 16) * sizeof(float), xv * sig);
                }
            }
            fence<fence_mask::local_barrier>();
            barrier();

            if (c == 0) {
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    if (r < M) {
                        uint32_t base = static_cast<uint32_t>(r * 4 * 16) * sizeof(float);
                        simd<float, 16> s0 = slm_block_load<float, 16>(base + 0);
                        simd<float, 16> s1 = slm_block_load<float, 16>(base + 64);
                        simd<float, 16> s2 = slm_block_load<float, 16>(base + 128);
                        simd<float, 16> s3 = slm_block_load<float, 16>(base + 192);
                        block_store<sycl::half, 16>(
                            Mixed_out + static_cast<size_t>(r) * H + ht * 16,
                            simd<sycl::half, 16>((s0 + s1 + s2 + s3) * inv_hc));
                    }
                }
            }
        });
    };

    if (M <= 4) run_up(std::integral_constant<int, 4>{});
    else        run_up(std::integral_constant<int, 8>{});
}

// Explicit template instantiations (Prefill / Batched XMX DPAS ONLY)
template void launch_qwen_w4a16_gemm_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int, const uint8_t*);
template void launch_qwen_w4a16_gemm_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int, const uint8_t*);
template void launch_qwen_w4a16_fused_swiglu_gemm_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int, const uint8_t*);
template void launch_qwen_w4a16_fused_swiglu_gemm_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int, const uint8_t*);
template void launch_qwen_w4a8_gemm_b60<32>(sycl::queue&, const int8_t*, const float*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_w4a8_gemm_b60<128>(sycl::queue&, const int8_t*, const float*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_moe_grouped_swiglu_b60<32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, sycl::half*, int32_t, int32_t, int32_t, bool, int32_t, int32_t, const uint8_t* const*);
template void launch_moe_grouped_swiglu_b60<128>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, sycl::half*, int32_t, int32_t, int32_t, bool, int32_t, int32_t, const uint8_t* const*);
template void launch_moe_grouped_down_w4_b60<32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, sycl::half*, int32_t, int32_t, int32_t, bool, int32_t, int32_t, const uint8_t* const*);
template void launch_moe_grouped_down_w4_b60<128>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, sycl::half*, int32_t, int32_t, int32_t, bool, int32_t, int32_t, const uint8_t* const*);

} // namespace carbide::kernels

#endif // CARBIDE_USE_SYCL
