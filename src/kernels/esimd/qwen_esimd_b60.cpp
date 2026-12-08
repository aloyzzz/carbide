// ============================================================================
// File: src/kernels/esimd/qwen_esimd_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21, native SIMD16, 2048-bit XMX)
//
// ISOLATED TRANSLATION UNIT (Blueprint Section 7.2 & 7.3 — intel/llvm#21741)
// Compile ONLY this TU with Large GRF mode enabled:
//   icpx -fsycl -O3 -fPIC -std=c++20 \
//     -fsycl-targets=spir64_gen \
//     -Xs "-device bmg -options -ze-opt-large-register-file" \
//     -c qwen_esimd_b60.cpp -o qwen_esimd_b60.o
//
// Tuned for GGUF Q4_K_M & Q4_K_L:
//   - GROUP_SIZE = 32  (Lossless Q4_K: 8 sub-blocks of 32, zero 6-bit bit-unpacking)
//   - GROUP_SIZE = 128 (AutoRound / AWQ / GPTQ uniform W4A16)
//   - Q6_K_B60_VNNI2   (Lossless Q6_K: 4b-lo + 2b-hi planes, G=16)
//   - Q8_0_B60_VNNI2/4 (Lossless Q8_0: Q4_K_L embd/lm_head & Qwen4 GDN)
//   - W4A8_B60_VNNI4   (M >= 32 s8 DPAS, 197 INT8 TOPS)
// ============================================================================

#ifdef CARBIDE_USE_SYCL

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "carbide/kernels.hpp"

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace carbide::kernels {

constexpr int K_STEP_FP16 = 16; // Xe2 FP16 DPAS: SD(8) * VNNI(2)
constexpr int K_STEP_INT8 = 32; // Xe2 INT8 DPAS: SD(8) * VNNI(4)

// ============================================================================
// 1. ZERO-SHUFFLE REGISTER DEQUANTIZER (Prefill / Batched M >= 2)
// Unpacks 128B [K=16, N=16] W4 micro-tile -> 256 fp16 VNNI-2 elements (8 GRFs)
// ============================================================================
ESIMD_INLINE simd<sycl::half, 256> unpack_w4_to_vnni2(
    const simd<uint8_t, 128>& raw,
    const simd<sycl::half, 16>& scale,
    const simd<sycl::half, 16>& szp) {

    simd<uint8_t, 128> q_lo = raw & 0x0F;
    simd<uint8_t, 128> q_hi = raw >> 4;
    simd<sycl::half, 256> b_vnni;

    // Xe2 native dst horizontal stride-2 writes directly into VNNI-2 slots
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        simd<sycl::half, 16> f_lo = q_lo.select<16, 1>(d * 16);
        simd<sycl::half, 16> f_hi = q_hi.select<16, 1>(d * 16);

        b_vnni.select<16, 2>(d * 32 + 0) = f_lo * scale + szp;
        b_vnni.select<16, 2>(d * 32 + 1) = f_hi * scale + szp;
    }
    return b_vnni;
}

// ============================================================================
// 2. PREFILL / BATCHED W4A16 LINEAR KERNEL (M >= 8, XMX DPAS 16x32 tile)
// Templated for GROUP_SIZE=32 (Lossless Q4_K) and GROUP_SIZE=128 (AutoRound)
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
    int M, int N, int K) {

    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16; // 2 for Q4_K (G=32), 8 for G=128
    constexpr int N_TILE = 32; // 2x SIMD16 columns per thread
    constexpr int M_TILE = 16; // 2x RC(8) rows per thread

    sycl::range<2> global_range(N / N_TILE, (M + M_TILE - 1) / M_TILE);

    q.parallel_for(global_range, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;
        const int k_tiles = K / K_STEP_FP16;
        const int g_tiles = K / GROUP_SIZE;

        // 4x FP32 accumulators (32 GRFs total)
        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            simd<sycl::half, 16> sc0  = block_load<sycl::half, 16>(Scales + (n0_tile * g_tiles + g) * 16);
            simd<sycl::half, 16> szp0 = block_load<sycl::half, 16>(Szps   + (n0_tile * g_tiles + g) * 16);
            simd<sycl::half, 16> sc1  = block_load<sycl::half, 16>(Scales + (n1_tile * g_tiles + g) * 16);
            simd<sycl::half, 16> szp1 = block_load<sycl::half, 16>(Szps   + (n1_tile * g_tiles + g) * 16);

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_FP16;

                simd<sycl::half, 128> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row0 = sycl::min(m_blk * 16 + r,     M - 1);
                    int row1 = sycl::min(m_blk * 16 + r + 8, M - 1);
                    a0.select<16, 1>(r * 16) = block_load<sycl::half, 16>(A + row0 * K + k_off);
                    a1.select<16, 1>(r * 16) = block_load<sycl::half, 16>(A + row1 * K + k_off);
                }

                auto raw0 = block_load<uint8_t, 128>(W_packed + (n0_tile * k_tiles + kt) * 128);
                auto raw1 = block_load<uint8_t, 128>(W_packed + (n1_tile * k_tiles + kt) * 128);

                auto b0 = unpack_w4_to_vnni2(raw0, sc0, szp0);
                auto b1 = unpack_w4_to_vnni2(raw1, sc1, szp1);

                acc00 = xmx::dpas<8, 8, float>(acc00, a0, b0);
                acc01 = xmx::dpas<8, 8, float>(acc01, a0, b1);
                acc10 = xmx::dpas<8, 8, float>(acc10, a1, b0);
                acc11 = xmx::dpas<8, 8, float>(acc11, a1, b1);
            }
        }

        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = block_load<sycl::half, 16>(Bias + n0_tile * 16);
            bias1 = block_load<sycl::half, 16>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;

            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row0 * N + n0_tile * 16));
                    v1 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row0 * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + row0 * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + row0 * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row1 * N + n0_tile * 16));
                    v1 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row1 * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + row1 * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + row1 * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
        }
    });
}

// ============================================================================
// 3. SPLIT-K + SLM LINEAR GEMV (M = 1) WITH FACTORED GROUP DEQUANTIZATION
// Templated for GROUP_SIZE=32 (Lossless Q4_K) and GROUP_SIZE=128 (AutoRound)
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
    int N, int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2, "SPLIT_K must be power of 2");
    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t SLM_BYTES = SPLIT_K * 16 * sizeof(float);
        slm_init<SLM_BYTES>();

        const int n_tile = item.get_group(0);
        const int sk     = item.get_local_id(0);

        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            simd<float, 16> sc  = block_load<sycl::half, 16>(Scales + (n_tile * g_tiles + g) * 16);
            simd<float, 16> szp = block_load<sycl::half, 16>(Szps   + (n_tile * g_tiles + g) * 16);

            simd<float, 16> acc_q(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_FP16;

                simd<float, 16> x_vec = block_load<sycl::half, 16>(X + k_off);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                const uint8_t* w_ptr = W_packed + (n_tile * k_tiles + kt) * 128;
                simd<uint8_t, 128> raw = block_load<uint8_t, 128>(w_ptr);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    simd<uint8_t, 16> packed_row = raw.select<16, 1>(d * 16);
                    simd<float, 16> q_lo = packed_row & 0x0F;
                    simd<float, 16> q_hi = packed_row >> 4;

                    acc_q += x_vec[2 * d]     * q_lo;
                    acc_q += x_vec[2 * d + 1] * q_hi;
                }
            }

            // Factored group dequantization: 2 vector FMAs per group
            acc_total += acc_q * sc + x_sum * szp;
        }

        slm_block_store<float, 16>(sk * 64, acc_total);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_total += slm_block_load<float, 16>((sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(sk * 64, acc_total);
                }
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            if (Bias != nullptr) {
                acc_total += simd<float, 16>(block_load<sycl::half, 16>(Bias + n_tile * 16));
            }
            if (Residual != nullptr) {
                acc_total += simd<float, 16>(block_load<sycl::half, 16>(Residual + n_tile * 16));
            }
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// ============================================================================
// 4. FUSED GATE + UP + SwiGLU DECODE KERNEL (SPLIT-K + SLM, M = 1)
// Interleaved 256B Gate+Up burst loads, reads X once, fuses SiLU(g)*u
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_gu_packed,
    const sycl::half* Scales_gu,
    const sycl::half* Szps_gu,
    sycl::half*       Y_out,
    int N_ff, int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2, "SPLIT_K must be power of 2");
    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;

    const int num_n_tiles = N_ff / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t GATE_SLM_BASE = 0;
        constexpr uint32_t UP_SLM_BASE   = SPLIT_K * 64;
        constexpr uint32_t SLM_BYTES     = 2 * SPLIT_K * 64;
        slm_init<SLM_BYTES>();

        const int n_tile = item.get_group(0);
        const int sk     = item.get_local_id(0);

        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_gate(0.0f);
        simd<float, 16> acc_up(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            const int meta_off = (n_tile * g_tiles + g) * 32;
            simd<sycl::half, 32> sc_pair  = block_load<sycl::half, 32>(Scales_gu + meta_off);
            simd<sycl::half, 32> szp_pair = block_load<sycl::half, 32>(Szps_gu   + meta_off);

            simd<float, 16> sc_g  = sc_pair.select<16, 1>(0);
            simd<float, 16> sc_u  = sc_pair.select<16, 1>(16);
            simd<float, 16> szp_g = szp_pair.select<16, 1>(0);
            simd<float, 16> szp_u = szp_pair.select<16, 1>(16);

            simd<float, 16> acc_qg(0.0f), acc_qu(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_FP16;

                simd<float, 16> x_vec = block_load<sycl::half, 16>(X + k_off);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                const uint8_t* w_ptr = W_gu_packed + (n_tile * k_tiles + kt) * 256;
                simd<uint8_t, 128> raw_g = block_load<uint8_t, 128>(w_ptr);
                simd<uint8_t, 128> raw_u = block_load<uint8_t, 128>(w_ptr + 128);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    simd<uint8_t, 16> pg = raw_g.select<16, 1>(d * 16);
                    acc_qg += x_even * simd<float, 16>(pg & 0x0F);
                    acc_qg += x_odd  * simd<float, 16>(pg >> 4);

                    simd<uint8_t, 16> pu = raw_u.select<16, 1>(d * 16);
                    acc_qu += x_even * simd<float, 16>(pu & 0x0F);
                    acc_qu += x_odd  * simd<float, 16>(pu >> 4);
                }
            }

            acc_gate += acc_qg * sc_g + x_sum * szp_g;
            acc_up   += acc_qu * sc_u + x_sum * szp_u;
        }

        slm_block_store<float, 16>(GATE_SLM_BASE + sk * 64, acc_gate);
        slm_block_store<float, 16>(UP_SLM_BASE   + sk * 64, acc_up);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_gate += slm_block_load<float, 16>(GATE_SLM_BASE + (sk + stride) * 64);
                acc_up   += slm_block_load<float, 16>(UP_SLM_BASE   + (sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(GATE_SLM_BASE + sk * 64, acc_gate);
                    slm_block_store<float, 16>(UP_SLM_BASE   + sk * 64, acc_up);
                }
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            simd<float, 16> silu_gate = acc_gate / (1.0f + exp(-acc_gate));
            simd<sycl::half, 16> out  = silu_gate * acc_up;
            block_store<sycl::half, 16>(Y_out + n_tile * 16, out);
        }
    });
}

// ============================================================================
// 5. W4A8 (s8 DPAS) LONG-CONTEXT PREFILL KERNEL (M >= 32, 197 INT8 TOPS)
// VNNI-4 layout [N/16, K/32, 8(d), 16(n), 2(bytes)], K_STEP = 32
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
    constexpr int M_TILE = 8;
    constexpr int N_TILE = 16;

    sycl::range<2> global_range(N / N_TILE, (M + M_TILE - 1) / M_TILE);

    q.parallel_for(global_range, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_tile  = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int k_tiles = K / K_STEP_INT8;
        const int g_tiles = K / GROUP_SIZE;

        simd<float, 128> acc_f32(0.0f);

        simd<float, 8> a_sc;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            a_sc[r] = A_scales[sycl::min(m_blk * 8 + r, M - 1)];
        }

        for (int g = 0; g < g_tiles; ++g) {
            simd<float, 16> w_sc = block_load<sycl::half, 16>(W_scales + (n_tile * g_tiles + g) * 16);
            simd<int32_t, 128> acc_i32(0);

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP_INT8;

                // Load A_i8 [8, 32] = 256 int8
                simd<int8_t, 256> a_tile;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row = sycl::min(m_blk * 8 + r, M - 1);
                    a_tile.select<32, 1>(r * 32) = block_load<int8_t, 32>(A_i8 + row * K + k_off);
                }

                // Load 256B VNNI-4 INT4 weights and sign-extend nibbles directly to int8_t
                simd<uint8_t, 256> raw = block_load<uint8_t, 256>(W_vnni4 + (n_tile * k_tiles + kt) * 256);
                simd<int8_t, 512> b_i8;
                simd<int8_t, 256> lo = simd<int8_t, 256>(raw << 4) >> 4;
                simd<int8_t, 256> hi = simd<int8_t, 256>(raw) >> 4;
                b_i8.select<256, 2>(0) = lo;
                b_i8.select<256, 2>(1) = hi;

                // Xe2 s8 DPAS: SD=8, RC=8, K_STEP=32 (197 TOPS)
                acc_i32 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc_i32, a_tile, b_i8);
            }

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                simd<float, 16> row_f = acc_i32.select<16, 1>(r * 16);
                acc_f32.select<16, 1>(r * 16) += row_f * (a_sc[r] * w_sc);
            }
        }

        simd<float, 16> bias(0.0f);
        if (Bias != nullptr) {
            bias = block_load<sycl::half, 16>(Bias + n_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row = m_blk * 8 + r;
            if (row < M) {
                simd<float, 16> v = acc_f32.select<16, 1>(r * 16) + bias;
                if (Residual != nullptr) {
                    v += simd<float, 16>(block_load<sycl::half, 16>(Residual + row * N + n_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + row * N + n_tile * 16, simd<sycl::half, 16>(v));
            }
        }
    });
}

// ============================================================================
// 6. LOSSLESS Q6_K SPLIT-K + SLM DECODE KERNEL (Q4_K_M & Q4_K_L Sensitive Layers)
// G = 16, low 4-bit plane (128B/tile) + high 2-bit plane (64B/tile)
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
    const int k_tiles     = K / 16; // G = 16 == K_STEP_FP16

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t SLM_BYTES = SPLIT_K * 16 * sizeof(float);
        slm_init<SLM_BYTES>();

        const int n_tile = item.get_group(0);
        const int sk     = item.get_local_id(0);

        const int kt_per_thr = (k_tiles + SPLIT_K - 1) / SPLIT_K;
        const int kt_start   = sk * kt_per_thr;
        const int kt_end     = sycl::min(kt_start + kt_per_thr, k_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int kt = kt_start; kt < kt_end; ++kt) {
            simd<float, 16> sc    = block_load<sycl::half, 16>(Scales + (n_tile * k_tiles + kt) * 16);
            simd<float, 16> x_vec = block_load<sycl::half, 16>(X + kt * 16);

            simd<uint8_t, 128> raw_lo = block_load<uint8_t, 128>(W_lo + (n_tile * k_tiles + kt) * 128);
            simd<uint8_t, 64>  raw_hi = block_load<uint8_t, 64> (W_hi + (n_tile * k_tiles + kt) * 64);

            simd<float, 16> acc_q(0.0f);
            float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

            #pragma unroll
            for (int q_slice = 0; q_slice < 4; ++q_slice) {
                simd<uint8_t, 16> hi_byte = raw_hi.select<16, 1>(q_slice * 16);
                simd<uint8_t, 16> lo0     = raw_lo.select<16, 1>((2 * q_slice + 0) * 16);
                simd<uint8_t, 16> lo1     = raw_lo.select<16, 1>((2 * q_slice + 1) * 16);

                simd<float, 16> u0 = (lo0 & 0x0F) | ((hi_byte & 0x03) << 4);
                simd<float, 16> u1 = (lo0 >> 4)   | (((hi_byte >> 2) & 0x03) << 4);
                simd<float, 16> u2 = (lo1 & 0x0F) | (((hi_byte >> 4) & 0x03) << 4);
                simd<float, 16> u3 = (lo1 >> 4)   | (((hi_byte >> 6) & 0x03) << 4);

                acc_q += x_vec[4 * q_slice + 0] * u0;
                acc_q += x_vec[4 * q_slice + 1] * u1;
                acc_q += x_vec[4 * q_slice + 2] * u2;
                acc_q += x_vec[4 * q_slice + 3] * u3;
            }
            // Signed 6-bit offset: q = u - 32 -> factored as (acc_q - 32 * x_sum) * sc
            acc_total += (acc_q - 32.0f * x_sum) * sc;
        }

        slm_block_store<float, 16>(sk * 64, acc_total);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_total += slm_block_load<float, 16>((sk + stride) * 64);
                if (stride > 1) slm_block_store<float, 16>(sk * 64, acc_total);
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(block_load<sycl::half, 16>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(block_load<sycl::half, 16>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// ============================================================================
// 7. LOSSLESS Q8_0 SPLIT-K + SLM DECODE KERNEL (Q4_K_L lm_head & Qwen4 GDN)
// ============================================================================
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
        constexpr uint32_t SLM_BYTES = SPLIT_K * 16 * sizeof(float);
        slm_init<SLM_BYTES>();

        const int n_tile = item.get_group(0);
        const int sk     = item.get_local_id(0);

        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            simd<float, 16> sc = block_load<sycl::half, 16>(Scales + (n_tile * g_tiles + g) * 16);
            simd<float, 16> acc_q(0.0f);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = g * 2 + sub;
                simd<float, 16> x_vec = block_load<sycl::half, 16>(X + kt * 16);
                const int8_t* tile_ptr = W_i8 + (n_tile * k_tiles + kt) * 256;

                #pragma unroll
                for (int k_in = 0; k_in < 16; ++k_in) {
                    simd<float, 16> w_row = block_load<int8_t, 16>(tile_ptr + k_in * 16);
                    acc_q += x_vec[k_in] * w_row;
                }
            }
            acc_total += acc_q * sc;
        }

        slm_block_store<float, 16>(sk * 64, acc_total);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_total += slm_block_load<float, 16>((sk + stride) * 64);
                if (stride > 1) slm_block_store<float, 16>(sk * 64, acc_total);
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(block_load<sycl::half, 16>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(block_load<sycl::half, 16>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// Explicit template instantiations for isolated TU linkage
template void launch_qwen_w4a16_gemm_b60<32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_w4a16_gemm_b60<128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<4, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<16, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_fused_swiglu_decode_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_fused_swiglu_decode_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a8_gemm_b60<32>(sycl::queue&, const int8_t*, const float*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_w4a8_gemm_b60<128>(sycl::queue&, const int8_t*, const float*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int, int);
template void launch_qwen_q6k_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const uint8_t*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_q8_0_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const int8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);

} // namespace carbide::kernels

#endif // CARBIDE_USE_SYCL
