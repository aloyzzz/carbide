// ============================================================================
// File: src/kernels/esimd/qwen_fused_ops_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21) — Standard 128-GRF TU
//
// Complete GPU-resident operator suite (zero CPU fallbacks / PCIe round-trips):
//   - Unified linear_forward & fused_swiglu_forward dispatch (M=1 Split-K vs M>1 XMX DPAS)
//   - Multi-thread SLM-reduced fused_rmsnorm (16 threads/token)
//   - On-GPU fused_qknorm_rope_kv_write (FP16 & K8V8 paged KV write)
//   - On-GPU gqa_attention_forward (group-shared KV streaming, strided Q)
//   - On-GPU moe_router_topk & moe_grouped_decode_forward (2 launches/layer)
//   - On-GPU embedding_lookup (F16, Q8_0, Q6_K, W4) & pack_qkv_rows
//   - Single-pass register-resident qwen4_gdn_decode_step (head_dim=128)
//   - Multi-token qwen4_gdn_prefill_chunk (holds S in registers across chunk)
//   - On-GPU qwen4_fused_hyperconn_rmsnorm & qwen4_qsa_indexer_topk
// ============================================================================

#ifdef CARBIDE_USE_SYCL

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "carbide/kernels.hpp"

#include <algorithm>
#include <cmath>

using namespace sycl::ext::intel::esimd;

namespace carbide::kernels {

// ============================================================================
// 1. Unified Quantized Linear Dispatch (M=1 128-GRF Split-K vs M>1 256-GRF DPAS)
// ============================================================================
void linear_forward(
    ExecContext& ctx,
    const half_t* A,
    const PackedWeightMatrix& W,
    const half_t* Residual,
    half_t* C_out,
    int M) {

    sycl::queue& q = *ctx.queue;
    const auto* A_h   = reinterpret_cast<const sycl::half*>(A);
    const auto* Sc_h  = reinterpret_cast<const sycl::half*>(W.scales);
    const auto* Szp_h = reinterpret_cast<const sycl::half*>(W.szps);
    const auto* B_h   = reinterpret_cast<const sycl::half*>(W.bias);
    const auto* R_h   = reinterpret_cast<const sycl::half*>(Residual);
    auto*       C_h   = reinterpret_cast<sycl::half*>(C_out);

    if (W.format == QuantFormat::W4_B60_VNNI2_G32) {
        if (M == 1 && W.N >= 8192) {
            launch_qwen_w4a16_decode_nosplit_b60<32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K, W.data_hi);
        } else if (M >= 2 && M <= 6 && W.N >= 16384) {
            launch_qwen_w4a16_decode_nosplit_batch_b60<32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K, W.data_hi);
        } else if (M == 1) {
            int sk = select_split_k(W.N, W.K, 32);
            if (sk == 16) {
                launch_qwen_w4a16_decode_splitk_b60<16, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K, W.data_hi);
            } else if (sk == 4) {
                launch_qwen_w4a16_decode_splitk_b60<4, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K, W.data_hi);
            } else if (sk == 2) {
                launch_qwen_w4a16_decode_splitk_b60<2, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K, W.data_hi);
            } else if (sk == 1) {
                launch_qwen_w4a16_decode_nosplit_b60<32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K, W.data_hi);
            } else {
                launch_qwen_w4a16_decode_splitk_b60<8, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K, W.data_hi);
            }
        } else if (M >= 32 && ctx.use_w4a8_prefill && (W.K % 32 == 0) && (W.N % 32 == 0) &&
                   ctx.w4a8_a_i8 != nullptr && ctx.w4a8_a_sc != nullptr &&
                   static_cast<size_t>(M) * W.K <= ctx.w4a8_cap_elems && M <= ctx.w4a8_cap_rows) {
            // Dynamic per-token INT8 activation quant + on-the-fly W4_VNNI2 -> s8 DPAS (197 INT8 TOPS!)
            int8_t* a_i8 = ctx.w4a8_a_i8;
            float*  a_sc = ctx.w4a8_a_sc;
            const int K = W.K;
            q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
                int m = static_cast<int>(idx.get_id(0));
                const sycl::half* row = A_h + static_cast<size_t>(m) * K;
                float amax = 0.0f;
                for (int k = 0; k < K; k += 16) {
                    simd<float, 16> v = block_load<sycl::half, 16>(row + k);
                    float lm = hmax<float>(abs(v));
                    if (lm > amax) amax = lm;
                }
                float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
                float inv_sc = 1.0f / sc;
                a_sc[m] = sc;
                int8_t* dst = a_i8 + static_cast<size_t>(m) * K;
                for (int k = 0; k < K; k += 16) {
                    simd<float, 16> v = block_load<sycl::half, 16>(row + k);
                    simd<int32_t, 16> qi = convert<int32_t>(v * inv_sc);
                    qi = max(min(qi, 127), -127);
                    block_store<int8_t, 16>(dst + k, convert<int8_t>(qi));
                }
            });
            launch_qwen_w4a16_as_w4a8_prefill_b60(q, a_i8, a_sc, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K, W.data_hi);
        } else {
            launch_qwen_w4a16_gemm_b60<32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K, W.data_hi);
        }
        return;
    }

    if (W.format == QuantFormat::W4_B60_VNNI2_G128) {
        if (M == 1 && W.N >= 16384) {
            launch_qwen_w4a16_decode_nosplit_b60<128>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K);
        } else if (M >= 2 && M <= 6 && W.N >= 16384) {
            launch_qwen_w4a16_decode_nosplit_batch_b60<128>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K);
        } else if (M == 1) {
            launch_qwen_w4a16_decode_splitk_b60<8, 128>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K);
        } else {
            launch_qwen_w4a16_gemm_b60<128>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K);
        }
        return;
    }

    if (W.format == QuantFormat::W4A8_B60_VNNI4_G32 || W.format == QuantFormat::W4A8_B60_VNNI4_G128) {
        // Dynamic per-token INT8 activation quantization on GPU + 16x32 s8 DPAS
        const size_t need_elems = static_cast<size_t>(M) * W.K;
        const bool use_prealloc = (ctx.w4a8_a_i8 != nullptr && ctx.w4a8_a_sc != nullptr &&
                                   need_elems <= ctx.w4a8_cap_elems && M <= ctx.w4a8_cap_rows);
        int8_t* a_i8 = use_prealloc ? ctx.w4a8_a_i8 : sycl::malloc_device<int8_t>(need_elems, q);
        float*  a_sc = use_prealloc ? ctx.w4a8_a_sc : sycl::malloc_device<float>(M, q);
        const int K = W.K;
        q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
            int m = idx.get_id(0);
            const sycl::half* row = A_h + static_cast<size_t>(m) * K;
            float amax = 0.0f;
            for (int k = 0; k < K; k += 16) {
                simd<float, 16> v = block_load<sycl::half, 16>(row + k);
                float lm = hmax<float>(abs(v));
                if (lm > amax) amax = lm;
            }
            float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            a_sc[m] = sc;
            int8_t* dst = a_i8 + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; k += 16) {
                simd<float, 16> v = block_load<sycl::half, 16>(row + k);
                simd<int32_t, 16> qi = convert<int32_t>(v * inv_sc);
                qi = max(min(qi, 127), -127);
                block_store<int8_t, 16>(dst + k, convert<int8_t>(qi));
            }
        });
        if (W.group_size == 32) {
            launch_qwen_w4a8_gemm_b60<32>(q, a_i8, a_sc, W.data, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        } else {
            launch_qwen_w4a8_gemm_b60<128>(q, a_i8, a_sc, W.data, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        }
        if (!use_prealloc) {
            q.wait();
            sycl::free(a_i8, q);
            sycl::free(a_sc, q);
        }
        return;
    }

    if (W.format == QuantFormat::Q6_K_B60_VNNI2) {
        if (M == 1 && W.N >= 16384) {
            launch_qwen_q6k_decode_nosplit_b60(q, A_h, W.data, W.data_hi, Sc_h, B_h, R_h, C_h, W.N, W.K);
        } else if (M >= 2 && M <= 6 && W.N >= 16384) {
            launch_qwen_q6k_decode_nosplit_batch_b60(q, A_h, W.data, W.data_hi, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        } else if (M == 1 || W.N < 32) {
            for (int m = 0; m < M; ++m) {
                launch_qwen_q6k_decode_splitk_b60<8>(
                    q, A_h + static_cast<size_t>(m) * W.K, W.data, W.data_hi, Sc_h, B_h,
                    R_h ? (R_h + static_cast<size_t>(m) * W.N) : nullptr,
                    C_h + static_cast<size_t>(m) * W.N, W.N, W.K);
            }
        } else {
            launch_qwen_q6k_gemm_b60(q, A_h, W.data, W.data_hi, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        }
        return;
    }

    if (W.format == QuantFormat::Q8_0_B60_VNNI2) {
        const auto* W_i8 = reinterpret_cast<const int8_t*>(W.data);
        if (M == 1 && W.N >= 16384) {
            launch_qwen_q8_0_decode_nosplit_b60(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, W.N, W.K);
        } else if (M >= 2 && M <= 4 && W.N >= 16384) {
            launch_qwen_q8_0_decode_nosplit_batch_b60(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        } else if (M == 1) {
            if (W.N <= 256 && W.K >= 1024) {
                launch_qwen_q8_0_decode_splitk_b60<32>(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, W.N, W.K);
            } else if (W.N <= 1024 && W.K >= 2048) {
                launch_qwen_q8_0_decode_splitk_b60<16>(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, W.N, W.K);
            } else {
                launch_qwen_q8_0_decode_splitk_b60<8>(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, W.N, W.K);
            }
        } else if ((W.N < 16) || (M > 8 && W.N < 32)) {
            // Single batched narrow-N Split-K launch (eliminates M sequential launches on hc_inject N=4!)
            launch_qwen_q8_0_narrow_batch_b60(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        } else {
            launch_qwen_q8_0_gemm_b60(q, A_h, W_i8, Sc_h, B_h, R_h, C_h, M, W.N, W.K);
        }
        return;
    }

    // F16 linear (used by MoE w_router & narrow ssm_beta_alpha):
    // M==1: Split-K=16 (N<=256)/8; 2<=M<=8: Small-M Split-K=16 (N<=256)/8; M>8: XMX DPAS 16x16!
    const auto* W_h = reinterpret_cast<const sycl::half*>(W.data);
    if (M == 1) {
        if (W.N <= 256 && W.K >= 1024 && (W.K % 32 == 0)) {
            launch_qwen_f16_decode_splitk_b60<16>(q, A_h, W_h, B_h, R_h, C_h, W.N, W.K);
        } else {
            launch_qwen_f16_decode_splitk_b60<8>(q, A_h, W_h, B_h, R_h, C_h, W.N, W.K);
        }
    } else if (M <= 8 && (W.K % 32 == 0)) {
        if (W.N <= 256 && W.K >= 1024) {
            launch_qwen_f16_smallm_splitk_b60<16>(q, A_h, W_h, B_h, R_h, C_h, M, W.N, W.K);
        } else {
            launch_qwen_f16_smallm_splitk_b60<8>(q, A_h, W_h, B_h, R_h, C_h, M, W.N, W.K);
        }
    } else if ((W.N % 16 == 0) && (W.K % 16 == 0)) {
        // XMX DPAS F16 GEMM (16x16 tile: 2x xmx::dpas<8, 8, float> per K-step) for M > 8 prefill (moe_router)
        const int N = W.N, K = W.K;
        const int n_tiles = N / 16;
        const int m_blks  = (M + 15) / 16;
        q.parallel_for(sycl::range<2>(static_cast<size_t>(m_blks), static_cast<size_t>(n_tiles)), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            const int m0     = static_cast<int>(idx.get_id(0)) * 16;
            const int n_tile = static_cast<int>(idx.get_id(1));
            const int n0     = n_tile * 16;
            simd<float, 128> acc0(0.0f), acc1(0.0f);
            for (int k = 0; k < K; k += 16) {
                simd<sycl::half, 128> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int r0 = (m0 + r < M)     ? (m0 + r)     : (M - 1);
                    int r1 = (m0 + 8 + r < M) ? (m0 + 8 + r) : (M - 1);
                    a0.select<16, 1>(r * 16) = block_load<sycl::half, 16>(A_h + static_cast<size_t>(r0) * K + k);
                    a1.select<16, 1>(r * 16) = block_load<sycl::half, 16>(A_h + static_cast<size_t>(r1) * K + k);
                }
                // Pack 16 rows x 16 cols of W_h[n0..n0+15, k..k+15] into VNNI-2 [8(d), 16(n), 2(k_sub)]
                simd<sycl::half, 256> b_vnni;
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    simd<sycl::half, 16> wr = block_load<sycl::half, 16>(W_h + static_cast<size_t>(n0 + lane) * K + k);
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        b_vnni[d * 32 + lane * 2 + 0] = wr[2 * d + 0];
                        b_vnni[d * 32 + lane * 2 + 1] = wr[2 * d + 1];
                    }
                }
                acc0 = xmx::dpas<8, 8, float>(acc0, b_vnni, a0);
                acc1 = xmx::dpas<8, 8, float>(acc1, b_vnni, a1);
            }
            simd<float, 16> bias_v(0.0f);
            if (B_h != nullptr) bias_v = block_load<sycl::half, 16>(B_h + n0);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int r0 = m0 + r;
                if (r0 < M) {
                    simd<float, 16> v = acc0.select<16, 1>(r * 16) + bias_v;
                    if (R_h != nullptr) v += simd<float, 16>(block_load<sycl::half, 16>(R_h + static_cast<size_t>(r0) * N + n0));
                    block_store<sycl::half, 16>(C_h + static_cast<size_t>(r0) * N + n0, simd<sycl::half, 16>(v));
                }
                int r1 = m0 + 8 + r;
                if (r1 < M) {
                    simd<float, 16> v = acc1.select<16, 1>(r * 16) + bias_v;
                    if (R_h != nullptr) v += simd<float, 16>(block_load<sycl::half, 16>(R_h + static_cast<size_t>(r1) * N + n0));
                    block_store<sycl::half, 16>(C_h + static_cast<size_t>(r1) * N + n0, simd<sycl::half, 16>(v));
                }
            }
        });
    } else if ((W.K % 32 == 0)) {
        const int N = W.N, K = W.K;
        const int m_blks = (M + 3) / 4;
        q.parallel_for(sycl::range<2>(static_cast<size_t>(m_blks), static_cast<size_t>(N)), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            const int m0 = static_cast<int>(idx.get_id(0)) * 4;
            const int n  = static_cast<int>(idx.get_id(1));
            const int rem = (M - m0 < 4) ? (M - m0) : 4;
            const sycl::half* w_row = W_h + static_cast<size_t>(n) * K;
            const sycl::half* a0_r  = A_h + static_cast<size_t>(m0) * K;
            const sycl::half* a1_r  = (rem > 1) ? (A_h + static_cast<size_t>(m0 + 1) * K) : a0_r;
            const sycl::half* a2_r  = (rem > 2) ? (A_h + static_cast<size_t>(m0 + 2) * K) : a0_r;
            const sycl::half* a3_r  = (rem > 3) ? (A_h + static_cast<size_t>(m0 + 3) * K) : a0_r;

            simd<float, 32> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
            for (int k = 0; k < K; k += 32) {
                simd<float, 32> wv = block_load<sycl::half, 32>(w_row + k);
                acc0 += simd<float, 32>(block_load<sycl::half, 32>(a0_r + k)) * wv;
                if (rem > 1) acc1 += simd<float, 32>(block_load<sycl::half, 32>(a1_r + k)) * wv;
                if (rem > 2) acc2 += simd<float, 32>(block_load<sycl::half, 32>(a2_r + k)) * wv;
                if (rem > 3) acc3 += simd<float, 32>(block_load<sycl::half, 32>(a3_r + k)) * wv;
            }
            float bv = B_h ? static_cast<float>(B_h[n]) : 0.0f;
            float t0 = sycl::ext::intel::esimd::reduce<float>(acc0, std::plus<>{}) + bv;
            if (R_h) t0 += static_cast<float>(R_h[static_cast<size_t>(m0) * N + n]);
            C_h[static_cast<size_t>(m0) * N + n] = static_cast<sycl::half>(t0);
            if (rem > 1) {
                float t1 = sycl::ext::intel::esimd::reduce<float>(acc1, std::plus<>{}) + bv;
                if (R_h) t1 += static_cast<float>(R_h[static_cast<size_t>(m0 + 1) * N + n]);
                C_h[static_cast<size_t>(m0 + 1) * N + n] = static_cast<sycl::half>(t1);
            }
            if (rem > 2) {
                float t2 = sycl::ext::intel::esimd::reduce<float>(acc2, std::plus<>{}) + bv;
                if (R_h) t2 += static_cast<float>(R_h[static_cast<size_t>(m0 + 2) * N + n]);
                C_h[static_cast<size_t>(m0 + 2) * N + n] = static_cast<sycl::half>(t2);
            }
            if (rem > 3) {
                float t3 = sycl::ext::intel::esimd::reduce<float>(acc3, std::plus<>{}) + bv;
                if (R_h) t3 += static_cast<float>(R_h[static_cast<size_t>(m0 + 3) * N + n]);
                C_h[static_cast<size_t>(m0 + 3) * N + n] = static_cast<sycl::half>(t3);
            }
        });
    } else {
        const int N = W.N, K = W.K;
        q.parallel_for(sycl::range<2>(M, N), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
            int m = idx.get_id(0);
            int n = idx.get_id(1);
            simd<float, 16> acc(0.0f);
            for (int k = 0; k < K; k += 16) {
                simd<float, 16> xv = block_load<sycl::half, 16>(A_h + static_cast<size_t>(m) * K + k);
                simd<float, 16> wv = block_load<sycl::half, 16>(W_h + static_cast<size_t>(n) * K + k);
                acc += xv * wv;
            }
            float total = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
            if (B_h) total += static_cast<float>(B_h[n]);
            if (R_h) total += static_cast<float>(R_h[static_cast<size_t>(m) * N + n]);
            C_h[static_cast<size_t>(m) * N + n] = static_cast<sycl::half>(total);
        });
    }
}

void fused_swiglu_forward(
    ExecContext& ctx,
    const half_t* X,
    const PackedWeightMatrix& W_gu,
    half_t* Y_out,
    int M) {

    sycl::queue& q = *ctx.queue;
    const auto* X_h   = reinterpret_cast<const sycl::half*>(X);
    const auto* Sc_h  = reinterpret_cast<const sycl::half*>(W_gu.scales);
    const auto* Szp_h = reinterpret_cast<const sycl::half*>(W_gu.szps);
    auto*       Y_h   = reinterpret_cast<sycl::half*>(Y_out);

    if (M == 1) {
        if (W_gu.group_size == 32) {
            launch_qwen_w4a16_fused_swiglu_decode_b60<8, 32>(q, X_h, W_gu.data, Sc_h, Szp_h, Y_h, W_gu.N, W_gu.K, W_gu.data_hi);
        } else {
            launch_qwen_w4a16_fused_swiglu_decode_b60<8, 128>(q, X_h, W_gu.data, Sc_h, Szp_h, Y_h, W_gu.N, W_gu.K, W_gu.data_hi);
        }
    } else {
        if (W_gu.group_size == 32) {
            launch_qwen_w4a16_fused_swiglu_gemm_b60<32>(q, X_h, W_gu.data, Sc_h, Szp_h, Y_h, M, W_gu.N, W_gu.K, W_gu.data_hi);
        } else {
            launch_qwen_w4a16_fused_swiglu_gemm_b60<128>(q, X_h, W_gu.data, Sc_h, Szp_h, Y_h, M, W_gu.N, W_gu.K);
        }
    }
}

// ============================================================================
// 2. Multi-Thread SLM-Reduced Fused RMSNorm (16 threads/token, nd_range)
// ============================================================================
void fused_rmsnorm(
    ExecContext& ctx,
    const half_t* X,
    const half_t* Weight,
    half_t* Y_out,
    int8_t* Y_i8_out,
    float*  Y_scale_out,
    int M, int H, float eps, bool zero_centered) {

    sycl::queue& q = *ctx.queue;
    const auto* X_h = reinterpret_cast<const sycl::half*>(X);
    const auto* W_h = reinterpret_cast<const sycl::half*>(Weight);
    auto*       Y_h = reinterpret_cast<sycl::half*>(Y_out);

    constexpr int WG_THREADS = 16;
    sycl::nd_range<1> range(M * WG_THREADS, WG_THREADS);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // 16-byte aligned slots (16 slots * 16B = 256B per reduction) for slm_block_store
        slm_init<512>();

        const int m   = item.get_group(0);
        const int tid = item.get_local_id(0);
        const sycl::half* x_row = X_h + static_cast<size_t>(m) * H;
        sycl::half*       y_row = Y_h + static_cast<size_t>(m) * H;

        const int chunks = H / 16;
        float local_sum_sq = 0.0f;
        for (int c = tid; c < chunks; c += WG_THREADS) {
            simd<float, 16> xv = block_load<sycl::half, 16>(x_row + c * 16);
            local_sum_sq += sycl::ext::intel::esimd::reduce<float>(xv * xv, std::plus<>{});
        }

        slm_scatter<float, 1>(simd<uint32_t, 1>(tid * sizeof(float)), simd<float, 1>(local_sum_sq));
        barrier();

        simd<float, WG_THREADS> all_sq = slm_block_load<float, WG_THREADS>(0);
        float total_sq = sycl::ext::intel::esimd::reduce<float>(all_sq, std::plus<>{});
        float inv_rms  = 1.0f / sycl::sqrt(total_sq / static_cast<float>(H) + eps);

        float local_amax = 0.0f;
        for (int c = tid; c < chunks; c += WG_THREADS) {
            simd<float, 16> xv = block_load<sycl::half, 16>(x_row + c * 16);
            simd<float, 16> wv(1.0f);
            if (W_h != nullptr) {
                wv = block_load<sycl::half, 16>(W_h + c * 16);
                if (zero_centered) wv += 1.0f;
            }
            simd<float, 16> yv = xv * inv_rms * wv;
            block_store<sycl::half, 16>(y_row + c * 16, simd<sycl::half, 16>(yv));
            if (Y_i8_out != nullptr) {
                float lm = hmax<float>(abs(yv));
                if (lm > local_amax) local_amax = lm;
            }
        }

        if (Y_i8_out != nullptr && Y_scale_out != nullptr) {
            constexpr uint32_t AMAX_BASE = 256;
            slm_scatter<float, 1>(simd<uint32_t, 1>(AMAX_BASE + tid * sizeof(float)), simd<float, 1>(local_amax));
            barrier();
            simd<float, WG_THREADS> all_amax = slm_block_load<float, WG_THREADS>(AMAX_BASE);
            float amax = hmax<float>(all_amax);
            float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            if (tid == 0) Y_scale_out[m] = sc;

            int8_t* y_i8_row = Y_i8_out + static_cast<size_t>(m) * H;
            for (int c = tid; c < chunks; c += WG_THREADS) {
                simd<float, 16> yv = block_load<sycl::half, 16>(y_row + c * 16);
                simd<int32_t, 16> qv = convert<int32_t>(yv * inv_sc);
                qv = max(min(qv, 127), -127);
                block_store<int8_t, 16>(y_i8_row + c * 16, convert<int8_t>(qv));
            }
        }
    });
}

// ============================================================================
// 3. On-GPU Fused QK-Norm + RoPE (with YaRN) + Paged KV-Cache Write
// ============================================================================
void fused_qknorm_rope_kv_write(
    ExecContext& ctx,
    half_t* QKV,
    const half_t* Q_norm_w,
    const half_t* K_norm_w,
    PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    const QwenModelConfig& cfg,
    const int32_t* dev_start_pos) {

    sycl::queue& q = *ctx.queue;
    auto*       qkv_h = reinterpret_cast<sycl::half*>(QKV);
    const auto* qnw_h = reinterpret_cast<const sycl::half*>(Q_norm_w);
    const auto* knw_h = reinterpret_cast<const sycl::half*>(K_norm_w);

    const int H_q      = cfg.num_q_heads;
    const int H_kv     = cfg.num_kv_heads;
    const int D        = cfg.head_dim;
    const int q_dim    = H_q * D;
    const int k_dim    = H_kv * D;
    const int stride   = q_dim + 2 * k_dim;
    const int rot_dim  = static_cast<int>(D * cfg.partial_rotary_factor);
    const int half_rot = rot_dim / 2;
    const float eps    = cfg.rms_norm_eps;
    const float theta  = cfg.rope_theta;
    const bool has_qkn = cfg.has_qk_norm;
    const bool zc_norm = cfg.zero_centered_norm;
    const float yarn_f = cfg.yarn_factor;
    const int yarn_ctx = cfg.yarn_orig_ctx;

    const int page_size   = kv_cache.page_size;
    const int max_pages   = kv_cache.max_pages;
    const KVQuantMode kqm = kv_cache.mode;
    auto* k_fp16  = reinterpret_cast<sycl::half*>(kv_cache.k_fp16);
    auto* v_fp16  = reinterpret_cast<sycl::half*>(kv_cache.v_fp16);
    auto* k_i8    = kv_cache.k_i8;
    auto* v_i8    = kv_cache.v_i8;
    auto* v_i4    = kv_cache.v_i4;
    auto* k_scale = reinterpret_cast<sycl::half*>(kv_cache.k_scale);
    auto* v_scale = reinterpret_cast<sycl::half*>(kv_cache.v_scale);

    // Vectorized 16-wide ESIMD fast path for D = 64 / 128 / 256 (eliminates scalar SYCL QK-norm/RoPE/K8V4!)
    const int total_heads = H_q + H_kv;
    if ((D == 64 || D == 128 || D == 256) && (half_rot % 16 == 0)) {
        const float inv_rot_dim = 1.0f / static_cast<float>(rot_dim);
        const float log_theta   = std::log(theta);
        auto launch_esimd_qk = [&](auto d_tag) {
            constexpr int D_C = decltype(d_tag)::value;
            q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(total_heads)),
                           [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
                const int m = static_cast<int>(idx.get_id(0));
                const int h = static_cast<int>(idx.get_id(1));
                const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
                const int pos = base_pos + m;
                sycl::half* row = qkv_h + static_cast<size_t>(m) * stride;

                const bool is_q = (h < H_q);
                sycl::half* vec = is_q ? (row + h * D_C) : (row + q_dim + (h - H_q) * D_C);
                const sycl::half* nw = is_q ? qnw_h : knw_h;

                simd<float, D_C> v_reg;
                #pragma unroll
                for (int d = 0; d < D_C; d += 16) {
                    v_reg.template select<16, 1>(d) = block_load<sycl::half, 16>(vec + d);
                }

                if (has_qkn && nw != nullptr) {
                    simd<float, 16> sq_acc(0.0f);
                    #pragma unroll
                    for (int d = 0; d < D_C; d += 16) {
                        simd<float, 16> x = v_reg.template select<16, 1>(d);
                        sq_acc += x * x;
                    }
                    float sum_sq = sycl::ext::intel::esimd::reduce<float>(sq_acc, std::plus<>{});
                    float inv_rms = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(D_C) + eps);
                    const float w_off = zc_norm ? 1.0f : 0.0f;
                    #pragma unroll
                    for (int d = 0; d < D_C; d += 16) {
                        simd<float, 16> w = simd<float, 16>(block_load<sycl::half, 16>(nw + d)) + w_off;
                        v_reg.template select<16, 1>(d) = v_reg.template select<16, 1>(d) * (inv_rms * w);
                    }
                }

                float scale_pos = static_cast<float>(pos);
                if (pos >= yarn_ctx && yarn_f > 1.0f) scale_pos /= yarn_f;
                const simd<float, 16> lane_f(0.0f, 1.0f);
                for (int i = 0; i < half_rot; i += 16) {
                    simd<float, 16> exp_arg = -(2.0f * (static_cast<float>(i) + lane_f) * inv_rot_dim) * log_theta;
                    simd<float, 16> angle   = scale_pos * sycl::ext::intel::esimd::exp(exp_arg);
                    simd<float, 16> cv      = sycl::ext::intel::esimd::cos(angle);
                    simd<float, 16> sv      = sycl::ext::intel::esimd::sin(angle);
                    simd<float, 16> x0      = v_reg.template select<16, 1>(i);
                    simd<float, 16> x1      = v_reg.template select<16, 1>(i + half_rot);
                    v_reg.template select<16, 1>(i)            = x0 * cv - x1 * sv;
                    v_reg.template select<16, 1>(i + half_rot) = x0 * sv + x1 * cv;
                }

                // Store rotated Q (and K) back to buf_qkv_
                #pragma unroll
                for (int d = 0; d < D_C; d += 16) {
                    block_store<sycl::half, 16>(vec + d, simd<sycl::half, 16>(v_reg.template select<16, 1>(d)));
                }

                if (!is_q) {
                    const int h_kv = h - H_q;
                    const sycl::half* v_src = row + q_dim + k_dim + h_kv * D_C;
                    const size_t slot = (static_cast<size_t>(kv_layer_idx) * max_pages + (pos / page_size)) * page_size + (pos % page_size);
                    const size_t base_elem = (slot * H_kv + h_kv) * D_C;

                    simd<float, D_C> vv_reg;
                    #pragma unroll
                    for (int d = 0; d < D_C; d += 16) {
                        vv_reg.template select<16, 1>(d) = block_load<sycl::half, 16>(v_src + d);
                    }

                    if (kqm == KVQuantMode::FP16) {
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 16) {
                            block_store<sycl::half, 16>(k_fp16 + base_elem + d, simd<sycl::half, 16>(v_reg.template select<16, 1>(d)));
                            block_store<sycl::half, 16>(v_fp16 + base_elem + d, simd<sycl::half, 16>(vv_reg.template select<16, 1>(d)));
                        }
                    } else {
                        simd<float, 16> km_v(0.0f), vm_v(0.0f);
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 16) {
                            simd<float, 16> kd = v_reg.template select<16, 1>(d);
                            simd<float, 16> vd = vv_reg.template select<16, 1>(d);
                            km_v = max(km_v, abs(kd));
                            vm_v = max(vm_v, abs(vd));
                        }
                        float k_amax = hmax<float>(km_v);
                        float v_amax = hmax<float>(vm_v);
                        float ks = (k_amax > 1e-8f) ? (k_amax / 127.0f) : 1.0f;
                        float inv_ks = 1.0f / ks;
                        const size_t sc_idx = slot * H_kv + h_kv;
                        k_scale[sc_idx] = static_cast<sycl::half>(ks);
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 16) {
                            simd<float, 16> scaled = v_reg.template select<16, 1>(d) * inv_ks;
                            simd<int32_t, 16> qk = convert<int32_t>(sycl::ext::intel::esimd::rnde<float>(scaled));
                            qk = max(min(qk, 127), -127);
                            block_store<int8_t, 16>(k_i8 + base_elem + d, convert<int8_t>(qk));
                        }
                        if (kqm == KVQuantMode::K8V4) {
                            float vs = (v_amax > 1e-8f) ? (v_amax / 7.0f) : 1.0f;
                            float inv_vs = 1.0f / vs;
                            v_scale[sc_idx] = static_cast<sycl::half>(vs);
                            uint8_t* vd4 = v_i4 + base_elem / 2;
                            #pragma unroll
                            for (int d = 0; d < D_C; d += 16) {
                                simd<float, 16> sv = vv_reg.template select<16, 1>(d) * inv_vs;
                                simd<int32_t, 16> qv = convert<int32_t>(sycl::ext::intel::esimd::rnde<float>(sv));
                                qv = max(min(qv, 7), -7) + 8;
                                simd<uint8_t, 8> q_even = qv.select<8, 2>(0);
                                simd<uint8_t, 8> q_odd  = qv.select<8, 2>(1);
                                block_store<uint8_t, 8>(vd4 + d / 2, (q_even & 0x0F) | ((q_odd & 0x0F) << 4));
                            }
                        } else {
                            float vs = (v_amax > 1e-8f) ? (v_amax / 127.0f) : 1.0f;
                            float inv_vs = 1.0f / vs;
                            v_scale[sc_idx] = static_cast<sycl::half>(vs);
                            #pragma unroll
                            for (int d = 0; d < D_C; d += 16) {
                                simd<float, 16> sv = vv_reg.template select<16, 1>(d) * inv_vs;
                                simd<int32_t, 16> qv = convert<int32_t>(sycl::ext::intel::esimd::rnde<float>(sv));
                                qv = max(min(qv, 127), -127);
                                block_store<int8_t, 16>(v_i8 + base_elem + d, convert<int8_t>(qv));
                            }
                        }
                    }
                }
            });
        };
        if (D == 64)       launch_esimd_qk(std::integral_constant<int, 64>{});
        else if (D == 128) launch_esimd_qk(std::integral_constant<int, 128>{});
        else               launch_esimd_qk(std::integral_constant<int, 256>{});
        return;
    }

    // Scalar fallback for unusual head_dim
    q.parallel_for(sycl::range<2>(M, total_heads), [=](sycl::item<2> idx) {
        const int m   = idx.get_id(0);
        const int h   = idx.get_id(1);
        const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
        const int pos = base_pos + m;
        sycl::half* row = qkv_h + static_cast<size_t>(m) * stride;

        const bool is_q = (h < H_q);
        sycl::half* vec = is_q ? (row + h * D) : (row + q_dim + (h - H_q) * D);
        const sycl::half* nw = is_q ? qnw_h : knw_h;

        if (has_qkn && nw != nullptr) {
            float sum_sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = static_cast<float>(vec[d]);
                sum_sq += v * v;
            }
            float inv_rms = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(D) + eps);
            for (int d = 0; d < D; ++d) {
                float w = static_cast<float>(nw[d]) + (zc_norm ? 1.0f : 0.0f);
                vec[d] = static_cast<sycl::half>(static_cast<float>(vec[d]) * inv_rms * w);
            }
        }

        float scale_pos = static_cast<float>(pos);
        if (pos >= yarn_ctx && yarn_f > 1.0f) scale_pos /= yarn_f;
        for (int i = 0; i < half_rot; ++i) {
            float freq  = 1.0f / sycl::pow(theta, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
            float angle = scale_pos * freq;
            float c = sycl::cos(angle);
            float s = sycl::sin(angle);
            float x0 = static_cast<float>(vec[i]);
            float x1 = static_cast<float>(vec[i + half_rot]);
            vec[i]            = static_cast<sycl::half>(x0 * c - x1 * s);
            vec[i + half_rot] = static_cast<sycl::half>(x0 * s + x1 * c);
        }

        // KV head threads write both K and V directly into PagedKVCache on GPU
        if (!is_q) {
            const int h_kv = h - H_q;
            const sycl::half* v_vec = row + q_dim + k_dim + h_kv * D;
            const size_t slot = (static_cast<size_t>(kv_layer_idx) * max_pages + (pos / page_size)) * page_size + (pos % page_size);
            const size_t base_elem = (slot * H_kv + h_kv) * D;

            if (kqm == KVQuantMode::FP16) {
                for (int d = 0; d < D; ++d) {
                    k_fp16[base_elem + d] = vec[d];
                    v_fp16[base_elem + d] = v_vec[d];
                }
            } else {
                float k_amax = 0.0f, v_amax = 0.0f;
                for (int d = 0; d < D; ++d) {
                    k_amax = sycl::max(k_amax, sycl::fabs(static_cast<float>(vec[d])));
                    v_amax = sycl::max(v_amax, sycl::fabs(static_cast<float>(v_vec[d])));
                }
                float ks = (k_amax > 1e-8f) ? (k_amax / 127.0f) : 1.0f;
                float inv_ks = 1.0f / ks;
                const size_t sc_idx = slot * H_kv + h_kv;
                k_scale[sc_idx] = static_cast<sycl::half>(ks);
                for (int d = 0; d < D; ++d) {
                    int qk = static_cast<int>(sycl::round(static_cast<float>(vec[d]) * inv_ks));
                    k_i8[base_elem + d] = static_cast<int8_t>(sycl::clamp(qk, -127, 127));
                }
                if (kqm == KVQuantMode::K8V4) {
                    float vs = (v_amax > 1e-8f) ? (v_amax / 7.0f) : 1.0f;
                    float inv_vs = 1.0f / vs;
                    v_scale[sc_idx] = static_cast<sycl::half>(vs);
                    uint8_t* vd4 = v_i4 + base_elem / 2;
                    for (int d = 0; d < D; d += 2) {
                        int q0 = sycl::clamp(static_cast<int>(sycl::round(static_cast<float>(v_vec[d]) * inv_vs)), -7, 7) + 8;
                        int q1 = sycl::clamp(static_cast<int>(sycl::round(static_cast<float>(v_vec[d + 1]) * inv_vs)), -7, 7) + 8;
                        vd4[d / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                } else {
                    float vs = (v_amax > 1e-8f) ? (v_amax / 127.0f) : 1.0f;
                    float inv_vs = 1.0f / vs;
                    v_scale[sc_idx] = static_cast<sycl::half>(vs);
                    for (int d = 0; d < D; ++d) {
                        int qv = static_cast<int>(sycl::round(static_cast<float>(v_vec[d]) * inv_vs));
                        v_i8[base_elem + d] = static_cast<int8_t>(sycl::clamp(qv, -127, 127));
                    }
                }
            }
        }
    });
}

// ============================================================================
// 4. On-GPU GQA FlashDecoding (Split-KV M=1) / FlashAttention (M>1)
// ============================================================================
void gqa_attention_forward(
    ExecContext& ctx,
    const half_t* Q,
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    half_t* O_out,
    const QwenModelConfig& cfg,
    int q_row_stride,
    const int32_t* dev_start_pos,
    const int32_t* sparse_blocks,
    int num_sparse_blocks,
    int sparse_block_size) {

    sycl::queue& q = *ctx.queue;
    const auto* Q_h = reinterpret_cast<const sycl::half*>(Q);
    auto*       O_h = reinterpret_cast<sycl::half*>(O_out);

    const int H_q        = cfg.num_q_heads;
    const int H_kv       = cfg.num_kv_heads;
    const int D          = cfg.head_dim;
    const int g_ratio    = cfg.gqa_ratio();
    const int q_stride   = (q_row_stride > 0) ? q_row_stride : (H_q * D);
    const float inv_sq_d = 1.0f / std::sqrt(static_cast<float>(D));
    const bool use_sparse = (sparse_blocks != nullptr && num_sparse_blocks > 0 && sparse_block_size > 0);

    const int page_size   = kv_cache.page_size;
    const int max_pages   = kv_cache.max_pages;
    const KVQuantMode kqm = kv_cache.mode;
    const auto* k_fp16  = reinterpret_cast<const sycl::half*>(kv_cache.k_fp16);
    const auto* v_fp16  = reinterpret_cast<const sycl::half*>(kv_cache.v_fp16);
    const auto* k_i8    = kv_cache.k_i8;
    const auto* v_i8    = kv_cache.v_i8;
    const auto* v_i4    = kv_cache.v_i4;
    const auto* k_scale = reinterpret_cast<const sycl::half*>(kv_cache.k_scale);
    const auto* v_scale = reinterpret_cast<const sycl::half*>(kv_cache.v_scale);

    // 8-Q-head GQA collaborative KV-sharing fast path (16 Q / 2 KV, D=128 or D=256):
    // Active for M >= 16 (prefill, where M * H_kv >= 32 saturates all 20 Xe2-cores);
    // for M < 16 decode/verify, SPLIT_T=16 below saturates all 160 XVEs with zero inner-loop barriers!
    if (M >= 16 && g_ratio == 8 && (D == 128 || D == 256)) {
        auto launch_gqa8_shared = [&](auto d_tag) {
            constexpr int D_C = decltype(d_tag)::value;
            constexpr int CHUNK = D_C / 8; // 16 for D=128, 32 for D=256
            constexpr uint32_t SLM_K = 0;
            constexpr uint32_t SLM_V = D_C * sizeof(float);
            sycl::nd_range<2> ndr(
                sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(H_kv) * 8),
                sycl::range<2>(1, 8));
            q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                slm_init<2 * D_C * sizeof(float)>();
                const int m        = static_cast<int>(item.get_group(0));
                const int h_kv     = static_cast<int>(item.get_group(1));
                const int q_local  = static_cast<int>(item.get_local_id(1));
                const int h_q      = h_kv * 8 + q_local;
                const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
                const int total_kv = base_pos + m + 1;
                const int total_steps = use_sparse ? (num_sparse_blocks * sparse_block_size) : total_kv;

                const sycl::half* q_vec = Q_h + static_cast<size_t>(m) * q_stride + h_q * D_C;
                sycl::half*       o_dst = O_h + static_cast<size_t>(m) * H_q * D_C + h_q * D_C;

                simd<float, D_C> q_reg(0.0f);
                #pragma unroll
                for (int d = 0; d < D_C; d += 16) {
                    q_reg.template select<16, 1>(d) = block_load<sycl::half, 16>(q_vec + d);
                }

                float m_stat = -1e30f;
                float l_stat = 0.0f;
                simd<float, D_C> o_acc(0.0f);

                for (int step = 0; step < total_steps; ++step) {
                    const int t = use_sparse
                        ? (sparse_blocks[step / sparse_block_size] * sparse_block_size + (step % sparse_block_size))
                        : step;
                    if (t < 0 || t >= total_kv) continue;

                    const size_t slot = (static_cast<size_t>(kv_layer_idx) * max_pages + (t / page_size)) * page_size + (t % page_size);
                    const size_t off  = (slot * H_kv + h_kv) * D_C;
                    const int d0      = q_local * CHUNK;

                    // Collaboratively load K[d0..d0+CHUNK-1] and V[d0..d0+CHUNK-1] ONCE across all 8 Q heads!
                    if (kqm == KVQuantMode::FP16) {
                        simd<float, CHUNK> kv = block_load<sycl::half, CHUNK>(k_fp16 + off + d0);
                        simd<float, CHUNK> vv = block_load<sycl::half, CHUNK>(v_fp16 + off + d0);
                        slm_block_store<float, CHUNK>(SLM_K + d0 * sizeof(float), kv);
                        slm_block_store<float, CHUNK>(SLM_V + d0 * sizeof(float), vv);
                    } else {
                        float ks = static_cast<float>(k_scale[slot * H_kv + h_kv]);
                        float vs = static_cast<float>(v_scale[slot * H_kv + h_kv]);
                        simd<int8_t, CHUNK> kb = block_load<int8_t, CHUNK>(k_i8 + off + d0);
                        slm_block_store<float, CHUNK>(SLM_K + d0 * sizeof(float), simd<float, CHUNK>(kb) * ks);
                        if (kqm == KVQuantMode::K8V4) {
                            const uint8_t* p4 = v_i4 + off / 2 + d0 / 2;
                            simd<uint8_t, CHUNK / 2> b = block_load<uint8_t, CHUNK / 2>(p4);
                            simd<float, CHUNK> vv;
                            vv.template select<CHUNK / 2, 2>(0) = simd<float, CHUNK / 2>(simd<int32_t, CHUNK / 2>(b & 0x0F) - 8) * vs;
                            vv.template select<CHUNK / 2, 2>(1) = simd<float, CHUNK / 2>(simd<int32_t, CHUNK / 2>(b >> 4)   - 8) * vs;
                            slm_block_store<float, CHUNK>(SLM_V + d0 * sizeof(float), vv);
                        } else {
                            simd<int8_t, CHUNK> vb = block_load<int8_t, CHUNK>(v_i8 + off + d0);
                            slm_block_store<float, CHUNK>(SLM_V + d0 * sizeof(float), simd<float, CHUNK>(vb) * vs);
                        }
                    }
                    barrier();

                    simd<float, 16> dot_vec(0.0f);
                    #pragma unroll
                    for (int d = 0; d < D_C; d += 16) {
                        simd<float, 16> kv = slm_block_load<float, 16>(SLM_K + d * sizeof(float));
                        dot_vec += q_reg.template select<16, 1>(d) * kv;
                    }
                    float score   = sycl::ext::intel::esimd::reduce<float>(dot_vec, std::plus<>{}) * inv_sq_d;
                    float m_new   = (score > m_stat) ? score : m_stat;
                    float exp_old = (m_stat > -1e29f) ? sycl::ext::intel::esimd::exp(simd<float, 1>(m_stat - m_new))[0] : 0.0f;
                    float exp_cur = sycl::ext::intel::esimd::exp(simd<float, 1>(score - m_new))[0];
                    l_stat = l_stat * exp_old + exp_cur;
                    m_stat = m_new;

                    #pragma unroll
                    for (int d = 0; d < D_C; d += 16) {
                        simd<float, 16> vv = slm_block_load<float, 16>(SLM_V + d * sizeof(float));
                        o_acc.template select<16, 1>(d) = o_acc.template select<16, 1>(d) * exp_old + vv * exp_cur;
                    }
                    barrier();
                }

                float inv_l = (l_stat > 0.0f) ? (1.0f / l_stat) : 0.0f;
                #pragma unroll
                for (int d = 0; d < D_C; d += 16) {
                    block_store<sycl::half, 16>(o_dst + d, simd<sycl::half, 16>(o_acc.template select<16, 1>(d) * inv_l));
                }
            });
        };
        if (D == 128) launch_gqa8_shared(std::integral_constant<int, 128>{});
        else          launch_gqa8_shared(std::integral_constant<int, 256>{});
        return;
    }

    // ESIMD Split-KV FlashAttention / FlashDecoding for ALL M >= 1 (compile-time D = 64/128/256, zero spills!)
    if (M >= 1 && (D == 64 || D == 128 || D == 256)) {
        auto launch_esimd_gqa = [&](auto d_tag) {
            constexpr int D_C = decltype(d_tag)::value;
            constexpr int SPLIT_T = 16;
            sycl::nd_range<2> ndr(
                sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(H_q) * SPLIT_T),
                sycl::range<2>(1, SPLIT_T));
            q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr uint32_t SLM_M = 0;
                constexpr uint32_t SLM_L = SPLIT_T * 4;
                constexpr uint32_t SLM_O = 128;
                slm_init<128 + SPLIT_T * D_C * 4>();

                const int m        = item.get_group(0);
                const int h_q      = item.get_group(1);
                const int tid      = item.get_local_id(1);
                const int h_kv     = h_q / g_ratio;
                const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
                const int total_kv = base_pos + m + 1;
                const int total_steps = use_sparse ? (num_sparse_blocks * sparse_block_size) : total_kv;

                const sycl::half* q_vec = Q_h + static_cast<size_t>(m) * q_stride + h_q * D_C;
                sycl::half*       o_dst = O_h + static_cast<size_t>(m) * H_q * D_C + h_q * D_C;

                simd<float, D_C> q_reg(0.0f);
                #pragma unroll
                for (int d = 0; d < D_C; d += 16) {
                    q_reg.template select<16, 1>(d) = block_load<sycl::half, 16>(q_vec + d);
                }

                float m_stat = -1e30f;
                float l_stat = 0.0f;
                simd<float, D_C> o_acc(0.0f);

                for (int step = tid; step < total_steps; step += SPLIT_T) {
                    const int t = use_sparse
                        ? (sparse_blocks[step / sparse_block_size] * sparse_block_size + (step % sparse_block_size))
                        : step;
                    if (t < 0 || t >= total_kv) continue;
                    const size_t slot = (static_cast<size_t>(kv_layer_idx) * max_pages + (t / page_size)) * page_size + (t % page_size);
                    const size_t off  = (slot * H_kv + h_kv) * D_C;

                    simd<float, 16> dot_vec(0.0f);
                    float dot = 0.0f;
                    if (kqm == KVQuantMode::FP16) {
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 32) {
                            simd<float, 32> kv = block_load<sycl::half, 32>(k_fp16 + off + d);
                            dot_vec += q_reg.template select<16, 1>(d)      * kv.select<16, 1>(0);
                            dot_vec += q_reg.template select<16, 1>(d + 16) * kv.select<16, 1>(16);
                        }
                        dot = sycl::ext::intel::esimd::reduce<float>(dot_vec, std::plus<>{});
                    } else {
                        float ks = static_cast<float>(k_scale[slot * H_kv + h_kv]);
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 64) {
                            simd<int8_t, 64> kb = block_load<int8_t, 64>(k_i8 + off + d);
                            dot_vec += q_reg.template select<16, 1>(d)      * simd<float, 16>(kb.select<16, 1>(0));
                            dot_vec += q_reg.template select<16, 1>(d + 16) * simd<float, 16>(kb.select<16, 1>(16));
                            dot_vec += q_reg.template select<16, 1>(d + 32) * simd<float, 16>(kb.select<16, 1>(32));
                            dot_vec += q_reg.template select<16, 1>(d + 48) * simd<float, 16>(kb.select<16, 1>(48));
                        }
                        dot = sycl::ext::intel::esimd::reduce<float>(dot_vec, std::plus<>{}) * ks;
                    }

                    float score   = dot * inv_sq_d;
                    float m_new   = (score > m_stat) ? score : m_stat;
                    float exp_old = (m_stat > -1e29f) ? sycl::ext::intel::esimd::exp(simd<float, 1>(m_stat - m_new))[0] : 0.0f;
                    float exp_cur = sycl::ext::intel::esimd::exp(simd<float, 1>(score - m_new))[0];
                    l_stat = l_stat * exp_old + exp_cur;
                    m_stat = m_new;

                    if (kqm == KVQuantMode::FP16) {
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 32) {
                            simd<float, 32> vv = block_load<sycl::half, 32>(v_fp16 + off + d);
                            o_acc.template select<16, 1>(d)      = o_acc.template select<16, 1>(d)      * exp_old + vv.select<16, 1>(0)  * exp_cur;
                            o_acc.template select<16, 1>(d + 16) = o_acc.template select<16, 1>(d + 16) * exp_old + vv.select<16, 1>(16) * exp_cur;
                        }
                    } else if (kqm == KVQuantMode::K8V4) {
                        float vs = static_cast<float>(v_scale[slot * H_kv + h_kv]) * exp_cur;
                        const uint8_t* p4 = v_i4 + off / 2;
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 64) {
                            simd<uint8_t, 32> b32 = block_load<uint8_t, 32>(p4 + d / 2);
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                simd<uint8_t, 8> b = b32.select<8, 1>(sub * 8);
                                simd<float, 16> vv;
                                vv.select<8, 2>(0) = simd<float, 8>(simd<int32_t, 8>(b & 0x0F) - 8);
                                vv.select<8, 2>(1) = simd<float, 8>(simd<int32_t, 8>(b >> 4)   - 8);
                                o_acc.template select<16, 1>(d + sub * 16) = o_acc.template select<16, 1>(d + sub * 16) * exp_old + vv * vs;
                            }
                        }
                    } else {
                        float vs = static_cast<float>(v_scale[slot * H_kv + h_kv]) * exp_cur;
                        #pragma unroll
                        for (int d = 0; d < D_C; d += 64) {
                            simd<int8_t, 64> vb = block_load<int8_t, 64>(v_i8 + off + d);
                            o_acc.template select<16, 1>(d)      = o_acc.template select<16, 1>(d)      * exp_old + simd<float, 16>(vb.select<16, 1>(0))  * vs;
                            o_acc.template select<16, 1>(d + 16) = o_acc.template select<16, 1>(d + 16) * exp_old + simd<float, 16>(vb.select<16, 1>(16)) * vs;
                            o_acc.template select<16, 1>(d + 32) = o_acc.template select<16, 1>(d + 32) * exp_old + simd<float, 16>(vb.select<16, 1>(32)) * vs;
                            o_acc.template select<16, 1>(d + 48) = o_acc.template select<16, 1>(d + 48) * exp_old + simd<float, 16>(vb.select<16, 1>(48)) * vs;
                        }
                    }
                }

                slm_scatter<float, 1>(simd<uint32_t, 1>(SLM_M + tid * 4), simd<float, 1>(m_stat));
                slm_scatter<float, 1>(simd<uint32_t, 1>(SLM_L + tid * 4), simd<float, 1>(l_stat));
                #pragma unroll
                for (int d = 0; d < D_C; d += 16) {
                    slm_block_store<float, 16>(SLM_O + (tid * D_C + d) * 4, o_acc.template select<16, 1>(d));
                }
                barrier();

                simd<float, SPLIT_T> all_m  = slm_block_load<float, SPLIT_T>(SLM_M);
                simd<float, SPLIT_T> all_l  = slm_block_load<float, SPLIT_T>(SLM_L);
                float g_m = hmax<float>(all_m);
                simd<float, SPLIT_T> all_sc = sycl::ext::intel::esimd::exp(all_m - g_m);
                all_sc.merge(0.0f, all_l <= 0.0f);
                float g_l = sycl::ext::intel::esimd::reduce<float>(all_l * all_sc, std::plus<>{});
                float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

                constexpr int chunks = D_C / 16;
                for (int c = tid; c < chunks; c += SPLIT_T) {
                    simd<float, 16> acc(0.0f);
                    #pragma unroll
                    for (int s = 0; s < SPLIT_T; ++s) {
                        float sc = all_sc[s];
                        if (sc > 0.0f) {
                            acc += slm_block_load<float, 16>(SLM_O + (s * D_C + c * 16) * 4) * sc;
                        }
                    }
                    block_store<sycl::half, 16>(o_dst + c * 16, simd<sycl::half, 16>(acc * inv_l));
                }
            });
        };
        if (D == 64)       launch_esimd_gqa(std::integral_constant<int, 64>{});
        else if (D == 128) launch_esimd_gqa(std::integral_constant<int, 128>{});
        else               launch_esimd_gqa(std::integral_constant<int, 256>{});
        return;
    }

    // M > 1 Prefill: 1 thread per (token, query_head) with online FlashAttention softmax
    q.parallel_for(sycl::range<2>(M, H_q), [=](sycl::item<2> idx) {
        const int m        = idx.get_id(0);
        const int h_q      = idx.get_id(1);
        const int h_kv     = h_q / g_ratio;
        const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
        const int total_kv = base_pos + m + 1;

        const sycl::half* q_vec = Q_h + static_cast<size_t>(m) * q_stride + h_q * D;
        sycl::half*       o_dst = O_h + static_cast<size_t>(m) * H_q * D + h_q * D;

        float m_stat = -1e30f;
        float l_stat = 0.0f;
        float o_acc[256]; // supports head_dim up to 256 (Qwen4 QSA d=256)
        for (int d = 0; d < D; ++d) o_acc[d] = 0.0f;

        for (int t = 0; t < total_kv; ++t) {
            const size_t slot = (static_cast<size_t>(kv_layer_idx) * max_pages + (t / page_size)) * page_size + (t % page_size);
            const size_t off  = (slot * H_kv + h_kv) * D;

            float dot = 0.0f;
            if (kqm == KVQuantMode::FP16) {
                for (int d = 0; d < D; ++d) dot += static_cast<float>(q_vec[d]) * static_cast<float>(k_fp16[off + d]);
            } else {
                float ks = static_cast<float>(k_scale[slot * H_kv + h_kv]);
                for (int d = 0; d < D; ++d) dot += static_cast<float>(q_vec[d]) * (static_cast<float>(k_i8[off + d]) * ks);
            }

            float score   = dot * inv_sq_d;
            float m_new   = sycl::max(m_stat, score);
            float exp_old = sycl::exp(m_stat - m_new);
            float exp_cur = sycl::exp(score - m_new);
            l_stat = l_stat * exp_old + exp_cur;
            m_stat = m_new;

            if (kqm == KVQuantMode::FP16) {
                for (int d = 0; d < D; ++d) o_acc[d] = o_acc[d] * exp_old + exp_cur * static_cast<float>(v_fp16[off + d]);
            } else if (kqm == KVQuantMode::K8V4) {
                float vs = static_cast<float>(v_scale[slot * H_kv + h_kv]);
                const uint8_t* p4 = v_i4 + off / 2;
                for (int d = 0; d < D; d += 2) {
                    uint8_t b = p4[d / 2];
                    float v0 = static_cast<float>(static_cast<int>(b & 0x0F) - 8) * vs;
                    float v1 = static_cast<float>(static_cast<int>(b >> 4)   - 8) * vs;
                    o_acc[d]     = o_acc[d]     * exp_old + exp_cur * v0;
                    o_acc[d + 1] = o_acc[d + 1] * exp_old + exp_cur * v1;
                }
            } else {
                float vs = static_cast<float>(v_scale[slot * H_kv + h_kv]);
                for (int d = 0; d < D; ++d) o_acc[d] = o_acc[d] * exp_old + exp_cur * (static_cast<float>(v_i8[off + d]) * vs);
            }
        }

        float inv_l = (l_stat > 0.0f) ? (1.0f / l_stat) : 0.0f;
        for (int d = 0; d < D; ++d) o_dst[d] = static_cast<sycl::half>(o_acc[d] * inv_l);
    });
}

// ============================================================================
// 5. On-GPU MoE Router Top-K & Grouped MoE Decode (2 Launches/Layer, 0 Syncs)
// ============================================================================
void moe_router_topk(
    ExecContext& ctx,
    const half_t* Router_logits,
    int32_t* topk_ids,
    float*   topk_weights,
    int M, int num_experts, int k_top, bool norm_topk_prob,
    const half_t* x_norm,
    const half_t* shared_gate_inp,
    int H) {

    launch_qwen_moe_router_topk_b60(
        *ctx.queue,
        reinterpret_cast<const sycl::half*>(Router_logits),
        topk_ids, topk_weights, M, num_experts, k_top, norm_topk_prob,
        reinterpret_cast<const sycl::half*>(x_norm),
        reinterpret_cast<const sycl::half*>(shared_gate_inp), H);
}

void moe_router_gemv_topk(
    ExecContext& ctx,
    const half_t* X_norm,
    const PackedWeightMatrix& W_router,
    half_t* Router_logits_scratch,
    int32_t* topk_ids,
    float*   topk_weights,
    int M, int num_experts, int k_top, bool norm_topk_prob,
    const half_t* shared_gate_inp,
    int H) {

    linear_forward(ctx, X_norm, W_router, nullptr, Router_logits_scratch, M);
    moe_router_topk(ctx, Router_logits_scratch, topk_ids, topk_weights,
                    M, num_experts, k_top, norm_topk_prob,
                    shared_gate_inp ? X_norm : nullptr, shared_gate_inp, H);
}

void moe_grouped_decode_forward(
    ExecContext& ctx,
    const half_t* X_norm,
    const MoELayerDeviceTable& table,
    const int32_t* topk_ids,
    const float*   topk_weights,
    half_t*        Y_mid_scratch,
    half_t*        X_res_inout,
    int num_experts,
    int top_k,
    int H,
    int N_ff,
    bool add_residual) {

    sycl::queue& q = *ctx.queue;
    const auto* X_h   = reinterpret_cast<const sycl::half*>(X_norm);
    auto*       Mid_h = reinterpret_cast<sycl::half*>(Y_mid_scratch);
    auto*       Res_h = reinterpret_cast<sycl::half*>(X_res_inout);
    const auto* Res_in = add_residual ? Res_h : nullptr;

    // 1. Grouped Gate+Up+SwiGLU for all active experts (+ shared if bundled)
    if (table.group_size == 32) {
        launch_qwen_moe_swiglu_decode_b60<8, 32>(
            q, X_h, table.gu_data,
            reinterpret_cast<const sycl::half* const*>(table.gu_scales),
            reinterpret_cast<const sycl::half* const*>(table.gu_szps),
            topk_ids, Mid_h, num_experts, top_k, table.shared_bundled, N_ff, H,
            table.gu_hi);
    } else {
        launch_qwen_moe_swiglu_decode_b60<8, 128>(
            q, X_h, table.gu_data,
            reinterpret_cast<const sycl::half* const*>(table.gu_scales),
            reinterpret_cast<const sycl::half* const*>(table.gu_szps),
            topk_ids, Mid_h, num_experts, top_k, table.shared_bundled, N_ff, H,
            table.gu_hi);
    }

    // 2. Grouped Down-Proj + Weighted Sum + Residual Add
    if (table.down_format == QuantFormat::Q6_K_B60_VNNI2) {
        launch_qwen_moe_down_reduce_q6k_b60<8>(
            q, Mid_h, table.dn_data, table.dn_hi,
            reinterpret_cast<const sycl::half* const*>(table.dn_scales),
            topk_ids, topk_weights, Res_in, Res_h,
            num_experts, top_k, table.shared_bundled, table.shared_gated, H, N_ff);
    } else if (table.group_size == 32) {
        // For N_ff <= 512 (16 groups of 32), SK=4 gives 4 groups/thread (2x less SLM barrier overhead than SK=8)
        if (N_ff <= 512) {
            launch_qwen_moe_down_reduce_w4_b60<4, 32>(
                q, Mid_h, table.dn_data,
                reinterpret_cast<const sycl::half* const*>(table.dn_scales),
                reinterpret_cast<const sycl::half* const*>(table.dn_szps),
                topk_ids, topk_weights, Res_in, Res_h,
                num_experts, top_k, table.shared_bundled, table.shared_gated, H, N_ff,
                table.dn_hi);
        } else {
            launch_qwen_moe_down_reduce_w4_b60<8, 32>(
                q, Mid_h, table.dn_data,
                reinterpret_cast<const sycl::half* const*>(table.dn_scales),
                reinterpret_cast<const sycl::half* const*>(table.dn_szps),
                topk_ids, topk_weights, Res_in, Res_h,
                num_experts, top_k, table.shared_bundled, table.shared_gated, H, N_ff,
                table.dn_hi);
        }
    } else {
        launch_qwen_moe_down_reduce_w4_b60<8, 128>(
            q, Mid_h, table.dn_data,
            reinterpret_cast<const sycl::half* const*>(table.dn_scales),
            reinterpret_cast<const sycl::half* const*>(table.dn_szps),
            topk_ids, topk_weights, Res_in, Res_h,
            num_experts, top_k, table.shared_bundled, table.shared_gated, H, N_ff,
            table.dn_hi);
    }
}

void moe_grouped_batched_forward(
    ExecContext& ctx,
    const half_t* X_norm,
    const MoELayerDeviceTable& table,
    const int32_t* topk_ids,
    const float*   topk_weights,
    const MoEBatchedScratch& scratch,
    half_t*        X_res_inout,
    int M,
    int num_experts,
    int top_k,
    int H,
    int N_ff,
    bool add_residual,
    half_t* hc_R_inout,
    const half_t* hc_inject,
    int hc_count,
    int hc_inj_stride,
    half_t* tap_out,
    int tap_row_stride) {

    if (M <= 1 || num_experts > 1024 || !scratch.expert_counts || !scratch.inter_buf || !scratch.pair_out) {
        const int w_stride = table.shared_gated ? (top_k + 1) : top_k;
        for (int m = 0; m < M; ++m) {
            moe_grouped_decode_forward(
                ctx,
                X_norm + static_cast<size_t>(m) * H,
                table,
                topk_ids + static_cast<size_t>(m) * top_k,
                topk_weights + static_cast<size_t>(m) * w_stride,
                scratch.inter_buf,
                X_res_inout + static_cast<size_t>(m) * H,
                num_experts, top_k, H, N_ff, add_residual);
        }
        return;
    }

    sycl::queue& q = *ctx.queue;
    const auto* X_h     = reinterpret_cast<const sycl::half*>(X_norm);
    auto*       Inter_h = reinterpret_cast<sycl::half*>(scratch.inter_buf);
    auto*       Pair_h  = reinterpret_cast<sycl::half*>(scratch.pair_out);
    auto*       Res_h   = reinterpret_cast<sycl::half*>(X_res_inout);

    // 1. On-device SLM histogram, prefix sum, active-expert compaction, and pair bucketing
    launch_moe_bucket_tokens_b60(
        q, topk_ids,
        scratch.expert_counts, scratch.expert_offsets,
        scratch.active_experts, scratch.num_active_experts,
        scratch.sorted_pair_idx,
        M * top_k, num_experts);

    // For large prefill chunks (M > 8), unbundle the shared expert from the routed grouped
    // kernels to eliminate the 32x serial straggler (shared expert has ALL M tokens vs ~8/routed).
    // At M <= 8 (MTP verify), keep it bundled so it overlaps with routed experts across all 160 XVEs.
    const bool split_shared_prefill = (M > 8 && table.shared_bundled &&
                                       table.sh_gu_data != nullptr && table.sh_dn_data != nullptr &&
                                       table.gu_format == QuantFormat::W4_B60_SWIGLU_VNNI2_G32 &&
                                       table.group_size == 32);
    const bool grouped_shared = table.shared_bundled && !split_shared_prefill;

    // 2. 256-GRF XMX DPAS grouped Gate+Up+SwiGLU (+ virtual shared expert if small M)
    if (table.group_size == 32) {
        launch_moe_grouped_swiglu_b60<32>(
            q, X_h,
            table.gu_data,
            reinterpret_cast<const sycl::half* const*>(table.gu_scales),
            reinterpret_cast<const sycl::half* const*>(table.gu_szps),
            scratch.expert_counts, scratch.expert_offsets,
            scratch.active_experts, scratch.num_active_experts,
            scratch.sorted_pair_idx, Inter_h,
            M, num_experts, top_k, grouped_shared, H, N_ff,
            table.gu_hi);
    } else {
        launch_moe_grouped_swiglu_b60<128>(
            q, X_h,
            table.gu_data,
            reinterpret_cast<const sycl::half* const*>(table.gu_scales),
            reinterpret_cast<const sycl::half* const*>(table.gu_szps),
            scratch.expert_counts, scratch.expert_offsets,
            scratch.active_experts, scratch.num_active_experts,
            scratch.sorted_pair_idx, Inter_h,
            M, num_experts, top_k, grouped_shared, H, N_ff,
            table.gu_hi);
    }

    // 3. 256-GRF XMX DPAS grouped Down-Projection (+ virtual shared expert if small M)
    if (table.down_format == QuantFormat::Q6_K_B60_VNNI2) {
        launch_moe_grouped_down_q6k_b60(
            q, Inter_h,
            table.dn_data, table.dn_hi,
            reinterpret_cast<const sycl::half* const*>(table.dn_scales),
            scratch.expert_counts, scratch.expert_offsets,
            scratch.active_experts, scratch.num_active_experts,
            scratch.sorted_pair_idx, Pair_h,
            M, num_experts, top_k, grouped_shared, H, N_ff);
    } else if (table.group_size == 32) {
        launch_moe_grouped_down_w4_b60<32>(
            q, Inter_h,
            table.dn_data,
            reinterpret_cast<const sycl::half* const*>(table.dn_scales),
            reinterpret_cast<const sycl::half* const*>(table.dn_szps),
            scratch.expert_counts, scratch.expert_offsets,
            scratch.active_experts, scratch.num_active_experts,
            scratch.sorted_pair_idx, Pair_h,
            M, num_experts, top_k, grouped_shared, H, N_ff,
            table.dn_hi);
    } else {
        launch_moe_grouped_down_w4_b60<128>(
            q, Inter_h,
            table.dn_data,
            reinterpret_cast<const sycl::half* const*>(table.dn_scales),
            reinterpret_cast<const sycl::half* const*>(table.dn_szps),
            scratch.expert_counts, scratch.expert_offsets,
            scratch.active_experts, scratch.num_active_experts,
            scratch.sorted_pair_idx, Pair_h,
            M, num_experts, top_k, grouped_shared, H, N_ff,
            table.dn_hi);
    }

    if (split_shared_prefill) {
        const size_t total_pairs = static_cast<size_t>(M) * top_k;
        sycl::half* sh_inter = Inter_h + total_pairs * N_ff;
        sycl::half* sh_out   = Pair_h  + total_pairs * H;
        launch_qwen_w4a16_fused_swiglu_gemm_b60<32>(
            q, X_h,
            table.sh_gu_data,
            reinterpret_cast<const sycl::half*>(table.sh_gu_scales),
            reinterpret_cast<const sycl::half*>(table.sh_gu_szps),
            sh_inter, M, N_ff, H,
            table.sh_gu_hi);
        if (table.down_format == QuantFormat::Q6_K_B60_VNNI2) {
            launch_qwen_q6k_gemm_b60(
                q, sh_inter,
                table.sh_dn_data, table.sh_dn_hi,
                reinterpret_cast<const sycl::half*>(table.sh_dn_scales),
                nullptr, nullptr, sh_out, M, H, N_ff);
        } else {
            launch_qwen_w4a16_gemm_b60<32>(
                q, sh_inter,
                table.sh_dn_data,
                reinterpret_cast<const sycl::half*>(table.sh_dn_scales),
                reinterpret_cast<const sycl::half*>(table.sh_dn_szps),
                nullptr, nullptr, sh_out, M, H, N_ff,
                table.sh_dn_hi);
        }
    }

    // 4. Deterministic coalesced weighted K-way reduction + optional residual add or fused HC write
    launch_moe_reduce_pairs_b60(
        q, Pair_h, topk_weights, Res_h,
        M, top_k, table.shared_bundled, table.shared_gated, H, add_residual,
        reinterpret_cast<sycl::half*>(hc_R_inout),
        reinterpret_cast<const sycl::half*>(hc_inject),
        hc_count, hc_inj_stride,
        reinterpret_cast<sycl::half*>(tap_out), tap_row_stride);
}

void linear_hc_write_forward(
    ExecContext& ctx,
    const half_t* A,
    const PackedWeightMatrix& W,
    half_t* tmp_out,
    half_t* R_inout,
    const half_t* inject,
    int M, int H, int hc, int inj_stride) {
    if (M >= 2 && M <= 8 && W.format == QuantFormat::Q8_0_B60_VNNI2 &&
        W.N == H && W.K >= 256 && (W.N % 16 == 0) && (W.K % 32 == 0)) {
        launch_qwen_q8_0_gemm_b60(
            *ctx.queue,
            reinterpret_cast<const sycl::half*>(A),
            reinterpret_cast<const int8_t*>(W.data),
            reinterpret_cast<const sycl::half*>(W.scales),
            reinterpret_cast<const sycl::half*>(W.bias),
            nullptr,
            reinterpret_cast<sycl::half*>(tmp_out),
            M, W.N, W.K,
            reinterpret_cast<sycl::half*>(R_inout),
            reinterpret_cast<const sycl::half*>(inject),
            hc, inj_stride);
        return;
    }
    linear_forward(ctx, A, W, nullptr, tmp_out, M);
    qwen4_hc_write(ctx, R_inout, tmp_out, inject, M, H, hc, inj_stride);
}

// ============================================================================
// 6. On-GPU Embedding Lookup & QKV Row Packing
// ============================================================================
void embedding_lookup(
    ExecContext& ctx,
    const PackedWeightMatrix& embd,
    const int32_t* token_ids,
    int M,
    half_t* out_hidden) {

    sycl::queue& q = *ctx.queue;
    auto* out_h = reinterpret_cast<sycl::half*>(out_hidden);
    const int H = embd.orig_K;
    const int orig_N = embd.orig_N;
    const int K = embd.K;
    const int G = embd.group_size;
    const QuantFormat fmt = embd.format;
    const uint8_t* data    = embd.data;
    const uint8_t* data_hi = embd.data_hi;
    const auto* scales     = reinterpret_cast<const sycl::half*>(embd.scales);
    const auto* szps       = reinterpret_cast<const sycl::half*>(embd.szps);

    q.parallel_for(sycl::range<2>(M, H), [=](sycl::item<2> idx) {
        const int m   = idx.get_id(0);
        const int k   = idx.get_id(1);
        const int tok = sycl::clamp(token_ids[m], 0, orig_N - 1);
        sycl::half& dst = out_h[static_cast<size_t>(m) * H + k];

        if (fmt == QuantFormat::F16) {
            const auto* src = reinterpret_cast<const sycl::half*>(data);
            dst = src[static_cast<size_t>(tok) * H + k];
        } else if (fmt == QuantFormat::Q8_0_B60_VNNI2) {
            const int nt = tok / 16, lane = tok % 16;
            const int k_tiles = K / 16, g_tiles = K / 32;
            const int kt = k / 16, k_in = k % 16, g = k / 32;
            float sc = static_cast<float>(scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane]);
            int8_t w = reinterpret_cast<const int8_t*>(data)[(static_cast<size_t>(nt) * k_tiles + kt) * 256 + k_in * 16 + lane];
            dst = static_cast<sycl::half>(static_cast<float>(w) * sc);
        } else if (fmt == QuantFormat::Q6_K_B60_VNNI2) {
            const int nt = tok / 16, lane = tok % 16;
            const int k_tiles = K / 16, kt = k / 16, k_in = k % 16;
            float sc = static_cast<float>(scales[(static_cast<size_t>(nt) * k_tiles + kt) * 16 + lane]);
            uint8_t lo = data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + (k_in / 2) * 16 + lane];
            uint8_t hi = data_hi[(static_cast<size_t>(nt) * k_tiles + kt) * 64 + (k_in / 4) * 16 + lane];
            uint8_t l4 = (k_in & 1) ? (lo >> 4) : (lo & 0x0F);
            uint8_t h2 = (hi >> (2 * (k_in & 3))) & 0x03;
            int w = static_cast<int>(l4 | (h2 << 4)) - 32;
            dst = static_cast<sycl::half>(static_cast<float>(w) * sc);
        } else {
            const int nt = tok / 16, lane = tok % 16;
            const int k_tiles = K / 16, g_tiles = K / G;
            const int kt = k / 16, k_in = k % 16, g = k / G;
            float sc, szp;
            if (data_hi != nullptr && G == 32) {
                const int sb_tiles = K / 256;
                const int sb = g >> 3;
                float d    = static_cast<float>(scales[(static_cast<size_t>(nt) * sb_tiles + sb) * 16 + lane]);
                float dmin = static_cast<float>(szps[(static_cast<size_t>(nt) * sb_tiles + sb) * 16 + lane]);
                const uint8_t* mp = data_hi + (static_cast<size_t>(nt) * g_tiles + g) * 32;
                sc  = d    * static_cast<float>(mp[lane]);
                szp = dmin * static_cast<float>(mp[16 + lane]);
            } else {
                sc  = static_cast<float>(scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane]);
                szp = static_cast<float>(szps[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane]);
            }
            uint8_t b = data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + (k_in / 2) * 16 + lane];
            uint8_t w = (k_in & 1) ? (b >> 4) : (b & 0x0F);
            dst = static_cast<sycl::half>(static_cast<float>(w) * sc + szp);
        }
    });
}

void pack_qkv_rows(
    ExecContext& ctx,
    const half_t* Q_in, const half_t* K_in, const half_t* V_in,
    half_t* QKV_out,
    int M, int q_dim, int kv_dim) {

    sycl::queue& q = *ctx.queue;
    const int qkv_d = q_dim + 2 * kv_dim;
    const auto* q_h = reinterpret_cast<const sycl::half*>(Q_in);
    const auto* k_h = reinterpret_cast<const sycl::half*>(K_in);
    const auto* v_h = reinterpret_cast<const sycl::half*>(V_in);
    auto* dst_h     = reinterpret_cast<sycl::half*>(QKV_out);

    q.parallel_for(sycl::range<2>(M, qkv_d), [=](sycl::item<2> idx) {
        int m = idx.get_id(0);
        int c = idx.get_id(1);
        sycl::half val;
        if (c < q_dim)             val = q_h[static_cast<size_t>(m) * q_dim + c];
        else if (c < q_dim + kv_dim) val = k_h[static_cast<size_t>(m) * kv_dim + (c - q_dim)];
        else                       val = v_h[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)];
        dst_h[static_cast<size_t>(m) * qkv_d + c] = val;
    });
}

// ============================================================================
// 7. Single-Pass Register-Resident Qwen4 GDN Decode & Multi-Token Prefill
// Specialized for head_dim == 128: single GDDR6 read + single store of s_row
// (33% less GDDR6 traffic on 30 of 40 layers) + decay-first S_decayed = alpha*S.
// ============================================================================
void qwen4_gdn_decode_step(
    ExecContext& ctx,
    const half_t* q_in,
    const half_t* k_in,
    const half_t* v_in,
    const float*  alpha_decay,
    const float*  beta_update,
    const half_t* z_out_gate,
    float* state_s,
    half_t* o_out,
    int num_v_heads, int head_dim) {

    sycl::queue& q = *ctx.queue;
    const auto* q_h = reinterpret_cast<const sycl::half*>(q_in);
    const auto* k_h = reinterpret_cast<const sycl::half*>(k_in);
    const auto* v_h = reinterpret_cast<const sycl::half*>(v_in);
    const auto* z_h = reinterpret_cast<const sycl::half*>(z_out_gate);
    auto*       o_h = reinterpret_cast<sycl::half*>(o_out);

    sycl::nd_range<1> range(num_v_heads * 16, 16);

    if (head_dim == 128) {
        q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            constexpr int D = 128;
            constexpr int ROWS = D / 16; // 8 rows per thread
            const int h      = item.get_group(0);
            const int tid    = item.get_local_id(0);
            const float alpha = alpha_decay[h];
            const float beta  = beta_update[h];

            float* S_head = state_s + static_cast<size_t>(h) * D * D;
            const sycl::half* qv = q_h + h * D;
            const sycl::half* kv = k_h + h * D;
            const sycl::half* vv = v_h + h * D;
            const sycl::half* zv = z_h + h * D;
            sycl::half*       ov = o_h + h * D;

            // Preload k and q ONCE per thread (4 GRFs each)
            simd<float, D> k_vec, q_vec;
            #pragma unroll
            for (int c = 0; c < D; c += 16) {
                k_vec.select<16, 1>(c) = block_load<sycl::half, 16>(kv + c);
                q_vec.select<16, 1>(c) = block_load<sycl::half, 16>(qv + c);
            }

            const int r_base = tid * ROWS;
            simd<float, ROWS> v_rows = block_load<sycl::half, ROWS>(vv + r_base);
            simd<float, ROWS> z_rows = block_load<sycl::half, ROWS>(zv + r_base);
            simd<float, ROWS> out_rows;

            #pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) {
                float* s_row = S_head + (r_base + rr) * D;

                // 1. Single GDDR6 read into 8 GRFs
                simd<float, D> sv;
                #pragma unroll
                for (int c = 0; c < D; c += 16) {
                    sv.select<16, 1>(c) = block_load<float, 16>(s_row + c);
                }

                // 2. Decay-first delta rule: S_decayed = alpha * S_{t-1}
                sv *= alpha;
                float sk    = sycl::ext::intel::esimd::reduce<float>(sv * k_vec, std::plus<>{});
                float delta = beta * (v_rows[rr] - sk);

                // 3. In-register update, single GDDR6 store, and output dot product
                sv += delta * k_vec;
                #pragma unroll
                for (int c = 0; c < D; c += 16) {
                    block_store<float, 16>(s_row + c, sv.select<16, 1>(c));
                }
                out_rows[rr] = sycl::ext::intel::esimd::reduce<float>(sv * q_vec, std::plus<>{});
            }

            // 4. Vectorized output gate + single block_store
            simd<float, ROWS> sig_z = 1.0f / (1.0f + exp(-z_rows));
            block_store<sycl::half, ROWS>(ov + r_base, simd<sycl::half, ROWS>(out_rows * sig_z));
        });
        return;
    }

    // Generic head_dim fallback (also decay-first)
    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int h   = item.get_group(0);
        const int tid = item.get_local_id(0);
        const int rows_per_thr = head_dim / 16;
        const float alpha = alpha_decay[h];
        const float beta  = beta_update[h];

        float* S_head = state_s + static_cast<size_t>(h) * head_dim * head_dim;
        const sycl::half* qv = q_h + h * head_dim;
        const sycl::half* kv = k_h + h * head_dim;
        const sycl::half* vv = v_h + h * head_dim;
        const sycl::half* zv = z_h + h * head_dim;
        sycl::half*       ov = o_h + h * head_dim;

        for (int rr = 0; rr < rows_per_thr; ++rr) {
            int r = tid * rows_per_thr + rr;
            float* s_row = S_head + r * head_dim;
            float sk = 0.0f;
            for (int c = 0; c < head_dim; c += 16) {
                simd<float, 16> sv = block_load<float, 16>(s_row + c) * alpha;
                simd<float, 16> k_chunk = block_load<sycl::half, 16>(kv + c);
                sk += sycl::ext::intel::esimd::reduce<float>(sv * k_chunk, std::plus<>{});
            }
            float delta = beta * (static_cast<float>(vv[r]) - sk);
            float out_r = 0.0f;
            for (int c = 0; c < head_dim; c += 16) {
                simd<float, 16> sv = block_load<float, 16>(s_row + c) * alpha;
                simd<float, 16> k_chunk = block_load<sycl::half, 16>(kv + c);
                simd<float, 16> q_chunk = block_load<sycl::half, 16>(qv + c);
                sv += delta * k_chunk;
                block_store<float, 16>(s_row + c, sv);
                out_r += sycl::ext::intel::esimd::reduce<float>(sv * q_chunk, std::plus<>{});
            }
            float sig_z = 1.0f / (1.0f + sycl::exp(-static_cast<float>(zv[r])));
            ov[r] = static_cast<sycl::half>(out_r * sig_z);
        }
    });
}

// Multi-token GDN prefill kernel: holds S_row in registers across all M tokens
// in the chunk, reading S once at chunk start and writing S once at chunk end!
// When src_slots/dst_slots != nullptr, reads/writes per-token speculative ring slots.
void qwen4_gdn_prefill_chunk(
    ExecContext& ctx,
    const half_t* qkv_in,
    int qkv_stride,
    const float*  alpha_decay,
    const float*  beta_update,
    float* state_s,
    half_t* o_out,
    int out_stride,
    int M, int num_v_heads, int head_dim,
    const uint32_t* src_slots,
    const uint32_t* dst_slots,
    size_t state_slot_stride) {

    sycl::queue& q = *ctx.queue;
    const auto* qkv_h = reinterpret_cast<const sycl::half*>(qkv_in);
    auto*       o_h   = reinterpret_cast<sycl::half*>(o_out);
    const size_t s_stride = state_slot_stride ? state_slot_stride : (static_cast<size_t>(num_v_heads) * head_dim * head_dim);
    const bool use_slots = (src_slots != nullptr && dst_slots != nullptr);

    // 1 thread per (head, row): holds s_row[0..D-1] in registers across tokens
    q.parallel_for(sycl::range<2>(num_v_heads, head_dim), [=](sycl::item<2> idx) {
        const int h = idx.get_id(0);
        const int r = idx.get_id(1);
        const float alpha = alpha_decay[h];
        const float beta  = beta_update[h];
        const size_t row_off = (static_cast<size_t>(h) * head_dim + r) * head_dim;

        float sv[128];
        if (!use_slots) {
            float* s_row = state_s + row_off;
            for (int c = 0; c < head_dim; ++c) sv[c] = s_row[c];
        }

        for (int m = 0; m < M; ++m) {
            if (use_slots && (m == 0 || src_slots[m] != dst_slots[m - 1])) {
                const float* src_row = state_s + static_cast<size_t>(src_slots[m]) * s_stride + row_off;
                for (int c = 0; c < head_dim; ++c) sv[c] = src_row[c];
            }
            const sycl::half* tok = qkv_h + static_cast<size_t>(m) * qkv_stride + h * head_dim;
            float sk = 0.0f;
            for (int c = 0; c < head_dim; ++c) {
                sv[c] *= alpha;
                sk += sv[c] * static_cast<float>(tok[c]);
            }
            float delta = beta * (static_cast<float>(tok[r]) - sk);
            float out_r = 0.0f;
            for (int c = 0; c < head_dim; ++c) {
                float kc = static_cast<float>(tok[c]);
                sv[c] += delta * kc;
                out_r += sv[c] * kc;
            }
            float sig_z = 1.0f / (1.0f + sycl::exp(-static_cast<float>(tok[r])));
            o_h[static_cast<size_t>(m) * out_stride + h * head_dim + r] = static_cast<sycl::half>(out_r * sig_z);

            if (use_slots) {
                float* dst_row = state_s + static_cast<size_t>(dst_slots[m]) * s_stride + row_off;
                for (int c = 0; c < head_dim; ++c) dst_row[c] = sv[c];
            }
        }

        if (!use_slots) {
            float* s_row = state_s + row_off;
            for (int c = 0; c < head_dim; ++c) s_row[c] = sv[c];
        }
    });
}

void qwen4_fused_hyperconn_rmsnorm(
    ExecContext& ctx,
    const fp8_e4m3fn_t* H_branches,
    const float* alpha_weights,
    const half_t* norm_weight,
    half_t* x_norm_out,
    int M, int H, float eps) {

    sycl::queue& q = *ctx.queue;
    const auto* nw_h = reinterpret_cast<const sycl::half*>(norm_weight);
    auto* out_h      = reinterpret_cast<sycl::half*>(x_norm_out);

    q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> idx) {
        int m = idx.get_id(0);
        float sum_sq = 0.0f;
        for (int k = 0; k < H; ++k) {
            float v = 0.0f;
            for (int b = 0; b < 4; ++b) {
                v += alpha_weights[b] * H_branches[(static_cast<size_t>(m) * 4 + b) * H + k].to_float();
            }
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(H) + eps);
        for (int k = 0; k < H; ++k) {
            float v = 0.0f;
            for (int b = 0; b < 4; ++b) {
                v += alpha_weights[b] * H_branches[(static_cast<size_t>(m) * 4 + b) * H + k].to_float();
            }
            float w = 1.0f + (nw_h ? static_cast<float>(nw_h[k]) : 0.0f);
            out_h[static_cast<size_t>(m) * H + k] = static_cast<sycl::half>(v * inv_rms * w);
        }
    });
}

void qwen4_qsa_build_block_summaries(
    ExecContext& ctx,
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int num_blocks,
    int block_size,
    const QwenModelConfig& cfg,
    int8_t* idx_k_blocks,
    half_t* idx_k_scales) {

    sycl::queue& q = *ctx.queue;
    const int D = cfg.head_dim;
    const int dim_sum = (D < 128) ? D : 128;
    const int H_kv = cfg.num_kv_heads;
    const int page_size = kv_cache.page_size;
    const int max_pages = kv_cache.max_pages;
    const KVQuantMode kqm = kv_cache.mode;
    const auto* k_fp16  = reinterpret_cast<const sycl::half*>(kv_cache.k_fp16);
    const auto* k_i8    = kv_cache.k_i8;
    const auto* k_scale = reinterpret_cast<const sycl::half*>(kv_cache.k_scale);
    auto* sc_out = reinterpret_cast<sycl::half*>(idx_k_scales);

    q.parallel_for(sycl::range<1>(static_cast<size_t>(num_blocks)), [=](sycl::item<1> idx) {
        const int b = static_cast<int>(idx.get_id(0));
        float avg[128];
        for (int d = 0; d < 128; ++d) avg[d] = 0.0f;
        int cnt = 0;
        for (int sub = 0; sub < block_size; ++sub) {
            const int t = b * block_size + sub;
            const size_t slot = (static_cast<size_t>(kv_layer_idx) * max_pages + (t / page_size)) * page_size + (t % page_size);
            for (int h = 0; h < H_kv; ++h) {
                const size_t off = (slot * H_kv + h) * D;
                if (kqm == KVQuantMode::FP16) {
                    for (int d = 0; d < dim_sum; ++d) avg[d] += static_cast<float>(k_fp16[off + d]);
                } else {
                    float ks = static_cast<float>(k_scale[slot * H_kv + h]);
                    for (int d = 0; d < dim_sum; ++d) avg[d] += static_cast<float>(k_i8[off + d]) * ks;
                }
                ++cnt;
            }
        }
        float inv_c = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 1.0f;
        float amax = 0.0f;
        for (int d = 0; d < 128; ++d) {
            avg[d] *= inv_c;
            float a = sycl::fabs(avg[d]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        sc_out[b] = static_cast<sycl::half>(sc);
        for (int d = 0; d < 128; ++d) {
            int qi = static_cast<int>(sycl::round(avg[d] * inv_sc));
            qi = sycl::clamp(qi, -127, 127);
            idx_k_blocks[static_cast<size_t>(b) * 128 + d] = static_cast<int8_t>(qi);
        }
    });
}

void qwen4_qsa_indexer_topk(
    ExecContext& ctx,
    const half_t* idx_q,
    const int8_t* idx_k_blocks,
    const half_t* idx_k_scales,
    int num_blocks,
    int top_k_blocks,
    int32_t* selected_blocks) {

    sycl::queue& q = *ctx.queue;
    const auto* q_h  = reinterpret_cast<const sycl::half*>(idx_q);
    const auto* sc_h = reinterpret_cast<const sycl::half*>(idx_k_scales);
    const int k_sel  = std::min(num_blocks, top_k_blocks);

    float* scores = sycl::malloc_device<float>(num_blocks, q);
    q.parallel_for(sycl::range<1>(num_blocks), [=](sycl::item<1> idx) {
        int b = idx.get_id(0);
        const int8_t* kb = idx_k_blocks + static_cast<size_t>(b) * 128;
        float sc = static_cast<float>(sc_h[b]);
        float best = -1e30f;
        for (int h = 0; h < 4; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) dot += static_cast<float>(q_h[h * 128 + d]) * static_cast<float>(kb[d]);
            best = sycl::max(best, dot * sc);
        }
        scores[b] = best;
    });
    q.single_task([=]() {
        for (int k = 0; k < k_sel; ++k) {
            float best_v = -1e30f;
            int best_b = 0;
            for (int b = 0; b < num_blocks; ++b) {
                bool picked = false;
                for (int p = 0; p < k; ++p) if (selected_blocks[p] == b) { picked = true; break; }
                if (!picked && scores[b] > best_v) { best_v = scores[b]; best_b = b; }
            }
            selected_blocks[k] = best_b;
        }
    }).wait();
    sycl::free(scores, q);
}

// ============================================================================
// 14. Qwen4 Hyper-Connections (4-branch GR) Primitives — ESIMD Vectorized
// ============================================================================
void qwen4_hc_broadcast(
    ExecContext& ctx,
    const half_t* x_embd,
    half_t* R_out,
    int M, int H, int hc) {
    sycl::queue& q = *ctx.queue;
    const auto* x_h = reinterpret_cast<const sycl::half*>(x_embd);
    auto*       r_h = reinterpret_cast<sycl::half*>(R_out);
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(M * hc, chunks), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        int mc = idx.get_id(0);
        int c  = idx.get_id(1);
        int m  = mc / hc;
        simd<sycl::half, 16> v = block_load<sycl::half, 16>(x_h + static_cast<size_t>(m) * H + c * 16);
        block_store<sycl::half, 16>(r_h + static_cast<size_t>(mc) * H + c * 16, v);
    });
}

void qwen4_hc_stream_rmsnorm(
    ExecContext& ctx,
    const half_t* R_in,
    const half_t* w_norm,
    half_t* xn_out,
    int M, int H, int hc, float eps) {
    sycl::queue& q = *ctx.queue;
    const auto* r_h = reinterpret_cast<const sycl::half*>(R_in);
    const auto* w_h = reinterpret_cast<const sycl::half*>(w_norm);
    auto*       o_h = reinterpret_cast<sycl::half*>(xn_out);
    constexpr int WG_THREADS = 16;
    const int chunks = H / 16;
    sycl::nd_range<2> ndr({static_cast<size_t>(M * hc), static_cast<size_t>(WG_THREADS)}, {1, WG_THREADS});
    q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        slm_init<256>();
        const int mc  = item.get_group(0);
        const int tid = item.get_local_id(1);
        const int c   = mc % hc;
        const sycl::half* src = r_h + static_cast<size_t>(mc) * H;
        const sycl::half* w   = w_h + static_cast<size_t>(c) * H;
        sycl::half*       dst = o_h + static_cast<size_t>(mc) * H;

        simd<float, 16> acc(0.0f);
        for (int k = tid; k < chunks; k += WG_THREADS) {
            simd<float, 16> xv = block_load<sycl::half, 16>(src + k * 16);
            acc += xv * xv;
        }
        float local_sq = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
        slm_scatter<float, 1>(simd<uint32_t, 1>(tid * sizeof(float)), simd<float, 1>(local_sq));
        barrier();

        simd<float, WG_THREADS> all_sq = slm_block_load<float, WG_THREADS>(0);
        float total_sq = sycl::ext::intel::esimd::reduce<float>(all_sq, std::plus<>{});
        float inv_rms  = 1.0f / sycl::sqrt(total_sq / static_cast<float>(H) + eps);

        for (int k = tid; k < chunks; k += WG_THREADS) {
            simd<float, 16> xv = block_load<sycl::half, 16>(src + k * 16);
            simd<float, 16> wv = block_load<sycl::half, 16>(w + k * 16);
            block_store<sycl::half, 16>(dst + k * 16, simd<sycl::half, 16>(xv * inv_rms * wv));
        }
    });
}

void qwen4_hc_silu_div(
    ExecContext& ctx,
    half_t* lo_inout,
    int M, int hc_lr, int hc) {
    sycl::queue& q = *ctx.queue;
    auto* lo_h = reinterpret_cast<sycl::half*>(lo_inout);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const size_t chunks = (static_cast<size_t>(M) * hc_lr) / 16;
    q.parallel_for(sycl::range<1>(chunks), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
        size_t off = idx.get_id(0) * 16;
        simd<float, 16> x = simd<float, 16>(block_load<sycl::half, 16>(lo_h + off)) * inv_hc;
        simd<float, 16> y = x / (1.0f + sycl::ext::intel::esimd::exp(-x));
        block_store<sycl::half, 16>(lo_h + off, simd<sycl::half, 16>(y));
    });
}

void qwen4_hc_mix(
    ExecContext& ctx,
    const half_t* xn,
    const half_t* gate_up,
    half_t* mixed_out,
    int M, int H, int hc) {
    sycl::queue& q = *ctx.queue;
    const auto* xn_h = reinterpret_cast<const sycl::half*>(xn);
    const auto* g_h  = reinterpret_cast<const sycl::half*>(gate_up);
    auto*       o_h  = reinterpret_cast<sycl::half*>(mixed_out);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(M, chunks), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        int m = idx.get_id(0);
        int k = idx.get_id(1);
        simd<float, 16> sum(0.0f);
        for (int c = 0; c < hc; ++c) {
            size_t off = (static_cast<size_t>(m) * hc + c) * H + k * 16;
            simd<float, 16> xv = block_load<sycl::half, 16>(xn_h + off);
            simd<float, 16> gv = block_load<sycl::half, 16>(g_h + off);
            simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-gv));
            sum += xv * sig;
        }
        block_store<sycl::half, 16>(o_h + static_cast<size_t>(m) * H + k * 16, simd<sycl::half, 16>(sum * inv_hc));
    });
}

void qwen4_mtp_eh_concat(
    ExecContext& ctx,
    const half_t* embd_norm,
    const half_t* h_norm,
    half_t*       eh_out,
    int H, int hc) {
    sycl::queue& q = *ctx.queue;
    const auto* e_h = reinterpret_cast<const sycl::half*>(embd_norm);
    const auto* h_h = reinterpret_cast<const sycl::half*>(h_norm);
    auto*       o_h = reinterpret_cast<sycl::half*>(eh_out);
    q.parallel_for(sycl::range<2>(hc, 2 * H), [=](sycl::item<2> idx) {
        const int s = static_cast<int>(idx.get_id(0));
        const int k = static_cast<int>(idx.get_id(1));
        o_h[static_cast<size_t>(s) * 2 * H + k] = (k < H) ? e_h[k] : h_h[static_cast<size_t>(s) * H + (k - H)];
    });
}

void copy_half_device(
    ExecContext& ctx,
    half_t*       dst,
    const half_t* src,
    size_t        count) {
    if (count == 0 || dst == src) return;
    sycl::queue& q = *ctx.queue;
    auto*       d_h = reinterpret_cast<sycl::half*>(dst);
    const auto* s_h = reinterpret_cast<const sycl::half*>(src);
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
        d_h[i] = s_h[i];
    });
}

void qwen4_hc_write(
    ExecContext& ctx,
    half_t* R_inout,
    const half_t* block_out,
    const half_t* inject,
    int M, int H, int hc, int inj_stride) {
    sycl::queue& q = *ctx.queue;
    auto*       r_h   = reinterpret_cast<sycl::half*>(R_inout);
    const auto* bo_h  = reinterpret_cast<const sycl::half*>(block_out);
    const auto* inj_h = reinterpret_cast<const sycl::half*>(inject);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(M * hc, chunks), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        int mc = idx.get_id(0);
        int k  = idx.get_id(1);
        int m  = mc / hc;
        int c  = mc % hc;
        float w = 2.0f / (1.0f + sycl::exp(-static_cast<float>(inj_h[static_cast<size_t>(m) * inj_stride + c]) * inv_hc));
        size_t r_off = static_cast<size_t>(mc) * H + k * 16;
        simd<float, 16> rv = block_load<sycl::half, 16>(r_h + r_off);
        simd<float, 16> bv = block_load<sycl::half, 16>(bo_h + static_cast<size_t>(m) * H + k * 16);
        block_store<sycl::half, 16>(r_h + r_off, simd<sycl::half, 16>(rv + bv * w));
    });
}

void qwen4_hc_silu_up_mix(
    ExecContext& ctx,
    const half_t* xn,
    const half_t* lo,
    const PackedWeightMatrix& W_up,
    half_t* mixed_out,
    half_t* gate_scratch,
    int M, int H, int hc, int hc_lr, int lo_stride) {
    const int eff_stride = (lo_stride > 0) ? lo_stride : hc_lr;
    if (W_up.format == QuantFormat::Q8_0_B60_VNNI2 &&
        (H % 16 == 0) && (hc_lr % 32 == 0) && W_up.K == hc_lr && W_up.N == hc * H && hc == 4) {
        launch_qwen4_hc_silu_up_mix_q8_b60(
            *ctx.queue,
            reinterpret_cast<const sycl::half*>(xn),
            reinterpret_cast<const sycl::half*>(lo),
            reinterpret_cast<const int8_t*>(W_up.data),
            reinterpret_cast<const sycl::half*>(W_up.scales),
            reinterpret_cast<sycl::half*>(mixed_out),
            H, hc, hc_lr, M, eff_stride);
        return;
    }
    // Generic fallback (non-Q8_0 W_up or hc != 4)
    // Note: when M == 1, lo[0..hc_lr-1] is already contiguous regardless of eff_stride (graph-safe, zero malloc/wait).
    if (eff_stride == hc_lr || M == 1) {
        qwen4_hc_silu_div(ctx, const_cast<half_t*>(lo), M, hc_lr, hc);
        linear_forward(ctx, lo, W_up, nullptr, gate_scratch, M);
    } else {
        sycl::queue& q = *ctx.queue;
        auto* tmp = sycl::malloc_device<half_t>(static_cast<size_t>(M) * hc_lr, q);
        const auto* src_h = reinterpret_cast<const sycl::half*>(lo);
        auto* dst_h = reinterpret_cast<sycl::half*>(tmp);
        q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(hc_lr)), [=](sycl::item<2> idx) {
            int m = idx.get_id(0);
            int k = idx.get_id(1);
            dst_h[static_cast<size_t>(m) * hc_lr + k] = src_h[static_cast<size_t>(m) * eff_stride + k];
        });
        qwen4_hc_silu_div(ctx, tmp, M, hc_lr, hc);
        linear_forward(ctx, tmp, W_up, nullptr, gate_scratch, M);
        q.wait();
        sycl::free(tmp, q);
    }
    qwen4_hc_mix(ctx, xn, gate_scratch, mixed_out, M, H, hc);
}

void qwen4_hc_pre_mix(
    ExecContext& ctx,
    const half_t* R_in,
    const half_t* w_norm,
    const PackedWeightMatrix& W_down,
    const PackedWeightMatrix& W_up,
    half_t* xn_fallback,
    float*  rrms_scratch,
    half_t* lo_out,
    half_t* mixed_out,
    half_t* gate_scratch,
    int M, int H, int hc, int hc_lr, float eps) {

    if (M >= 1 && hc == 4 && rrms_scratch != nullptr &&
        W_down.format == QuantFormat::Q8_0_B60_VNNI2 &&
        W_up.format == QuantFormat::Q8_0_B60_VNNI2 &&
        (H % 32 == 0) && (hc_lr % 32 == 0) && (W_down.N % 16 == 0) &&
        W_down.K == hc * H && W_up.K == hc_lr && W_up.N == hc * H) {

        sycl::queue& q = *ctx.queue;
        const auto* r_h = reinterpret_cast<const sycl::half*>(R_in);
        const auto* w_h = reinterpret_cast<const sycl::half*>(w_norm);

        // Stage 1: Zero-copy rrms scalars ONLY ([M, 4] floats instead of [M, 4, H] buf_hc_xn_!)
        constexpr int WG_THREADS = 16;
        const int chunks = H / 32;
        sycl::nd_range<2> ndr({static_cast<size_t>(M * hc), static_cast<size_t>(WG_THREADS)}, {1, WG_THREADS});
        q.parallel_for(ndr, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            slm_init<256>();
            const int mc  = static_cast<int>(item.get_group(0));
            const int tid = static_cast<int>(item.get_local_id(1));
            const sycl::half* src = r_h + static_cast<size_t>(mc) * H;
            simd<float, 32> acc(0.0f);
            for (int k = tid; k < chunks; k += WG_THREADS) {
                simd<float, 32> xv = block_load<sycl::half, 32>(src + k * 32);
                acc += xv * xv;
            }
            float local_sq = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
            slm_scatter<float, 1>(simd<uint32_t, 1>(static_cast<uint32_t>(tid) * sizeof(float)), simd<float, 1>(local_sq));
            barrier();
            if (tid == 0) {
                simd<float, WG_THREADS> all_sq = slm_block_load<float, WG_THREADS>(0);
                float total_sq = sycl::ext::intel::esimd::reduce<float>(all_sq, std::plus<>{});
                rrms_scratch[mc] = 1.0f / sycl::sqrt(total_sq / static_cast<float>(H) + eps);
            }
        });

        // Stage 2 & 3: Fused zero-copy RMSNorm + down_inject + silu_up_mix (tiled in 8-row slices for M > 8 prefill!)
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int step = (M - m0 < 8) ? (M - m0) : 8;
            const sycl::half* r_tile    = r_h + static_cast<size_t>(m0) * hc * H;
            const float*      rrms_tile = rrms_scratch + static_cast<size_t>(m0) * hc;
            sycl::half*       lo_tile   = reinterpret_cast<sycl::half*>(lo_out) + static_cast<size_t>(m0) * W_down.N;
            sycl::half*       mix_tile  = reinterpret_cast<sycl::half*>(mixed_out) + static_cast<size_t>(m0) * H;

            launch_qwen4_hc_down_rmsnorm_q8_b60(
                q, r_tile, w_h, rrms_tile,
                reinterpret_cast<const int8_t*>(W_down.data),
                reinterpret_cast<const sycl::half*>(W_down.scales),
                lo_tile, step, W_down.N, H, hc);

            launch_qwen4_hc_silu_up_mix_rmsnorm_q8_b60(
                q, r_tile, w_h, rrms_tile, lo_tile,
                reinterpret_cast<const int8_t*>(W_up.data),
                reinterpret_cast<const sycl::half*>(W_up.scales),
                mix_tile, step, H, hc, hc_lr, W_down.N);
        }
        return;
    }

    qwen4_hc_stream_rmsnorm(ctx, R_in, w_norm, xn_fallback, M, H, hc, eps);
    linear_forward(ctx, xn_fallback, W_down, nullptr, lo_out, M);
    qwen4_hc_silu_up_mix(ctx, xn_fallback, lo_out, W_up, mixed_out, gate_scratch, M, H, hc, hc_lr, W_down.N);
}

void qwen4_mtp_concat_eh(
    ExecContext& ctx,
    const half_t* emb_norm,
    const half_t* h_norm,
    half_t*       eh_out,
    int M, int H, int hc) {
    sycl::queue& q = *ctx.queue;
    const auto* e_h = reinterpret_cast<const sycl::half*>(emb_norm);
    const auto* h_h = reinterpret_cast<const sycl::half*>(h_norm);
    auto*       o_h = reinterpret_cast<sycl::half*>(eh_out);
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M) * hc, static_cast<size_t>(chunks)), [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int ms = idx.get_id(0);
        const int c  = idx.get_id(1);
        const int m  = ms / hc;
        simd<sycl::half, 16> ev = block_load<sycl::half, 16>(e_h + static_cast<size_t>(m) * H + c * 16);
        simd<sycl::half, 16> hv = block_load<sycl::half, 16>(h_h + static_cast<size_t>(ms) * H + c * 16);
        sycl::half* dst = o_h + static_cast<size_t>(ms) * (2 * H);
        block_store<sycl::half, 16>(dst + c * 16, ev);
        block_store<sycl::half, 16>(dst + H + c * 16, hv);
    });
}

void argmax_f16(
    ExecContext& ctx,
    const half_t* logits,
    int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_id) {
    sycl::queue& q = *ctx.queue;
    const auto* lg = reinterpret_cast<const sycl::half*>(logits);
    constexpr int NUM_PARTS = 256;

    // Stage 1: 256 ESIMD threads scan vocab_size in 16-wide vector chunks
    q.parallel_for(sycl::range<1>(NUM_PARTS), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
        const int tid = idx.get_id(0);
        const int chunk_elems = (vocab_size + NUM_PARTS - 1) / NUM_PARTS;
        const int start = tid * chunk_elems;
        const int end   = (start + chunk_elems < vocab_size) ? (start + chunk_elems) : vocab_size;

        float best_v = -1e30f;
        int32_t best_i = start < vocab_size ? start : 0;

        int i = start;
        // Align to 16 if possible
        for (; i + 16 <= end; i += 16) {
            simd<float, 16> v = block_load<sycl::half, 16>(lg + i);
            float lm = hmax<float>(v);
            if (lm > best_v) {
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    float val = v[lane];
                    if (val > best_v) { best_v = val; best_i = i + lane; }
                }
            }
        }
        for (; i < end; ++i) {
            float val = static_cast<float>(lg[i]);
            if (val > best_v) { best_v = val; best_i = i; }
        }
        partial_vals[tid] = best_v;
        partial_idxs[tid] = best_i;
    });

    // Stage 2: 1 ESIMD thread reduces 256 partials -> single int32_t winning token ID
    q.single_task([=]() SYCL_ESIMD_KERNEL {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int p = 0; p < NUM_PARTS; p += 16) {
            simd<float, 16> pv = block_load<float, 16>(partial_vals + p);
            float lm = hmax<float>(pv);
            if (lm > best_v) {
                simd<int32_t, 16> pi = block_load<int32_t, 16>(partial_idxs + p);
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    float val = pv[lane];
                    if (val > best_v) { best_v = val; best_i = pi[lane]; }
                }
            }
        }
        out_id[0] = best_i;
    });
}

void linear_argmax_forward(
    ExecContext& ctx,
    const half_t* A_in,
    const PackedWeightMatrix& W,
    half_t* logits_fallback_scratch,
    int M, int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_ids,
    float*   partial_sums,
    float*   out_max_prob) {

    sycl::queue& q    = *ctx.queue;
    const auto* A_h   = reinterpret_cast<const sycl::half*>(A_in);
    const auto* Sc_h  = reinterpret_cast<const sycl::half*>(W.scales);
    const auto* Szp_h = reinterpret_cast<const sycl::half*>(W.szps);
    const auto* B_h   = reinterpret_cast<const sycl::half*>(W.bias);

    if (W.format == QuantFormat::Q6_K_B60_VNNI2 && M >= 1 && M <= 8 && W.N >= 16384) {
        launch_qwen_q6k_decode_nosplit_batch_argmax_b60(
            q, A_h, W.data, W.data_hi, Sc_h, B_h,
            M, W.N, W.K, vocab_size, partial_vals, partial_idxs, out_ids,
            partial_sums, out_max_prob);
        return;
    }
    if (W.format == QuantFormat::W4_B60_VNNI2_G32 && M >= 1 && M <= 6 && W.N >= 16384) {
        if (M == 1) {
            launch_qwen_w4a16_decode_nosplit_argmax_b60<32>(
                q, A_h, W.data, Sc_h, Szp_h, B_h,
                W.N, W.K, vocab_size,
                partial_vals, partial_idxs, out_ids,
                partial_sums, out_max_prob, W.data_hi);
        } else {
            launch_qwen_w4a16_decode_nosplit_batch_argmax_b60<32>(
                q, A_h, W.data, Sc_h, Szp_h, B_h,
                M, W.N, W.K, vocab_size,
                partial_vals, partial_idxs, out_ids,
                partial_sums, out_max_prob, W.data_hi);
        }
        return;
    }
    if (W.format == QuantFormat::W4_B60_VNNI2_G128 && M >= 1 && M <= 6 && W.N >= 16384) {
        if (M == 1) {
            launch_qwen_w4a16_decode_nosplit_argmax_b60<128>(
                q, A_h, W.data, Sc_h, Szp_h, B_h,
                W.N, W.K, vocab_size,
                partial_vals, partial_idxs, out_ids,
                partial_sums, out_max_prob);
        } else {
            launch_qwen_w4a16_decode_nosplit_batch_argmax_b60<128>(
                q, A_h, W.data, Sc_h, Szp_h, B_h,
                M, W.N, W.K, vocab_size,
                partial_vals, partial_idxs, out_ids,
                partial_sums, out_max_prob);
        }
        return;
    }

    // Fallback for smaller vocab / other formats
    linear_forward(ctx, A_in, W, nullptr, logits_fallback_scratch, M);
    for (int m = 0; m < M; ++m) {
        const half_t* row = logits_fallback_scratch + static_cast<size_t>(m) * W.N;
        argmax_f16(ctx, row, vocab_size, partial_vals, partial_idxs, out_ids + m);
    }
    if (out_max_prob != nullptr && M >= 1) {
        const auto* lg = reinterpret_cast<const sycl::half*>(logits_fallback_scratch);
        q.single_task([=]() SYCL_ESIMD_KERNEL {
            int32_t best_i = out_ids[0];
            float max_v = static_cast<float>(lg[best_i]);
            float sum_exp = 0.0f;
            for (int i = 0; i < vocab_size; ++i) {
                sum_exp += sycl::exp(static_cast<float>(lg[i]) - max_v);
            }
            out_max_prob[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;
        });
    }
}

void sample_token_f16(
    ExecContext& ctx,
    const half_t* logits,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    uint32_t rng_seed,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_id,
    const float*    dev_temperature,
    const int32_t*  dev_top_k,
    const float*    dev_top_p,
    const uint32_t* dev_rng_seed,
    const uint8_t*  seen_mask,
    float           presence_penalty,
    const float*    dev_presence_penalty) {

    sycl::queue& q = *ctx.queue;
    const auto* lg = reinterpret_cast<const sycl::half*>(logits);
    constexpr int NUM_PARTS = 256;

    // Stage 1: 256 ESIMD threads find per-chunk max logit & index (with on-the-fly GPU presence_penalty!)
    q.parallel_for(sycl::range<1>(NUM_PARTS), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
        const int tid = idx.get_id(0);
        const int chunk_elems = (vocab_size + NUM_PARTS - 1) / NUM_PARTS;
        const int start = tid * chunk_elems;
        const int end   = (start + chunk_elems < vocab_size) ? (start + chunk_elems) : vocab_size;
        const float pen = dev_presence_penalty ? *dev_presence_penalty : presence_penalty;
        const bool apply_pen = (seen_mask != nullptr && pen > 0.0f);

        float best_v = -1e30f;
        int32_t best_i = start < vocab_size ? start : 0;

        int i = start;
        for (; i + 16 <= end; i += 16) {
            simd<float, 16> v = block_load<sycl::half, 16>(lg + i);
            if (apply_pen) {
                simd<uint8_t, 16> sm = block_load<uint8_t, 16>(seen_mask + i);
                v -= simd<float, 16>(sm) * pen;
            }
            float lm = hmax<float>(v);
            if (lm > best_v) {
                #pragma unroll
                for (int lane = 0; lane < 16; ++lane) {
                    float val = v[lane];
                    if (val > best_v) { best_v = val; best_i = i + lane; }
                }
            }
        }
        for (; i < end; ++i) {
            float val = static_cast<float>(lg[i]);
            if (apply_pen && seen_mask[i]) val -= pen;
            if (val > best_v) { best_v = val; best_i = i; }
        }
        partial_vals[tid] = best_v;
        partial_idxs[tid] = best_i;
    });

    // Stage 2: On-device Top-K + Temperature Softmax + Top-P + Xorshift64 (4-byte out_id)
    q.single_task([=]() {
        const float temp  = dev_temperature ? *dev_temperature : temperature;
        const int   k_req = dev_top_k ? *dev_top_k : top_k;
        const float p_req = dev_top_p ? *dev_top_p : top_p;
        uint64_t    rng   = static_cast<uint64_t>(dev_rng_seed ? *dev_rng_seed : rng_seed);
        if (rng == 0) rng = 42;

        if (temp <= 1e-5f || k_req <= 1) {
            float best_v = partial_vals[0];
            int32_t best_i = partial_idxs[0];
            for (int p = 1; p < NUM_PARTS; ++p) {
                if (partial_vals[p] > best_v) { best_v = partial_vals[p]; best_i = partial_idxs[p]; }
            }
            out_id[0] = best_i;
            return;
        }

        const int K = (k_req < 64) ? (k_req > 1 ? k_req : 1) : 64;
        float   top_v[64];
        int32_t top_i[64];
        bool    used[NUM_PARTS];
        for (int p = 0; p < NUM_PARTS; ++p) used[p] = false;

        int actual_k = 0;
        for (int k = 0; k < K; ++k) {
            float best_v = -1e30f;
            int best_p = -1;
            for (int p = 0; p < NUM_PARTS; ++p) {
                if (!used[p] && partial_vals[p] > best_v) {
                    best_v = partial_vals[p];
                    best_p = p;
                }
            }
            if (best_p < 0) break;
            used[best_p] = true;
            top_v[actual_k] = best_v;
            top_i[actual_k] = partial_idxs[best_p];
            ++actual_k;
        }

        float max_l = top_v[0];
        float probs[64];
        float sum = 0.0f;
        for (int k = 0; k < actual_k; ++k) {
            probs[k] = sycl::exp((top_v[k] - max_l) / temp);
            sum += probs[k];
        }
        float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (int k = 0; k < actual_k; ++k) probs[k] *= inv_s;

        float cum = 0.0f;
        int cutoff = actual_k;
        for (int k = 0; k < actual_k; ++k) {
            cum += probs[k];
            if (cum >= p_req) { cutoff = k + 1; break; }
        }
        float renorm = 0.0f;
        for (int k = 0; k < cutoff; ++k) renorm += probs[k];

        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        double r = static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
        float acc = 0.0f;
        int32_t chosen = top_i[0];
        for (int k = 0; k < cutoff; ++k) {
            acc += probs[k] / renorm;
            if (r <= acc) { chosen = top_i[k]; break; }
        }
        out_id[0] = chosen;
    });
}

void mark_seen_tokens(
    ExecContext& ctx,
    uint8_t* seen_mask,
    int vocab_size,
    const int32_t* dev_tokens,
    int count) {
    if (!seen_mask || !dev_tokens || count <= 0) return;
    sycl::queue& q = *ctx.queue;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(count)), [=](sycl::item<1> idx) {
        int32_t t = dev_tokens[idx.get_id(0)];
        if (t >= 0 && t < vocab_size) {
            seen_mask[t] = 1;
        }
    });
}

// ============================================================================
// 15. Qwen4 Full GDN Step (Mega-Fused ESIMD: Conv1d+SiLU+L2Norm -> Single-Pass Delta-Rule)
// Fast path for D == 128, d_conv == 4:
//   - Fuses conv1d + SiLU + L2-norm(Q, K) into 1 coalesced ESIMD kernel
//   - Single-pass ESIMD delta-rule reads & writes S_h ONCE (50% less GDDR6 traffic!)
// ============================================================================
void qwen4_gdn_step_full(
    ExecContext& ctx,
    const half_t* qkv_in,
    const half_t* z_in,
    const half_t* raw_alpha,
    const half_t* raw_beta,
    const float*  conv_w,
    const float*  dt_bias,
    const float*  ssm_a,
    const float*  ssm_norm,
    float*        conv_state,
    float*        conv_tmp,
    float*        state_s,
    half_t*       o_out,
    int M, int num_k_heads, int num_v_heads, int head_dim, int d_conv, float eps,
    const uint32_t* src_slots,
    const uint32_t* dst_slots,
    size_t state_slot_stride,
    size_t conv_slot_stride,
    int qkv_stride,
    int z_stride,
    float* specla_k,
    float* specla_delta,
    float* specla_dec,
    const int32_t* dev_specla_commit_count,
    const int32_t* dev_specla_bank,
    size_t specla_k_bank_stride,
    int ab_stride) {

    sycl::queue& q = *ctx.queue;
    const auto* qkv_h = reinterpret_cast<const sycl::half*>(qkv_in);
    const auto* z_h   = reinterpret_cast<const sycl::half*>(z_in);
    const auto* al_h  = reinterpret_cast<const sycl::half*>(raw_alpha);
    const auto* be_h  = reinterpret_cast<const sycl::half*>(raw_beta);
    auto*       out_h = reinterpret_cast<sycl::half*>(o_out);

    const int D     = head_dim;
    const int h_k   = num_k_heads;
    const int h_v   = num_v_heads;
    const int qk_d  = h_k * D;
    const int v_d   = h_v * D;
    const int C     = 2 * qk_d + v_d;
    const int eff_qkv_stride = (qkv_stride > 0) ? qkv_stride : C;
    const int eff_z_stride   = (z_stride > 0)   ? z_stride   : v_d;
    const int eff_ab_stride  = (ab_stride > 0)  ? ab_stride  : h_v;
    const int hist  = d_conv - 1;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t s_stride = state_slot_stride ? state_slot_stride : (static_cast<size_t>(h_v) * D * D);
    const size_t c_stride = conv_slot_stride  ? conv_slot_stride  : (static_cast<size_t>(C) * std::max(1, hist));
    const bool use_slots  = (src_slots != nullptr && dst_slots != nullptr);
    const bool use_specla = (use_slots && specla_k != nullptr && specla_delta != nullptr && specla_dec != nullptr &&
                             dev_specla_commit_count != nullptr && dev_specla_bank != nullptr && specla_k_bank_stride > 0);

    // Multi-token register-resident fast path for D==128, d_conv==4 (M=2..16 SpecLA verify OR any M>1 prefill chunk):
    // Holds all 4 rows of S (32 GRFs/thread) in Xe2 registers across all M tokens (1 GDDR6 read+write of S for entire chunk!).
    if (D == 128 && d_conv == 4 && M > 1 && ((!use_slots) || (use_specla && M <= 16))) {
        const int total_heads = 2 * h_k + h_v;

        // Stage 1: Single launch for all M tokens — Conv1d(4-tap) + SiLU + Per-Head L2-Norm(Q, K)
        q.parallel_for(sycl::range<1>(total_heads), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
            const int head = static_cast<int>(idx.get_id(0));
            const int base = head * 128;
            const float* init_cs = use_slots ? (conv_state + static_cast<size_t>(src_slots[0]) * c_stride) : conv_state;

            simd<float, 128> cs0, cs1, cs2;
            #pragma unroll
            for (int ch = 0; ch < 128; ch += 16) {
                const int c = base + ch;
                cs0.select<16, 1>(ch) = block_load<float, 16>(init_cs + c);
                cs1.select<16, 1>(ch) = block_load<float, 16>(init_cs + static_cast<size_t>(C) + c);
                cs2.select<16, 1>(ch) = block_load<float, 16>(init_cs + static_cast<size_t>(2 * C) + c);
            }

            for (int m = 0; m < M; ++m) {
                const sycl::half* qkv_m = qkv_h + static_cast<size_t>(m) * eff_qkv_stride;
                float* dst_cs = use_slots ? (conv_state + static_cast<size_t>(dst_slots[m]) * c_stride) : conv_state;
                float* tmp_m  = conv_tmp + static_cast<size_t>(m) * C;

                simd<float, 128> y_head;
                float sum_sq = 0.0f;
                #pragma unroll
                for (int ch = 0; ch < 128; ch += 16) {
                    const int c = base + ch;
                    simd<float, 16> x_new = block_load<sycl::half, 16>(qkv_m + c);
                    simd<float, 64> w64   = block_load<float, 64>(conv_w + static_cast<size_t>(c) * 4);
                    simd<float, 16> w0    = w64.select<16, 4>(0);
                    simd<float, 16> w1    = w64.select<16, 4>(1);
                    simd<float, 16> w2    = w64.select<16, 4>(2);
                    simd<float, 16> w3    = w64.select<16, 4>(3);

                    simd<float, 16> c0 = cs0.select<16, 1>(ch);
                    simd<float, 16> c1 = cs1.select<16, 1>(ch);
                    simd<float, 16> c2 = cs2.select<16, 1>(ch);
                    simd<float, 16> acc = c0 * w0 + c1 * w1 + c2 * w2 + x_new * w3;

                    cs0.select<16, 1>(ch) = c1;
                    cs1.select<16, 1>(ch) = c2;
                    cs2.select<16, 1>(ch) = x_new;

                    if (use_slots || m == M - 1) {
                        block_store<float, 16>(dst_cs + c, c1);
                        block_store<float, 16>(dst_cs + static_cast<size_t>(C) + c, c2);
                        block_store<float, 16>(dst_cs + static_cast<size_t>(2 * C) + c, x_new);
                    }

                    simd<float, 16> y = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
                    y_head.select<16, 1>(ch) = y;
                    if (head < 2 * h_k) {
                        sum_sq += sycl::ext::intel::esimd::reduce<float>(y * y, std::plus<>{});
                    }
                }

                if (head < 2 * h_k) {
                    float inv = 1.0f / sycl::sqrt(sum_sq + eps);
                    if (head < h_k) inv *= q_scale;
                    #pragma unroll
                    for (int ch = 0; ch < 128; ch += 16) {
                        block_store<float, 16>(tmp_m + base + ch, y_head.select<16, 1>(ch) * inv);
                    }
                } else {
                    #pragma unroll
                    for (int ch = 0; ch < 128; ch += 16) {
                        block_store<float, 16>(tmp_m + base + ch, y_head.select<16, 1>(ch));
                    }
                }
            }
        });

        // Stage 2: Single launch for all M tokens — S resident in 32 GRFs/thread + SpecLA deferred commit
        sycl::nd_range<1> ndr(static_cast<size_t>(h_v) * 32, 32);
        q.parallel_for(ndr, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            constexpr int ROWS = 4; // 128 / 32
            slm_init<256>();

            const int h      = static_cast<int>(item.get_group(0));
            const int tid    = static_cast<int>(item.get_local_id(0));
            const int kh     = h % h_k;
            const int r_base = tid * ROWS;

            simd<float, ROWS> nw_rows = block_load<float, ROWS>(ssm_norm + r_base);
            float* S_h = state_s + static_cast<size_t>(h) * 128 * 128;

            // 1. Load 4 rows of S ONCE from GDDR6 into 32 GRFs
            simd<float, 128> sv0, sv1, sv2, sv3;
            #pragma unroll
            for (int c = 0; c < 128; c += 16) {
                sv0.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 0) * 128 + c);
                sv1.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 1) * 128 + c);
                sv2.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 2) * 128 + c);
                sv3.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 3) * 128 + c);
            }

            int write_bank = 0;
            if (use_specla) {
                const int commit_cnt = dev_specla_commit_count[0];
                write_bank = dev_specla_bank[0] & 1;
                const int read_bank = 1 - write_bank;
                if (commit_cnt > 0) {
                    const float* k_rbank = specla_k + static_cast<size_t>(read_bank) * specla_k_bank_stride;
                    for (int p = 0; p < commit_cnt; ++p) {
                        const float p_dec = specla_dec[static_cast<size_t>(p) * h_v + h];
                        simd<float, ROWS> p_d = block_load<float, ROWS>(
                            specla_delta + (static_cast<size_t>(p) * h_v + h) * 128 + r_base);
                        simd<float, 128> p_k;
                        const float* pk_ptr = k_rbank + (static_cast<size_t>(p) * h_k + kh) * 128;
                        #pragma unroll
                        for (int c = 0; c < 128; c += 16) {
                            p_k.select<16, 1>(c) = block_load<float, 16>(pk_ptr + c);
                        }
                        sv0 = sv0 * p_dec + static_cast<float>(p_d[0]) * p_k;
                        sv1 = sv1 * p_dec + static_cast<float>(p_d[1]) * p_k;
                        sv2 = sv2 * p_dec + static_cast<float>(p_d[2]) * p_k;
                        sv3 = sv3 * p_dec + static_cast<float>(p_d[3]) * p_k;
                    }
                    // Write newly committed durable S ONCE back to GDDR6
                    #pragma unroll
                    for (int c = 0; c < 128; c += 16) {
                        block_store<float, 16>(S_h + static_cast<size_t>(r_base + 0) * 128 + c, sv0.select<16, 1>(c));
                        block_store<float, 16>(S_h + static_cast<size_t>(r_base + 1) * 128 + c, sv1.select<16, 1>(c));
                        block_store<float, 16>(S_h + static_cast<size_t>(r_base + 2) * 128 + c, sv2.select<16, 1>(c));
                        block_store<float, 16>(S_h + static_cast<size_t>(r_base + 3) * 128 + c, sv3.select<16, 1>(c));
                    }
                }
            }

            float* k_wbank = use_specla ? (specla_k + static_cast<size_t>(write_bank) * specla_k_bank_stride) : nullptr;

            // 2. Run all M tokens purely in registers (zero S GDDR6 traffic per token!)
            for (int m = 0; m < M; ++m) {
                const sycl::half* z_m   = z_h   + static_cast<size_t>(m) * eff_z_stride;
                const sycl::half* al_m  = al_h  + static_cast<size_t>(m) * eff_ab_stride;
                const sycl::half* be_m  = be_h  + static_cast<size_t>(m) * eff_ab_stride;
                sycl::half*       out_m = out_h + static_cast<size_t>(m) * v_d;
                const float*      tmp_m = conv_tmp + static_cast<size_t>(m) * C;

                float a_in = static_cast<float>(al_m[h]) + dt_bias[h];
                float sp   = (a_in > 20.0f) ? a_in : sycl::log(1.0f + sycl::exp(a_in));
                float dec  = sycl::exp(sp * ssm_a[h]);
                float beta = 1.0f / (1.0f + sycl::exp(-static_cast<float>(be_m[h])));

                const float* q_ptr = tmp_m + static_cast<size_t>(kh) * 128;
                const float* k_ptr = tmp_m + static_cast<size_t>(qk_d + kh * 128);
                simd<float, 128> q_vec, k_vec;
                #pragma unroll
                for (int c = 0; c < 128; c += 16) {
                    q_vec.select<16, 1>(c) = block_load<float, 16>(q_ptr + c);
                    k_vec.select<16, 1>(c) = block_load<float, 16>(k_ptr + c);
                }

                simd<float, ROWS> v_rows = block_load<float, ROWS>(tmp_m + static_cast<size_t>(2 * qk_d) + static_cast<size_t>(h) * 128 + r_base);
                simd<float, ROWS> z_rows = block_load<sycl::half, ROWS>(z_m + static_cast<size_t>(h) * 128 + r_base);
                simd<float, ROWS> d_rows, out_rows;

                sv0 *= dec;
                float d0 = (v_rows[0] - sycl::ext::intel::esimd::reduce<float>(sv0 * k_vec, std::plus<>{})) * beta;
                sv0 += d0 * k_vec;
                out_rows[0] = sycl::ext::intel::esimd::reduce<float>(sv0 * q_vec, std::plus<>{});
                d_rows[0] = d0;

                sv1 *= dec;
                float d1 = (v_rows[1] - sycl::ext::intel::esimd::reduce<float>(sv1 * k_vec, std::plus<>{})) * beta;
                sv1 += d1 * k_vec;
                out_rows[1] = sycl::ext::intel::esimd::reduce<float>(sv1 * q_vec, std::plus<>{});
                d_rows[1] = d1;

                sv2 *= dec;
                float d2 = (v_rows[2] - sycl::ext::intel::esimd::reduce<float>(sv2 * k_vec, std::plus<>{})) * beta;
                sv2 += d2 * k_vec;
                out_rows[2] = sycl::ext::intel::esimd::reduce<float>(sv2 * q_vec, std::plus<>{});
                d_rows[2] = d2;

                sv3 *= dec;
                float d3 = (v_rows[3] - sycl::ext::intel::esimd::reduce<float>(sv3 * k_vec, std::plus<>{})) * beta;
                sv3 += d3 * k_vec;
                out_rows[3] = sycl::ext::intel::esimd::reduce<float>(sv3 * q_vec, std::plus<>{});
                d_rows[3] = d3;

                if (use_specla) {
                    block_store<float, ROWS>(specla_delta + (static_cast<size_t>(m) * h_v + h) * 128 + r_base, d_rows);
                    if (tid == 0) {
                        specla_dec[static_cast<size_t>(m) * h_v + h] = dec;
                        if (h < h_k) {
                            float* dst_k = k_wbank + (static_cast<size_t>(m) * h_k + kh) * 128;
                            #pragma unroll
                            for (int c = 0; c < 128; c += 16) {
                                block_store<float, 16>(dst_k + c, k_vec.select<16, 1>(c));
                            }
                        }
                    }
                }

                float local_sq = sycl::ext::intel::esimd::reduce<float>(out_rows * out_rows, std::plus<>{});
                slm_scatter<float, 1>(simd<uint32_t, 1>(tid * sizeof(float)), simd<float, 1>(local_sq));
                barrier();

                simd<float, 32> all_sq = slm_block_load<float, 32>(0);
                float total_sq = sycl::ext::intel::esimd::reduce<float>(all_sq, std::plus<>{});
                float inv_rms  = 1.0f / sycl::sqrt(total_sq / 128.0f + eps);

                simd<float, ROWS> zg = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-z_rows));
                block_store<sycl::half, ROWS>(
                    out_m + static_cast<size_t>(h) * 128 + r_base,
                    simd<sycl::half, ROWS>(out_rows * inv_rms * nw_rows * zg));
                barrier();
            }

            // 3. For non-speculative prefill chunks, store final S ONCE back to GDDR6
            if (!use_slots) {
                #pragma unroll
                for (int c = 0; c < 128; c += 16) {
                    block_store<float, 16>(S_h + static_cast<size_t>(r_base + 0) * 128 + c, sv0.select<16, 1>(c));
                    block_store<float, 16>(S_h + static_cast<size_t>(r_base + 1) * 128 + c, sv1.select<16, 1>(c));
                    block_store<float, 16>(S_h + static_cast<size_t>(r_base + 2) * 128 + c, sv2.select<16, 1>(c));
                    block_store<float, 16>(S_h + static_cast<size_t>(r_base + 3) * 128 + c, sv3.select<16, 1>(c));
                }
            }
        });
        return;
    }

    if (D == 128 && d_conv == 4) {
        const int total_heads = 2 * h_k + h_v;
        for (int m = 0; m < M; ++m) {
            const sycl::half* qkv_m = qkv_h + static_cast<size_t>(m) * eff_qkv_stride;
            const sycl::half* z_m   = z_h   + static_cast<size_t>(m) * eff_z_stride;
            const sycl::half* al_m  = al_h  + static_cast<size_t>(m) * h_v;
            const sycl::half* be_m  = be_h  + static_cast<size_t>(m) * h_v;
            sycl::half*       out_m = out_h + static_cast<size_t>(m) * v_d;

            // Stage 1: Fused Coalesced ESIMD Conv1d(4-tap) + SiLU + Per-Head L2-Norm(Q, K)
            // conv_state internal layout: [3, C] for 64B coalesced vector loads/stores
            q.parallel_for(sycl::range<1>(total_heads), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
                const int head = idx.get_id(0);
                const int base = head * 128;
                const float* src_cs = use_slots ? (conv_state + static_cast<size_t>(src_slots[m]) * c_stride) : conv_state;
                float*       dst_cs = use_slots ? (conv_state + static_cast<size_t>(dst_slots[m]) * c_stride) : conv_state;
                simd<float, 128> y_head;
                float sum_sq = 0.0f;

                #pragma unroll
                for (int ch = 0; ch < 128; ch += 16) {
                    const int c = base + ch;
                    simd<float, 16> x_new = block_load<sycl::half, 16>(qkv_m + c);
                    simd<float, 16> cs0   = block_load<float, 16>(src_cs + c);
                    simd<float, 16> cs1   = block_load<float, 16>(src_cs + static_cast<size_t>(C) + c);
                    simd<float, 16> cs2   = block_load<float, 16>(src_cs + static_cast<size_t>(2 * C) + c);

                    simd<float, 64> w64   = block_load<float, 64>(conv_w + static_cast<size_t>(c) * 4);
                    simd<float, 16> w0    = w64.select<16, 4>(0);
                    simd<float, 16> w1    = w64.select<16, 4>(1);
                    simd<float, 16> w2    = w64.select<16, 4>(2);
                    simd<float, 16> w3    = w64.select<16, 4>(3);

                    simd<float, 16> acc = cs0 * w0 + cs1 * w1 + cs2 * w2 + x_new * w3;
                    block_store<float, 16>(dst_cs + c, cs1);
                    block_store<float, 16>(dst_cs + static_cast<size_t>(C) + c, cs2);
                    block_store<float, 16>(dst_cs + static_cast<size_t>(2 * C) + c, x_new);

                    simd<float, 16> y = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
                    y_head.select<16, 1>(ch) = y;
                    if (head < 2 * h_k) {
                        sum_sq += sycl::ext::intel::esimd::reduce<float>(y * y, std::plus<>{});
                    }
                }

                if (head < 2 * h_k) {
                    float inv = 1.0f / sycl::sqrt(sum_sq + eps);
                    if (head < h_k) inv *= q_scale;
                    #pragma unroll
                    for (int ch = 0; ch < 128; ch += 16) {
                        block_store<float, 16>(conv_tmp + base + ch, y_head.select<16, 1>(ch) * inv);
                    }
                } else {
                    #pragma unroll
                    for (int ch = 0; ch < 128; ch += 16) {
                        block_store<float, 16>(conv_tmp + base + ch, y_head.select<16, 1>(ch));
                    }
                }
            });

            // Stage 2: Single-Pass ESIMD Delta-Rule + Per-Head RMSNorm * ssm_norm * sigmoid(z)
            sycl::nd_range<1> ndr(static_cast<size_t>(h_v) * 32, 32);
            q.parallel_for(ndr, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                constexpr int ROWS = 4; // 128 / 32
                slm_init<256>();

                const int h   = item.get_group(0);
                const int tid = item.get_local_id(0);
                const int kh  = h % h_k;

                float a_in = static_cast<float>(al_m[h]) + dt_bias[h];
                float sp   = (a_in > 20.0f) ? a_in : sycl::log(1.0f + sycl::exp(a_in));
                float dec  = sycl::exp(sp * ssm_a[h]);
                float beta = 1.0f / (1.0f + sycl::exp(-static_cast<float>(be_m[h])));

                const float* q_ptr = conv_tmp + static_cast<size_t>(kh) * 128;
                const float* k_ptr = conv_tmp + static_cast<size_t>(qk_d + kh * 128);
                simd<float, 128> q_vec, k_vec;
                #pragma unroll
                for (int c = 0; c < 128; c += 16) {
                    q_vec.select<16, 1>(c) = block_load<float, 16>(q_ptr + c);
                    k_vec.select<16, 1>(c) = block_load<float, 16>(k_ptr + c);
                }

                const int r_base = tid * ROWS;
                simd<float, ROWS> v_rows  = block_load<float, ROWS>(conv_tmp + static_cast<size_t>(2 * qk_d) + static_cast<size_t>(h) * 128 + r_base);
                simd<float, ROWS> z_rows  = block_load<sycl::half, ROWS>(z_m + static_cast<size_t>(h) * 128 + r_base);
                simd<float, ROWS> nw_rows = block_load<float, ROWS>(ssm_norm + r_base);
                simd<float, ROWS> out_rows;

                const float* src_S_h = (use_slots ? (state_s + static_cast<size_t>(src_slots[m]) * s_stride) : state_s)
                                       + static_cast<size_t>(h) * 128 * 128;
                float*       dst_S_h = (use_slots ? (state_s + static_cast<size_t>(dst_slots[m]) * s_stride) : state_s)
                                       + static_cast<size_t>(h) * 128 * 128;

                #pragma unroll
                for (int rr = 0; rr < ROWS; ++rr) {
                    const float* src_row = src_S_h + static_cast<size_t>(r_base + rr) * 128;
                    float*       dst_row = dst_S_h + static_cast<size_t>(r_base + rr) * 128;

                    simd<float, 128> sv;
                    #pragma unroll
                    for (int c = 0; c < 128; c += 16) {
                        sv.select<16, 1>(c) = block_load<float, 16>(src_row + c);
                    }

                    sv *= dec;
                    float sk    = sycl::ext::intel::esimd::reduce<float>(sv * k_vec, std::plus<>{});
                    float delta = (v_rows[rr] - sk) * beta;
                    sv += delta * k_vec;

                    #pragma unroll
                    for (int c = 0; c < 128; c += 16) {
                        block_store<float, 16>(dst_row + c, sv.select<16, 1>(c));
                    }
                    out_rows[rr] = sycl::ext::intel::esimd::reduce<float>(sv * q_vec, std::plus<>{});
                }

                float local_sq = sycl::ext::intel::esimd::reduce<float>(out_rows * out_rows, std::plus<>{});
                slm_scatter<float, 1>(simd<uint32_t, 1>(tid * sizeof(float)), simd<float, 1>(local_sq));
                barrier();

                simd<float, 32> all_sq = slm_block_load<float, 32>(0);
                float total_sq = sycl::ext::intel::esimd::reduce<float>(all_sq, std::plus<>{});
                float inv_rms  = 1.0f / sycl::sqrt(total_sq / 128.0f + eps);

                simd<float, ROWS> zg = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-z_rows));
                block_store<sycl::half, ROWS>(
                    out_m + static_cast<size_t>(h) * 128 + r_base,
                    simd<sycl::half, ROWS>(out_rows * inv_rms * nw_rows * zg));
            });
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        const sycl::half* qkv_m = qkv_h + static_cast<size_t>(m) * eff_qkv_stride;
        const sycl::half* z_m   = z_h   + static_cast<size_t>(m) * eff_z_stride;
        const sycl::half* al_m  = al_h  + static_cast<size_t>(m) * h_v;
        const sycl::half* be_m  = be_h  + static_cast<size_t>(m) * h_v;
        sycl::half*       out_m = out_h + static_cast<size_t>(m) * v_d;

        // 1. Causal 4-tap conv1d + SiLU
        q.parallel_for(sycl::range<1>(C), [=](sycl::item<1> idx) {
            int c = idx.get_id(0);
            const float* src_cs = (use_slots ? (conv_state + static_cast<size_t>(src_slots[m]) * c_stride) : conv_state)
                                  + static_cast<size_t>(c) * hist;
            float*       dst_cs = (use_slots ? (conv_state + static_cast<size_t>(dst_slots[m]) * c_stride) : conv_state)
                                  + static_cast<size_t>(c) * hist;
            const float* kw = conv_w + static_cast<size_t>(c) * d_conv;
            float x_new = static_cast<float>(qkv_m[c]);
            float acc = 0.0f;
            for (int t = 0; t < hist; ++t) acc += src_cs[t] * kw[t];
            acc += x_new * kw[hist];
            for (int t = 0; t + 1 < hist; ++t) dst_cs[t] = src_cs[t + 1];
            if (hist > 0) dst_cs[hist - 1] = x_new;
            conv_tmp[c] = acc / (1.0f + sycl::exp(-acc));
        });

        // 2. Vectorized ESIMD Per-head L2 norm on Q and K
        q.parallel_for(sycl::range<1>(2 * h_k), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
            int head = idx.get_id(0);
            float* vec = conv_tmp + static_cast<size_t>(head) * D;
            simd<float, 16> acc(0.0f);
            for (int d = 0; d < D; d += 16) {
                simd<float, 16> v = block_load<float, 16>(vec + d);
                acc += v * v;
            }
            float sum_sq = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
            float inv = 1.0f / sycl::sqrt(sum_sq + eps);
            if (head < h_k) inv *= q_scale;
            for (int d = 0; d < D; d += 16) {
                simd<float, 16> v = block_load<float, 16>(vec + d);
                block_store<float, 16>(vec + d, v * inv);
            }
        });

        // 3. Fused Delta-Rule Recurrence + SLM Q/K Cache + Per-Head RMSNorm * ssm_norm * sigmoid(z)
        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> q_sh(sycl::range<1>(D), cgh);
            sycl::local_accessor<float, 1> k_sh(sycl::range<1>(D), cgh);
            sycl::nd_range<2> ndr({static_cast<size_t>(h_v), static_cast<size_t>(D)}, {1, static_cast<size_t>(D)});
            cgh.parallel_for(ndr, [=](sycl::nd_item<2> item) {
                const int h  = item.get_group(0);
                const int j  = item.get_local_id(1);
                const int kh = h % h_k;

                q_sh[j] = conv_tmp[static_cast<size_t>(kh) * D + j];
                k_sh[j] = conv_tmp[static_cast<size_t>(qk_d + kh * D) + j];
                sycl::group_barrier(item.get_group());

                float a_in = static_cast<float>(al_m[h]) + dt_bias[h];
                float sp   = (a_in > 20.0f) ? a_in : sycl::log(1.0f + sycl::exp(a_in));
                float dec  = sycl::exp(sp * ssm_a[h]);
                float beta = 1.0f / (1.0f + sycl::exp(-static_cast<float>(be_m[h])));

                float v_hj = conv_tmp[static_cast<size_t>(2 * qk_d) + static_cast<size_t>(h) * D + j];
                const float* src_S_h = (use_slots ? (state_s + static_cast<size_t>(src_slots[m]) * s_stride) : state_s)
                                       + static_cast<size_t>(h) * D * D;
                float*       dst_S_h = (use_slots ? (state_s + static_cast<size_t>(dst_slots[m]) * s_stride) : state_s)
                                       + static_cast<size_t>(h) * D * D;

                float sk = 0.0f;
                for (int i = 0; i < D; ++i) {
                    float s = src_S_h[i * D + j] * dec;
                    dst_S_h[i * D + j] = s;
                    sk += s * k_sh[i];
                }
                float delta = (v_hj - sk) * beta;
                float o_hj  = 0.0f;
                for (int i = 0; i < D; ++i) {
                    float s = dst_S_h[i * D + j] + k_sh[i] * delta;
                    dst_S_h[i * D + j] = s;
                    o_hj += s * q_sh[i];
                }

                float sum_sq = sycl::reduce_over_group(item.get_group(), o_hj * o_hj, sycl::plus<float>{});
                float inv_rms = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(D) + eps);
                float zg = 1.0f / (1.0f + sycl::exp(-static_cast<float>(z_m[static_cast<size_t>(h) * D + j])));
                out_m[static_cast<size_t>(h) * D + j] = static_cast<sycl::half>(o_hj * inv_rms * ssm_norm[j] * zg);
            });
        });
    }
}

void qwen4_gdn_specla_commit(
    ExecContext& ctx,
    float* state_s,
    const float* specla_k,
    const float* specla_delta,
    const float* specla_dec,
    int commit_count,
    int read_bank,
    size_t specla_k_bank_stride,
    int num_k_heads, int num_v_heads, int head_dim) {
    if (commit_count <= 0 || head_dim != 128) return;
    sycl::queue& q = *ctx.queue;
    const int h_k = num_k_heads;
    const int h_v = num_v_heads;
    const float* k_rbank = specla_k + static_cast<size_t>(read_bank & 1) * specla_k_bank_stride;

    sycl::nd_range<1> ndr(static_cast<size_t>(h_v) * 32, 32);
    q.parallel_for(ndr, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr int ROWS = 4;
        const int h      = static_cast<int>(item.get_group(0));
        const int tid    = static_cast<int>(item.get_local_id(0));
        const int kh     = h % h_k;
        const int r_base = tid * ROWS;
        float* S_h = state_s + static_cast<size_t>(h) * 128 * 128;

        simd<float, 128> sv0, sv1, sv2, sv3;
        #pragma unroll
        for (int c = 0; c < 128; c += 16) {
            sv0.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 0) * 128 + c);
            sv1.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 1) * 128 + c);
            sv2.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 2) * 128 + c);
            sv3.select<16, 1>(c) = block_load<float, 16>(S_h + static_cast<size_t>(r_base + 3) * 128 + c);
        }

        for (int p = 0; p < commit_count; ++p) {
            const float p_dec = specla_dec[static_cast<size_t>(p) * h_v + h];
            simd<float, ROWS> p_d = block_load<float, ROWS>(
                specla_delta + (static_cast<size_t>(p) * h_v + h) * 128 + r_base);
            simd<float, 128> p_k;
            const float* pk_ptr = k_rbank + (static_cast<size_t>(p) * h_k + kh) * 128;
            #pragma unroll
            for (int c = 0; c < 128; c += 16) {
                p_k.select<16, 1>(c) = block_load<float, 16>(pk_ptr + c);
            }
            sv0 = sv0 * p_dec + static_cast<float>(p_d[0]) * p_k;
            sv1 = sv1 * p_dec + static_cast<float>(p_d[1]) * p_k;
            sv2 = sv2 * p_dec + static_cast<float>(p_d[2]) * p_k;
            sv3 = sv3 * p_dec + static_cast<float>(p_d[3]) * p_k;
        }

        #pragma unroll
        for (int c = 0; c < 128; c += 16) {
            block_store<float, 16>(S_h + static_cast<size_t>(r_base + 0) * 128 + c, sv0.select<16, 1>(c));
            block_store<float, 16>(S_h + static_cast<size_t>(r_base + 1) * 128 + c, sv1.select<16, 1>(c));
            block_store<float, 16>(S_h + static_cast<size_t>(r_base + 2) * 128 + c, sv2.select<16, 1>(c));
            block_store<float, 16>(S_h + static_cast<size_t>(r_base + 3) * 128 + c, sv3.select<16, 1>(c));
        }
    });
}

// ============================================================================
// 16. Qwen4 QSA Interleaved Q/Gate Unpack & Output Sigmoid Gate
// ============================================================================
void qwen4_qsa_unpack_qkv(
    ExecContext& ctx,
    const half_t* q_full,
    const half_t* k_in,
    const half_t* v_in,
    half_t*       qkv_out,
    int M, int num_q_heads, int num_kv_heads, int head_dim) {
    sycl::queue& q = *ctx.queue;
    const auto* qf_h  = reinterpret_cast<const sycl::half*>(q_full);
    const auto* k_h   = reinterpret_cast<const sycl::half*>(k_in);
    const auto* v_h   = reinterpret_cast<const sycl::half*>(v_in);
    auto*       out_h = reinterpret_cast<sycl::half*>(qkv_out);
    const int q_dim   = num_q_heads * head_dim;
    const int kv_dim  = num_kv_heads * head_dim;
    const int stride  = q_dim + 2 * kv_dim;
    q.parallel_for(sycl::range<2>(M, stride), [=](sycl::item<2> idx) {
        int m = idx.get_id(0);
        int c = idx.get_id(1);
        sycl::half val;
        if (c < q_dim) {
            int h = c / head_dim;
            int d = c % head_dim;
            val = qf_h[(static_cast<size_t>(m) * num_q_heads + h) * (2 * head_dim) + d];
        } else if (c < q_dim + kv_dim) {
            val = k_h[static_cast<size_t>(m) * kv_dim + (c - q_dim)];
        } else {
            val = v_h[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)];
        }
        out_h[static_cast<size_t>(m) * stride + c] = val;
    });
}

void qwen4_qsa_apply_gate(
    ExecContext& ctx,
    half_t*       attn_inout,
    const half_t* q_full,
    int M, int num_q_heads, int head_dim) {
    sycl::queue& q = *ctx.queue;
    auto*       a_h  = reinterpret_cast<sycl::half*>(attn_inout);
    const auto* qf_h = reinterpret_cast<const sycl::half*>(q_full);
    const int q_dim  = num_q_heads * head_dim;
    q.parallel_for(sycl::range<2>(M, q_dim), [=](sycl::item<2> idx) {
        int m = idx.get_id(0);
        int c = idx.get_id(1);
        int h = c / head_dim;
        int d = c % head_dim;
        float g = static_cast<float>(qf_h[(static_cast<size_t>(m) * num_q_heads + h) * (2 * head_dim) + head_dim + d]);
        float sig = 1.0f / (1.0f + sycl::exp(-g));
        size_t off = static_cast<size_t>(m) * q_dim + c;
        a_h[off] = static_cast<sycl::half>(static_cast<float>(a_h[off]) * sig);
    });
}

// ============================================================================
// 17. Qwen4 Shared Expert Scalar Sigmoid Gate + Residual Add — ESIMD Vectorized
// ============================================================================
void qwen4_shared_expert_gate_add(
    ExecContext& ctx,
    const half_t* x_norm,
    const half_t* gate_w,
    const half_t* shared_out,
    half_t*       dst_inout,
    int M, int H) {
    sycl::queue& q = *ctx.queue;
    const auto* x_h  = reinterpret_cast<const sycl::half*>(x_norm);
    const auto* gw_h = reinterpret_cast<const sycl::half*>(gate_w);
    const auto* s_h  = reinterpret_cast<const sycl::half*>(shared_out);
    auto*       d_h  = reinterpret_cast<sycl::half*>(dst_inout);
    constexpr int WG_THREADS = 16;
    const int chunks = H / 16;
    sycl::nd_range<1> ndr({static_cast<size_t>(M * WG_THREADS)}, {WG_THREADS});
    q.parallel_for(ndr, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<256>();
        const int m   = item.get_group(0);
        const int tid = item.get_local_id(0);
        const sycl::half* xm = x_h + static_cast<size_t>(m) * H;
        const sycl::half* sm = s_h + static_cast<size_t>(m) * H;
        sycl::half*       dm = d_h + static_cast<size_t>(m) * H;

        simd<float, 16> acc(0.0f);
        for (int k = tid; k < chunks; k += WG_THREADS) {
            simd<float, 16> xv = block_load<sycl::half, 16>(xm + k * 16);
            simd<float, 16> wv = block_load<sycl::half, 16>(gw_h + k * 16);
            acc += xv * wv;
        }
        float local_dot = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
        slm_scatter<float, 1>(simd<uint32_t, 1>(tid * sizeof(float)), simd<float, 1>(local_dot));
        barrier();

        simd<float, WG_THREADS> all_dot = slm_block_load<float, WG_THREADS>(0);
        float dot = sycl::ext::intel::esimd::reduce<float>(all_dot, std::plus<>{});
        float g   = 1.0f / (1.0f + sycl::exp(-dot));

        for (int k = tid; k < chunks; k += WG_THREADS) {
            simd<float, 16> dv = block_load<sycl::half, 16>(dm + k * 16);
            simd<float, 16> sv = block_load<sycl::half, 16>(sm + k * 16);
            block_store<sycl::half, 16>(dm + k * 16, simd<sycl::half, 16>(dv + sv * g));
        }
    });
}

// ============================================================================
// 18. Qwen4 PLE (Per-Layer N-Gram Embedding) Post-Ops (blk.1)
// ============================================================================
void qwen4_ple_postops(
    ExecContext& ctx,
    half_t*       R_inout,
    const half_t* key_in,
    const half_t* val_in,
    const float*  norm_key,
    const float*  norm_query,
    const float*  norm_conv,
    const float*  conv_w,
    float*        hist_state,
    float*        tmp_buf,
    int M, int H, int hc, int d_conv, int ngram_size, float eps) {

    sycl::queue& q = *ctx.queue;
    auto*       r_h = reinterpret_cast<sycl::half*>(R_inout);
    const auto* k_h = reinterpret_cast<const sycl::half*>(key_in);
    const auto* v_h = reinterpret_cast<const sycl::half*>(val_in);

    const int hc_dim    = hc * H;
    const int hist_rows = (d_conv - 1) * ngram_size; // 9
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    float* gated_buf  = tmp_buf;
    float* normed_buf = tmp_buf + static_cast<size_t>(M) * hc_dim;

    // 1. Batched per-stream grouped RMSNorm on key & query, signed-sqrt sigmoid gate, gated & norm_conv
    //    Processes ALL M tokens in ONE launch instead of M sequential launches!
    q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M) * hc, 128}, {1, 128}),
        [=](sycl::nd_item<2> item) {
            const int mc  = static_cast<int>(item.get_group(0));
            const int tid = static_cast<int>(item.get_local_id(1));
            const int m   = mc / hc;
            const int c   = mc % hc;
            const int base = c * H;

            const sycl::half* r_m = r_h + static_cast<size_t>(m) * hc_dim + base;
            const sycl::half* k_m = k_h + static_cast<size_t>(m) * hc_dim + base;
            const sycl::half* v_m = v_h + static_cast<size_t>(m) * H;
            float* g_out = gated_buf  + static_cast<size_t>(m) * hc_dim + base;
            float* n_out = normed_buf + static_cast<size_t>(m) * hc_dim + base;

            float ksq = 0.0f, qsq = 0.0f;
            for (int d = tid; d < H; d += 128) {
                float kv = static_cast<float>(k_m[d]);
                float qv = static_cast<float>(r_m[d]);
                ksq += kv * kv;
                qsq += qv * qv;
            }
            float inv_rk = 1.0f / sycl::sqrt(sycl::reduce_over_group(item.get_group(), ksq, sycl::plus<float>{}) / static_cast<float>(H) + eps);
            float inv_rq = 1.0f / sycl::sqrt(sycl::reduce_over_group(item.get_group(), qsq, sycl::plus<float>{}) / static_cast<float>(H) + eps);

            float dot = 0.0f;
            for (int d = tid; d < H; d += 128) {
                float kn = static_cast<float>(k_m[d]) * inv_rk * norm_key[base + d];
                float qn = static_cast<float>(r_m[d]) * inv_rq * norm_query[base + d];
                dot += kn * qn;
            }
            float s = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>{}) * inv_sqrt_h;
            float s_abs = sycl::fabs(s);
            float s_srt = (s >= 0.0f ? 1.0f : -1.0f) * sycl::sqrt(s_abs > 1e-6f ? s_abs : 1e-6f);
            float gate  = 1.0f / (1.0f + sycl::exp(-s_srt));

            float gsq = 0.0f;
            for (int d = tid; d < H; d += 128) {
                float g = static_cast<float>(v_m[d]) * gate;
                g_out[d] = g;
                gsq += g * g;
            }
            float inv_rg = 1.0f / sycl::sqrt(sycl::reduce_over_group(item.get_group(), gsq, sycl::plus<float>{}) / static_cast<float>(H) + eps);
            for (int d = tid; d < H; d += 128) {
                n_out[d] = g_out[d] * inv_rg * norm_conv[base + d];
            }
        });

    // 2. 100% Parallel 16-wide ESIMD dilated causal conv1d FIR filter across ALL (M, hc_dim/16)!
    //    Dilated causal conv1d is a pure FIR filter (no recurrence), so all M tokens run in parallel!
    const int chunks16 = hc_dim / 16;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(chunks16)),
                   [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int m  = static_cast<int>(idx.get_id(0));
        const int c  = static_cast<int>(idx.get_id(1));
        const int ch = c * 16;

        simd<float, 16> conv(0.0f);
        for (int tap = 0; tap < d_conv; ++tap) {
            const int src_m = m - (d_conv - 1 - tap) * ngram_size;
            simd<float, 16> x_tap;
            if (src_m >= 0) {
                x_tap = block_load<float, 16>(normed_buf + static_cast<size_t>(src_m) * hc_dim + ch);
            } else {
                // Read from hist_state[ch + lane, hist_rows + src_m]
                const int hr = hist_rows + src_m;
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    x_tap[l] = hist_state[static_cast<size_t>(ch + l) * hist_rows + hr];
                }
            }
            simd<float, 16> w_tap;
            #pragma unroll
            for (int l = 0; l < 16; ++l) {
                w_tap[l] = conv_w[static_cast<size_t>(ch + l) * d_conv + tap];
            }
            conv += x_tap * w_tap;
        }
        const size_t off = static_cast<size_t>(m) * hc_dim + ch;
        simd<float, 16> silu_c = conv / (1.0f + sycl::ext::intel::esimd::exp(-conv));
        simd<float, 16> rv     = block_load<sycl::half, 16>(r_h + off);
        simd<float, 16> gv     = block_load<float, 16>(gated_buf + off);
        block_store<sycl::half, 16>(r_h + off, simd<sycl::half, 16>(rv + gv + silu_c));
    });

    // 3. Advance hist_state by M tokens (single parallel pass over hc_dim)
    q.parallel_for(sycl::range<1>(hc_dim), [=](sycl::item<1> idx) {
        const int ch = static_cast<int>(idx.get_id(0));
        float* hs = hist_state + static_cast<size_t>(ch) * hist_rows;
        if (M >= hist_rows) {
            for (int r = 0; r < hist_rows; ++r) {
                hs[r] = normed_buf[static_cast<size_t>(M - hist_rows + r) * hc_dim + ch];
            }
        } else {
            for (int r = 0; r < hist_rows - M; ++r) hs[r] = hs[r + M];
            for (int r = 0; r < M; ++r) {
                hs[hist_rows - M + r] = normed_buf[static_cast<size_t>(r) * hc_dim + ch];
            }
        }
    });
}

// ============================================================================
// 16. DFlash2 Parallel Block-Diffusion Draft Kernels (B60 ESIMD/SYCL, Graph-Safe)
// ============================================================================
void dflash2_tap_hc_hidden(
    ExecContext& ctx,
    const half_t* src_R_or_x,
    half_t*       df_taps,
    int tap_slot, int num_taps, int M, int H, int hc) {
    sycl::queue& q = *ctx.queue;
    const auto* src_h = reinterpret_cast<const sycl::half*>(src_R_or_x);
    auto*       dst_h = reinterpret_cast<sycl::half*>(df_taps);
    const int chunks = H / 16;
    const float inv_hc = (hc > 1) ? (1.0f / static_cast<float>(hc)) : 1.0f;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(chunks)),
                   [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int m = static_cast<int>(idx.get_id(0));
        const int c = static_cast<int>(idx.get_id(1));
        const int h = c * 16;
        sycl::half* out_p = dst_h + (static_cast<size_t>(m) * num_taps + tap_slot) * H + h;
        if (hc <= 1) {
            simd<sycl::half, 16> v = block_load<sycl::half, 16>(src_h + static_cast<size_t>(m) * H + h);
            block_store<sycl::half, 16>(out_p, v);
        } else {
            const sycl::half* r_m = src_h + static_cast<size_t>(m) * hc * H;
            simd<float, 16> acc(0.0f);
            for (int s = 0; s < hc; ++s) {
                acc += simd<float, 16>(block_load<sycl::half, 16>(r_m + static_cast<size_t>(s) * H + h));
            }
            block_store<sycl::half, 16>(out_p, simd<sycl::half, 16>(acc * inv_hc));
        }
    });
}

void dflash2_grouped_dynamic_conv_prepare(
    ExecContext& ctx,
    const half_t* x_norm,
    const float*  conv_base,
    const half_t* conv_proj_out,
    half_t*       y_out,
    int B, int H, int group_size) {
    sycl::queue& q = *ctx.queue;
    const auto* x_h    = reinterpret_cast<const sycl::half*>(x_norm);
    const auto* proj_h = reinterpret_cast<const sycl::half*>(conv_proj_out);
    auto*       y_h    = reinterpret_cast<sycl::half*>(y_out);
    const int G = H / group_size;
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(B), static_cast<size_t>(chunks)),
                   [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int t = static_cast<int>(idx.get_id(0));
        const int c = static_cast<int>(idx.get_id(1));
        const int h = c * 16;
        const int g = h / group_size;
        const sycl::half* pt = proj_h + static_cast<size_t>(t) * 4 * G;
        float d0 = static_cast<float>(pt[0 * G + g]);
        float d1 = static_cast<float>(pt[1 * G + g]);
        simd<float, 16> w0 = block_load<float, 16>(conv_base + 0 * H + h) + d0;
        simd<float, 16> w1 = block_load<float, 16>(conv_base + 1 * H + h) + d1;
        simd<float, 16> xc = block_load<sycl::half, 16>(x_h + static_cast<size_t>(t) * H + h);
        simd<float, 16> res = w0 * xc;
        if (t > 0) {
            simd<float, 16> xp = block_load<sycl::half, 16>(x_h + static_cast<size_t>(t - 1) * H + h);
            res += w1 * xp;
        }
        res = sycl::ext::intel::esimd::max(sycl::ext::intel::esimd::min(res, simd<float, 16>(65000.0f)), simd<float, 16>(-65000.0f));
        block_store<sycl::half, 16>(y_h + static_cast<size_t>(t) * H + h, simd<sycl::half, 16>(res));
    });
}

void dflash2_init_block_f32(
    ExecContext& ctx,
    const half_t* anchor_emb,
    const half_t* mask_emb,
    float*        x_f32_out,
    int B, int H) {
    sycl::queue& q = *ctx.queue;
    const auto* a_h = reinterpret_cast<const sycl::half*>(anchor_emb);
    const auto* m_h = reinterpret_cast<const sycl::half*>(mask_emb);
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(B), static_cast<size_t>(chunks)),
                   [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int t = static_cast<int>(idx.get_id(0));
        const int h = static_cast<int>(idx.get_id(1)) * 16;
        const sycl::half* src = (t == 0) ? a_h : m_h;
        simd<float, 16> v = block_load<sycl::half, 16>(src + h);
        block_store<float, 16>(x_f32_out + static_cast<size_t>(t) * H + h, v);
    });
}

void dflash2_rmsnorm_f32_to_f16(
    ExecContext& ctx,
    const float*  x_f32,
    const half_t* weight,
    half_t*       y_f16_out,
    int M, int H, float eps) {
    sycl::queue& q = *ctx.queue;
    const auto* w_h = reinterpret_cast<const sycl::half*>(weight);
    auto*       y_h = reinterpret_cast<sycl::half*>(y_f16_out);
    constexpr int WG = 16;
    sycl::nd_range<1> ndr(static_cast<size_t>(M) * WG, WG);
    q.parallel_for(ndr, [=](sycl::nd_item<1> item) {
        auto slm_sq = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WG]>(item.get_group());
        const int m   = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        const float* xr = x_f32 + static_cast<size_t>(m) * H;
        sycl::half*  yr = y_h   + static_cast<size_t>(m) * H;
        float sq = 0.0f;
        for (int h = tid; h < H; h += WG) {
            float v = xr[h];
            sq += v * v;
        }
        slm_sq[tid] = sq;
        sycl::group_barrier(item.get_group());
        float total_sq = 0.0f;
        for (int i = 0; i < WG; ++i) total_sq += slm_sq[i];
        float inv_rms = 1.0f / sycl::sqrt(total_sq / static_cast<float>(H) + eps);
        for (int h = tid; h < H; h += WG) {
            float out_v = xr[h] * inv_rms * static_cast<float>(w_h[h]);
            yr[h] = static_cast<sycl::half>(out_v);
        }
    });
}

void dflash2_grouped_dynamic_conv_finish(
    ExecContext& ctx,
    const half_t* sub_out,
    const float*  conv_base,
    const half_t* conv_proj_out,
    float*        x_res_inout,
    int B, int H, int group_size) {
    sycl::queue& q = *ctx.queue;
    const auto* s_h    = reinterpret_cast<const sycl::half*>(sub_out);
    const auto* proj_h = reinterpret_cast<const sycl::half*>(conv_proj_out);
    const int G = H / group_size;
    const int chunks = H / 16;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(B), static_cast<size_t>(chunks)),
                   [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int t = static_cast<int>(idx.get_id(0));
        const int c = static_cast<int>(idx.get_id(1));
        const int h = c * 16;
        const int g = h / group_size;
        const sycl::half* pt = proj_h + static_cast<size_t>(t) * 4 * G;
        float d0 = static_cast<float>(pt[2 * G + g]);
        float d1 = static_cast<float>(pt[3 * G + g]);
        simd<float, 16> w0 = block_load<float, 16>(conv_base + 2 * H + h) + d0;
        simd<float, 16> w1 = block_load<float, 16>(conv_base + 3 * H + h) + d1;
        simd<float, 16> sc = block_load<sycl::half, 16>(s_h + static_cast<size_t>(t) * H + h);
        simd<float, 16> rv = block_load<float, 16>(x_res_inout + static_cast<size_t>(t) * H + h);
        simd<float, 16> res = rv + w0 * sc;
        if (t > 0) {
            simd<float, 16> sp = block_load<sycl::half, 16>(s_h + static_cast<size_t>(t - 1) * H + h);
            res += w1 * sp;
        }
        block_store<float, 16>(x_res_inout + static_cast<size_t>(t) * H + h, res);
    });
}

void dflash2_kv_append_and_rope(
    ExecContext& ctx,
    const half_t* k_in,
    const half_t* v_in,
    const half_t* k_norm_w,
    half_t*       k_cache_layer,
    half_t*       v_cache_layer,
    int M, int start_pos, const int32_t* dev_start_pos,
    int sliding_window, int num_kv_heads, int head_dim,
    float rope_theta, float eps) {
    sycl::queue& q = *ctx.queue;
    const auto* k_h  = reinterpret_cast<const sycl::half*>(k_in);
    const auto* v_h  = reinterpret_cast<const sycl::half*>(v_in);
    const auto* kn_h = reinterpret_cast<const sycl::half*>(k_norm_w);
    auto*       kc_h = reinterpret_cast<sycl::half*>(k_cache_layer);
    auto*       vc_h = reinterpret_cast<sycl::half*>(v_cache_layer);
    const int kv_dim = num_kv_heads * head_dim;
    const int half_d = head_dim / 2;

    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(num_kv_heads)),
                   [=](sycl::item<2> idx) {
        const int m  = static_cast<int>(idx.get_id(0));
        const int kh = static_cast<int>(idx.get_id(1));
        const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
        const int pos  = base_pos + m;
        const int slot = pos % sliding_window;
        const sycl::half* ks = k_h + static_cast<size_t>(m) * kv_dim + kh * head_dim;
        const sycl::half* vs = v_h + static_cast<size_t>(m) * kv_dim + kh * head_dim;
        sycl::half* kd = kc_h + static_cast<size_t>(slot) * kv_dim + kh * head_dim;
        sycl::half* vd = vc_h + static_cast<size_t>(slot) * kv_dim + kh * head_dim;

        float tmp[256];
        float sq = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            float val = static_cast<float>(ks[d]);
            tmp[d] = val;
            sq += val * val;
            vd[d] = vs[d];
        }
        if (kn_h != nullptr) {
            float inv_rms = 1.0f / sycl::sqrt(sq / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) tmp[d] = tmp[d] * inv_rms * static_cast<float>(kn_h[d]);
        }
        for (int d = 0; d < half_d; ++d) {
            float freq = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
            float ang  = static_cast<float>(pos) * freq;
            float cv = sycl::cos(ang), sv = sycl::sin(ang);
            float x0 = tmp[d], x1 = tmp[d + half_d];
            kd[d]          = static_cast<sycl::half>(x0 * cv - x1 * sv);
            kd[d + half_d] = static_cast<sycl::half>(x0 * sv + x1 * cv);
        }
    });
}

void dflash2_sliding_gqa_attention(
    ExecContext& ctx,
    const half_t* q_in,
    const half_t* k_blk,
    const half_t* v_blk,
    const half_t* q_norm_w,
    const half_t* k_norm_w,
    const half_t* k_cache_layer,
    const half_t* v_cache_layer,
    half_t*       attn_out,
    int B, int ctx_pos, const int32_t* dev_ctx_pos,
    int sliding_window, int num_q_heads, int num_kv_heads, int head_dim,
    bool causal, float rope_theta, float eps) {
    sycl::queue& q = *ctx.queue;
    const auto* q_h  = reinterpret_cast<const sycl::half*>(q_in);
    auto*       kb_h = const_cast<sycl::half*>(reinterpret_cast<const sycl::half*>(k_blk));
    const auto* vb_h = reinterpret_cast<const sycl::half*>(v_blk);
    const auto* qn_h = reinterpret_cast<const sycl::half*>(q_norm_w);
    const auto* kn_h = reinterpret_cast<const sycl::half*>(k_norm_w);
    const auto* kc_h = reinterpret_cast<const sycl::half*>(k_cache_layer);
    const auto* vc_h = reinterpret_cast<const sycl::half*>(v_cache_layer);
    auto*       o_h  = reinterpret_cast<sycl::half*>(attn_out);
    const int q_dim  = num_q_heads  * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int half_d = head_dim / 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // 1. In-place QK-norm + RoPE on ephemeral block K [B, kv_dim]
    q.parallel_for(sycl::range<2>(static_cast<size_t>(B), static_cast<size_t>(num_kv_heads)),
                   [=](sycl::item<2> idx) {
        const int t  = static_cast<int>(idx.get_id(0));
        const int kh = static_cast<int>(idx.get_id(1));
        const int c_pos = dev_ctx_pos ? *dev_ctx_pos : ctx_pos;
        const int pos   = c_pos + t;
        sycl::half* kp  = kb_h + static_cast<size_t>(t) * kv_dim + kh * head_dim;
        float tmp[256];
        float sq = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            float val = static_cast<float>(kp[d]);
            tmp[d] = val;
            sq += val * val;
        }
        if (kn_h != nullptr) {
            float inv_rms = 1.0f / sycl::sqrt(sq / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) tmp[d] = tmp[d] * inv_rms * static_cast<float>(kn_h[d]);
        }
        for (int d = 0; d < half_d; ++d) {
            float freq = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
            float ang  = static_cast<float>(pos) * freq;
            float cv = sycl::cos(ang), sv = sycl::sin(ang);
            float x0 = tmp[d], x1 = tmp[d + half_d];
            kp[d]          = static_cast<sycl::half>(x0 * cv - x1 * sv);
            kp[d + half_d] = static_cast<sycl::half>(x0 * sv + x1 * cv);
        }
    });

    // 2. Online-softmax FlashAttention over [sliding_window ring KV || ephemeral block KV]
    //    For D=128, simd<float, 128> = 8 GRFs -> zero spills, 128 threads (B=8 x H_q=16) on 160 XVEs!
    if (head_dim == 128) {
        const float neg_log_theta_over_d = -std::log(rope_theta) / 128.0f;
        const size_t total_threads = static_cast<size_t>(B) * static_cast<size_t>(num_q_heads);
        q.parallel_for(sycl::range<1>(total_threads),
                       [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
            const int gid = static_cast<int>(idx.get_id(0));
            const int t   = gid / num_q_heads;
            const int qh  = gid % num_q_heads;
            const int kh  = qh / gqa_ratio;
            const int c_pos     = dev_ctx_pos ? *dev_ctx_pos : ctx_pos;
            const int ctx_len   = (c_pos > 0 && sliding_window - 1 - t > 0)
                ? ((c_pos < sliding_window - 1 - t) ? c_pos : sliding_window - 1 - t) : 0;
            const int ctx_start = c_pos - ctx_len;
            const int n_blk     = causal ? t + 1 : B;
            const int pos       = c_pos + t;
            const sycl::half* qp = q_h + static_cast<size_t>(t) * q_dim + qh * 128;
            simd<float, 64> q0 = block_load<sycl::half, 64>(qp);
            simd<float, 64> q1 = block_load<sycl::half, 64>(qp + 64);
            if (qn_h != nullptr) {
                float sq = sycl::ext::intel::esimd::reduce<float>(q0 * q0 + q1 * q1, std::plus<>{});
                float inv_rms = 1.0f / sycl::ext::intel::esimd::sqrt(sq / 128.0f + eps);
                simd<float, 64> qw0 = block_load<sycl::half, 64>(qn_h);
                simd<float, 64> qw1 = block_load<sycl::half, 64>(qn_h + 64);
                q0 = q0 * inv_rms * qw0;
                q1 = q1 * inv_rms * qw1;
            }
            // NeoX RoPE on q0[0..63] / q1[0..63] in 32-wide ESIMD math chunks
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int off = c * 32;
                simd<float, 32> a0 = q0.select<32, 1>(off);
                simd<float, 32> a1 = q1.select<32, 1>(off);
                simd<float, 32> d_idx(static_cast<float>(2 * off), 2.0f);
                simd<float, 32> freq = sycl::ext::intel::esimd::exp(d_idx * neg_log_theta_over_d);
                simd<float, 32> ang  = freq * static_cast<float>(pos);
                simd<float, 32> cv   = sycl::ext::intel::esimd::cos(ang);
                simd<float, 32> sv   = sycl::ext::intel::esimd::sin(ang);
                q0.select<32, 1>(off) = a0 * cv - a1 * sv;
                q1.select<32, 1>(off) = a0 * sv + a1 * cv;
            }

            float m_val = -1e30f;
            float l_val = 0.0f;
            simd<float, 64> o0(0.0f);
            simd<float, 64> o1(0.0f);

            const int total_keys = ctx_len + n_blk;
            for (int i = 0; i < total_keys; ++i) {
                const sycl::half* kp;
                const sycl::half* vp;
                if (i < ctx_len) {
                    int slot = (ctx_start + i) % sliding_window;
                    kp = kc_h + static_cast<size_t>(slot) * kv_dim + kh * 128;
                    vp = vc_h + static_cast<size_t>(slot) * kv_dim + kh * 128;
                } else {
                    int bt = i - ctx_len;
                    kp = kb_h + static_cast<size_t>(bt) * kv_dim + kh * 128;
                    vp = vb_h + static_cast<size_t>(bt) * kv_dim + kh * 128;
                }
                simd<float, 64> k0 = block_load<sycl::half, 64>(kp);
                simd<float, 64> k1 = block_load<sycl::half, 64>(kp + 64);
                float score = sycl::ext::intel::esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) * scale;
                float m_new = (score > m_val) ? score : m_val;
                float alpha = sycl::ext::intel::esimd::exp(m_val - m_new);
                float p     = sycl::ext::intel::esimd::exp(score - m_new);
                l_val = l_val * alpha + p;
                simd<float, 64> v0 = block_load<sycl::half, 64>(vp);
                simd<float, 64> v1 = block_load<sycl::half, 64>(vp + 64);
                o0 = o0 * alpha + v0 * p;
                o1 = o1 * alpha + v1 * p;
                m_val = m_new;
            }
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            sycl::half* op = o_h + static_cast<size_t>(t) * q_dim + qh * 128;
            block_store<sycl::half, 64>(op,      simd<sycl::half, 64>(o0 * inv_l));
            block_store<sycl::half, 64>(op + 64, simd<sycl::half, 64>(o1 * inv_l));
        });
    } else {
        q.parallel_for(sycl::range<2>(static_cast<size_t>(B), static_cast<size_t>(num_q_heads)),
                       [=](sycl::item<2> idx) {
            const int t  = static_cast<int>(idx.get_id(0));
            const int qh = static_cast<int>(idx.get_id(1));
            const int kh = qh / gqa_ratio;
            const int c_pos     = dev_ctx_pos ? *dev_ctx_pos : ctx_pos;
            const int ctx_len   = (c_pos > 0 && sliding_window - 1 - t > 0)
                ? ((c_pos < sliding_window - 1 - t) ? c_pos : sliding_window - 1 - t) : 0;
            const int ctx_start = c_pos - ctx_len;
            const int n_blk     = causal ? t + 1 : B;
            const int pos       = c_pos + t;
            float qv[256], oa[256];
            float sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float val = static_cast<float>(q_h[static_cast<size_t>(t) * q_dim + qh * head_dim + d]);
                qv[d] = val; oa[d] = 0.0f; sq += val * val;
            }
            if (qn_h != nullptr) {
                float inv_rms = 1.0f / sycl::sqrt(sq / static_cast<float>(head_dim) + eps);
                for (int d = 0; d < head_dim; ++d) qv[d] = qv[d] * inv_rms * static_cast<float>(qn_h[d]);
            }
            for (int d = 0; d < half_d; ++d) {
                float freq = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
                float ang  = static_cast<float>(pos) * freq;
                float cv = sycl::cos(ang), sv = sycl::sin(ang);
                float x0 = qv[d], x1 = qv[d + half_d];
                qv[d]          = x0 * cv - x1 * sv;
                qv[d + half_d] = x0 * sv + x1 * cv;
            }
            float m_val = -1e30f, l_val = 0.0f;
            const int total_keys = ctx_len + n_blk;
            for (int i = 0; i < total_keys; ++i) {
                const sycl::half* kp = (i < ctx_len)
                    ? (kc_h + static_cast<size_t>((ctx_start + i) % sliding_window) * kv_dim + kh * head_dim)
                    : (kb_h + static_cast<size_t>(i - ctx_len) * kv_dim + kh * head_dim);
                const sycl::half* vp = (i < ctx_len)
                    ? (vc_h + static_cast<size_t>((ctx_start + i) % sliding_window) * kv_dim + kh * head_dim)
                    : (vb_h + static_cast<size_t>(i - ctx_len) * kv_dim + kh * head_dim);
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qv[d] * static_cast<float>(kp[d]);
                float score = dot * scale;
                float m_new = (score > m_val) ? score : m_val;
                float alpha = sycl::exp(m_val - m_new);
                float p     = sycl::exp(score - m_new);
                l_val = l_val * alpha + p;
                for (int d = 0; d < head_dim; ++d) oa[d] = oa[d] * alpha + static_cast<float>(vp[d]) * p;
                m_val = m_new;
            }
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            sycl::half* dst = o_h + static_cast<size_t>(t) * q_dim + qh * head_dim;
            for (int d = 0; d < head_dim; ++d) dst[d] = static_cast<sycl::half>(oa[d] * inv_l);
        });
    }
}

void dflash2_lm_head_topk(
    ExecContext& ctx,
    const half_t* x_norm,
    const PackedWeightMatrix& lm_head,
    half_t*       logits_scratch,
    float*        partial_vals,
    int32_t*      partial_idxs,
    int32_t*      topk_ids_out,
    float*        topk_vals_out,
    int M, int vocab_size, int top_k) {
    sycl::queue& q = *ctx.queue;
    if (lm_head.format == QuantFormat::Q6_K_B60_VNNI2 && lm_head.N >= 16384 && M <= 8 && top_k == 16) {
        launch_qwen_q6k_decode_nosplit_batch_topk16_b60(
            q, reinterpret_cast<const sycl::half*>(x_norm), lm_head.data, lm_head.data_hi,
            reinterpret_cast<const sycl::half*>(lm_head.scales),
            reinterpret_cast<const sycl::half*>(lm_head.bias),
            M, lm_head.N, lm_head.K, vocab_size, partial_vals, partial_idxs, topk_ids_out, topk_vals_out);
        return;
    }

    linear_forward(ctx, x_norm, lm_head, nullptr, logits_scratch, M);

    // Parallel SLM Top-K selection per token (WG=64 threads per token -> 64*7=448 threads, graph-safe!)
    const auto* lg_h = reinterpret_cast<const sycl::half*>(logits_scratch);
    constexpr int WG = 64;
    sycl::nd_range<1> ndr(static_cast<size_t>(M) * WG, WG);
    q.parallel_for(ndr, [=](sycl::nd_item<1> item) {
        auto slm_vals = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WG * 16]>(item.get_group());
        auto slm_idxs = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[WG * 16]>(item.get_group());
        const int m   = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        const sycl::half* row = lg_h + static_cast<size_t>(m) * vocab_size;
        const int eff_k = (top_k <= 16) ? top_k : 16;

        float   lv[16];
        int32_t li[16];
        for (int k = 0; k < eff_k; ++k) { lv[k] = -1e30f; li[k] = 0; }
        for (int v = tid; v < vocab_size; v += WG) {
            float val = static_cast<float>(row[v]);
            if (val > lv[eff_k - 1]) {
                lv[eff_k - 1] = val;
                li[eff_k - 1] = v;
                for (int j = eff_k - 1; j > 0 && lv[j] > lv[j - 1]; --j) {
                    float tv = lv[j]; lv[j] = lv[j - 1]; lv[j - 1] = tv;
                    int32_t ti = li[j]; li[j] = li[j - 1]; li[j - 1] = ti;
                }
            }
        }
        for (int k = 0; k < eff_k; ++k) {
            slm_vals[tid * 16 + k] = lv[k];
            slm_idxs[tid * 16 + k] = li[k];
        }
        sycl::group_barrier(item.get_group());

        if (tid == 0) {
            float   gv[16];
            int32_t gi[16];
            for (int k = 0; k < eff_k; ++k) { gv[k] = -1e30f; gi[k] = 0; }
            for (int t = 0; t < WG; ++t) {
                for (int k = 0; k < eff_k; ++k) {
                    float val = slm_vals[t * 16 + k];
                    int32_t id = slm_idxs[t * 16 + k];
                    if (val > gv[eff_k - 1]) {
                        gv[eff_k - 1] = val;
                        gi[eff_k - 1] = id;
                        for (int j = eff_k - 1; j > 0 && gv[j] > gv[j - 1]; --j) {
                            float tv = gv[j]; gv[j] = gv[j - 1]; gv[j - 1] = tv;
                            int32_t ti = gi[j]; gi[j] = gi[j - 1]; gi[j - 1] = ti;
                        }
                    } else {
                        break; // thread t's list is sorted descending
                    }
                }
            }
            for (int k = 0; k < eff_k; ++k) {
                topk_vals_out[m * top_k + k] = gv[k];
                topk_ids_out [m * top_k + k] = gi[k];
            }
        }
    });
}

void dflash2_candidate_selector(
    ExecContext& ctx,
    const int32_t* topk_ids,
    const float*   topk_vals,
    const half_t*  sel_h,
    const uint8_t* pred_cb_data,
    bool           pred_is_q8,
    const uint8_t* succ_cb_data,
    bool           succ_is_q8,
    const int32_t* anchor_id_dev,
    int32_t*       draft_ids_out,
    float*         draft_confs_out,
    int num_pos, int top_k, int vocab_size, int rank) {
    sycl::queue& q = *ctx.queue;
    const auto* h_h = reinterpret_cast<const sycl::half*>(sel_h);
    constexpr int WG = 16; // 1 thread per candidate (top_k <= 16)
    sycl::nd_range<1> ndr(WG, WG);

    q.parallel_for(ndr, [=](sycl::nd_item<1> item) {
        auto slm_u      = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[256]>(item.get_group());
        auto slm_scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(item.get_group());
        auto slm_prev   = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[1]>(item.get_group());
        const int tid = static_cast<int>(item.get_local_id(0));
        const int eff_rank = (rank <= 256) ? rank : 256;
        const int nb = eff_rank / 32;

        if (tid == 0) slm_prev[0] = anchor_id_dev[0];
        sycl::group_barrier(item.get_group());

        for (int t = 0; t < num_pos; ++t) {
            int32_t prev_id = sycl::clamp(slm_prev[0], 0, vocab_size - 1);
            const sycl::half* ht = h_h + static_cast<size_t>(t) * rank;

            // Load pred_cb[prev_id] * sel_h[t] into SLM u[0..rank-1] cooperatively across 16 threads
            if (pred_is_q8) {
                const uint8_t* prow = pred_cb_data + static_cast<size_t>(prev_id) * nb * 34;
                for (int r = tid; r < eff_rank; r += WG) {
                    int b = r >> 5;
                    int j = r & 31;
                    uint16_t d_bits = static_cast<uint16_t>(prow[b * 34]) | (static_cast<uint16_t>(prow[b * 34 + 1]) << 8);
                    sycl::half dh = sycl::bit_cast<sycl::half>(d_bits);
                    int8_t qv = static_cast<int8_t>(prow[b * 34 + 2 + j]);
                    slm_u[r] = static_cast<float>(dh) * static_cast<float>(qv) * static_cast<float>(ht[r]);
                }
            } else {
                const auto* prow = reinterpret_cast<const sycl::half*>(pred_cb_data) + static_cast<size_t>(prev_id) * rank;
                for (int r = tid; r < eff_rank; r += WG) {
                    slm_u[r] = static_cast<float>(prow[r]) * static_cast<float>(ht[r]);
                }
            }
            sycl::group_barrier(item.get_group());

            // Each thread c computes score[c] = topk_vals[t, c] + dot(u, succ_cb[cand_c])
            float my_score = -1e30f;
            if (tid < top_k) {
                int32_t cand = sycl::clamp(topk_ids[t * top_k + tid], 0, vocab_size - 1);
                float dot = 0.0f;
                if (succ_is_q8) {
                    const uint8_t* srow = succ_cb_data + static_cast<size_t>(cand) * nb * 34;
                    for (int b = 0; b < nb; ++b) {
                        uint16_t d_bits = static_cast<uint16_t>(srow[b * 34]) | (static_cast<uint16_t>(srow[b * 34 + 1]) << 8);
                        float d = static_cast<float>(sycl::bit_cast<sycl::half>(d_bits));
                        const int8_t* qs = reinterpret_cast<const int8_t*>(srow + b * 34 + 2);
                        float bsum = 0.0f;
                        for (int j = 0; j < 32; ++j) bsum += slm_u[b * 32 + j] * static_cast<float>(qs[j]);
                        dot += d * bsum;
                    }
                } else {
                    const auto* srow = reinterpret_cast<const sycl::half*>(succ_cb_data) + static_cast<size_t>(cand) * rank;
                    for (int r = 0; r < eff_rank; ++r) dot += slm_u[r] * static_cast<float>(srow[r]);
                }
                my_score = topk_vals[t * top_k + tid] + dot;
            }
            slm_scores[tid] = my_score;
            sycl::group_barrier(item.get_group());

            if (tid == 0) {
                float best_s = -1e30f;
                int best_c = 0;
                for (int c = 0; c < top_k; ++c) {
                    if (slm_scores[c] > best_s) { best_s = slm_scores[c]; best_c = c; }
                }
                float sum_e = 0.0f;
                for (int c = 0; c < top_k; ++c) sum_e += sycl::exp(slm_scores[c] - best_s);
                int32_t chosen = topk_ids[t * top_k + best_c];
                draft_ids_out[t]   = chosen;
                draft_confs_out[t] = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
                slm_prev[0]        = chosen;
            }
            sycl::group_barrier(item.get_group());
        }
    });
}

} // namespace carbide::kernels

#endif // CARBIDE_USE_SYCL
