// ============================================================================
// File: src/kernels/esimd/qwen_fused_ops_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21) — Default GRF Mode TU
//
// Implements:
//   - Fused RMSNorm (+ optional dynamic INT8 quant for W4A8 prefill)
//   - Fused QK-Norm + RoPE (with YaRN) + Paged KV-Cache Write (FP16 / K8V8)
//   - GQA FlashDecoding (group-shared KV loads, register-resident queries)
//   - Qwen4 Fused Hyper-Connection + Zero-Centered RMSNorm
//   - Qwen4 Gated DeltaNet (GDN) Single-Pass Decode (1 WG per head, SLM state)
//   - Unified SYCL dispatch glue to qwen_esimd_b60.cpp
// ============================================================================

#ifdef CARBIDE_USE_SYCL

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "carbide/kernels.hpp"

#include <algorithm>
#include <cmath>

using namespace sycl::ext::intel::esimd;

namespace carbide::kernels {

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
        if (M == 1) {
            int sk = select_split_k(W.N, W.K, 32);
            if (sk == 16) {
                launch_qwen_w4a16_decode_splitk_b60<16, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K);
            } else if (sk == 4) {
                launch_qwen_w4a16_decode_splitk_b60<4, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K);
            } else {
                launch_qwen_w4a16_decode_splitk_b60<8, 32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K);
            }
        } else {
            launch_qwen_w4a16_gemm_b60<32>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K);
        }
        return;
    }

    if (W.format == QuantFormat::W4_B60_VNNI2_G128) {
        if (M == 1) {
            launch_qwen_w4a16_decode_splitk_b60<8, 128>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, W.N, W.K);
        } else {
            launch_qwen_w4a16_gemm_b60<128>(q, A_h, W.data, Sc_h, Szp_h, B_h, R_h, C_h, M, W.N, W.K);
        }
        return;
    }

    if (W.format == QuantFormat::Q6_K_B60_VNNI2) {
        for (int m = 0; m < M; ++m) {
            launch_qwen_q6k_decode_splitk_b60<8>(
                q, A_h + m * W.K, W.data, W.data_hi, Sc_h, B_h,
                R_h ? (R_h + m * W.N) : nullptr, C_h + m * W.N, W.N, W.K);
        }
        return;
    }

    if (W.format == QuantFormat::Q8_0_B60_VNNI2) {
        const auto* W_i8 = reinterpret_cast<const int8_t*>(W.data);
        for (int m = 0; m < M; ++m) {
            launch_qwen_q8_0_decode_splitk_b60<8>(
                q, A_h + m * W.K, W_i8, Sc_h, B_h,
                R_h ? (R_h + m * W.N) : nullptr, C_h + m * W.N, W.N, W.K);
        }
        return;
    }

    // Fallback F16 linear
    const auto* W_h = reinterpret_cast<const sycl::half*>(W.data);
    q.parallel_for(sycl::range<2>(M, W.N), [=](sycl::item<2> idx) {
        int m = idx.get_id(0);
        int n = idx.get_id(1);
        float acc = 0.0f;
        for (int k = 0; k < W.K; ++k) {
            acc += static_cast<float>(A_h[m * W.K + k]) * static_cast<float>(W_h[n * W.K + k]);
        }
        if (B_h) acc += static_cast<float>(B_h[n]);
        if (R_h) acc += static_cast<float>(R_h[m * W.N + n]);
        C_h[m * W.N + n] = static_cast<sycl::half>(acc);
    });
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

    for (int m = 0; m < M; ++m) {
        if (W_gu.group_size == 32) {
            launch_qwen_w4a16_fused_swiglu_decode_b60<8, 32>(
                q, X_h + m * W_gu.K, W_gu.data, Sc_h, Szp_h, Y_h + m * W_gu.N, W_gu.N, W_gu.K);
        } else {
            launch_qwen_w4a16_fused_swiglu_decode_b60<8, 128>(
                q, X_h + m * W_gu.K, W_gu.data, Sc_h, Szp_h, Y_h + m * W_gu.N, W_gu.N, W_gu.K);
        }
    }
}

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

    q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
        const int m = idx.get_id(0);
        const sycl::half* x_row = X_h + m * H;
        sycl::half*       y_row = Y_h + m * H;

        float sum_sq = 0.0f;
        for (int k = 0; k < H; k += 16) {
            simd<float, 16> xv = block_load<sycl::half, 16>(x_row + k);
            sum_sq += sycl::ext::intel::esimd::reduce<float>(xv * xv, std::plus<>{});
        }
        float inv_rms = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(H) + eps);

        float amax = 0.0f;
        for (int k = 0; k < H; k += 16) {
            simd<float, 16> xv = block_load<sycl::half, 16>(x_row + k);
            simd<float, 16> wv = block_load<sycl::half, 16>(W_h + k);
            if (zero_centered) wv += 1.0f;
            simd<float, 16> yv = xv * inv_rms * wv;
            block_store<sycl::half, 16>(y_row + k, simd<sycl::half, 16>(yv));
            if (Y_i8_out != nullptr) {
                simd<float, 16> av = abs(yv);
                float lane_max = sycl::ext::intel::esimd::hmax<float>(av);
                amax = sycl::max(amax, lane_max);
            }
        }

        if (Y_i8_out != nullptr && Y_scale_out != nullptr) {
            float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            Y_scale_out[m] = sc;
            int8_t* y_i8_row = Y_i8_out + m * H;
            for (int k = 0; k < H; k += 16) {
                simd<float, 16> yv = block_load<sycl::half, 16>(y_row + k);
                simd<int32_t, 16> qv = convert<int32_t>(yv * inv_sc);
                qv = max(min(qv, 127), -127);
                block_store<int8_t, 16>(y_i8_row + k, convert<int8_t>(qv));
            }
        }
    });
}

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

    // 1 workgroup per V-head (32 WGs for Qwen4-A3B, 48 for Flash-Next)
    // 16 threads per WG -> each thread owns head_dim/16 rows of S_t
    sycl::queue& q = *ctx.queue;
    const auto* q_h = reinterpret_cast<const sycl::half*>(q_in);
    const auto* k_h = reinterpret_cast<const sycl::half*>(k_in);
    const auto* v_h = reinterpret_cast<const sycl::half*>(v_in);
    const auto* z_h = reinterpret_cast<const sycl::half*>(z_out_gate);
    auto*       o_h = reinterpret_cast<sycl::half*>(o_out);

    sycl::nd_range<1> range(num_v_heads * 16, 16);
    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int h   = item.get_group(0);
        const int tid = item.get_local_id(0);
        const int rows_per_thr = head_dim / 16;
        const float alpha = alpha_decay[h];
        const float beta  = beta_update[h];

        float* S_head = state_s + h * head_dim * head_dim;
        const sycl::half* qv = q_h + h * head_dim;
        const sycl::half* kv = k_h + h * head_dim;
        const sycl::half* vv = v_h + h * head_dim;
        const sycl::half* zv = z_h + h * head_dim;
        sycl::half*       ov = o_h + h * head_dim;

        // Each thread updates its assigned output rows r of S_t (row = output dim, col = key dim)
        for (int rr = 0; rr < rows_per_thr; ++rr) {
            int r = tid * rows_per_thr + rr;
            float* s_row = S_head + r * head_dim;

            // 1. Compute S_{t-1}[r, :] . k_t
            float sk = 0.0f;
            for (int c = 0; c < head_dim; c += 16) {
                simd<float, 16> sv = block_load<float, 16>(s_row + c);
                simd<float, 16> k_chunk = block_load<sycl::half, 16>(kv + c);
                sk += sycl::ext::intel::esimd::reduce<float>(sv * k_chunk, std::plus<>{});
            }

            float delta = beta * (static_cast<float>(vv[r]) - sk);

            // 2. Delta-rule state update & output dot product o_t[r] = S_t[r, :] . q_t
            float out_r = 0.0f;
            for (int c = 0; c < head_dim; c += 16) {
                simd<float, 16> sv = block_load<float, 16>(s_row + c);
                simd<float, 16> k_chunk = block_load<sycl::half, 16>(kv + c);
                simd<float, 16> q_chunk = block_load<sycl::half, 16>(qv + c);
                sv = alpha * sv + delta * k_chunk;
                block_store<float, 16>(s_row + c, sv);
                out_r += sycl::ext::intel::esimd::reduce<float>(sv * q_chunk, std::plus<>{});
            }

            // 3. Apply sigmoid output gate
            float z_val = static_cast<float>(zv[r]);
            float sig_z = 1.0f / (1.0f + sycl::exp(-z_val));
            ov[r] = static_cast<sycl::half>(out_r * sig_z);
        }
    });
}

} // namespace carbide::kernels

#endif // CARBIDE_USE_SYCL
