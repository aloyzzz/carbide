#pragma once

#include "carbide/kv_cache.hpp"
#include "carbide/model_config.hpp"
#include "carbide/types.hpp"

#include <cstdint>

#ifdef CARBIDE_USE_SYCL
#include <sycl/sycl.hpp>
#endif

namespace carbide {

// ============================================================================
// Execution Context (SYCL Queue on B60 or Lightweight Host Context on CPU_REF)
// ============================================================================
struct ExecContext {
#ifdef CARBIDE_USE_SYCL
    sycl::queue* queue = nullptr;
#endif
    bool use_w4a8_prefill = true;
    int  default_split_k  = 8;
};

// ============================================================================
// Unified Kernel Dispatch API
// Automatically selects:
//   - W4_B60_VNNI2_G32 (Lossless Q4_K) / G128 -> Split-K SLM (M=1) or XMX DPAS (M>=2)
//   - Q6_K_B60_VNNI2 (Lossless Q6_K for Q4_K_M/Q4_K_L v_proj, down_proj, lm_head)
//   - Q8_0_B60_VNNI2/4 (Lossless Q8_0 for Q4_K_L embd/lm_head, Qwen4 GDN)
//   - W4A8_B60_VNNI4 (M >= 32 s8 DPAS, 197 TOPS)
// ============================================================================
namespace kernels {

// 1. Unified Quantized Linear Projection: C[M, N] = A[M, K] * W^T + Bias + Residual
void linear_forward(
    ExecContext& ctx,
    const half_t* A,               // [M, K]
    const PackedWeightMatrix& W,   // Q4_K_G32, W4_G128, Q6_K, Q8_0, W4A8, or F16
    const half_t* Residual,        // [M, N] optional or nullptr
    half_t* C_out,                 // [M, N]
    int M);

// 2. Fused Gate + Up + SwiGLU Projection: Y[M, N_ff] = SiLU(X * W_gate^T) * (X * W_up^T)
void fused_swiglu_forward(
    ExecContext& ctx,
    const half_t* X,                  // [M, K]
    const PackedWeightMatrix& W_gu,   // W4_B60_SWIGLU_VNNI2_G32 or G128
    half_t* Y_out,                    // [M, N_ff]
    int M);

// 3. Fused RMSNorm (with optional zero-centered Qwen4 norm & dynamic INT8 quant for W4A8)
void fused_rmsnorm(
    ExecContext& ctx,
    const half_t* X,           // [M, H]
    const half_t* Weight,      // [H]
    half_t* Y_out,             // [M, H]
    int8_t* Y_i8_out,          // [M, H] optional for W4A8 (nullptr to skip)
    float*  Y_scale_out,       // [M] optional per-token scale
    int M, int H, float eps, bool zero_centered = false);

// 4. Fused QK-Norm (Qwen3/4) + RoPE (with YaRN) + Paged KV-Cache Write
void fused_qknorm_rope_kv_write(
    ExecContext& ctx,
    half_t* QKV,               // [M, (H_q + 2*H_kv) * D] in-place Q/K norm & RoPE
    const half_t* Q_norm_w,    // [D] or nullptr (Qwen2.5)
    const half_t* K_norm_w,    // [D] or nullptr (Qwen2.5)
    PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    const QwenModelConfig& cfg);

// 5. GQA FlashAttention (Prefill M > 1) & GQA FlashDecoding (Decode M = 1)
void gqa_attention_forward(
    ExecContext& ctx,
    const half_t* Q,           // [M, H_q * D]
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    half_t* O_out,             // [M, H_q * D]
    const QwenModelConfig& cfg);

// 6. MoE Router Top-K Softmax (Qwen3-MoE & Qwen4-MoE)
void moe_router_topk(
    ExecContext& ctx,
    const half_t* Router_logits, // [M, num_experts]
    int32_t* topk_ids,           // [M, K_top]
    float*   topk_weights,       // [M, K_top]
    int M, int num_experts, int k_top, bool norm_topk_prob = true);

// 7. Qwen4 Fused 4-Branch Hyper-Connection (GR) + Zero-Centered RMSNorm
void qwen4_fused_hyperconn_rmsnorm(
    ExecContext& ctx,
    const fp8_e4m3fn_t* H_branches, // [M, 4, H] FP8 4-branch residual stream
    const float* alpha_weights,     // [4] branch mix weights
    const half_t* norm_weight,      // [H]
    half_t* x_norm_out,             // [M, H]
    int M, int H, float eps);

// 8. Qwen4 Gated DeltaNet (GDN) Single-Pass Decode Step (128x128 SLM state)
void qwen4_gdn_decode_step(
    ExecContext& ctx,
    const half_t* q_in,        // [H_v, D]
    const half_t* k_in,        // [H_v, D]
    const half_t* v_in,        // [H_v, D]
    const float*  alpha_decay, // [H_v] decay gate
    const float*  beta_update, // [H_v] delta-rule update gate
    const half_t* z_out_gate,  // [H_v, D] sigmoid output gate
    float* state_s,            // [H_v, D, D] in-place recurrent state S_t
    half_t* o_out,             // [H_v, D]
    int num_v_heads, int head_dim);

// 9. Qwen4 Two-Stage QSA Sparse Indexer Top-K Block Selection
void qwen4_qsa_indexer_topk(
    ExecContext& ctx,
    const half_t* idx_q,       // [4, 128]
    const int8_t* idx_k_blocks,// [num_blocks, 128] INT8 block summaries
    const half_t* idx_k_scales,// [num_blocks]
    int num_blocks,
    int top_k_blocks,          // e.g. 512 blocks (= 2048 tokens)
    int32_t* selected_blocks); // [top_k_blocks]

// 10. Embedding Lookup (Supports F16, Q6_K [Q4_K_M], and Q8_0 [Q4_K_L])
void embedding_lookup(
    ExecContext& ctx,
    const PackedWeightMatrix& embd,
    const int32_t* token_ids,
    int M,
    half_t* out_hidden);

// ============================================================================
// Direct B60 ESIMD Launchers (Defined in src/kernels/esimd/qwen_esimd_b60.cpp)
// ============================================================================
#ifdef CARBIDE_USE_SYCL
template <int GROUP_SIZE>
void launch_qwen_w4a16_gemm_b60(
    sycl::queue& q,
    const sycl::half* A, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K);

template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_gu_packed,
    const sycl::half* Scales_gu, const sycl::half* Szps_gu,
    sycl::half* Y_out, int N_ff, int K);

template <int GROUP_SIZE>
void launch_qwen_w4a8_gemm_b60(
    sycl::queue& q,
    const int8_t* A_i8, const float* A_scales,
    const uint8_t* W_vnni4, const sycl::half* W_scales,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K);

template <int SPLIT_K>
void launch_qwen_q6k_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

template <int SPLIT_K>
void launch_qwen_q8_0_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const int8_t* W_i8,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);
#endif

} // namespace kernels
} // namespace carbide
