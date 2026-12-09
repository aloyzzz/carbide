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
// Device-Resident MoE Expert Pointer Table (Built Once at Model Load)
// Eliminates per-expert host loops and mid-token CPU syncs during M=1 decode.
// ============================================================================
struct MoELayerDeviceTable {
    const uint8_t**  gu_data   = nullptr; // [num_experts + 1] (last slot = shared if bundled)
    const uint8_t**  gu_hi     = nullptr; // populated for compact W4_B60_SWIGLU_VNNI2_G32 metadata
    const half_t**   gu_scales = nullptr;
    const half_t**   gu_szps   = nullptr;

    const uint8_t**  dn_data   = nullptr;
    const uint8_t**  dn_hi     = nullptr; // populated for Q6_K_B60_VNNI2 or compact W4_B60_VNNI2_G32
    const half_t**   dn_scales = nullptr;
    const half_t**   dn_szps   = nullptr;

    QuantFormat gu_format      = QuantFormat::W4_B60_SWIGLU_VNNI2_G32;
    QuantFormat down_format    = QuantFormat::W4_B60_VNNI2_G32;
    int         group_size     = 32;
    bool        shared_bundled = false;   // true when has_shared && shared_expert_interm == moe_intermediate_size
    bool        shared_gated   = false;   // true when Qwen4 shared_gate_inp is folded into grouped MoE

    // Host-side copies of the shared expert's device pointers (for 2D-tiled prefill unbundling)
    const uint8_t* sh_gu_data   = nullptr;
    const uint8_t* sh_gu_hi     = nullptr;
    const half_t*  sh_gu_scales = nullptr;
    const half_t*  sh_gu_szps   = nullptr;
    const uint8_t* sh_dn_data   = nullptr;
    const uint8_t* sh_dn_hi     = nullptr;
    const half_t*  sh_dn_scales = nullptr;
    const half_t*  sh_dn_szps   = nullptr;
};

struct MoEBatchedScratch {
    int32_t* expert_counts      = nullptr; // [max(256, num_experts + 16)]
    int32_t* expert_offsets     = nullptr; // [max(256, num_experts + 16)]
    int32_t* active_experts     = nullptr; // [max(256, num_experts + 16)]
    int32_t* num_active_experts = nullptr; // [1]
    int32_t* sorted_pair_idx    = nullptr; // [max_chunk * top_k + 16]
    half_t*  inter_buf          = nullptr; // [max_chunk * (top_k + 1) * N_ff]
    half_t*  pair_out           = nullptr; // [max_chunk * (top_k + 1) * H]
};

// ============================================================================
// Execution Context (SYCL Queue on B60 or Lightweight Host Context on CPU_REF)
// ============================================================================
struct ExecContext {
#ifdef CARBIDE_USE_SYCL
    sycl::queue* queue = nullptr;
#endif
    bool use_w4a8_prefill = true;
    int  default_split_k  = 8;

    // Pre-allocated W4A8 scratch buffers (owned by Scratch StaticArena, zero per-call allocs)
    int8_t* w4a8_a_i8      = nullptr;
    float*  w4a8_a_sc      = nullptr;
    size_t  w4a8_cap_elems = 0;
    int     w4a8_cap_rows  = 0;

    inline void sync() const {
#ifdef CARBIDE_USE_SYCL
        if (queue) queue->wait();
#endif
    }
};

// ============================================================================
// Unified Kernel Dispatch API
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
    const QwenModelConfig& cfg,
    const int32_t* dev_start_pos = nullptr);

// 5. GQA FlashAttention (Prefill M > 1) & GQA FlashDecoding (Decode M = 1)
// q_row_stride: stride in elements between consecutive token rows of Q (0 => contiguous H_q * D)
void gqa_attention_forward(
    ExecContext& ctx,
    const half_t* Q,           // [M, q_row_stride] (first H_q * D elements per row)
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    half_t* O_out,             // [M, H_q * D]
    const QwenModelConfig& cfg,
    int q_row_stride = 0,
    const int32_t* dev_start_pos = nullptr,
    const int32_t* sparse_blocks = nullptr,
    int num_sparse_blocks = 0,
    int sparse_block_size = 4);

// 6. MoE Router Top-K Softmax (Device-side on B60, zero host readback)
// If shared_gate_inp != nullptr and x_norm != nullptr, computes sigmoid(dot(x_norm, shared_gate_inp))
// and writes it to topk_weights[m * (k_top + 1) + k_top] (stride = k_top + 1 when shared_gated).
void moe_router_topk(
    ExecContext& ctx,
    const half_t* Router_logits, // [M, num_experts]
    int32_t* topk_ids,           // [M, K_top]
    float*   topk_weights,       // [M, K_top] or [M, K_top + 1] if shared_gate_inp != nullptr
    int M, int num_experts, int k_top, bool norm_topk_prob = true,
    const half_t* x_norm = nullptr,
    const half_t* shared_gate_inp = nullptr,
    int H = 0);

// 6b. Fused F16 MoE Router GEMV + Softmax + Top-K + Shared-Gate (1 launch/layer for M <= 8)
void moe_router_gemv_topk(
    ExecContext& ctx,
    const half_t* X_norm,        // [M, H]
    const PackedWeightMatrix& W_router,
    half_t* Router_logits_scratch, // [M, num_experts] (used by fallback)
    int32_t* topk_ids,           // [M, K_top]
    float*   topk_weights,       // [M, K_top] or [M, K_top + 1]
    int M, int num_experts, int k_top, bool norm_topk_prob = true,
    const half_t* shared_gate_inp = nullptr,
    int H = 0);

// 7. Grouped MoE Decode (M = 1, Zero Host Sync: 2 grouped ESIMD launches per layer)
void moe_grouped_decode_forward(
    ExecContext& ctx,
    const half_t* X_norm,               // [H]
    const MoELayerDeviceTable& table,
    const int32_t* topk_ids,            // [top_k] device-resident
    const float*   topk_weights,        // [top_k] (or [top_k + 1] when table.shared_gated)
    half_t*        Y_mid_scratch,       // [(top_k + 1) * N_ff]
    half_t*        X_res_inout,         // [H] residual + output in-place
    int num_experts,
    int top_k,
    int H,
    int N_ff,
    bool add_residual = true);

// 7b. Expert-Grouped Batched MoE (M > 1: SLM bucket sort + 256-GRF XMX DPAS SwiGLU & Down + coalesced reduce)
void moe_grouped_batched_forward(
    ExecContext& ctx,
    const half_t* X_norm,               // [M, H]
    const MoELayerDeviceTable& table,
    const int32_t* topk_ids,            // [M, top_k] device-resident
    const float*   topk_weights,        // [M, top_k] (or [M, top_k + 1] when table.shared_gated)
    const MoEBatchedScratch& scratch,
    half_t*        X_res_inout,         // [M, H] residual + output in-place
    int M,
    int num_experts,
    int top_k,
    int H,
    int N_ff,
    bool add_residual = true,
    half_t* hc_R_inout = nullptr,
    const half_t* hc_inject = nullptr,
    int hc_count = 0,
    int hc_inj_stride = 0,
    half_t* tap_out = nullptr,          // optional DFlash2 tap: [M, tap_row_stride] gets mean over HC streams
    int tap_row_stride = 0);

// Fused linear + Qwen4 HC write epilogue (eliminates standalone hc_write + [M, H] round-trip on Q8_0 o_proj)
void linear_hc_write_forward(
    ExecContext& ctx,
    const half_t* A,
    const PackedWeightMatrix& W,
    half_t* tmp_out,
    half_t* R_inout,
    const half_t* inject,
    int M, int H, int hc, int inj_stride);

// 8. Qwen4 Fused 4-Branch Hyper-Connection (GR) + Zero-Centered RMSNorm
void qwen4_fused_hyperconn_rmsnorm(
    ExecContext& ctx,
    const fp8_e4m3fn_t* H_branches, // [M, 4, H] FP8 4-branch residual stream
    const float* alpha_weights,     // [4] branch mix weights
    const half_t* norm_weight,      // [H]
    half_t* x_norm_out,             // [M, H]
    int M, int H, float eps);

// 9. Qwen4 Gated DeltaNet (GDN) Single-Pass Decode Step (decay-first S_decayed = alpha * S)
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

// 10. Qwen4 GDN Multi-Token Chunked Prefill (keeps state S resident across M tokens; supports ring-buffer slots)
void qwen4_gdn_prefill_chunk(
    ExecContext& ctx,
    const half_t* qkv_in,      // [M, qkv_stride]
    int qkv_stride,
    const float*  alpha_decay, // [H_v]
    const float*  beta_update, // [H_v]
    float* state_s,            // [H_v, D, D] (or layer_state_base when src_slots/dst_slots != nullptr)
    half_t* o_out,             // [M, out_stride]
    int out_stride,
    int M, int num_v_heads, int head_dim,
    const uint32_t* src_slots = nullptr,
    const uint32_t* dst_slots = nullptr,
    size_t state_slot_stride = 0);

// 11. Qwen4 Two-Stage QSA Sparse Indexer Block Summary & Top-K Block Selection
void qwen4_qsa_build_block_summaries(
    ExecContext& ctx,
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int num_blocks,
    int block_size,
    const QwenModelConfig& cfg,
    int8_t* idx_k_blocks,      // [num_blocks, 128]
    half_t* idx_k_scales);     // [num_blocks]

void qwen4_qsa_indexer_topk(
    ExecContext& ctx,
    const half_t* idx_q,       // [4, 128]
    const int8_t* idx_k_blocks,// [num_blocks, 128] INT8 block summaries
    const half_t* idx_k_scales,// [num_blocks]
    int num_blocks,
    int top_k_blocks,          // e.g. 512 blocks (= 2048 tokens)
    int32_t* selected_blocks); // [top_k_blocks]

// 12. Embedding Lookup (Supports F16, Q6_K [Q4_K_M], Q8_0 [Q4_K_L], W4)
void embedding_lookup(
    ExecContext& ctx,
    const PackedWeightMatrix& embd,
    const int32_t* token_ids,
    int M,
    half_t* out_hidden);

// 13. Interleave separate Q[M, q_dim], K[M, kv_dim], V[M, kv_dim] into QKV[M, qkv_dim] on device
void pack_qkv_rows(
    ExecContext& ctx,
    const half_t* Q_in, const half_t* K_in, const half_t* V_in,
    half_t* QKV_out,
    int M, int q_dim, int kv_dim);

// 14. Qwen4 Hyper-Connections (GR) Primitives
void qwen4_hc_broadcast(
    ExecContext& ctx,
    const half_t* x_embd,      // [M, H]
    half_t* R_out,             // [M, hc * H]
    int M, int H, int hc);

void qwen4_hc_stream_rmsnorm(
    ExecContext& ctx,
    const half_t* R_in,        // [M, hc * H]
    const half_t* w_norm,      // [hc * H]
    half_t* xn_out,            // [M, hc * H]
    int M, int H, int hc, float eps);

void qwen4_hc_silu_div(
    ExecContext& ctx,
    half_t* lo_inout,          // [M, hc_lr]
    int M, int hc_lr, int hc);

void qwen4_hc_mix(
    ExecContext& ctx,
    const half_t* xn,          // [M, hc * H]
    const half_t* gate_up,     // [M, hc * H]
    half_t* mixed_out,         // [M, H]
    int M, int H, int hc);

void qwen4_hc_write(
    ExecContext& ctx,
    half_t* R_inout,           // [M, hc * H]
    const half_t* block_out,   // [M, H]
    const half_t* inject,      // [M, inj_stride] (first hc entries per token)
    int M, int H, int hc, int inj_stride);

// Fused MTP [enorm(embd), hnorm(h_s)] concat for s=0..hc-1 (replaces 2*hc memcpy calls, graph-safe)
void qwen4_mtp_eh_concat(
    ExecContext& ctx,
    const half_t* embd_norm,   // [H]
    const half_t* h_norm,      // [hc * H]
    half_t*       eh_out,      // [hc * 2 * H]
    int H, int hc);

// Graph-safe device-to-device FP16 vector copy (avoids queue.memcpy inside SYCL command_graph)
void copy_half_device(
    ExecContext& ctx,
    half_t*       dst,
    const half_t* src,
    size_t        count);

// Fused HC: silu(lo / hc) -> linear(W_up) -> sigmoid(gate) * xn -> reduce across hc -> mixed_out[H]
// Eliminates 2 kernel launches + 16 KB intermediate gate buffer per HC block (162 launches/token)!
void qwen4_hc_silu_up_mix(
    ExecContext& ctx,
    const half_t* xn,          // [M, hc * H]
    const half_t* lo,          // [M, lo_stride] (first hc_lr entries per row, BEFORE silu_div)
    const PackedWeightMatrix& W_up, // [hc * H, hc_lr] (Q8_0_B60_VNNI2 fast path, or generic fallback)
    half_t* mixed_out,         // [M, H]
    half_t* gate_scratch,      // [M, hc * H] fallback scratch if M > 1 or non-Q8_0
    int M, int H, int hc, int hc_lr, int lo_stride = 0);

// Zero-copy fused HC pre-block (M=2..8 B60 fast path):
// Computes [M, hc] rrms scalars, fused RMSNorm+down Q8_0 DPAS (SK=32, RC=4/8),
// and fused RMSNorm+SiLU+up_mix Q8_0 XMX DPAS directly from R_in without writing buf_hc_xn_!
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
    int M, int H, int hc, int hc_lr, float eps);

// GPU Two-Stage Argmax over FP16 logits [vocab_size] -> writes winning token ID to out_id[0]
void argmax_f16(
    ExecContext& ctx,
    const half_t* logits,      // [vocab_size]
    int vocab_size,
    float*   partial_vals,     // [256]
    int32_t* partial_idxs,     // [256]
    int32_t* out_id);          // [1]

// Fused LM head linear + Stage-1/Stage-2 argmax (and optional max_prob confidence for MTP).
// Eliminates [M, vocab] FP16 logit writes & reads on B60 Q6_K/W4 nosplit heads.
void linear_argmax_forward(
    ExecContext& ctx,
    const half_t* A_in,
    const PackedWeightMatrix& W,
    half_t* logits_fallback_scratch,
    int M, int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_ids,
    float*   partial_sums = nullptr,
    float*   out_max_prob = nullptr);

// GPU On-Device Top-K / Top-P / Temperature Sampling over FP16 logits [vocab_size] -> 4-byte out_id[0]
// Uses device-resident rng_seed / temperature / top_k / top_p when dev_args != nullptr (graph-capture safe!)
void sample_token_f16(
    ExecContext& ctx,
    const half_t* logits,      // [vocab_size]
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    uint32_t rng_seed,
    float*   partial_vals,     // [256]
    int32_t* partial_idxs,     // [256]
    int32_t* out_id,           // [1]
    const float*    dev_temperature      = nullptr,
    const int32_t*  dev_top_k            = nullptr,
    const float*    dev_top_p            = nullptr,
    const uint32_t* dev_rng_seed         = nullptr,
    const uint8_t*  seen_mask            = nullptr,
    float           presence_penalty     = 0.0f,
    const float*    dev_presence_penalty = nullptr);

// Mark committed token IDs in the device-resident [vocab_size] uint8_t seen-token mask
void mark_seen_tokens(
    ExecContext& ctx,
    uint8_t* seen_mask,
    int vocab_size,
    const int32_t* dev_tokens,
    int count);

// 15. Qwen4 Full GDN Step (conv1d + SiLU + L2 norm + alpha/beta gates + delta-rule + RMSNorm*sigmoid(z))
// When src_slots/dst_slots != nullptr, conv_state and state_s point to ring-buffer bases for this layer.
void qwen4_gdn_step_full(
    ExecContext& ctx,
    const half_t* qkv_in,      // [M, 2*h_k*D + h_v*D]
    const half_t* z_in,        // [M, h_v*D]
    const half_t* raw_alpha,   // [M, h_v]
    const half_t* raw_beta,    // [M, h_v]
    const float*  conv_w,      // [C * d_conv] (c * d_conv + tap)
    const float*  dt_bias,     // [h_v]
    const float*  ssm_a,       // [h_v]
    const float*  ssm_norm,    // [D]
    float*        conv_state,  // [C * (d_conv - 1)] or ring base
    float*        conv_tmp,    // [C] scratch buffer
    float*        state_s,     // [h_v, D, D] or ring base
    half_t*       o_out,       // [M, h_v * D]
    int M, int num_k_heads, int num_v_heads, int head_dim, int d_conv, float eps,
    const uint32_t* src_slots = nullptr,
    const uint32_t* dst_slots = nullptr,
    size_t state_slot_stride = 0,
    size_t conv_slot_stride = 0,
    int qkv_stride = 0,
    int z_stride = 0,
    float* specla_k = nullptr,
    float* specla_delta = nullptr,
    float* specla_dec = nullptr,
    const int32_t* dev_specla_commit_count = nullptr,
    const int32_t* dev_specla_bank = nullptr,
    size_t specla_k_bank_stride = 0,
    int ab_stride = 0);

// Flush pending SpecLA deferred rank-1 updates into durable GDN state_s
void qwen4_gdn_specla_commit(
    ExecContext& ctx,
    float* state_s,
    const float* specla_k,
    const float* specla_delta,
    const float* specla_dec,
    int commit_count,
    int read_bank,
    size_t specla_k_bank_stride,
    int num_k_heads, int num_v_heads, int head_dim);

// Batched MTP EH concat: eh_out[m, s, 0..H-1] = emb[m, :], eh_out[m, s, H..2H-1] = h[m, s, :]
void qwen4_mtp_concat_eh(
    ExecContext& ctx,
    const half_t* emb_norm,    // [M, H]
    const half_t* h_norm,      // [M, hc * H]
    half_t*       eh_out,      // [M * hc, 2 * H]
    int M, int H, int hc);

// 16. Qwen4 QSA Interleaved Q/Gate Unpack & Output Sigmoid Gate
void qwen4_qsa_unpack_qkv(
    ExecContext& ctx,
    const half_t* q_full,      // [M, H_q * 2 * D] interleaved [q_h(D), gate_h(D)]
    const half_t* k_in,        // [M, H_kv * D]
    const half_t* v_in,        // [M, H_kv * D]
    half_t*       qkv_out,     // [M, (H_q + 2*H_kv) * D]
    int M, int num_q_heads, int num_kv_heads, int head_dim);

void qwen4_qsa_apply_gate(
    ExecContext& ctx,
    half_t*       attn_inout,  // [M, H_q * D]
    const half_t* q_full,      // [M, H_q * 2 * D]
    int M, int num_q_heads, int head_dim);

// 17. Qwen4 Shared Expert Scalar Sigmoid Gate + Residual Add
void qwen4_shared_expert_gate_add(
    ExecContext& ctx,
    const half_t* x_norm,      // [M, H]
    const half_t* gate_w,      // [H]
    const half_t* shared_out,  // [M, H]
    half_t*       dst_inout,   // [M, H]
    int M, int H);

// 18. Qwen4 PLE (Per-Layer N-Gram Embedding) Post-Projection Norm, Gate, Dilated Conv1d & Residual Add
void qwen4_ple_postops(
    ExecContext& ctx,
    half_t*       R_inout,     // [M, hc * H] updated in place
    const half_t* key_in,      // [M, hc * H]
    const half_t* val_in,      // [M, H]
    const float*  norm_key,    // [hc * H]
    const float*  norm_query,  // [hc * H]
    const float*  norm_conv,   // [hc * H]
    const float*  conv_w,      // [hc * H * d_conv] (c * d_conv + tap)
    float*        hist_state,  // [hc * H * (d_conv - 1) * ngram_size] updated in place
    float*        tmp_buf,     // [2 * hc * H] scratch (gated + normed)
    int M, int H, int hc, int d_conv, int ngram_size, float eps);

// ============================================================================
// Direct B60 ESIMD Launchers
//   - Prefill/Batched XMX DPAS (256-GRF TU): src/kernels/esimd/qwen_esimd_b60.cpp
//   - Decode Split-K & Grouped MoE (128-GRF TU): src/kernels/esimd/qwen_decode_esimd_b60.cpp
// ============================================================================
#ifdef CARBIDE_USE_SYCL
// --- 256-GRF Prefill / Batched XMX DPAS Kernels ---
template <int GROUP_SIZE>
void launch_qwen_w4a16_gemm_b60(
    sycl::queue& q,
    const sycl::half* A, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K,
    const uint8_t* Meta_u8 = nullptr);

template <int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_gemm_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_gu_packed,
    const sycl::half* Scales_gu, const sycl::half* Szps_gu,
    sycl::half* Y_out, int M, int N_ff, int K,
    const uint8_t* Meta_gu_u8 = nullptr);

template <int GROUP_SIZE>
void launch_qwen_w4a8_gemm_b60(
    sycl::queue& q,
    const int8_t* A_i8, const float* A_scales,
    const uint8_t* W_vnni4, const sycl::half* W_scales,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K);

// On-the-fly W4_B60_VNNI2_G32 -> s8 DPAS prefill (197 INT8 TOPS, zero extra weight copy, exact asymmetric szp)
void launch_qwen_w4a16_as_w4a8_prefill_b60(
    sycl::queue& q,
    const int8_t* A_i8, const float* A_scales,
    const uint8_t* W_vnni2, const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K,
    const uint8_t* Meta_u8 = nullptr);

void launch_qwen_q6k_gemm_b60(
    sycl::queue& q,
    const sycl::half* A, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K);

void launch_qwen_q8_0_gemm_b60(
    sycl::queue& q,
    const sycl::half* A, const int8_t* W_i8,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* C_out, int M, int N, int K,
    sycl::half* Hc_R_inout = nullptr, const sycl::half* Hc_inject = nullptr,
    int hc_count = 0, int hc_inj_stride = 0);

// --- 256-GRF Expert-Grouped Batched MoE (M > 1) ---
void launch_moe_bucket_tokens_b60(
    sycl::queue& q,
    const int32_t* topk_ids,
    int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* active_experts,
    int32_t* num_active_experts,
    int32_t* sorted_pair_idx,
    int32_t total_pairs,
    int32_t num_experts);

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
    const uint8_t* const* gu_hi_ptrs = nullptr);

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
    const uint8_t* const* dn_hi_ptrs = nullptr);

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
    int32_t hidden_size, int32_t ffn_dim);

void launch_moe_reduce_pairs_b60(
    sycl::queue& q,
    const sycl::half* pair_out,
    const float* topk_weights,
    sycl::half* x_res_inout,
    int32_t M, int32_t top_k, bool include_shared, bool shared_gated, int32_t hidden_size, bool add_residual,
    sycl::half* hc_R_inout = nullptr, const sycl::half* hc_inject = nullptr,
    int32_t hc_count = 0, int32_t hc_inj_stride = 0,
    sycl::half* tap_out = nullptr, int32_t tap_row_stride = 0);

// --- 128-GRF Decode Split-K & Grouped MoE Kernels ---
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K,
    const uint8_t* Meta_u8 = nullptr);

template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K,
    const uint8_t* Meta_u8 = nullptr);

template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_argmax_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias,
    int N, int K, int vocab_size,
    float* partial_vals, int32_t* partial_idxs,
    int32_t* out_id,
    float* partial_sums = nullptr, float* out_max_prob = nullptr,
    const uint8_t* Meta_u8 = nullptr);

template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_batch_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int M, int N, int K,
    const uint8_t* Meta_u8 = nullptr);

template <int GROUP_SIZE>
void launch_qwen_w4a16_decode_nosplit_batch_argmax_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_packed,
    const sycl::half* Scales, const sycl::half* Szps,
    const sycl::half* Bias,
    int M, int N, int K, int vocab_size,
    float* partial_vals, int32_t* partial_idxs,
    int32_t* out_ids,
    float* partial_sums = nullptr, float* out_max_prob = nullptr,
    const uint8_t* Meta_u8 = nullptr);

template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_gu_packed,
    const sycl::half* Scales_gu, const sycl::half* Szps_gu,
    sycl::half* Y_out, int N_ff, int K,
    const uint8_t* Meta_gu_u8 = nullptr);

template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_moe_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t* const* Gu_data_ptrs,
    const sycl::half* const* Gu_sc_ptrs,
    const sycl::half* const* Gu_szp_ptrs,
    const int32_t* Topk_ids,
    sycl::half* Y_mid,
    int num_experts, int top_k, bool include_shared, int N_ff, int K,
    const uint8_t* const* Gu_hi_ptrs = nullptr);

template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_moe_down_reduce_w4_b60(
    sycl::queue& q,
    const sycl::half* Y_mid,
    const uint8_t* const* Dn_data_ptrs,
    const sycl::half* const* Dn_sc_ptrs,
    const sycl::half* const* Dn_szp_ptrs,
    const int32_t* Topk_ids,
    const float* Topk_weights,
    const sycl::half* Residual,
    sycl::half* Y_out,
    int num_experts, int top_k, bool include_shared, bool shared_gated, int H, int K,
    const uint8_t* const* Dn_hi_ptrs = nullptr);

template <int SPLIT_K>
void launch_qwen_moe_down_reduce_q6k_b60(
    sycl::queue& q,
    const sycl::half* Y_mid,
    const uint8_t* const* Dn_lo_ptrs,
    const uint8_t* const* Dn_hi_ptrs,
    const sycl::half* const* Dn_sc_ptrs,
    const int32_t* Topk_ids,
    const float* Topk_weights,
    const sycl::half* Residual,
    sycl::half* Y_out,
    int num_experts, int top_k, bool include_shared, bool shared_gated, int H, int K);

template <int SPLIT_K>
void launch_qwen_f16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const sycl::half* W_f16,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

template <int SPLIT_K>
void launch_qwen_f16_smallm_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const sycl::half* W_f16,
    const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int M, int N, int K);

void launch_qwen_moe_router_topk_b60(
    sycl::queue& q,
    const sycl::half* Router_logits,
    int32_t* Topk_ids,
    float* Topk_weights,
    int M, int num_experts, int top_k, bool norm_topk_prob,
    const sycl::half* X_norm = nullptr,
    const sycl::half* Shared_gate_inp = nullptr,
    int H = 0);

void launch_qwen_moe_router_fused_f16_b60(
    sycl::queue& q,
    const sycl::half* X_norm,
    const sycl::half* W_router_f16,
    int32_t* Topk_ids,
    float* Topk_weights,
    int M, int num_experts, int top_k, bool norm_topk_prob,
    const sycl::half* Shared_gate_inp,
    int H);

template <int SPLIT_K>
void launch_qwen_q6k_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

void launch_qwen_q6k_decode_nosplit_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

void launch_qwen_q6k_decode_nosplit_batch_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int M, int N, int K);

void launch_qwen_q6k_decode_nosplit_batch_argmax_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias,
    int M, int N, int K, int vocab_size,
    float* partial_vals, int32_t* partial_idxs,
    int32_t* out_ids,
    float* partial_sums = nullptr, float* out_max_prob = nullptr);
void launch_qwen_q6k_decode_nosplit_batch_topk16_b60(
    sycl::queue& q,
    const sycl::half* X, const uint8_t* W_lo, const uint8_t* W_hi,
    const sycl::half* Scales, const sycl::half* Bias,
    int M, int N, int K, int vocab_size,
    float* partial_vals, int32_t* partial_idxs,
    int32_t* out_ids, float* out_vals);

template <int SPLIT_K>
void launch_qwen_q8_0_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X, const int8_t* W_i8,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

void launch_qwen_q8_0_narrow_batch_b60(
    sycl::queue& q,
    const sycl::half* X, const int8_t* W_i8,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int M, int N, int K);

void launch_qwen_q8_0_decode_nosplit_b60(
    sycl::queue& q,
    const sycl::half* X, const int8_t* W_i8,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int N, int K);

void launch_qwen_q8_0_decode_nosplit_batch_b60(
    sycl::queue& q,
    const sycl::half* X, const int8_t* W_i8,
    const sycl::half* Scales, const sycl::half* Bias, const sycl::half* Residual,
    sycl::half* Y_out, int M, int N, int K);

void launch_qwen4_hc_silu_up_mix_q8_b60(
    sycl::queue& q,
    const sycl::half* Xn,
    const sycl::half* Lo,
    const int8_t* W_up_i8,
    const sycl::half* W_up_scales,
    sycl::half* Mixed_out,
    int H, int hc, int hc_lr, int M = 1, int lo_stride = 0);

// Zero-copy fused HC Q8_0 XMX DPAS down & silu_up_mix (128-GRF, RC=4 for M<=4, RC=8 for M<=8)
void launch_qwen4_hc_down_rmsnorm_q8_b60(
    sycl::queue& q,
    const sycl::half* R_in,
    const sycl::half* w_norm,
    const float* rrms,
    const int8_t* W_i8,
    const sycl::half* Scales,
    sycl::half* C_out,
    int M, int N, int H, int hc);

void launch_qwen4_hc_silu_up_mix_rmsnorm_q8_b60(
    sycl::queue& q,
    const sycl::half* R_in,
    const sycl::half* w_norm,
    const float* rrms,
    const sycl::half* Lo,
    const int8_t* W_up_i8,
    const sycl::half* W_up_scales,
    sycl::half* Mixed_out,
    int M, int H, int hc, int hc_lr, int lo_stride);

// Raw cold-L2 GDDR6 streaming bandwidth probe (D32 256B L1:streaming L2:uncached)
void launch_b60_raw_stream_bw_probe(
    sycl::queue& q,
    const uint32_t* src,
    uint32_t* sink,
    size_t num_u32);
#endif

// ============================================================================
// DFlash2 Parallel Block-Diffusion Draft Kernels
// ============================================================================
void dflash2_tap_hc_hidden(
    ExecContext& ctx,
    const half_t* src_R_or_x, // [M, hc * H] (or [M, H] when hc == 1)
    half_t*       df_taps,    // [M, num_taps * H]
    int tap_slot, int num_taps, int M, int H, int hc);

void dflash2_init_block_f32(
    ExecContext& ctx,
    const half_t* anchor_emb,    // [H]
    const half_t* mask_emb,      // [H]
    float*        x_f32_out,     // [B, H]
    int B, int H);

void dflash2_rmsnorm_f32_to_f16(
    ExecContext& ctx,
    const float*  x_f32,         // [M, H]
    const half_t* weight,        // [H]
    half_t*       y_f16_out,     // [M, H]
    int M, int H, float eps);

void dflash2_grouped_dynamic_conv_prepare(
    ExecContext& ctx,
    const half_t* x_norm,        // [B, H]
    const float*  conv_base,     // [2, 2, H]
    const half_t* conv_proj_out, // [B, 4 * num_groups]
    half_t*       y_out,         // [B, H]
    int B, int H, int group_size);

void dflash2_grouped_dynamic_conv_finish(
    ExecContext& ctx,
    const half_t* sub_out,       // [B, H]
    const float*  conv_base,     // [2, 2, H]
    const half_t* conv_proj_out, // [B, 4 * num_groups]
    float*        x_res_inout,   // [B, H] FP32 residual stream
    int B, int H, int group_size);

void dflash2_kv_append_and_rope(
    ExecContext& ctx,
    const half_t* k_in,          // [M, num_kv_heads * head_dim]
    const half_t* v_in,          // [M, num_kv_heads * head_dim]
    const half_t* k_norm_w,      // [head_dim] (nullable)
    half_t*       k_cache_layer, // [sliding_window, num_kv_heads * head_dim]
    half_t*       v_cache_layer, // [sliding_window, num_kv_heads * head_dim]
    int M, int start_pos, const int32_t* dev_start_pos,
    int sliding_window, int num_kv_heads, int head_dim,
    float rope_theta, float eps);

void dflash2_sliding_gqa_attention(
    ExecContext& ctx,
    const half_t* q_in,          // [B, num_q_heads * head_dim]
    const half_t* k_blk,         // [B, num_kv_heads * head_dim]
    const half_t* v_blk,         // [B, num_kv_heads * head_dim]
    const half_t* q_norm_w,      // [head_dim] (nullable)
    const half_t* k_norm_w,      // [head_dim] (nullable)
    const half_t* k_cache_layer, // [sliding_window, num_kv_heads * head_dim]
    const half_t* v_cache_layer, // [sliding_window, num_kv_heads * head_dim]
    half_t*       attn_out,      // [B, num_q_heads * head_dim]
    int B, int ctx_pos, const int32_t* dev_ctx_pos,
    int sliding_window, int num_q_heads, int num_kv_heads, int head_dim, bool causal,
    float rope_theta, float eps);

void dflash2_lm_head_topk(
    ExecContext& ctx,
    const half_t* x_norm,          // [M, H] (M = B - 1 = 7)
    const PackedWeightMatrix& lm_head,
    half_t*       logits_scratch,  // [M, vocab_size] (fallback only)
    float*        partial_vals,    // [M, ceil(vocab_size / 256) * 16]
    int32_t*      partial_idxs,    // [M, ceil(vocab_size / 256) * 16]
    int32_t*      topk_ids_out,    // [M, top_k]
    float*        topk_vals_out,   // [M, top_k]
    int M, int vocab_size, int top_k);

void dflash2_candidate_selector(
    ExecContext& ctx,
    const int32_t* topk_ids,        // [num_pos, top_k]
    const float*   topk_vals,       // [num_pos, top_k]
    const half_t*  sel_h,           // [num_pos, rank]
    const uint8_t* pred_cb_data,    // [vocab_size, rank] (Q8_0 blocks or F16)
    bool           pred_is_q8,
    const uint8_t* succ_cb_data,    // [vocab_size, rank] (Q8_0 blocks or F16)
    bool           succ_is_q8,
    const int32_t* anchor_id_dev,   // [1]
    int32_t*       draft_ids_out,   // [num_pos]
    float*         draft_confs_out, // [num_pos]
    int num_pos, int top_k, int vocab_size, int rank);

} // namespace kernels
} // namespace carbide
