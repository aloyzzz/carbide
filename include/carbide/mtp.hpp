#pragma once

#include "carbide/kernels.hpp"
#include "carbide/model_config.hpp"
#include "carbide/types.hpp"

#include <cstdint>
#include <vector>

namespace carbide {

// ============================================================================
// Per-Layer Quantized Weights (Supports Q4_K_M, Q4_K_L, AutoRound, MoE, Qwen4)
// ============================================================================
struct TransformerLayerWeights {
    LayerType type = LayerType::STANDARD_GQA;

    // Pre-attention & post-attention RMSNorm weights
    const half_t* input_layernorm     = nullptr; // [H]
    const half_t* post_attn_layernorm = nullptr; // [H]

    // Attention projections:
    //   - If fused_qkv is populated (Q, K, V all same format), runs single Fused_QKV_Linear.
    //   - In Q4_K_M / Q4_K_L where attn_v is elevated to Q6_K while Q/K are Q4_K,
    //     runs Q/K in W4_B60_VNNI2_G32 and V in lossless Q6_K_B60_VNNI2!
    bool has_fused_qkv = false;
    PackedWeightMatrix w_qkv;
    PackedWeightMatrix w_q;
    PackedWeightMatrix w_k;
    PackedWeightMatrix w_v; // Q6_K_B60_VNNI2 in Q4_K_M & Q4_K_L
    PackedWeightMatrix w_o; // W4_B60_VNNI2_G32

    // Optional Qwen3/4 per-head QK-Norm weights
    const half_t* q_norm = nullptr; // [D]
    const half_t* k_norm = nullptr; // [D]

    // Dense FFN (Qwen2.5 / Qwen3 Dense):
    //   - Interleaved Gate+Up W4_B60_SWIGLU_VNNI2_G32 (256B coalesced burst loads)
    //   - DownProj in W4_B60_VNNI2_G32 or Q6_K_B60_VNNI2 (Q4_K_M/Q4_K_L sensitive layers)
    PackedWeightMatrix w_gate_up_swiglu;
    PackedWeightMatrix w_down;

    // MoE FFN (Qwen3-MoE / Qwen4-Hybrid)
    PackedWeightMatrix w_router; // [num_experts, H] F16
    std::vector<PackedWeightMatrix> experts_gate_up;
    std::vector<PackedWeightMatrix> experts_down;
    PackedWeightMatrix shared_gate_up;
    PackedWeightMatrix shared_down;
    const half_t*      shared_gate_inp = nullptr; // [H] Qwen4 ffn_gate_inp_shexp.weight
    MoELayerDeviceTable moe_table; // Device-resident expert pointer table for grouped M=1/M>1 MoE

    // Qwen4 Hyper-Connections (4-branch GR)
    bool               has_hc         = false;
    const half_t*      hc_attn_norm   = nullptr; // [hc * H]
    PackedWeightMatrix hc_attn_down;             // [hc_lr, hc * H]
    PackedWeightMatrix hc_attn_up;               // [hc * H, hc_lr]
    PackedWeightMatrix hc_attn_inject;           // [hc, hc * H]
    const half_t*      hc_ffn_norm    = nullptr; // [hc * H]
    PackedWeightMatrix hc_ffn_down;              // [hc_lr, hc * H]
    PackedWeightMatrix hc_ffn_up;                // [hc * H, hc_lr]
    PackedWeightMatrix hc_ffn_inject;            // [hc, hc * H]

    // Qwen4 Gated DeltaNet (GDN) extra projections & parameters
    PackedWeightMatrix w_gdn_gate;               // [gdn_v_dim, H] attn_gate.weight
    PackedWeightMatrix w_ssm_alpha;              // [gdn_v_heads, H] ssm_alpha.weight
    PackedWeightMatrix w_ssm_beta;               // [gdn_v_heads, H] ssm_beta.weight
    PackedWeightMatrix w_ssm_beta_alpha;         // [2*gdn_v_heads, H] fused [beta; alpha] F16 (halves narrow launches)
    const float*       ssm_conv1d     = nullptr; // [conv_channels * d_conv]
    const float*       ssm_a          = nullptr; // [gdn_v_heads]
    const float*       ssm_dt_bias    = nullptr; // [gdn_v_heads]
    const float*       ssm_norm       = nullptr; // [gdn_head_dim]

    // Qwen4 Per-Layer N-Gram Embedding (PLE) at blk.1
    bool               has_ple        = false;
    PackedWeightMatrix ple_key;                  // [hc * H, H]
    PackedWeightMatrix ple_value;                // [H, H]
    const float*       ple_norm_key   = nullptr; // [hc * H]
    const float*       ple_norm_query = nullptr; // [hc * H]
    const float*       ple_norm_conv  = nullptr; // [hc * H]
    const float*       ple_conv1d     = nullptr; // [hc * H * d_conv]
};

using QwenLayerWeights = TransformerLayerWeights;

// ============================================================================
// Multi-Token Prediction (MTP) Telemetry & Configuration (Blueprint Section 3.6)
// ============================================================================
struct GenerationStats {
    int    prompt_tokens     = 0;
    int    completion_tokens = 0;
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;

    // MTP speculative decoding counters
    int    mtp_depth         = 0;
    int    mtp_steps         = 0;
    int    mtp_drafted       = 0;
    int    mtp_accepted      = 0;

    double prefill_tok_s() const {
        return (prefill_ms > 0.0) ? (prompt_tokens * 1000.0 / prefill_ms) : 0.0;
    }
    double decode_tok_s() const {
        return (decode_ms > 0.0) ? (completion_tokens * 1000.0 / decode_ms) : 0.0;
    }
    double mtp_acceptance_rate() const {
        return (mtp_drafted > 0) ? (static_cast<double>(mtp_accepted) / mtp_drafted) : 0.0;
    }
};

// 1-layer W4A16/Q8_0 MTP Draft Head (supports full GGUF transformer block + lightweight synthetic head)
struct MTPHeadWeights {
    bool enabled        = false;
    bool has_full_layer = false;         // true when full attention + FFN/MoE `layer` is loaded from GGUF
    const half_t* enorm = nullptr;       // [H] mtp.pre_fc_norm_embedding.weight / blk.<L>.enorm.weight
    const half_t* hnorm = nullptr;       // [H] mtp.pre_fc_norm_hidden.weight    / blk.<L>.hnorm.weight
    PackedWeightMatrix eh_proj;          // [H, 2*H] mtp.fc.weight               / blk.<L>.eh_proj.weight
    QwenLayerWeights layer;              // Full attention + FFN/MoE block from blk.<L>.*
    const half_t* output_norm = nullptr; // [H] mtp.norm.weight                  / blk.<L>.shared_head.norm.weight

    // Lightweight FFN-only fallback (used by synthetic MTP head when has_full_layer == false)
    PackedWeightMatrix ffn_gate_up;      // [N_ff, H] W4_B60_SWIGLU_VNNI2_G32
    PackedWeightMatrix ffn_down;         // [H, N_ff] W4_B60_VNNI2_G32
    const half_t* final_norm = nullptr;  // [H]

    // Optional Qwen4 HC head inside standalone MTP GGUF (blk.<L>.nextn.hc_head_*)
    bool               has_hc_head  = false;
    const half_t*      hc_head_norm = nullptr;
    PackedWeightMatrix hc_head_down;
    PackedWeightMatrix hc_head_up;

    // Optional pruned-vocab W4 proposal head (top V_draft = 65536 rows of lm_head)
    bool                 has_draft_lm_head    = false;
    bool                 has_draft_token_embd = false;
    int                  draft_vocab_size     = 0;
    PackedWeightMatrix   draft_lm_head;
    PackedWeightMatrix   draft_token_embd;    // GPU-resident FR-Spec subset of token_embd (zero host syncs!)
    const int32_t*       dev_draft_to_full    = nullptr;
    std::vector<int32_t> draft_to_full;

    size_t total_bytes = 0;
};

} // namespace carbide
