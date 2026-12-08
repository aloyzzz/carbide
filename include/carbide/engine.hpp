#pragma once

#include "carbide/kernels.hpp"
#include "carbide/kv_cache.hpp"
#include "carbide/l0_graph.hpp"
#include "carbide/memory.hpp"
#include "carbide/model_config.hpp"
#include "carbide/repacker.hpp"
#include "carbide/types.hpp"

#include <string>
#include <vector>

namespace carbide {

// ============================================================================
// Per-Layer Quantized Weights (Supports Q4_K_M, Q4_K_L, AutoRound, MoE, Qwen4)
// ============================================================================
struct TransformerLayerWeights {
    LayerType type = LayerType::STANDARD_GQA;

    // Pre-attention & post-attention RMSNorm weights
    const half_t* input_layernorm    = nullptr; // [H]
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
};

struct QwenModelWeights {
    QwenModelConfig config;
    StaticArena weight_arena;

    PackedWeightMatrix token_embd; // Q6_K (Q4_K_M) or Q8_0 (Q4_K_L) or F16
    PackedWeightMatrix lm_head;    // Q6_K (Q4_K_M) or Q8_0 (Q4_K_L) or F16
    const half_t* final_norm = nullptr; // [H]

    std::vector<TransformerLayerWeights> layers;
    size_t total_weight_bytes = 0;
};

// ============================================================================
// Self-Test & Roofline Telemetry Results
// ============================================================================
struct KernelCheckResult {
    std::string name;
    bool passed        = false;
    double max_abs_err = 0.0;
    double cosine_sim  = 0.0;
};

struct SelfTestReport {
    bool all_passed = false;
    std::vector<KernelCheckResult> checks;
    std::string summary() const;
};

// ============================================================================
// Qwen Inference Engine (Static Arena + Chunked Prefill + Decode Graph)
// ============================================================================
class QwenEngine {
public:
    QwenEngine() = default;

    // Initialize from a synthetic Q4_K_M / Q4_K_L quantized model (for testing & benchmarking)
    bool init_synthetic(const QwenModelConfig& cfg, uint32_t seed = 1337);

    // Initialize from a repacked .b60w4 file
    bool init_from_b60w4(const std::string& b60w4_path, std::string& err_out);

    // Reset KV cache and GDN state for a new conversation
    void reset_state();

    // Forward pass for `M` tokens starting at `start_pos`. Returns logits [vocab_size] for the last token.
    std::vector<float> forward(const std::vector<int32_t>& tokens, int start_pos);

    // Chunked prefill + autoregressive decode loop
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_tokens,
        int max_new_tokens,
        const SamplingConfig& sampling);

    // Sample next token from logits using Qwen temperature / top-k / top-p / presence penalty
    int32_t sample_token(
        const std::vector<float>& logits,
        const std::vector<int32_t>& history,
        const SamplingConfig& sampling,
        uint64_t& rng_state) const;

    const QwenModelConfig& config() const { return weights_.config; }
    size_t weight_bytes() const { return weights_.total_weight_bytes; }
    size_t scratch_bytes() const { return scratch_arena_.used_bytes(); }

    // Print B60 VRAM budget & roofline estimate for this model + quant profile
    std::string vram_and_roofline_report() const;

private:
    void init_scratch_and_kv();
    void run_layer(int layer_idx, int kv_layer_idx, int start_pos, int M);

    ExecContext ctx_;
    QwenModelWeights weights_;
    StaticArena scratch_arena_;
    PagedKVCache kv_cache_;
    GDNStatePool gdn_pool_;
    DecodeGraphCapture decode_graph_;

    // Static scratchpad buffers (allocated once in scratch_arena_, zero runtime allocs)
    half_t* buf_x_        = nullptr; // [max_chunk, H]
    half_t* buf_x_norm_   = nullptr; // [max_chunk, H]
    half_t* buf_qkv_      = nullptr; // [max_chunk, (H_q + 2*H_kv)*D]
    half_t* buf_attn_out_ = nullptr; // [max_chunk, H_q*D]
    half_t* buf_mlp_mid_  = nullptr; // [max_chunk, max(N_ff, moe_N_ff)]
    half_t* buf_logits_   = nullptr; // [vocab_size]
    half_t* buf_moe_r_    = nullptr; // [max_chunk, num_experts]
    half_t* buf_moe_tmp_  = nullptr; // [max_chunk, H]
    int32_t* buf_topk_id_ = nullptr; // [max_chunk, K_top]
    float*   buf_topk_w_  = nullptr; // [max_chunk, K_top]
};

// Startup automated numerical verification (Blueprint Section 7.3 — intel/llvm#21741)
SelfTestReport run_startup_selftest(ExecContext& ctx);

} // namespace carbide
