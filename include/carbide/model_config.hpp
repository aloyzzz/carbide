#pragma once

#include "carbide/quant_profile.hpp"
#include "carbide/types.hpp"

#include <cstdint>
#include <string>

namespace carbide {

enum class QwenArch : uint32_t {
    QWEN2_5_DENSE = 0, // GQA with QKV biases, no QK-Norm, dense SwiGLU
    QWEN3_DENSE   = 1, // GQA without QKV biases, per-head QK-Norm, dense SwiGLU
    QWEN3_MOE     = 2, // Qwen3 + 128 experts top-8, no shared expert
    QWEN4_HYBRID  = 3, // 3:1 GDN + QSA, 4-branch GR/HC, N-gram PLE, MoE + shared expert, MTP/DFlash2
};

inline const char* qwen_arch_name(QwenArch arch) {
    switch (arch) {
        case QwenArch::QWEN2_5_DENSE: return "Qwen2.5-Dense";
        case QwenArch::QWEN3_DENSE:   return "Qwen3-Dense";
        case QwenArch::QWEN3_MOE:     return "Qwen3-MoE";
        case QwenArch::QWEN4_HYBRID:  return "Qwen4-Hybrid";
    }
    return "Unknown";
}

enum class LayerType : uint32_t {
    STANDARD_GQA = 0,
    GATED_DELTANET = 1, // Qwen4 GDN (75% of layers)
    QWEN_SPARSE_ATTN = 2, // Qwen4 QSA (25% of layers)
};

enum class KVQuantMode : uint32_t {
    FP16 = 0,
    K8V8 = 1, // Recommended default on 24 GB B60 (per-head INT8/Q8_0)
    K8V4 = 2, // Ultra-long context on 32B models (>64K)
};

struct SamplingConfig {
    float temperature      = 0.7f;
    float top_p            = 0.80f;
    int   top_k            = 20;
    float presence_penalty = 1.5f;
    uint64_t seed          = 42;

    static SamplingConfig qwen_thinking() {
        return {1.0f, 0.95f, 20, 0.0f, 42};
    }
    static SamplingConfig qwen_non_thinking() {
        return {0.7f, 0.80f, 20, 1.5f, 42};
    }
    static SamplingConfig greedy() {
        return {0.0f, 1.0f, 1, 0.0f, 42};
    }
};

struct QwenModelConfig {
    std::string name          = "Qwen3-8B";
    QwenArch    arch          = QwenArch::QWEN3_DENSE;
    QuantProfile quant_profile = QuantProfile::Q4_K_M;

    // Core Transformer dimensions
    int vocab_size            = 151936;
    int hidden_size           = 4096;
    int intermediate_size     = 12288;
    int num_layers            = 36;
    int num_q_heads           = 32;
    int num_kv_heads          = 8;
    int head_dim              = 128;
    int max_seq_len           = 32768;

    // Normalization & RoPE
    float rms_norm_eps        = 1e-6f;
    float rope_theta          = 1000000.0f;
    bool  has_qkv_bias        = false; // true for Qwen2.5, false for Qwen3/4
    bool  has_qk_norm         = true;  // true for Qwen3/4
    bool  zero_centered_norm  = false; // true for Qwen4 GR/HC
    bool  tie_word_embeddings = false;

    // YaRN long-context scaling (activated when seq_len > yarn_orig_ctx)
    float yarn_factor         = 1.0f;
    float partial_rotary_factor = 1.0f;
    int   yarn_orig_ctx       = 262144;

    // MoE parameters
    int num_experts           = 0;     // 128 (Qwen3-30B-A3B), 256 (Qwen4-35B-A3B), 512 (Flash-Next)
    int num_experts_per_tok   = 0;     // 8 or 10
    int moe_intermediate_size = 0;     // 768 (Qwen3-MoE), 512 (Qwen4-A3B), 640 (Flash-Next)
    bool has_shared_expert    = false; // true for Qwen4
    int shared_expert_interm  = 0;

    // Qwen4 Hybrid (GDN + QSA + Hyper-Connections + N-gram PLE)
    int gdn_num_k_heads       = 0;
    int gdn_num_v_heads       = 0;
    int gdn_head_dim          = 128;
    int gdn_conv_kernel       = 4;
    int qsa_indexer_q_heads   = 4;
    int qsa_indexer_kv_heads  = 1;
    int qsa_indexer_dim       = 128;
    int qsa_token_budget      = 2048;
    int qsa_block_size        = 32;
    int hc_count              = 1;     // 4 for Qwen4 Hyper-Connections
    int hc_lowrank            = 0;     // 256 for Qwen4
    int ngram_ple_layer       = -1;    // 1 (Qwen4-A3B), 2 (Flash-Next)
    int ple_ngram_size        = 3;
    int ple_heads_per_ngram   = 8;
    int ple_conv_kernel       = 4;
    int ple_head_dim          = 128;
    int32_t ple_eos_token_id  = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_vocab_sizes;
    std::vector<uint64_t> ple_head_offsets;
    int mtp_depth             = 0;     // 2-3 for Qwen4-A3B, 0 for dense

    // Runtime engine tuning
    int chunked_prefill_size  = 256;
    int kv_page_size          = 16;    // 16 or 32 tokens per page
    KVQuantMode kv_quant      = KVQuantMode::K8V4; // Stack A default on 24 GiB B60
    bool enable_w4a8_prefill  = true;
    bool strict_vram          = false; // Abort if weight + scratch > 22.5 GiB

    LayerType layer_type(int layer_idx) const {
        if (arch != QwenArch::QWEN4_HYBRID) {
            return LayerType::STANDARD_GQA;
        }
        // 3:1 GDN + QSA hybrid schedule
        return ((layer_idx + 1) % 4 == 0) ? LayerType::QWEN_SPARSE_ATTN : LayerType::GATED_DELTANET;
    }

    int gqa_ratio() const {
        return (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    }

    int qkv_dim() const {
        return (num_q_heads + 2 * num_kv_heads) * head_dim;
    }

    int num_kv_layers() const {
        if (arch != QwenArch::QWEN4_HYBRID) return num_layers;
        int count = 0;
        for (int i = 0; i < num_layers; ++i) {
            if (layer_type(i) == LayerType::QWEN_SPARSE_ATTN) ++count;
        }
        return count;
    }

    // KV bytes per token across all KV-storing layers
    double kv_bytes_per_token() const {
        double b_elem = 2.0;
        if (kv_quant == KVQuantMode::K8V8) b_elem = 1.0625;
        else if (kv_quant == KVQuantMode::K8V4) b_elem = 0.8125;
        return 2.0 * static_cast<double>(num_kv_layers()) * num_kv_heads * head_dim * b_elem;
    }

    // Presets from the blueprint
    static QwenModelConfig preset_qwen3_8b(QuantProfile prof = QuantProfile::Q4_K_M) {
        QwenModelConfig c;
        c.name = "Qwen3-8B";
        c.arch = QwenArch::QWEN3_DENSE;
        c.quant_profile = prof;
        c.vocab_size = 151936;
        c.hidden_size = 4096;
        c.intermediate_size = 12288;
        c.num_layers = 36;
        c.num_q_heads = 32;
        c.num_kv_heads = 8;
        c.head_dim = 128;
        c.has_qkv_bias = false;
        c.has_qk_norm = true;
        return c;
    }

    static QwenModelConfig preset_qwen2_5_14b(QuantProfile prof = QuantProfile::Q4_K_M) {
        QwenModelConfig c;
        c.name = "Qwen2.5-14B";
        c.arch = QwenArch::QWEN2_5_DENSE;
        c.quant_profile = prof;
        c.vocab_size = 152064;
        c.hidden_size = 5120;
        c.intermediate_size = 13824;
        c.num_layers = 48;
        c.num_q_heads = 40;
        c.num_kv_heads = 8;
        c.head_dim = 128;
        c.has_qkv_bias = true;
        c.has_qk_norm = false;
        return c;
    }

    static QwenModelConfig preset_qwen3_30b_a3b(QuantProfile prof = QuantProfile::Q4_K_M) {
        QwenModelConfig c;
        c.name = "Qwen3-30B-A3B";
        c.arch = QwenArch::QWEN3_MOE;
        c.quant_profile = prof;
        c.vocab_size = 151936;
        c.hidden_size = 2048;
        c.intermediate_size = 768;
        c.num_layers = 48;
        c.num_q_heads = 32;
        c.num_kv_heads = 4;
        c.head_dim = 128;
        c.has_qkv_bias = false;
        c.has_qk_norm = true;
        c.num_experts = 128;
        c.num_experts_per_tok = 8;
        c.moe_intermediate_size = 768;
        return c;
    }

    static QwenModelConfig preset_qwen4_35b_a3b(QuantProfile prof = QuantProfile::Q4_K_L) {
        QwenModelConfig c;
        c.name = "Qwen4-35B-A3B";
        c.arch = QwenArch::QWEN4_HYBRID;
        c.quant_profile = prof;
        c.vocab_size = 151936;
        c.hidden_size = 2048;
        c.intermediate_size = 512;
        c.num_layers = 40;
        c.num_q_heads = 16;
        c.num_kv_heads = 2;
        c.head_dim = 256;
        c.has_qkv_bias = false;
        c.has_qk_norm = true;
        c.zero_centered_norm = true;
        c.num_experts = 256;
        c.num_experts_per_tok = 8;
        c.moe_intermediate_size = 512;
        c.has_shared_expert = true;
        c.shared_expert_interm = 512;
        c.gdn_num_k_heads = 32;
        c.gdn_num_v_heads = 32;
        c.gdn_head_dim = 128;
        c.hc_count = 4;
        c.hc_lowrank = 256;
        c.ngram_ple_layer = 1;
        c.mtp_depth = 2;
        return c;
    }

    static QwenModelConfig preset_tiny_test(QwenArch a = QwenArch::QWEN3_DENSE,
                                            QuantProfile prof = QuantProfile::Q4_K_L) {
        QwenModelConfig c;
        c.name = "Qwen-Tiny-Test";
        c.arch = a;
        c.quant_profile = prof;
        c.vocab_size = 256;
        c.hidden_size = 256;
        c.intermediate_size = 512;
        c.num_layers = (a == QwenArch::QWEN4_HYBRID) ? 4 : 2;
        c.num_q_heads = 4;
        c.num_kv_heads = 2;
        c.head_dim = 64;
        c.max_seq_len = 512;
        c.has_qkv_bias = (a == QwenArch::QWEN2_5_DENSE);
        c.has_qk_norm = (a != QwenArch::QWEN2_5_DENSE);
        c.zero_centered_norm = (a == QwenArch::QWEN4_HYBRID);
        if (a == QwenArch::QWEN3_MOE || a == QwenArch::QWEN4_HYBRID) {
            c.num_experts = 8;
            c.num_experts_per_tok = 2;
            c.moe_intermediate_size = 256;
            c.has_shared_expert = (a == QwenArch::QWEN4_HYBRID);
            c.shared_expert_interm = 256;
        }
        if (a == QwenArch::QWEN4_HYBRID) {
            c.gdn_num_k_heads = 4;
            c.gdn_num_v_heads = 4;
            c.gdn_head_dim = 32;
            c.hc_count = 4;
            c.hc_lowrank = 64;
        }
        return c;
    }
};

} // namespace carbide
