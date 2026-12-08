#pragma once

#include "carbide/types.hpp"

#include <string>
#include <vector>

namespace carbide {

// ============================================================================
// Quantization Profiles Tuned for Q4_K_M and Q4_K_L on Intel Arc Pro B60
// ============================================================================
// How GGUF Q4_K_M and Q4_K_L map onto zero-shuffle Xe2 VNNI-2 layouts:
//
// 1. Q4_K_M:
//    - attn_q, attn_k, attn_o, ffn_gate, ffn_up, (most) ffn_down -> GGUF Q4_K
//      => Losslessly repacked to W4_B60_VNNI2_G32 (0.0 quantization loss,
//         zero 6-bit scale bit-unpacking at runtime, SoA FP16 scales/szps).
//         Gate+Up are interleaved into W4_B60_SWIGLU_VNNI2_G32 (256B bursts).
//    - attn_v, sensitive ffn_down (every 2nd layer / first & last),
//      token_embd, output (lm_head) -> GGUF Q6_K
//      => Losslessly repacked to Q6_K_B60_VNNI2 (G=16, 4b-lo + 2b-hi planes).
//
// 2. Q4_K_L:
//    - Identical to Q4_K_M for transformer blocks (Q4_K + Q6_K on attn_v /
//      sensitive ffn_down), EXCEPT:
//    - token_embd and output (lm_head) -> GGUF Q8_0
//      => Losslessly repacked to Q8_0_B60_VNNI2 (and Q8_0_B60_VNNI4 for
//         INT8 DPAS prefill), preserving maximum Qwen math/code perplexity
//         and logit fidelity with only ~2-3% extra VRAM over Q4_K_M.
//
// 3. AUTOROUND_W4_G128:
//    - Blueprint's Intel AutoRound mixed-precision recipe (W4A16 g128 routed
//      experts, W8A16 g128 GDN projections, FP8 E4M3FN N-gram PLE, BF16/FP16
//      routers/QSA/lm_head).
// ============================================================================

enum class QuantProfile : uint32_t {
    Q4_K_M          = 0,
    Q4_K_L          = 1,
    AUTOROUND_W4_G128 = 2,
};

enum class TensorRole : uint32_t {
    TOKEN_EMBD,
    LM_HEAD,
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_O,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
    MOE_ROUTER,
    MOE_EXPERT_GATE,
    MOE_EXPERT_UP,
    MOE_EXPERT_DOWN,
    MOE_SHARED_EXPERT,
    GDN_PROJ,          // Qwen4 Gated DeltaNet projections
    QSA_INDEXER,       // Qwen4 QSA sparse indexer
    HYPER_CONN,        // Qwen4 4-branch Gated Residual
    NGRAM_PLE,         // Qwen4 N-gram PLE / Engram table
    NORM_OR_BIAS,
};

inline const char* quant_profile_name(QuantProfile p) {
    switch (p) {
        case QuantProfile::Q4_K_M:            return "Q4_K_M";
        case QuantProfile::Q4_K_L:            return "Q4_K_L";
        case QuantProfile::AUTOROUND_W4_G128: return "AUTOROUND_W4_G128";
    }
    return "UNKNOWN";
}

// Recommended target B60 format for a given tensor role & layer under a profile
inline QuantFormat target_format_for_role(QuantProfile profile, TensorRole role, int layer_idx, int num_layers) {
    if (role == TensorRole::NORM_OR_BIAS || role == TensorRole::MOE_ROUTER ||
        role == TensorRole::QSA_INDEXER  || role == TensorRole::HYPER_CONN) {
        return QuantFormat::F16;
    }
    if (role == TensorRole::NGRAM_PLE) {
        return QuantFormat::FP8_E4M3FN;
    }

    if (profile == QuantProfile::Q4_K_M) {
        switch (role) {
            case TensorRole::TOKEN_EMBD:
            case TensorRole::LM_HEAD:
            case TensorRole::ATTN_V:
                return QuantFormat::Q6_K_B60_VNNI2;
            case TensorRole::FFN_DOWN:
                // llama.cpp Q4_K_M elevates sensitive ffn_down layers to Q6_K
                if (layer_idx < num_layers / 8 || layer_idx >= (7 * num_layers) / 8 || (layer_idx % 3 == 0)) {
                    return QuantFormat::Q6_K_B60_VNNI2;
                }
                return QuantFormat::W4_B60_VNNI2_G32;
            case TensorRole::GDN_PROJ:
                return QuantFormat::Q8_0_B60_VNNI2;
            default:
                return QuantFormat::W4_B60_VNNI2_G32;
        }
    }

    if (profile == QuantProfile::Q4_K_L) {
        switch (role) {
            case TensorRole::TOKEN_EMBD:
            case TensorRole::LM_HEAD:
                // Q4_K_L signature: Q8_0 for embeddings and output head
                return QuantFormat::Q8_0_B60_VNNI2;
            case TensorRole::ATTN_V:
                return QuantFormat::Q6_K_B60_VNNI2;
            case TensorRole::FFN_DOWN:
                if (layer_idx < num_layers / 8 || layer_idx >= (7 * num_layers) / 8 || (layer_idx % 2 == 0)) {
                    return QuantFormat::Q6_K_B60_VNNI2;
                }
                return QuantFormat::W4_B60_VNNI2_G32;
            case TensorRole::GDN_PROJ:
                return QuantFormat::Q8_0_B60_VNNI2;
            default:
                return QuantFormat::W4_B60_VNNI2_G32;
        }
    }

    // AUTOROUND_W4_G128
    switch (role) {
        case TensorRole::TOKEN_EMBD:
        case TensorRole::LM_HEAD:
        case TensorRole::MOE_SHARED_EXPERT:
            return QuantFormat::F16;
        case TensorRole::GDN_PROJ:
            return QuantFormat::Q8_0_B60_VNNI2;
        default:
            return QuantFormat::W4_B60_VNNI2_G128;
    }
}

// Effective bytes per weight (including SoA metadata) for B60 VRAM & roofline estimation
inline double effective_bytes_per_weight(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:                      return 4.0;
        case QuantFormat::F16:                      return 2.0;
        // W4_B60_VNNI2_G32: 0.5B weight + 2B scale / 32 + 2B szp / 32 = 0.625 B/weight
        // (vs raw Q4_K 144/256 = 0.5625 B/w; +0.0625 B/w eliminates ALL 6-bit scale unpacking!)
        case QuantFormat::W4_B60_VNNI2_G32:
        case QuantFormat::W4_B60_SWIGLU_VNNI2_G32:  return 0.625;
        // W4_B60_VNNI2_G128: 0.5B + 4B / 128 = 0.53125 B/weight
        case QuantFormat::W4_B60_VNNI2_G128:
        case QuantFormat::W4_B60_SWIGLU_VNNI2_G128: return 0.53125;
        case QuantFormat::W4A8_B60_VNNI4_G32:       return 0.5625;
        case QuantFormat::W4A8_B60_VNNI4_G128:      return 0.515625;
        // Q6_K_B60_VNNI2: 0.5B lo + 0.25B hi + 2B scale / 16 = 0.875 B/weight
        case QuantFormat::Q6_K_B60_VNNI2:           return 0.875;
        // Q8_0_B60_VNNI2/4: 1.0B weight + 2B scale / 32 = 1.0625 B/weight
        case QuantFormat::Q8_0_B60_VNNI2:
        case QuantFormat::Q8_0_B60_VNNI4:           return 1.0625;
        case QuantFormat::FP8_E4M3FN:               return 1.0;
    }
    return 2.0;
}

} // namespace carbide
