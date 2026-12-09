#pragma once

#include "carbide/kernels.hpp"
#include "carbide/memory.hpp"
#include "carbide/types.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace carbide {

// ============================================================================
// DFlash2 Parallel Block-Diffusion Speculative Draft Model
// Matches RadixArk/Qwen4-35B-A3B-Dflash2 & GGUF conversions (general.architecture="dflash")
// ============================================================================
struct DFlash2Config {
    int   num_layers        = 5;
    int   hidden_size       = 2048;
    int   intermediate_size = 6144;
    int   num_q_heads       = 16;
    int   num_kv_heads      = 2;
    int   head_dim          = 128;
    int   sliding_window    = 2048;
    bool  causal           = false;  // DFlash1 drafts are non-causal unless metadata says otherwise
    int   block_size        = 8;     // [anchor, MASK x 7] -> 7 drafted tokens
    int   vocab_size        = 248320;
    int   mask_token_id     = 248077;
    int   conv_kernel_size  = 2;
    int   conv_group_size   = 16;    // hidden_size / conv_group_size = 128 groups
    int   selector_rank     = 256;
    int   selector_top_k    = 16;
    float rms_norm_eps      = 1e-6f;
    float rope_theta        = 10000000.0f;
    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};

    int num_conv_groups() const {
        return (conv_group_size > 0) ? (hidden_size / conv_group_size) : 0;
    }
    int conv_proj_dim() const {
        return 2 * conv_kernel_size * num_conv_groups(); // 2 (in/out) * 2 (tap0/tap1) * 128 = 512
    }
    int q_dim() const  { return num_q_heads  * head_dim; }
    int kv_dim() const { return num_kv_heads * head_dim; }
};

// Row-indexed codebook [vocab_size, rank] for DFlash2 CandidateSelector (predecessor / successor).
// Stored compactly in Q8_0 blocks (34B per 32 elems -> ~68 MiB per table) or FP16 (~127 MiB per table).
struct DFlash2Codebook {
    bool          is_q8_0    = false;
    int           vocab_size = 0;
    int           rank       = 0;
    const uint8_t* data      = nullptr; // Q8_0 raw blocks [vocab_size, rank/32 * 34B] OR half_t [vocab_size, rank]
    size_t        row_bytes  = 0;
};

struct DFlash2LayerWeights {
    const half_t*      attn_norm      = nullptr; // [H]
    const float*       attn_conv_base = nullptr; // [2(in/out), 2(tap0/tap1), H]
    PackedWeightMatrix attn_conv_proj;           // [512, H]
    PackedWeightMatrix w_q;                      // [q_dim, H]
    PackedWeightMatrix w_k;                      // [kv_dim, H]
    PackedWeightMatrix w_v;                      // [kv_dim, H]
    const half_t*      q_norm         = nullptr; // [head_dim]
    const half_t*      k_norm         = nullptr; // [head_dim]
    PackedWeightMatrix w_o;                      // [H, q_dim]

    const half_t*      ffn_norm       = nullptr; // [H]
    const float*       ffn_conv_base  = nullptr; // [2(in/out), 2(tap0/tap1), H]
    PackedWeightMatrix ffn_conv_proj;            // [512, H]
    PackedWeightMatrix w_gate_up_swiglu;         // [intermediate_size, H] fused SwiGLU
    PackedWeightMatrix w_down;                   // [H, intermediate_size]
};

struct DFlash2HeadWeights {
    bool enabled = false;
    DFlash2Config config;

    PackedWeightMatrix fc;              // [H, num_taps * H] (2048 x 10240)
    const half_t*      hidden_norm  = nullptr; // [H] enc.output_norm.weight
    const half_t*      output_norm  = nullptr; // [H] output_norm.weight
    const half_t*      mask_embd    = nullptr; // [H] pre-cached target token_embd[mask_token_id] on GPU

    PackedWeightMatrix selector_hidden; // [selector_rank, H] (256 x 2048)
    DFlash2Codebook    selector_pred;   // [vocab_size, selector_rank]
    DFlash2Codebook    selector_succ;   // [vocab_size, selector_rank]

    std::vector<DFlash2LayerWeights> layers; // [num_layers]
};

// ============================================================================
// Compact FP16 Sliding-Window KV Cache for DFlash2 Context Features (~10 MiB)
// Layout: [num_layers, sliding_window, num_kv_heads, head_dim] FP16
// Stores ONLY committed target-context K/V so rejected drafts never pollute KV!
// ============================================================================
struct DFlash2SlidingKVCache {
    int num_layers     = 0;
    int sliding_window = 0;
    int num_kv_heads   = 0;
    int head_dim       = 0;
    int seq_len        = 0; // total target-context tokens written (ring pos = t % sliding_window)

    half_t* k_cache      = nullptr;
    half_t* v_cache      = nullptr;
    half_t* k_cache_ckpt = nullptr;
    half_t* v_cache_ckpt = nullptr;

    static size_t elems_per_table(const DFlash2Config& cfg) {
        return static_cast<size_t>(cfg.num_layers) * cfg.sliding_window * cfg.num_kv_heads * cfg.head_dim;
    }

    static size_t required_bytes(const DFlash2Config& cfg) {
        // K + V + K_ckpt + V_ckpt in FP16 (~20 MiB total for 5 layers x 2048 x 2 x 128)
        return elems_per_table(cfg) * 4 * sizeof(half_t) + 4096;
    }

    void init(StaticArena& arena, const DFlash2Config& cfg) {
        num_layers     = cfg.num_layers;
        sliding_window = cfg.sliding_window;
        num_kv_heads   = cfg.num_kv_heads;
        head_dim       = cfg.head_dim;
        seq_len        = 0;
        size_t n = elems_per_table(cfg);
        k_cache      = arena.alloc<half_t>(n);
        v_cache      = arena.alloc<half_t>(n);
        k_cache_ckpt = arena.alloc<half_t>(n);
        v_cache_ckpt = arena.alloc<half_t>(n);
    }

    void reset() { seq_len = 0; }

    size_t layer_stride() const {
        return static_cast<size_t>(sliding_window) * num_kv_heads * head_dim;
    }
    half_t* layer_k(int l) const { return k_cache + static_cast<size_t>(l) * layer_stride(); }
    half_t* layer_v(int l) const { return v_cache + static_cast<size_t>(l) * layer_stride(); }

    void save_checkpoint(const StaticArena& arena) const {
        if (!k_cache || !k_cache_ckpt) return;
        size_t bytes = static_cast<size_t>(num_layers) * layer_stride() * sizeof(half_t);
        arena.copy_device_to_device_async(k_cache_ckpt, k_cache, bytes);
        arena.copy_device_to_device_async(v_cache_ckpt, v_cache, bytes);
    }

    void restore_checkpoint(const StaticArena& arena, int ckpt_seq_len) {
        if (!k_cache || !k_cache_ckpt) return;
        size_t bytes = static_cast<size_t>(num_layers) * layer_stride() * sizeof(half_t);
        arena.copy_device_to_device_async(k_cache, k_cache_ckpt, bytes);
        arena.copy_device_to_device_async(v_cache, v_cache_ckpt, bytes);
        seq_len = ckpt_seq_len;
    }
};

} // namespace carbide
