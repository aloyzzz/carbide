#pragma once

#include "carbide/memory.hpp"
#include "carbide/model_config.hpp"
#include "carbide/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace carbide {

// ============================================================================
// Paged KV-Cache (Section 6.2)
// Supports FP16, K8V8 (per-head INT8 with FP16 scale — recommended B60 default),
// and K8V4 (ultra-long context on 32B models).
// Layout per layer:
//   FP16: k_pages [num_pages, page_size, H_kv, D] (half_t)
//         v_pages [num_pages, page_size, H_kv, D] (half_t)
//   K8V8: k_i8    [num_pages, page_size, H_kv, D] (int8_t)
//         k_scale [num_pages, page_size, H_kv]    (half_t)
//         v_i8    [num_pages, page_size, H_kv, D] (int8_t)
//         v_scale [num_pages, page_size, H_kv]    (half_t)
// ============================================================================
struct PagedKVCache {
    int num_kv_layers = 0;
    int num_kv_heads  = 0;
    int head_dim      = 0;
    int page_size     = 16;
    int max_pages     = 0;
    KVQuantMode mode  = KVQuantMode::K8V8;

    // FP16 storage (used when mode == FP16)
    half_t* k_fp16 = nullptr;
    half_t* v_fp16 = nullptr;

    // K8V8 storage (used when mode == K8V8 or K8V4)
    int8_t* k_i8    = nullptr;
    half_t* k_scale = nullptr;
    int8_t* v_i8    = nullptr;
    half_t* v_scale = nullptr;

    // Logical -> physical page block table for active sequence
    std::vector<int32_t> block_table;
    int seq_len = 0;

    static size_t required_bytes(const QwenModelConfig& cfg, int max_seq_len) {
        int kv_layers = cfg.num_kv_layers();
        int pages = (max_seq_len + cfg.kv_page_size - 1) / cfg.kv_page_size;
        size_t tokens_cap = static_cast<size_t>(kv_layers) * pages * cfg.kv_page_size;
        size_t elems = tokens_cap * cfg.num_kv_heads * cfg.head_dim;
        size_t scales = tokens_cap * cfg.num_kv_heads;
        if (cfg.kv_quant == KVQuantMode::FP16) {
            return 2 * elems * sizeof(half_t) + 4096;
        }
        return 2 * elems * sizeof(int8_t) + 2 * scales * sizeof(half_t) + 4096;
    }

    void init(StaticArena& arena, const QwenModelConfig& cfg, int max_seq_len) {
        num_kv_layers = cfg.num_kv_layers();
        num_kv_heads  = cfg.num_kv_heads;
        head_dim      = cfg.head_dim;
        page_size     = cfg.kv_page_size;
        max_pages     = (max_seq_len + page_size - 1) / page_size;
        mode          = cfg.kv_quant;
        seq_len       = 0;

        size_t tokens_cap = static_cast<size_t>(num_kv_layers) * max_pages * page_size;
        size_t elems      = tokens_cap * num_kv_heads * head_dim;
        size_t scales     = tokens_cap * num_kv_heads;

        if (mode == KVQuantMode::FP16) {
            k_fp16 = arena.alloc<half_t>(elems);
            v_fp16 = arena.alloc<half_t>(elems);
        } else {
            k_i8    = arena.alloc<int8_t>(elems);
            k_scale = arena.alloc<half_t>(scales);
            v_i8    = arena.alloc<int8_t>(elems);
            v_scale = arena.alloc<half_t>(scales);
        }

        block_table.resize(max_pages);
        for (int p = 0; p < max_pages; ++p) {
            block_table[p] = p; // Identity mapping for single-sequence arena
        }
    }

    void reset() { seq_len = 0; }

    inline size_t token_slot(int kv_layer, int pos) const {
        int logical_page = pos / page_size;
        int page_off     = pos % page_size;
        int phys_page    = block_table[logical_page];
        return (static_cast<size_t>(kv_layer) * max_pages + phys_page) * page_size + page_off;
    }

    void write_token(int kv_layer, int pos, const half_t* k_in, const half_t* v_in) {
        size_t slot = token_slot(kv_layer, pos);
        size_t base_elem = slot * num_kv_heads * head_dim;

        if (mode == KVQuantMode::FP16) {
            std::memcpy(k_fp16 + base_elem, k_in, num_kv_heads * head_dim * sizeof(half_t));
            std::memcpy(v_fp16 + base_elem, v_in, num_kv_heads * head_dim * sizeof(half_t));
        } else {
            size_t base_sc = slot * num_kv_heads;
            for (int h = 0; h < num_kv_heads; ++h) {
                const half_t* kh = k_in + h * head_dim;
                const half_t* vh = v_in + h * head_dim;

                float k_amax = 0.0f, v_amax = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    k_amax = std::max(k_amax, std::fabs(kh[d].to_float()));
                    v_amax = std::max(v_amax, std::fabs(vh[d].to_float()));
                }
                float ks = (k_amax > 1e-8f) ? (k_amax / 127.0f) : 1.0f;
                float vs = (v_amax > 1e-8f) ? (v_amax / 127.0f) : 1.0f;
                float inv_ks = 1.0f / ks;
                float inv_vs = 1.0f / vs;

                k_scale[base_sc + h] = half_t::from_float(ks);
                v_scale[base_sc + h] = half_t::from_float(vs);

                int8_t* kd = k_i8 + base_elem + h * head_dim;
                int8_t* vd = v_i8 + base_elem + h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    int qk = static_cast<int>(std::nearbyint(kh[d].to_float() * inv_ks));
                    int qv = static_cast<int>(std::nearbyint(vh[d].to_float() * inv_vs));
                    kd[d] = static_cast<int8_t>(std::clamp(qk, -127, 127));
                    vd[d] = static_cast<int8_t>(std::clamp(qv, -127, 127));
                }
            }
        }
    }

    void read_head_k(int kv_layer, int pos, int h, float* out_d) const {
        size_t slot = token_slot(kv_layer, pos);
        size_t off  = (slot * num_kv_heads + h) * head_dim;
        if (mode == KVQuantMode::FP16) {
            for (int d = 0; d < head_dim; ++d) out_d[d] = k_fp16[off + d].to_float();
        } else {
            float sc = k_scale[slot * num_kv_heads + h].to_float();
            for (int d = 0; d < head_dim; ++d) out_d[d] = static_cast<float>(k_i8[off + d]) * sc;
        }
    }

    void read_head_v(int kv_layer, int pos, int h, float* out_d) const {
        size_t slot = token_slot(kv_layer, pos);
        size_t off  = (slot * num_kv_heads + h) * head_dim;
        if (mode == KVQuantMode::FP16) {
            for (int d = 0; d < head_dim; ++d) out_d[d] = v_fp16[off + d].to_float();
        } else {
            float sc = v_scale[slot * num_kv_heads + h].to_float();
            for (int d = 0; d < head_dim; ++d) out_d[d] = static_cast<float>(v_i8[off + d]) * sc;
        }
    }
};

// ============================================================================
// Gated DeltaNet (GDN) Double-Buffered Recurrent State Pool (Section 3.6)
// Enables zero-recompute speculative rollback for Qwen4-35B-A3B / Flash-Next.
// Each head stores S_t in R^{D x D} (e.g., 128 x 128 = 32 KB in FP16).
// ============================================================================
struct GDNStatePool {
    int num_gdn_layers = 0;
    int num_v_heads    = 0;
    int head_dim       = 0;
    int conv_kernel    = 4;
    int spec_depth     = 1; // 1 committed + spec_depth speculative slots

    // State tensor: [num_gdn_layers, 1 + spec_depth, num_v_heads, head_dim, head_dim]
    float* state_ring = nullptr;
    // Short conv1d history: [num_gdn_layers, conv_kernel, num_v_heads * head_dim]
    float* conv_state = nullptr;
    int committed_slot = 0;

    static size_t required_bytes(const QwenModelConfig& cfg) {
        if (cfg.arch != QwenArch::QWEN4_HYBRID) return 0;
        int gdn_layers = cfg.num_layers - cfg.num_kv_layers();
        int slots = 1 + std::max(1, cfg.mtp_depth);
        size_t state_elems = static_cast<size_t>(gdn_layers) * slots * cfg.gdn_num_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
        size_t conv_elems  = static_cast<size_t>(gdn_layers) * cfg.gdn_conv_kernel * cfg.gdn_num_v_heads * cfg.gdn_head_dim;
        return (state_elems + conv_elems) * sizeof(float) + 4096;
    }

    void init(StaticArena& arena, const QwenModelConfig& cfg) {
        if (cfg.arch != QwenArch::QWEN4_HYBRID) return;
        num_gdn_layers = cfg.num_layers - cfg.num_kv_layers();
        num_v_heads    = cfg.gdn_num_v_heads;
        head_dim       = cfg.gdn_head_dim;
        conv_kernel    = cfg.gdn_conv_kernel;
        spec_depth     = std::max(1, cfg.mtp_depth);
        committed_slot = 0;

        size_t state_elems = static_cast<size_t>(num_gdn_layers) * (1 + spec_depth) * num_v_heads * head_dim * head_dim;
        size_t conv_elems  = static_cast<size_t>(num_gdn_layers) * conv_kernel * num_v_heads * head_dim;
        state_ring = arena.alloc<float>(state_elems);
        conv_state = arena.alloc<float>(conv_elems);
    }

    float* layer_state(int gdn_layer, int slot) const {
        size_t stride = static_cast<size_t>(num_v_heads) * head_dim * head_dim;
        return state_ring + (static_cast<size_t>(gdn_layer) * (1 + spec_depth) + slot) * stride;
    }

    // Zero-recompute rollback promotion when `accepted` of `drafted` tokens are kept
    void commit_speculative(int accepted_slot) {
        committed_slot = accepted_slot % (1 + spec_depth);
    }

    void reset() {
        committed_slot = 0;
        if (state_ring && num_gdn_layers > 0) {
            size_t state_elems = static_cast<size_t>(num_gdn_layers) * (1 + spec_depth) * num_v_heads * head_dim * head_dim;
            std::memset(state_ring, 0, state_elems * sizeof(float));
        }
        if (conv_state && num_gdn_layers > 0) {
            size_t conv_elems = static_cast<size_t>(num_gdn_layers) * conv_kernel * num_v_heads * head_dim;
            std::memset(conv_state, 0, conv_elems * sizeof(float));
        }
    }
};

} // namespace carbide
