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

    // K8V8 / K8V4 storage:
    //   K8V8: k_i8 [elems], v_i8 [elems], k_scale [scales], v_scale [scales]
    //   K8V4: k_i8 [elems], v_i4 [elems/2] (2 signed 4-bit nibbles [-7..7]+8 per byte), k_scale, v_scale
    int8_t*  k_i8    = nullptr;
    half_t*  k_scale = nullptr;
    int8_t*  v_i8    = nullptr;
    uint8_t* v_i4    = nullptr;
    half_t*  v_scale = nullptr;

    // Logical -> physical page block table for active sequence
    std::vector<int32_t> block_table;
    int seq_len = 0;

    static size_t required_bytes(const QwenModelConfig& cfg, int max_seq_len, int extra_kv_layers = 0) {
        int kv_layers = cfg.num_kv_layers() + std::max(0, extra_kv_layers);
        int pages = (max_seq_len + cfg.kv_page_size - 1) / cfg.kv_page_size;
        size_t tokens_cap = static_cast<size_t>(kv_layers) * pages * cfg.kv_page_size;
        size_t elems = tokens_cap * cfg.num_kv_heads * cfg.head_dim;
        size_t scales = tokens_cap * cfg.num_kv_heads;
        if (cfg.kv_quant == KVQuantMode::FP16) {
            return 2 * elems * sizeof(half_t) + 4096;
        }
        if (cfg.kv_quant == KVQuantMode::K8V4) {
            return elems * sizeof(int8_t) + (elems / 2) * sizeof(uint8_t) + 2 * scales * sizeof(half_t) + 4096;
        }
        return 2 * elems * sizeof(int8_t) + 2 * scales * sizeof(half_t) + 4096;
    }

    void init(StaticArena& arena, const QwenModelConfig& cfg, int max_seq_len, int extra_kv_layers = 0) {
        num_kv_layers = cfg.num_kv_layers() + std::max(0, extra_kv_layers);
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
        } else if (mode == KVQuantMode::K8V4) {
            k_i8    = arena.alloc<int8_t>(elems);
            k_scale = arena.alloc<half_t>(scales);
            v_i4    = arena.alloc<uint8_t>(elems / 2);
            v_scale = arena.alloc<half_t>(scales);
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
    void truncate(int new_len) { seq_len = std::max(0, new_len); }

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
                float inv_ks = 1.0f / ks;
                k_scale[base_sc + h] = half_t::from_float(ks);
                int8_t* kd = k_i8 + base_elem + h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    int qk = static_cast<int>(std::nearbyint(kh[d].to_float() * inv_ks));
                    kd[d] = static_cast<int8_t>(std::clamp(qk, -127, 127));
                }

                if (mode == KVQuantMode::K8V4) {
                    float vs = (v_amax > 1e-8f) ? (v_amax / 7.0f) : 1.0f;
                    float inv_vs = 1.0f / vs;
                    v_scale[base_sc + h] = half_t::from_float(vs);
                    uint8_t* vd4 = v_i4 + (base_elem + h * head_dim) / 2;
                    for (int d = 0; d < head_dim; d += 2) {
                        int q0 = std::clamp(static_cast<int>(std::nearbyint(vh[d].to_float() * inv_vs)), -7, 7) + 8;
                        int q1 = std::clamp(static_cast<int>(std::nearbyint(vh[d + 1].to_float() * inv_vs)), -7, 7) + 8;
                        vd4[d / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                } else {
                    float vs = (v_amax > 1e-8f) ? (v_amax / 127.0f) : 1.0f;
                    float inv_vs = 1.0f / vs;
                    v_scale[base_sc + h] = half_t::from_float(vs);
                    int8_t* vd = v_i8 + base_elem + h * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        int qv = static_cast<int>(std::nearbyint(vh[d].to_float() * inv_vs));
                        vd[d] = static_cast<int8_t>(std::clamp(qv, -127, 127));
                    }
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
        } else if (mode == KVQuantMode::K8V4) {
            float sc = v_scale[slot * num_kv_heads + h].to_float();
            const uint8_t* p4 = v_i4 + off / 2;
            for (int d = 0; d < head_dim; d += 2) {
                uint8_t b = p4[d / 2];
                out_d[d]     = static_cast<float>(static_cast<int>(b & 0x0F) - 8) * sc;
                out_d[d + 1] = static_cast<float>(static_cast<int>(b >> 4)   - 8) * sc;
            }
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
struct GDNVerifySlots {
    uint32_t committed_slot = 0;
    uint32_t ring_size      = 1; // 1 + max_spec_depth
    uint32_t src_slots[16]  = {};
    uint32_t dst_slots[16]  = {};
};

struct GDNStatePool {
    int      num_gdn_layers = 0;
    int      num_k_heads    = 0;
    int      num_v_heads    = 0;
    int      head_dim       = 0;
    int      conv_kernel    = 4;
    int      conv_channels  = 0;
    int      spec_depth       = 0; // speculative depth; ring_size = 2 + spec_depth (for conv ring)
    uint32_t ring_size        = 1;
    uint32_t state_ring_slots = 1; // 1 when SpecLA deferred commit is active, else ring_size
    bool     use_specla       = false;
    int32_t  pending_commit_count = 0;
    int32_t  specla_bank          = 0; // ping-pong bank (0 or 1) for race-free specla_k

    // State tensor: [num_gdn_layers, state_ring_slots, num_v_heads, head_dim, head_dim]
    float* state_ring = nullptr;
    // Short conv1d history: [num_gdn_layers, ring_size, conv_channels, conv_kernel - 1]
    float* conv_state = nullptr;
    // SpecLA deferred rank-1 commit factors (only when use_specla == true):
    //   specla_k:     [num_gdn_layers, 2, MAX_SPECLA_M, num_k_heads, head_dim] (ping-ponged)
    //   specla_delta: [num_gdn_layers, MAX_SPECLA_M, num_v_heads, head_dim]
    //   specla_dec:   [num_gdn_layers, MAX_SPECLA_M, num_v_heads]
    static constexpr int MAX_SPECLA_M = 16;
    float* specla_k     = nullptr;
    float* specla_delta = nullptr;
    float* specla_dec   = nullptr;
    // Single-slot prefix-reuse checkpoint (saved after prompt prefill)
    float* checkpoint_state = nullptr; // [num_gdn_layers, num_v_heads, head_dim, head_dim]
    float* checkpoint_conv  = nullptr; // [num_gdn_layers, conv_channels, conv_kernel - 1]
    uint32_t committed_slot = 0;

    inline uint32_t spec_slot(uint32_t step) const {
        return (committed_slot + 1u + step) % ring_size;
    }

    inline size_t state_slot_stride() const {
        return static_cast<size_t>(num_v_heads) * head_dim * head_dim;
    }

    inline size_t conv_slot_stride() const {
        return static_cast<size_t>(conv_channels) * std::max(1, conv_kernel - 1);
    }

    inline size_t specla_k_bank_stride() const {
        return static_cast<size_t>(MAX_SPECLA_M) * num_k_heads * head_dim;
    }
    inline size_t specla_delta_layer_stride() const {
        return static_cast<size_t>(MAX_SPECLA_M) * num_v_heads * head_dim;
    }
    inline size_t specla_dec_layer_stride() const {
        return static_cast<size_t>(MAX_SPECLA_M) * num_v_heads;
    }
    inline float* layer_specla_k(int gdn_layer) const {
        return specla_k ? (specla_k + static_cast<size_t>(gdn_layer) * 2 * specla_k_bank_stride()) : nullptr;
    }
    inline float* layer_specla_delta(int gdn_layer) const {
        return specla_delta ? (specla_delta + static_cast<size_t>(gdn_layer) * specla_delta_layer_stride()) : nullptr;
    }
    inline float* layer_specla_dec(int gdn_layer) const {
        return specla_dec ? (specla_dec + static_cast<size_t>(gdn_layer) * specla_dec_layer_stride()) : nullptr;
    }

    static bool supports_specla(const QwenModelConfig& cfg, int eff_spec) {
        return eff_spec > 0 && cfg.gdn_head_dim == 128 && cfg.gdn_conv_kernel == 4;
    }

    static size_t required_bytes(const QwenModelConfig& cfg, int min_spec_depth = 0) {
        if (cfg.arch != QwenArch::QWEN4_HYBRID) return 0;
        int gdn_layers = cfg.num_layers - cfg.num_kv_layers();
        const int eff_spec = std::max(std::max(0, cfg.mtp_depth), min_spec_depth);
        const int r_size = (eff_spec > 0) ? (2 + eff_spec) : 1;
        const bool specla = supports_specla(cfg, eff_spec);
        const int s_ring_slots = specla ? 1 : r_size;
        int total_s_slots = s_ring_slots + 1;
        int total_c_slots = r_size + 1;
        int c_ch  = (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim;
        size_t state_elems = static_cast<size_t>(gdn_layers) * total_s_slots * cfg.gdn_num_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
        size_t conv_elems  = static_cast<size_t>(gdn_layers) * total_c_slots * std::max(1, cfg.gdn_conv_kernel - 1) * c_ch;
        size_t specla_elems = 0;
        if (specla) {
            specla_elems = static_cast<size_t>(gdn_layers) * MAX_SPECLA_M *
                (2 * static_cast<size_t>(cfg.gdn_num_k_heads) * cfg.gdn_head_dim +
                 static_cast<size_t>(cfg.gdn_num_v_heads) * cfg.gdn_head_dim +
                 static_cast<size_t>(cfg.gdn_num_v_heads));
        }
        return (state_elems + conv_elems + specla_elems) * sizeof(float) + 16384;
    }

    void init(StaticArena& arena, const QwenModelConfig& cfg, int min_spec_depth = 0) {
        if (cfg.arch != QwenArch::QWEN4_HYBRID) return;
        num_gdn_layers = cfg.num_layers - cfg.num_kv_layers();
        num_k_heads    = cfg.gdn_num_k_heads;
        num_v_heads    = cfg.gdn_num_v_heads;
        head_dim       = cfg.gdn_head_dim;
        conv_kernel    = cfg.gdn_conv_kernel;
        conv_channels  = (2 * num_k_heads + num_v_heads) * head_dim;
        spec_depth     = std::max(std::max(0, cfg.mtp_depth), min_spec_depth);
        ring_size      = static_cast<uint32_t>((spec_depth > 0) ? (2 + spec_depth) : 1);
        use_specla     = supports_specla(cfg, spec_depth);
        state_ring_slots = use_specla ? 1u : ring_size;
        committed_slot = 0;
        pending_commit_count = 0;
        specla_bank = 0;

        size_t state_elems = static_cast<size_t>(num_gdn_layers) * state_ring_slots * state_slot_stride();
        size_t conv_elems  = static_cast<size_t>(num_gdn_layers) * ring_size * conv_slot_stride();
        state_ring       = arena.alloc<float>(state_elems);
        conv_state       = arena.alloc<float>(conv_elems);
        checkpoint_state = arena.alloc<float>(static_cast<size_t>(num_gdn_layers) * state_slot_stride());
        checkpoint_conv  = arena.alloc<float>(static_cast<size_t>(num_gdn_layers) * conv_slot_stride());
        if (use_specla) {
            specla_k     = arena.alloc<float>(static_cast<size_t>(num_gdn_layers) * 2 * specla_k_bank_stride());
            specla_delta = arena.alloc<float>(static_cast<size_t>(num_gdn_layers) * specla_delta_layer_stride());
            specla_dec   = arena.alloc<float>(static_cast<size_t>(num_gdn_layers) * specla_dec_layer_stride());
        }
    }

    void save_checkpoint(const StaticArena& arena) const {
        if (num_gdn_layers <= 0 || !checkpoint_state) return;
        const size_t s_bytes = state_slot_stride() * sizeof(float);
        const size_t c_bytes = conv_slot_stride()  * sizeof(float);
        for (int l = 0; l < num_gdn_layers; ++l) {
            const float* src_s = layer_state(l, committed_slot);
            float*       dst_s = checkpoint_state + static_cast<size_t>(l) * state_slot_stride();
            const float* src_c = layer_conv_state(l, committed_slot);
            float*       dst_c = checkpoint_conv  + static_cast<size_t>(l) * conv_slot_stride();
            arena.copy_device_to_device_async(dst_s, src_s, s_bytes);
            arena.copy_device_to_device_async(dst_c, src_c, c_bytes);
        }
    }

    void restore_checkpoint(const StaticArena& arena) {
        if (num_gdn_layers <= 0 || !checkpoint_state) return;
        committed_slot = 0;
        const size_t s_bytes = state_slot_stride() * sizeof(float);
        const size_t c_bytes = conv_slot_stride()  * sizeof(float);
        for (int l = 0; l < num_gdn_layers; ++l) {
            const float* src_s = checkpoint_state + static_cast<size_t>(l) * state_slot_stride();
            float*       dst_s = layer_state(l, 0);
            const float* src_c = checkpoint_conv  + static_cast<size_t>(l) * conv_slot_stride();
            float*       dst_c = layer_conv_state(l, 0);
            arena.copy_device_to_device_async(dst_s, src_s, s_bytes);
            arena.copy_device_to_device_async(dst_c, src_c, c_bytes);
        }
    }

    float* layer_state_base(int gdn_layer) const {
        return state_ring + static_cast<size_t>(gdn_layer) * state_ring_slots * state_slot_stride();
    }

    float* layer_state(int gdn_layer, uint32_t slot) const {
        return layer_state_base(gdn_layer) + static_cast<size_t>(slot % state_ring_slots) * state_slot_stride();
    }

    float* layer_conv_state_base(int gdn_layer) const {
        return conv_state + static_cast<size_t>(gdn_layer) * ring_size * conv_slot_stride();
    }

    float* layer_conv_state(int gdn_layer, uint32_t slot) const {
        return layer_conv_state_base(gdn_layer) + static_cast<size_t>(slot % ring_size) * conv_slot_stride();
    }

    float* layer_conv_state(int gdn_layer) const {
        return layer_conv_state(gdn_layer, committed_slot);
    }

    // Zero-recompute rollback promotion when `accepted` of `drafted` tokens are kept
    void commit_speculative(uint32_t new_committed_slot) {
        committed_slot = new_committed_slot % ring_size;
    }

    void reset(const StaticArena& arena) {
        committed_slot = 0;
        pending_commit_count = 0;
        specla_bank = 0;
        if (state_ring && num_gdn_layers > 0) {
            size_t state_elems = static_cast<size_t>(num_gdn_layers) * state_ring_slots * state_slot_stride();
            arena.zero(state_ring, state_elems * sizeof(float));
        }
        if (conv_state && num_gdn_layers > 0) {
            size_t conv_elems = static_cast<size_t>(num_gdn_layers) * ring_size * conv_slot_stride();
            arena.zero(conv_state, conv_elems * sizeof(float));
        }
    }
};

} // namespace carbide
