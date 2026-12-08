#include "carbide/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>

namespace carbide {

namespace {

// Deterministic helper to generate a quantized weight matrix according to target QuantFormat
PackedWeightMatrix make_synthetic_matrix(
    StaticArena& arena,
    QuantFormat fmt,
    int N, int K,
    std::mt19937& rng,
    const std::string& name,
    size_t& byte_counter) {

    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::vector<float> fp32(static_cast<size_t>(N) * K);
    for (float& v : fp32) v = dist(rng);

    RepackedTensorHost repacked;
    if (fmt == QuantFormat::W4_B60_VNNI2_G32) {
        int nb = K / 256;
        std::vector<BlockQ4K> blocks(static_cast<size_t>(N) * nb);
        for (int r = 0; r < N; ++r) {
            quantize_row_q4_k(fp32.data() + static_cast<size_t>(r) * K, blocks.data() + static_cast<size_t>(r) * nb, K);
        }
        repacked = repack_q4_k_to_b60_vnni2_g32(blocks.data(), N, K, name);
    } else if (fmt == QuantFormat::Q6_K_B60_VNNI2) {
        int nb = K / 256;
        std::vector<BlockQ6K> blocks(static_cast<size_t>(N) * nb);
        for (int r = 0; r < N; ++r) {
            quantize_row_q6_k(fp32.data() + static_cast<size_t>(r) * K, blocks.data() + static_cast<size_t>(r) * nb, K);
        }
        repacked = repack_q6_k_to_b60_vnni2(blocks.data(), N, K, name);
    } else if (fmt == QuantFormat::Q8_0_B60_VNNI2) {
        int nb = K / 32;
        std::vector<BlockQ8_0> blocks(static_cast<size_t>(N) * nb);
        for (int r = 0; r < N; ++r) {
            quantize_row_q8_0(fp32.data() + static_cast<size_t>(r) * K, blocks.data() + static_cast<size_t>(r) * nb, K);
        }
        repacked = repack_q8_0_to_b60_vnni2(blocks.data(), N, K, name);
    } else if (fmt == QuantFormat::W4_B60_VNNI2_G128) {
        int ng = K / 128;
        std::vector<uint8_t> w4(static_cast<size_t>(N) * K);
        std::vector<half_t> sc(static_cast<size_t>(N) * ng);
        std::vector<half_t> zp(static_cast<size_t>(N) * ng);
        for (int r = 0; r < N; ++r) {
            for (int g = 0; g < ng; ++g) {
                float vmin = 1e9f, vmax = -1e9f;
                for (int i = 0; i < 128; ++i) {
                    float v = fp32[static_cast<size_t>(r) * K + g * 128 + i];
                    vmin = std::min(vmin, v);
                    vmax = std::max(vmax, v);
                }
                float s = std::max((vmax - vmin) / 15.0f, 1e-6f);
                float z = -vmin / s;
                sc[r * ng + g] = half_t::from_float(s);
                zp[r * ng + g] = half_t::from_float(z);
                for (int i = 0; i < 128; ++i) {
                    int q = std::clamp<int>(static_cast<int>(std::nearbyint((fp32[static_cast<size_t>(r) * K + g * 128 + i] - vmin) / s)), 0, 15);
                    w4[static_cast<size_t>(r) * K + g * 128 + i] = static_cast<uint8_t>(q);
                }
            }
        }
        repacked = repack_w4_g128_to_b60_vnni2(w4.data(), sc.data(), zp.data(), N, K, name);
    } else {
        // F16
        repacked.name = name;
        repacked.format = QuantFormat::F16;
        repacked.N = N;
        repacked.K = K;
        repacked.orig_N = N;
        repacked.orig_K = K;
        repacked.group_size = 1;
        repacked.data.resize(static_cast<size_t>(N) * K * sizeof(half_t));
        auto* dst = reinterpret_cast<half_t*>(repacked.data.data());
        for (size_t i = 0; i < fp32.size(); ++i) dst[i] = half_t::from_float(fp32[i]);
    }

    PackedWeightMatrix m = repacked.upload_to_arena(arena);
    byte_counter += m.total_bytes();
    return m;
}

PackedWeightMatrix make_synthetic_swiglu(
    StaticArena& arena,
    QuantProfile profile,
    int N_ff, int K,
    std::mt19937& rng,
    const std::string& name,
    size_t& byte_counter) {

    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::vector<float> fg(static_cast<size_t>(N_ff) * K);
    std::vector<float> fu(static_cast<size_t>(N_ff) * K);
    for (float& v : fg) v = dist(rng);
    for (float& v : fu) v = dist(rng);

    RepackedTensorHost repacked;
    if (profile == QuantProfile::Q4_K_M || profile == QuantProfile::Q4_K_L) {
        int nb = K / 256;
        std::vector<BlockQ4K> bg(static_cast<size_t>(N_ff) * nb);
        std::vector<BlockQ4K> bu(static_cast<size_t>(N_ff) * nb);
        for (int r = 0; r < N_ff; ++r) {
            quantize_row_q4_k(fg.data() + static_cast<size_t>(r) * K, bg.data() + static_cast<size_t>(r) * nb, K);
            quantize_row_q4_k(fu.data() + static_cast<size_t>(r) * K, bu.data() + static_cast<size_t>(r) * nb, K);
        }
        repacked = repack_q4_k_swiglu_b60_vnni2_g32(bg.data(), bu.data(), N_ff, K, name);
    } else {
        int ng = K / 128;
        std::vector<uint8_t> wg(static_cast<size_t>(N_ff) * K), wu(static_cast<size_t>(N_ff) * K);
        std::vector<half_t> sg(static_cast<size_t>(N_ff) * ng), zg(static_cast<size_t>(N_ff) * ng);
        std::vector<half_t> su(static_cast<size_t>(N_ff) * ng), zu(static_cast<size_t>(N_ff) * ng);
        auto q128 = [&](const std::vector<float>& src, std::vector<uint8_t>& w, std::vector<half_t>& s, std::vector<half_t>& z) {
            for (int r = 0; r < N_ff; ++r) {
                for (int g = 0; g < ng; ++g) {
                    float vmin = 1e9f, vmax = -1e9f;
                    for (int i = 0; i < 128; ++i) {
                        float v = src[static_cast<size_t>(r) * K + g * 128 + i];
                        vmin = std::min(vmin, v);
                        vmax = std::max(vmax, v);
                    }
                    float sc = std::max((vmax - vmin) / 15.0f, 1e-6f);
                    s[r * ng + g] = half_t::from_float(sc);
                    z[r * ng + g] = half_t::from_float(-vmin / sc);
                    for (int i = 0; i < 128; ++i) {
                        int q = std::clamp<int>(static_cast<int>(std::nearbyint((src[static_cast<size_t>(r) * K + g * 128 + i] - vmin) / sc)), 0, 15);
                        w[static_cast<size_t>(r) * K + g * 128 + i] = static_cast<uint8_t>(q);
                    }
                }
            }
        };
        q128(fg, wg, sg, zg);
        q128(fu, wu, su, zu);
        repacked = repack_w4_g128_swiglu_b60_vnni2(wg.data(), sg.data(), zg.data(), wu.data(), su.data(), zu.data(), N_ff, K, name);
    }

    PackedWeightMatrix m = repacked.upload_to_arena(arena);
    byte_counter += m.total_bytes();
    return m;
}

half_t* make_ones_vec(StaticArena& arena, int n, float val = 1.0f) {
    half_t* p = arena.alloc<half_t>(n);
    half_t hv = half_t::from_float(val);
    for (int i = 0; i < n; ++i) p[i] = hv;
    return p;
}

} // namespace

bool QwenEngine::init_synthetic(const QwenModelConfig& cfg, uint32_t seed) {
    weights_.config = cfg;
    weights_.total_weight_bytes = 0;

    // Estimate generous static arena size for synthetic weights
    size_t est_bytes = 64ULL * 1024ULL * 1024ULL;
    weights_.weight_arena.init_host(est_bytes);

    std::mt19937 rng(seed);
    const int H     = cfg.hidden_size;
    const int q_dim = cfg.num_q_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;

    // Embeddings & LM head follow Q4_K_M (Q6_K) vs Q4_K_L (Q8_0) profile!
    QuantFormat embd_fmt = target_format_for_role(cfg.quant_profile, TensorRole::TOKEN_EMBD, 0, cfg.num_layers);
    QuantFormat head_fmt = target_format_for_role(cfg.quant_profile, TensorRole::LM_HEAD,    0, cfg.num_layers);

    weights_.token_embd = make_synthetic_matrix(
        weights_.weight_arena, embd_fmt, cfg.vocab_size, H, rng, "token_embd", weights_.total_weight_bytes);
    weights_.lm_head = make_synthetic_matrix(
        weights_.weight_arena, head_fmt, cfg.vocab_size, H, rng, "lm_head", weights_.total_weight_bytes);
    weights_.final_norm = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);

    weights_.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = weights_.layers[l];
        lw.type = cfg.layer_type(l);
        lw.input_layernorm     = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);
        lw.post_attn_layernorm = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);

        QuantFormat q_fmt = target_format_for_role(cfg.quant_profile, TensorRole::ATTN_Q, l, cfg.num_layers);
        QuantFormat k_fmt = target_format_for_role(cfg.quant_profile, TensorRole::ATTN_K, l, cfg.num_layers);
        QuantFormat v_fmt = target_format_for_role(cfg.quant_profile, TensorRole::ATTN_V, l, cfg.num_layers);
        QuantFormat o_fmt = target_format_for_role(cfg.quant_profile, TensorRole::ATTN_O, l, cfg.num_layers);

        lw.has_fused_qkv = false;
        lw.w_q = make_synthetic_matrix(weights_.weight_arena, q_fmt, q_dim,  H, rng, "w_q", weights_.total_weight_bytes);
        lw.w_k = make_synthetic_matrix(weights_.weight_arena, k_fmt, kv_dim, H, rng, "w_k", weights_.total_weight_bytes);
        lw.w_v = make_synthetic_matrix(weights_.weight_arena, v_fmt, kv_dim, H, rng, "w_v", weights_.total_weight_bytes);
        lw.w_o = make_synthetic_matrix(weights_.weight_arena, o_fmt, H, q_dim,  rng, "w_o", weights_.total_weight_bytes);

        if (cfg.has_qk_norm) {
            lw.q_norm = make_ones_vec(weights_.weight_arena, cfg.head_dim, cfg.zero_centered_norm ? 0.0f : 1.0f);
            lw.k_norm = make_ones_vec(weights_.weight_arena, cfg.head_dim, cfg.zero_centered_norm ? 0.0f : 1.0f);
        }

        QuantFormat down_fmt = target_format_for_role(cfg.quant_profile, TensorRole::FFN_DOWN, l, cfg.num_layers);

        if (cfg.num_experts > 0) {
            lw.w_router = make_synthetic_matrix(
                weights_.weight_arena, QuantFormat::F16, cfg.num_experts, H, rng, "router", weights_.total_weight_bytes);
            lw.experts_gate_up.resize(cfg.num_experts);
            lw.experts_down.resize(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; ++e) {
                lw.experts_gate_up[e] = make_synthetic_swiglu(
                    weights_.weight_arena, cfg.quant_profile, cfg.moe_intermediate_size, H, rng, "exp_gu", weights_.total_weight_bytes);
                lw.experts_down[e] = make_synthetic_matrix(
                    weights_.weight_arena, down_fmt, H, cfg.moe_intermediate_size, rng, "exp_down", weights_.total_weight_bytes);
            }
            if (cfg.has_shared_expert) {
                lw.shared_gate_up = make_synthetic_swiglu(
                    weights_.weight_arena, cfg.quant_profile, cfg.shared_expert_interm, H, rng, "sh_gu", weights_.total_weight_bytes);
                lw.shared_down = make_synthetic_matrix(
                    weights_.weight_arena, down_fmt, H, cfg.shared_expert_interm, rng, "sh_down", weights_.total_weight_bytes);
            }
        } else {
            lw.w_gate_up_swiglu = make_synthetic_swiglu(
                weights_.weight_arena, cfg.quant_profile, cfg.intermediate_size, H, rng, "ffn_gu", weights_.total_weight_bytes);
            lw.w_down = make_synthetic_matrix(
                weights_.weight_arena, down_fmt, H, cfg.intermediate_size, rng, "ffn_down", weights_.total_weight_bytes);
        }
    }

    init_scratch_and_kv();
    return true;
}

bool QwenEngine::init_from_b60w4(const std::string& b60w4_path, std::string& err_out) {
    QwenModelConfig cfg;
    std::vector<RepackedTensorHost> host_tensors;
    if (!load_b60w4_container(b60w4_path, cfg, host_tensors, err_out)) {
        return false;
    }

    weights_.config = cfg;
    weights_.total_weight_bytes = 0;
    size_t total_needed = 4096;
    for (const auto& t : host_tensors) {
        total_needed += StaticArena::align_up(t.data.size(), b60::ALIGN_BYTES)
                      + StaticArena::align_up(t.data_hi.size(), b60::ALIGN_BYTES)
                      + StaticArena::align_up(t.scales.size() * sizeof(half_t), b60::ALIGN_BYTES)
                      + StaticArena::align_up(t.szps.size() * sizeof(half_t), b60::ALIGN_BYTES)
                      + 1024;
    }
    weights_.weight_arena.init_host(total_needed);

    std::unordered_map<std::string, PackedWeightMatrix> loaded;
    for (const auto& t : host_tensors) {
        PackedWeightMatrix m = t.upload_to_arena(weights_.weight_arena);
        weights_.total_weight_bytes += m.total_bytes();
        loaded[t.name] = m;
    }

    if (loaded.count("token_embd.weight")) weights_.token_embd = loaded["token_embd.weight"];
    if (loaded.count("output.weight"))     weights_.lm_head    = loaded["output.weight"];
    else                                   weights_.lm_head    = weights_.token_embd;

    weights_.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = weights_.layers[l];
        lw.type = cfg.layer_type(l);
        std::string p = "blk." + std::to_string(l) + ".";
        if (loaded.count(p + "attn_q.weight"))      lw.w_q = loaded[p + "attn_q.weight"];
        if (loaded.count(p + "attn_k.weight"))      lw.w_k = loaded[p + "attn_k.weight"];
        if (loaded.count(p + "attn_v.weight"))      lw.w_v = loaded[p + "attn_v.weight"];
        if (loaded.count(p + "attn_output.weight")) lw.w_o = loaded[p + "attn_output.weight"];
        if (loaded.count(p + "ffn_gate_up.b60"))    lw.w_gate_up_swiglu = loaded[p + "ffn_gate_up.b60"];
        if (loaded.count(p + "ffn_down.weight"))    lw.w_down = loaded[p + "ffn_down.weight"];
    }

    init_scratch_and_kv();
    return true;
}

void QwenEngine::init_scratch_and_kv() {
    const auto& cfg = weights_.config;
    const int chunk = std::min(cfg.chunked_prefill_size, cfg.max_seq_len);
    const int H     = cfg.hidden_size;
    const int qkv_d = cfg.qkv_dim();
    const int q_d   = cfg.num_q_heads * cfg.head_dim;
    const int mid_d = std::max(cfg.intermediate_size, std::max(cfg.moe_intermediate_size, cfg.shared_expert_interm));

    size_t kv_bytes  = PagedKVCache::required_bytes(cfg, cfg.max_seq_len);
    size_t gdn_bytes = GDNStatePool::required_bytes(cfg);
    size_t act_bytes = (static_cast<size_t>(chunk) * (2 * H + qkv_d + q_d + mid_d + std::max(1, cfg.num_experts) + H) + cfg.vocab_size) * sizeof(half_t)
                     + static_cast<size_t>(chunk) * std::max(1, cfg.num_experts_per_tok) * (sizeof(int32_t) + sizeof(float))
                     + 64 * 1024;

    scratch_arena_.init_host(kv_bytes + gdn_bytes + act_bytes);
    kv_cache_.init(scratch_arena_, cfg, cfg.max_seq_len);
    gdn_pool_.init(scratch_arena_, cfg);

    buf_x_        = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
    buf_x_norm_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
    buf_qkv_      = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * qkv_d);
    buf_attn_out_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * q_d);
    buf_mlp_mid_  = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * mid_d);
    buf_logits_   = scratch_arena_.alloc<half_t>(cfg.vocab_size);
    if (cfg.num_experts > 0) {
        buf_moe_r_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * cfg.num_experts);
        buf_moe_tmp_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
        buf_topk_id_ = scratch_arena_.alloc<int32_t>(static_cast<size_t>(chunk) * cfg.num_experts_per_tok);
        buf_topk_w_  = scratch_arena_.alloc<float>(static_cast<size_t>(chunk) * cfg.num_experts_per_tok);
    }
}

void QwenEngine::reset_state() {
    kv_cache_.reset();
    gdn_pool_.reset();
}

void QwenEngine::run_layer(int layer_idx, int kv_layer_idx, int start_pos, int M) {
    const auto& cfg = weights_.config;
    const auto& lw  = weights_.layers[layer_idx];
    const int H      = cfg.hidden_size;
    const int q_dim  = cfg.num_q_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int qkv_d  = cfg.qkv_dim();

    // 1. Pre-Attention RMSNorm
    kernels::fused_rmsnorm(
        ctx_, buf_x_, lw.input_layernorm, buf_x_norm_, nullptr, nullptr,
        M, H, cfg.rms_norm_eps, cfg.zero_centered_norm);

    // 2. QKV Linear Projection (supports both Fused QKV and Q4_K_M/Q4_K_L mixed Q/K[Q4_K] + V[Q6_K])
    if (lw.has_fused_qkv) {
        kernels::linear_forward(ctx_, buf_x_norm_, lw.w_qkv, nullptr, buf_qkv_, M);
    } else {
        std::vector<half_t> tmp_q(static_cast<size_t>(M) * q_dim);
        std::vector<half_t> tmp_k(static_cast<size_t>(M) * kv_dim);
        std::vector<half_t> tmp_v(static_cast<size_t>(M) * kv_dim);
        kernels::linear_forward(ctx_, buf_x_norm_, lw.w_q, nullptr, tmp_q.data(), M);
        kernels::linear_forward(ctx_, buf_x_norm_, lw.w_k, nullptr, tmp_k.data(), M);
        kernels::linear_forward(ctx_, buf_x_norm_, lw.w_v, nullptr, tmp_v.data(), M);
        for (int m = 0; m < M; ++m) {
            half_t* dst = buf_qkv_ + static_cast<size_t>(m) * qkv_d;
            std::memcpy(dst,                  tmp_q.data() + static_cast<size_t>(m) * q_dim,  q_dim  * sizeof(half_t));
            std::memcpy(dst + q_dim,          tmp_k.data() + static_cast<size_t>(m) * kv_dim, kv_dim * sizeof(half_t));
            std::memcpy(dst + q_dim + kv_dim, tmp_v.data() + static_cast<size_t>(m) * kv_dim, kv_dim * sizeof(half_t));
        }
    }

    // 3. Fused QK-Norm + RoPE + Paged KV Write (or GDN recurrent step for Qwen4 GDN layers)
    if (lw.type == LayerType::GATED_DELTANET) {
        int gdn_idx = layer_idx - kv_layer_idx;
        float* state_s = gdn_pool_.layer_state(gdn_idx, gdn_pool_.committed_slot);
        std::vector<float> alpha(cfg.gdn_num_v_heads, 0.95f);
        std::vector<float> beta(cfg.gdn_num_v_heads, 0.10f);
        for (int m = 0; m < M; ++m) {
            half_t* row = buf_qkv_ + static_cast<size_t>(m) * qkv_d;
            half_t* out_row = buf_attn_out_ + static_cast<size_t>(m) * q_dim;
            int gdn_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
            if (gdn_dim < q_dim) {
                std::memset(out_row + gdn_dim, 0, static_cast<size_t>(q_dim - gdn_dim) * sizeof(half_t));
            }
            kernels::qwen4_gdn_decode_step(
                ctx_, row, row, row, alpha.data(), beta.data(), row,
                state_s, out_row,
                cfg.gdn_num_v_heads, cfg.gdn_head_dim);
        }
    } else {
        kernels::fused_qknorm_rope_kv_write(
            ctx_, buf_qkv_, lw.q_norm, lw.k_norm, kv_cache_, kv_layer_idx, start_pos, M, cfg);

        // Extract contiguous Q [M, q_dim] for attention
        std::vector<half_t> q_contig(static_cast<size_t>(M) * q_dim);
        for (int m = 0; m < M; ++m) {
            std::memcpy(q_contig.data() + static_cast<size_t>(m) * q_dim,
                        buf_qkv_ + static_cast<size_t>(m) * qkv_d,
                        q_dim * sizeof(half_t));
        }
        // 4. GQA FlashAttention / FlashDecoding
        kernels::gqa_attention_forward(
            ctx_, q_contig.data(), kv_cache_, kv_layer_idx, start_pos, M, buf_attn_out_, cfg);
    }

    // 5. Fused O_proj + Residual Add
    kernels::linear_forward(ctx_, buf_attn_out_, lw.w_o, buf_x_, buf_x_, M);

    // 6. Post-Attention RMSNorm
    kernels::fused_rmsnorm(
        ctx_, buf_x_, lw.post_attn_layernorm, buf_x_norm_, nullptr, nullptr,
        M, H, cfg.rms_norm_eps, cfg.zero_centered_norm);

    // 7. Fused Gate+Up+SwiGLU + Fused DownProj+Residual (Dense or MoE)
    if (cfg.num_experts > 0) {
        kernels::linear_forward(ctx_, buf_x_norm_, lw.w_router, nullptr, buf_moe_r_, M);
        kernels::moe_router_topk(
            ctx_, buf_moe_r_, buf_topk_id_, buf_topk_w_, M, cfg.num_experts, cfg.num_experts_per_tok);

        for (int m = 0; m < M; ++m) {
            std::vector<float> acc_h(H, 0.0f);
            const half_t* x_tok = buf_x_norm_ + static_cast<size_t>(m) * H;
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                int e = buf_topk_id_[m * cfg.num_experts_per_tok + k];
                float w = buf_topk_w_[m * cfg.num_experts_per_tok + k];
                kernels::fused_swiglu_forward(ctx_, x_tok, lw.experts_gate_up[e], buf_mlp_mid_, 1);
                kernels::linear_forward(ctx_, buf_mlp_mid_, lw.experts_down[e], nullptr, buf_moe_tmp_, 1);
                for (int i = 0; i < H; ++i) acc_h[i] += w * buf_moe_tmp_[i].to_float();
            }
            if (cfg.has_shared_expert) {
                kernels::fused_swiglu_forward(ctx_, x_tok, lw.shared_gate_up, buf_mlp_mid_, 1);
                kernels::linear_forward(ctx_, buf_mlp_mid_, lw.shared_down, nullptr, buf_moe_tmp_, 1);
                for (int i = 0; i < H; ++i) acc_h[i] += buf_moe_tmp_[i].to_float();
            }
            half_t* res = buf_x_ + static_cast<size_t>(m) * H;
            for (int i = 0; i < H; ++i) res[i] = half_t::from_float(res[i].to_float() + acc_h[i]);
        }
    } else {
        kernels::fused_swiglu_forward(ctx_, buf_x_norm_, lw.w_gate_up_swiglu, buf_mlp_mid_, M);
        kernels::linear_forward(ctx_, buf_mlp_mid_, lw.w_down, buf_x_, buf_x_, M);
    }
}

std::vector<float> QwenEngine::forward(const std::vector<int32_t>& tokens, int start_pos) {
    const auto& cfg = weights_.config;
    const int total_m = static_cast<int>(tokens.size());
    const int chunk_sz = std::min(cfg.chunked_prefill_size, cfg.max_seq_len);
    const int H = cfg.hidden_size;

    // Chunked prefill bounds activation scratchpad inside 24 GB VRAM (Section 2.1)
    for (int offset = 0; offset < total_m; offset += chunk_sz) {
        int M = std::min(chunk_sz, total_m - offset);
        kernels::embedding_lookup(ctx_, weights_.token_embd, tokens.data() + offset, M, buf_x_);

        int kv_layer_idx = 0;
        for (int l = 0; l < cfg.num_layers; ++l) {
            run_layer(l, kv_layer_idx, start_pos + offset, M);
            if (weights_.layers[l].type != LayerType::GATED_DELTANET) {
                ++kv_layer_idx;
            }
        }
        kv_cache_.seq_len = start_pos + offset + M;

        // Compute logits only for the very last token in the final chunk
        if (offset + M == total_m) {
            const half_t* last_h = buf_x_ + static_cast<size_t>(M - 1) * H;
            kernels::fused_rmsnorm(
                ctx_, last_h, weights_.final_norm, buf_x_norm_, nullptr, nullptr,
                1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
        }
    }

    std::vector<float> logits(cfg.vocab_size);
    for (int i = 0; i < cfg.vocab_size; ++i) {
        logits[i] = buf_logits_[i].to_float();
    }
    return logits;
}

int32_t QwenEngine::sample_token(
    const std::vector<float>& logits,
    const std::vector<int32_t>& history,
    const SamplingConfig& sampling,
    uint64_t& rng_state) const {

    const int V = static_cast<int>(logits.size());
    std::vector<float> adj = logits;

    if (sampling.presence_penalty > 0.0f) {
        for (int32_t tok : history) {
            if (tok >= 0 && tok < V) adj[tok] -= sampling.presence_penalty;
        }
    }

    if (sampling.temperature <= 1e-5f || sampling.top_k == 1) {
        return static_cast<int32_t>(std::max_element(adj.begin(), adj.end()) - adj.begin());
    }

    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    int k = std::min(V, std::max(1, sampling.top_k));
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return adj[a] > adj[b]; });

    float max_l = adj[idx[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((adj[idx[i]] - max_l) / sampling.temperature);
        sum += probs[i];
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum;

    // Top-p nucleus truncation
    float cum = 0.0f;
    int cutoff = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= sampling.top_p) { cutoff = i + 1; break; }
    }
    float renorm = 0.0f;
    for (int i = 0; i < cutoff; ++i) renorm += probs[i];

    // xorshift64*
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    double r = static_cast<double>((rng_state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);

    float acc = 0.0f;
    for (int i = 0; i < cutoff; ++i) {
        acc += probs[i] / renorm;
        if (r <= acc) return idx[i];
    }
    return idx[0];
}

std::vector<int32_t> QwenEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    int max_new_tokens,
    const SamplingConfig& sampling) {

    reset_state();
    std::vector<int32_t> out = prompt_tokens;
    uint64_t rng_state = sampling.seed ? sampling.seed : 42;

    // 1. Prefill prompt
    std::vector<float> logits = forward(prompt_tokens, 0);
    int pos = static_cast<int>(prompt_tokens.size());

    // 2. Autoregressive decode
    for (int step = 0; step < max_new_tokens; ++step) {
        int32_t next_tok = sample_token(logits, out, sampling, rng_state);
        out.push_back(next_tok);
        if (step + 1 < max_new_tokens) {
            logits = forward({next_tok}, pos);
            ++pos;
        }
    }
    return out;
}

std::string QwenEngine::vram_and_roofline_report() const {
    const auto& cfg = weights_.config;
    double weight_gb = static_cast<double>(weights_.total_weight_bytes) / (1024.0 * 1024.0 * 1024.0);
    double kv_mb_1k  = (cfg.kv_bytes_per_token() * 1024.0) / (1024.0 * 1024.0);
    double eff_bw_gbs = b60::PEAK_BW_GBS * 0.82; // 82% bus efficiency = 374 GB/s
    double est_tok_s = (weight_gb > 0.0) ? (eff_bw_gbs / weight_gb) : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "=== Carbide Arc Pro B60 Roofline & VRAM Report ===\n"
        << "  Model:         " << cfg.name << " (" << qwen_arch_name(cfg.arch) << ")\n"
        << "  Quant Profile: " << quant_profile_name(cfg.quant_profile) << "\n"
        << "  Weight Arena:  " << (static_cast<double>(weights_.total_weight_bytes) / (1024.0 * 1024.0)) << " MiB (" << weight_gb << " GiB)\n"
        << "  KV Cost / 1K:  " << kv_mb_1k << " MiB (mode=" << (cfg.kv_quant == KVQuantMode::FP16 ? "FP16" : "K8V8") << ")\n"
        << "  B60 Target BW: " << eff_bw_gbs << " GB/s (82% of 456 GB/s GDDR6)\n"
        << "  Est. Decode:   " << est_tok_s << " tok/s (M=1 roofline)\n";
    return oss.str();
}

} // namespace carbide
