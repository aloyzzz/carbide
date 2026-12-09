#include "carbide/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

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
    std::vector<half_t> host_v(n, half_t::from_float(val));
    half_t* p = arena.alloc<half_t>(n);
    arena.copy_from_host(p, host_v.data(), static_cast<size_t>(n) * sizeof(half_t));
    return p;
}

} // namespace

QwenEngine::~QwenEngine() {
    stop_ple_worker();
#ifdef CARBIDE_USE_SYCL
    if (pinned_ple_emb_ && ctx_.queue) {
        sycl::free(pinned_ple_emb_, *ctx_.queue);
        pinned_ple_emb_ = nullptr;
        pinned_ple_cap_ = 0;
    }
#endif
}

half_t* QwenEngine::ple_host_ptr(size_t needed_elems) {
#ifdef CARBIDE_USE_SYCL
    if (ctx_.queue) {
        if (needed_elems > pinned_ple_cap_) {
            if (pinned_ple_emb_) sycl::free(pinned_ple_emb_, *ctx_.queue);
            pinned_ple_emb_ = sycl::malloc_host<half_t>(needed_elems, *ctx_.queue);
            pinned_ple_cap_ = pinned_ple_emb_ ? needed_elems : 0;
        }
        if (pinned_ple_emb_) return pinned_ple_emb_;
    }
#endif
    if (host_ple_emb_.size() < needed_elems) host_ple_emb_.resize(needed_elems);
    return host_ple_emb_.data();
}

void QwenEngine::start_ple_worker() {
    if (ple_pool_started_) return;
    ple_worker_stop_ = false;
    ple_jobs_head_ = ple_jobs_tail_ = ple_jobs_queued_ = ple_jobs_inflight_ = 0;
    ple_pool_started_ = true;
    for (int t = 0; t < PLE_POOL_THREADS; ++t) {
        ple_workers_[t] = std::thread([this]() {
            while (true) {
                PLEJob job{};
                {
                    std::unique_lock<std::mutex> lk(ple_mu_);
                    ple_cv_in_.wait(lk, [this]() { return ple_worker_stop_ || ple_jobs_queued_ > 0; });
                    if (ple_worker_stop_ && ple_jobs_queued_ == 0) return;
                    job = ple_jobs_[ple_jobs_head_];
                    ple_jobs_head_ = (ple_jobs_head_ + 1) % PLE_QUEUE_CAP;
                    --ple_jobs_queued_;
                    ple_cv_done_.notify_all();
                }
                compute_ple_row_into(job.tok, job.prev0, job.prev1, job.dst);
                {
                    std::lock_guard<std::mutex> lk(ple_mu_);
                    --ple_jobs_inflight_;
                    if (ple_jobs_inflight_ == 0) ple_cv_done_.notify_all();
                }
            }
        });
    }
}

void QwenEngine::stop_ple_worker() {
    if (!ple_pool_started_) return;
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_worker_stop_ = true;
    }
    ple_cv_in_.notify_all();
    for (auto& w : ple_workers_) {
        if (w.joinable()) w.join();
    }
    ple_pool_started_ = false;
}

void QwenEngine::drain_ple_worker() {
    if (!ple_pool_started_) return;
    std::unique_lock<std::mutex> lk(ple_mu_);
    ple_cv_done_.wait(lk, [this]() { return ple_jobs_inflight_ == 0 && ple_jobs_queued_ == 0; });
}

void QwenEngine::init_backend_queue() {
#ifdef CARBIDE_USE_SYCL
    if (!owned_queue_) {
        owned_queue_ = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        ctx_.queue = owned_queue_.get();
        decode_graph_.init_sycl(*ctx_.queue);
        for (auto& vg : verify_graphs_) vg.init_sycl(*ctx_.queue);
        for (auto& pg : verify_pre_ple_graphs_) pg.init_sycl(*ctx_.queue);
        mtp_draft_graph_.init_sycl(*ctx_.queue);
        for (auto& dg : mtp_draft_k_graphs_) dg.init_sycl(*ctx_.queue);
        dflash2_draft_graph_.init_sycl(*ctx_.queue);
    }
#endif
}

void QwenEngine::init_arena(StaticArena& arena, size_t bytes) {
#ifdef CARBIDE_USE_SYCL
    init_backend_queue();
    arena.init_device(*ctx_.queue, bytes);
#else
    arena.init_host(bytes);
#endif
}

void QwenEngine::build_moe_device_table(TransformerLayerWeights& lw, const QwenModelConfig& cfg) {
    if (cfg.num_experts <= 0 || lw.experts_gate_up.empty()) return;

    auto& tbl = lw.moe_table;
    tbl.gu_format   = lw.experts_gate_up[0].format;
    tbl.down_format = lw.experts_down[0].format;
    tbl.group_size  = lw.experts_gate_up[0].group_size;
    tbl.shared_bundled = cfg.has_shared_expert &&
                         (cfg.shared_expert_interm == cfg.moe_intermediate_size) &&
                         (lw.shared_gate_up.format == tbl.gu_format) &&
                         (lw.shared_down.format == tbl.down_format);
    tbl.shared_gated = tbl.shared_bundled && (lw.shared_gate_inp != nullptr);
    const int slots = cfg.num_experts + (tbl.shared_bundled ? 1 : 0);

    std::vector<const uint8_t*> gu_d(slots), gu_h(slots, nullptr), dn_d(slots), dn_h(slots, nullptr);
    std::vector<const half_t*>  gu_s(slots), gu_z(slots), dn_s(slots), dn_z(slots, nullptr);

    for (int e = 0; e < cfg.num_experts; ++e) {
        gu_d[e] = lw.experts_gate_up[e].data;
        gu_h[e] = lw.experts_gate_up[e].data_hi;
        gu_s[e] = lw.experts_gate_up[e].scales;
        gu_z[e] = lw.experts_gate_up[e].szps;
        dn_d[e] = lw.experts_down[e].data;
        dn_h[e] = lw.experts_down[e].data_hi;
        dn_s[e] = lw.experts_down[e].scales;
        dn_z[e] = lw.experts_down[e].szps;
    }
    if (tbl.shared_bundled) {
        gu_d[cfg.num_experts] = lw.shared_gate_up.data;
        gu_h[cfg.num_experts] = lw.shared_gate_up.data_hi;
        gu_s[cfg.num_experts] = lw.shared_gate_up.scales;
        gu_z[cfg.num_experts] = lw.shared_gate_up.szps;
        dn_d[cfg.num_experts] = lw.shared_down.data;
        dn_h[cfg.num_experts] = lw.shared_down.data_hi;
        dn_s[cfg.num_experts] = lw.shared_down.scales;
        dn_z[cfg.num_experts] = lw.shared_down.szps;

        tbl.sh_gu_data   = lw.shared_gate_up.data;
        tbl.sh_gu_hi     = lw.shared_gate_up.data_hi;
        tbl.sh_gu_scales = lw.shared_gate_up.scales;
        tbl.sh_gu_szps   = lw.shared_gate_up.szps;
        tbl.sh_dn_data   = lw.shared_down.data;
        tbl.sh_dn_hi     = lw.shared_down.data_hi;
        tbl.sh_dn_scales = lw.shared_down.scales;
        tbl.sh_dn_szps   = lw.shared_down.szps;
    }

    auto upload_ptrs = [&](auto& vec) {
        using PtrT = typename std::decay_t<decltype(vec)>::value_type;
        PtrT* dst = weights_.weight_arena.alloc<PtrT>(vec.size());
        weights_.weight_arena.copy_from_host(dst, vec.data(), vec.size() * sizeof(PtrT));
        return dst;
    };

    const bool has_gu_hi = (gu_h[0] != nullptr);
    const bool has_dn_hi = (tbl.down_format == QuantFormat::Q6_K_B60_VNNI2) || (dn_h[0] != nullptr);
    tbl.gu_data   = upload_ptrs(gu_d);
    tbl.gu_hi     = has_gu_hi ? upload_ptrs(gu_h) : nullptr;
    tbl.gu_scales = upload_ptrs(gu_s);
    tbl.gu_szps   = upload_ptrs(gu_z);
    tbl.dn_data   = upload_ptrs(dn_d);
    tbl.dn_hi     = has_dn_hi ? upload_ptrs(dn_h) : nullptr;
    tbl.dn_scales = upload_ptrs(dn_s);
    tbl.dn_szps   = upload_ptrs(dn_z);
}

bool QwenEngine::init_synthetic(const QwenModelConfig& cfg, uint32_t seed) {
    init_backend_queue();
    weights_.config = cfg;
    weights_.total_weight_bytes = 0;
    weights_.active_weight_bytes_per_token = 0;

    size_t est_bytes = 64ULL * 1024ULL * 1024ULL;
    init_arena(weights_.weight_arena, est_bytes);

    std::mt19937 rng(seed);
    const int H      = cfg.hidden_size;
    const int q_dim  = cfg.num_q_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;

    QuantFormat embd_fmt = target_format_for_role(cfg.quant_profile, TensorRole::TOKEN_EMBD, 0, cfg.num_layers);
    QuantFormat head_fmt = target_format_for_role(cfg.quant_profile, TensorRole::LM_HEAD,    0, cfg.num_layers);

    weights_.token_embd = make_synthetic_matrix(
        weights_.weight_arena, embd_fmt, cfg.vocab_size, H, rng, "token_embd", weights_.total_weight_bytes);
    weights_.lm_head = make_synthetic_matrix(
        weights_.weight_arena, head_fmt, cfg.vocab_size, H, rng, "lm_head", weights_.total_weight_bytes);
    weights_.final_norm = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);

    // lm_head is read every decode step; token_embd reads 1 row (~H bytes)
    weights_.active_weight_bytes_per_token += weights_.lm_head.total_bytes();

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

        weights_.active_weight_bytes_per_token +=
            lw.w_q.total_bytes() + lw.w_k.total_bytes() + lw.w_v.total_bytes() + lw.w_o.total_bytes();

        if (cfg.has_qk_norm) {
            lw.q_norm = make_ones_vec(weights_.weight_arena, cfg.head_dim, cfg.zero_centered_norm ? 0.0f : 1.0f);
            lw.k_norm = make_ones_vec(weights_.weight_arena, cfg.head_dim, cfg.zero_centered_norm ? 0.0f : 1.0f);
        }

        QuantFormat down_fmt = target_format_for_role(
            cfg.quant_profile,
            cfg.num_experts > 0 ? TensorRole::MOE_EXPERT_DOWN : TensorRole::FFN_DOWN,
            l, cfg.num_layers);

        if (cfg.num_experts > 0) {
            lw.w_router = make_synthetic_matrix(
                weights_.weight_arena, QuantFormat::F16, cfg.num_experts, H, rng, "router", weights_.total_weight_bytes);
            weights_.active_weight_bytes_per_token += lw.w_router.total_bytes();

            lw.experts_gate_up.resize(cfg.num_experts);
            lw.experts_down.resize(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; ++e) {
                lw.experts_gate_up[e] = make_synthetic_swiglu(
                    weights_.weight_arena, cfg.quant_profile, cfg.moe_intermediate_size, H, rng, "exp_gu", weights_.total_weight_bytes);
                lw.experts_down[e] = make_synthetic_matrix(
                    weights_.weight_arena, down_fmt, H, cfg.moe_intermediate_size, rng, "exp_down", weights_.total_weight_bytes);
            }
            // Only top_k experts are read per token!
            weights_.active_weight_bytes_per_token +=
                static_cast<size_t>(cfg.num_experts_per_tok) *
                (lw.experts_gate_up[0].total_bytes() + lw.experts_down[0].total_bytes());

            if (cfg.has_shared_expert) {
                lw.shared_gate_up = make_synthetic_swiglu(
                    weights_.weight_arena, cfg.quant_profile, cfg.shared_expert_interm, H, rng, "sh_gu", weights_.total_weight_bytes);
                lw.shared_down = make_synthetic_matrix(
                    weights_.weight_arena, down_fmt, H, cfg.shared_expert_interm, rng, "sh_down", weights_.total_weight_bytes);
                weights_.active_weight_bytes_per_token +=
                    lw.shared_gate_up.total_bytes() + lw.shared_down.total_bytes();
            }
            build_moe_device_table(lw, cfg);
        } else {
            lw.w_gate_up_swiglu = make_synthetic_swiglu(
                weights_.weight_arena, cfg.quant_profile, cfg.intermediate_size, H, rng, "ffn_gu", weights_.total_weight_bytes);
            lw.w_down = make_synthetic_matrix(
                weights_.weight_arena, down_fmt, H, cfg.intermediate_size, rng, "ffn_down", weights_.total_weight_bytes);
            weights_.active_weight_bytes_per_token +=
                lw.w_gate_up_swiglu.total_bytes() + lw.w_down.total_bytes();
        }
    }

    // Initialize 1-layer W4A16 MTP Draft Head (Blueprint Section 3.6)
    {
        auto& mtp = weights_.mtp_head;
        mtp.enabled        = true;
        mtp.has_full_layer = false;
        mtp.enorm          = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);
        mtp.hnorm          = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);
        mtp.final_norm     = make_ones_vec(weights_.weight_arena, H, cfg.zero_centered_norm ? 0.0f : 1.0f);
        mtp.output_norm    = weights_.final_norm;
        size_t mtp_bytes = 0;
        QuantFormat mtp_fmt = (cfg.quant_profile == QuantProfile::AUTOROUND_W4_G128)
                                  ? QuantFormat::W4_B60_VNNI2_G128
                                  : QuantFormat::W4_B60_VNNI2_G32;
        int mtp_ff = (cfg.moe_intermediate_size > 0) ? cfg.moe_intermediate_size : cfg.intermediate_size;
        mtp.eh_proj     = make_synthetic_matrix(weights_.weight_arena, mtp_fmt, H, 2 * H, rng, "mtp_eh", mtp_bytes);
        mtp.ffn_gate_up = make_synthetic_swiglu(weights_.weight_arena, cfg.quant_profile, mtp_ff, H, rng, "mtp_gu", mtp_bytes);
        mtp.ffn_down    = make_synthetic_matrix(weights_.weight_arena, mtp_fmt, H, mtp_ff, rng, "mtp_dn", mtp_bytes);
        mtp.total_bytes = mtp_bytes;
        weights_.total_weight_bytes += mtp_bytes;
    }

    tokenizer_.init_byte_fallback(cfg.vocab_size);
    init_scratch_and_kv();
    return true;
}

bool QwenEngine::init_from_b60w4(const std::string& b60w4_path, std::string& err_out) {
    init_backend_queue();
    QwenModelConfig cfg;
    std::vector<RepackedTensorHost> host_tensors;
    if (!load_b60w4_container(b60w4_path, cfg, host_tensors, err_out)) {
        return false;
    }

    weights_.config = cfg;
    weights_.total_weight_bytes = 0;
    size_t total_needed = 65536;
    for (const auto& t : host_tensors) {
        total_needed += StaticArena::align_up(t.data.size(), b60::ALIGN_BYTES)
                      + StaticArena::align_up(t.data_hi.size(), b60::ALIGN_BYTES)
                      + StaticArena::align_up(t.scales.size() * sizeof(half_t), b60::ALIGN_BYTES)
                      + StaticArena::align_up(t.szps.size() * sizeof(half_t), b60::ALIGN_BYTES)
                      + 1024;
    }
    init_arena(weights_.weight_arena, total_needed);

    std::unordered_map<std::string, PackedWeightMatrix> loaded;
    for (const auto& t : host_tensors) {
        PackedWeightMatrix m = t.upload_to_arena(weights_.weight_arena);
        weights_.total_weight_bytes += m.total_bytes();
        loaded[t.name] = m;
    }

    if (loaded.count("token_embd.weight")) weights_.token_embd = loaded["token_embd.weight"];
    if (loaded.count("output.weight"))     weights_.lm_head    = loaded["output.weight"];
    else                                   weights_.lm_head    = weights_.token_embd;

    weights_.active_weight_bytes_per_token = weights_.lm_head.total_bytes();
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
        weights_.active_weight_bytes_per_token +=
            lw.w_q.total_bytes() + lw.w_k.total_bytes() + lw.w_v.total_bytes() +
            lw.w_o.total_bytes() + lw.w_gate_up_swiglu.total_bytes() + lw.w_down.total_bytes();
    }

    tokenizer_.init_byte_fallback(cfg.vocab_size);
    init_scratch_and_kv();
    return true;
}

bool QwenEngine::init_from_gguf(const std::string& gguf_path, int max_context_override, std::string& err_out,
                                const std::string& ple_gguf_path, int mtp_depth_override,
                                const std::string& mtp_gguf_path, bool strict_vram,
                                const std::string& dflash_gguf_path) {
    if (!mtp_gguf_path.empty() && !dflash_gguf_path.empty()) {
        err_out = "--mtp-model and --dflash-model are mutually exclusive";
        return false;
    }
    init_backend_queue();

    GGUFFile gguf;
    if (!gguf.open(gguf_path, err_out)) return false;

    GGUFFile dflash_gguf;
    bool has_dflash_gguf = false;
    if (!dflash_gguf_path.empty()) {
        std::string df_err;
        if (dflash_gguf.open(dflash_gguf_path, df_err)) {
            has_dflash_gguf = true;
            std::cout << "[carbide] Opened DFlash2 draft GGUF: " << dflash_gguf_path
                      << " (" << dflash_gguf.tensors.size() << " tensors)" << std::endl;
        } else {
            err_out = "Could not open --dflash-model: " + df_err;
            return false;
        }
    }

    GGUFFile mtp_ext_gguf;
    bool has_ext_mtp_gguf = false;
    if (!has_dflash_gguf && !mtp_gguf_path.empty()) {
        std::string mtp_err;
        if (mtp_ext_gguf.open(mtp_gguf_path, mtp_err)) {
            has_ext_mtp_gguf = true;
            std::cout << "[carbide] Opened standalone MTP GGUF: " << mtp_gguf_path
                      << " (" << mtp_ext_gguf.tensors.size() << " tensors)" << std::endl;
        } else {
            std::cerr << "[carbide] Warning: could not open --mtp-model (" << mtp_err << ")" << std::endl;
        }
    }

    // Optional external PLE N-gram embedding table (mmap on host, 0 bytes GPU VRAM)
    ple_table_data_ = nullptr;
    ple_table_rows_ = 0;
    if (!ple_gguf_path.empty()) {
        std::string ple_err;
        if (ple_gguf_.open(ple_gguf_path, ple_err)) {
            if (const auto* pt = ple_gguf_.find_tensor("per_layer_token_embd.weight"); pt && pt->dims.size() >= 2) {
                ple_table_data_ = ple_gguf_.tensor_data(*pt);
                ple_table_rows_ = pt->dims[1];
                ple_table_type_ = pt->type;
#if defined(__linux__) || defined(__APPLE__)
                {
                    // Prevent 128 KB kernel readahead amplification on random 72B PLE reads,
                    // and asynchronously warm the PLE table into host page cache on Linux!
                    const size_t row_b = (pt->type == GGMLType::IQ4_NL)
                        ? (static_cast<size_t>(pt->dims[0] / 32) * sizeof(BlockIQ4NL))
                        : (static_cast<size_t>(pt->dims[0]) * 2);
                    const size_t total_b = static_cast<size_t>(pt->dims[1]) * row_b;
                    uintptr_t addr = reinterpret_cast<uintptr_t>(ple_table_data_) & ~static_cast<uintptr_t>(4095);
                    size_t len = total_b + (reinterpret_cast<uintptr_t>(ple_table_data_) - addr);
                    ::madvise(reinterpret_cast<void*>(addr), len, MADV_RANDOM);
#ifdef __linux__
                    if (!strict_vram) {
                        std::thread([addr, len]() {
                            const size_t slice = 64ULL * 1024ULL * 1024ULL;
                            for (size_t off = 0; off < len; off += slice) {
                                size_t n = std::min(slice, len - off);
                                ::madvise(reinterpret_cast<void*>(addr + off), n, MADV_WILLNEED);
                            }
                        }).detach();
                    }
#endif
                }
#endif
                std::cout << "[carbide] Mapped external PLE N-gram table: " << ple_gguf_path
                          << " (" << pt->dims[0] << " x " << pt->dims[1] << ", "
                          << ggml_type_name(pt->type) << ", host mmap)" << std::endl;
            }
        } else {
            std::cerr << "[carbide] Warning: could not open PLE GGUF (" << ple_err << "), running without PLE" << std::endl;
        }
    }

    QwenModelConfig cfg = gguf.extract_model_config();
    if (max_context_override > 0) {
        cfg.max_seq_len = max_context_override;
    } else if (cfg.max_seq_len > 131072) {
        cfg.max_seq_len = 131072; // Cap default VRAM KV allocation to 128K on 24 GB B60
    }
    if (mtp_depth_override >= 0) {
        cfg.mtp_depth = mtp_depth_override;
    }
    if (has_dflash_gguf) {
        int df_blk = 8;
        if (auto it = dflash_gguf.kv_ints.find("dflash.block_size"); it != dflash_gguf.kv_ints.end() && it->second >= 2) {
            df_blk = static_cast<int>(it->second);
        }
        if (dflash2_block_override_ > 0) df_blk = std::clamp(dflash2_block_override_, 2, df_blk);
        cfg.mtp_depth = std::max(cfg.mtp_depth, df_blk - 1);
    }
    cfg.strict_vram = strict_vram;
    ctx_.use_w4a8_prefill = cfg.enable_w4a8_prefill;
    weights_.config = cfg;
    weights_.total_weight_bytes = 0;
    weights_.active_weight_bytes_per_token = 0;
    weights_.mtp_head = MTPHeadWeights{};
    weights_.dflash2_head = DFlash2HeadWeights{};
    clear_prefix_cache();

    // Load full GPT-2 byte-level BPE tokenizer from GGUF metadata
    tokenizer_.load_from_gguf(gguf);

    // Keep token_embd on host memory when untied from lm_head (saves ~300-600 MiB VRAM!)
    const bool has_separate_lm_head = (gguf.find_tensor("output.weight") != nullptr);
    const auto* t_embd_info = gguf.find_tensor("token_embd.weight");
    const uint64_t embd_raw_bytes = (has_separate_lm_head && t_embd_info) ? t_embd_info->byte_size : 0;

    // VRAM guard: when mtp_depth == 0, exclude trailing MTP tensors from VRAM arena reservation
    const std::string mtp_blk_prefix = "blk." + std::to_string(cfg.num_layers) + ".";
    auto is_mtp_tensor = [&](const std::string& name) {
        return name.rfind("mtp.", 0) == 0 || name.rfind(mtp_blk_prefix, 0) == 0;
    };

    // Estimate required device weight arena bytes tightly (avoids over-reserving VRAM near 24 GB cliff)
    uint64_t raw_bytes = 0;
    for (const auto& t : gguf.tensors) {
        if (cfg.mtp_depth == 0 && is_mtp_tensor(t.name)) continue;
        raw_bytes += t.byte_size;
    }
    if (has_dflash_gguf) {
        for (const auto& t : dflash_gguf.tensors) {
            raw_bytes += t.byte_size;
        }
    } else {
        if (cfg.mtp_depth > 0 && has_ext_mtp_gguf) {
            // Standalone MTP GGUF: exclude duplicate output.weight / token_embd.weight from VRAM estimate
            for (const auto& t : mtp_ext_gguf.tensors) {
                if (t.name == "output.weight" || t.name == "token_embd.weight") continue;
                raw_bytes += t.byte_size;
            }
        }
        if (cfg.mtp_depth > 0 && cfg.vocab_size > 65536) {
            // Reserve ~85 MiB for FR-Spec W4 proposal head (65536 x H)
            raw_bytes += static_cast<uint64_t>(65536) * cfg.hidden_size;
        }
    }
    const uint64_t dev_raw_bytes = (raw_bytes > embd_raw_bytes) ? (raw_bytes - embd_raw_bytes) : raw_bytes;
    size_t arena_cap = static_cast<size_t>(static_cast<double>(dev_raw_bytes) * 1.10) + (64ULL * 1024ULL * 1024ULL);
    const size_t max_b60_weight_arena = 22300ULL * 1024ULL * 1024ULL;
    if (arena_cap > max_b60_weight_arena) arena_cap = max_b60_weight_arena;
    std::cout << "[carbide] Loading GGUF " << gguf_path << " (" << cfg.name << ", "
              << cfg.num_layers << " layers, arena=" << (arena_cap / (1024 * 1024)) << " MiB)..." << std::endl;
    init_arena(weights_.weight_arena, arena_cap);

    auto upload_vec_fp16 = [&](const std::string& name, int expected_len, float default_val) -> const half_t* {
        const auto* info = gguf.find_tensor(name);
        if (!info) return make_ones_vec(weights_.weight_arena, expected_len, default_val);
        int len = static_cast<int>(info->dims[0]);
        auto host_v = load_gguf_vec_as_fp16(gguf.tensor_data(*info), info->type, len);
        if (len > expected_len) host_v.resize(expected_len);
        half_t* dev = weights_.weight_arena.alloc<half_t>(host_v.size());
        weights_.weight_arena.copy_from_host(dev, host_v.data(), host_v.size() * sizeof(half_t));
        weights_.total_weight_bytes += host_v.size() * sizeof(half_t);
        return dev;
    };

    auto upload_vec_fp32 = [&](const std::string& name) -> const float* {
        const auto* info = gguf.find_tensor(name);
        if (!info) return nullptr;
        size_t ne = 1;
        for (uint64_t d : info->dims) ne *= d;
        std::vector<float> host_v(ne, 0.0f);
        if (info->type == GGMLType::F32) {
            std::memcpy(host_v.data(), gguf.tensor_data(*info), ne * sizeof(float));
        } else {
            auto h16 = load_gguf_vec_as_fp16(gguf.tensor_data(*info), info->type, static_cast<int>(ne));
            for (size_t i = 0; i < ne; ++i) host_v[i] = h16[i].to_float();
        }
        float* dev = weights_.weight_arena.alloc<float>(ne);
        weights_.weight_arena.copy_from_host(dev, host_v.data(), ne * sizeof(float));
        weights_.total_weight_bytes += ne * sizeof(float);
        return dev;
    };

    auto upload_opt_bias = [&](const std::string& name) -> const half_t* {
        const auto* info = gguf.find_tensor(name);
        if (!info) return nullptr;
        int len = static_cast<int>(info->dims[0]);
        auto host_v = load_gguf_vec_as_fp16(gguf.tensor_data(*info), info->type, len);
        half_t* dev = weights_.weight_arena.alloc<half_t>(host_v.size());
        weights_.weight_arena.copy_from_host(dev, host_v.data(), host_v.size() * sizeof(half_t));
        weights_.total_weight_bytes += host_v.size() * sizeof(half_t);
        return dev;
    };

    auto upload_matrix = [&](const std::string& name, const half_t* bias = nullptr) -> PackedWeightMatrix {
        const auto* info = gguf.find_tensor(name);
        if (!info || info->dims.size() < 2) return PackedWeightMatrix{};
        int K = static_cast<int>(info->dims[0]);
        int N = static_cast<int>(info->dims[1]);
        auto rep = repack_gguf_matrix_to_b60(gguf.tensor_data(*info), info->type, N, K, name);
        auto m   = rep.upload_to_arena(weights_.weight_arena, bias);
        weights_.total_weight_bytes += m.total_bytes();
        return m;
    };

    // Keep narrow GDN gate projections (N < 64, e.g. ssm_alpha / ssm_beta) in FP16 to avoid narrow-N Q8 fallbacks
    [[maybe_unused]] auto upload_matrix_f16 = [&](const std::string& name) -> PackedWeightMatrix {
        const auto* info = gguf.find_tensor(name);
        if (!info || info->dims.size() < 2) return PackedWeightMatrix{};
        int K = static_cast<int>(info->dims[0]);
        int N = static_cast<int>(info->dims[1]);
        RepackedTensorHost rep;
        rep.name       = name;
        rep.format     = QuantFormat::F16;
        rep.N          = N;
        rep.K          = K;
        rep.orig_N     = N;
        rep.orig_K     = K;
        rep.group_size = 1;
        rep.data.resize(static_cast<size_t>(N) * K * sizeof(half_t));
        auto* dst = reinterpret_cast<half_t*>(rep.data.data());
        const uint8_t* raw = gguf.tensor_data(*info);
        if (info->type == GGMLType::Q8_0 && K % 32 == 0) {
            std::vector<float> row_f32(K);
            const auto* b = reinterpret_cast<const BlockQ8_0*>(raw);
            for (int r = 0; r < N; ++r) {
                dequantize_row_q8_0(b + static_cast<size_t>(r) * (K / 32), row_f32.data(), K);
                for (int k = 0; k < K; ++k) dst[static_cast<size_t>(r) * K + k] = half_t::from_float(row_f32[k]);
            }
        } else {
            auto h16 = load_gguf_vec_as_fp16(raw, info->type, N * K);
            std::memcpy(dst, h16.data(), static_cast<size_t>(N) * K * sizeof(half_t));
        }
        auto m = rep.upload_to_arena(weights_.weight_arena);
        weights_.total_weight_bytes += m.total_bytes();
        return m;
    };

    // 1. Embeddings (on host memory when untied -> 0 VRAM!), Final Norm, LM Head
    weights_.token_embd_on_host = false;
    if (has_separate_lm_head && t_embd_info && t_embd_info->dims.size() >= 2) {
        int K_e = static_cast<int>(t_embd_info->dims[0]);
        int N_e = static_cast<int>(t_embd_info->dims[1]);
        auto rep_e = repack_gguf_matrix_to_b60(gguf.tensor_data(*t_embd_info), t_embd_info->type, N_e, K_e, "token_embd.weight");
        size_t host_need = StaticArena::align_up(rep_e.data.size(), b60::ALIGN_BYTES)
                         + StaticArena::align_up(rep_e.data_hi.size(), b60::ALIGN_BYTES)
                         + StaticArena::align_up(rep_e.scales.size() * sizeof(half_t), b60::ALIGN_BYTES)
                         + StaticArena::align_up(rep_e.szps.size() * sizeof(half_t), b60::ALIGN_BYTES) + 4096;
        weights_.host_embd_arena.init_host(host_need);
        weights_.token_embd = rep_e.upload_to_arena(weights_.host_embd_arena);
        weights_.token_embd_on_host = true;
        std::cout << "[carbide] Placed token_embd on host RAM (" << (weights_.token_embd.total_bytes() / (1024 * 1024))
                  << " MiB saved from GPU VRAM)" << std::endl;
    } else {
        weights_.token_embd = upload_matrix("token_embd.weight");
    }
    if (has_separate_lm_head) {
        weights_.lm_head = upload_matrix("output.weight");
    } else {
        weights_.lm_head = weights_.token_embd;
    }
    weights_.final_norm = upload_vec_fp16("output_norm.weight", cfg.hidden_size, cfg.zero_centered_norm ? 0.0f : 1.0f);
    if (gguf.find_tensor("output_hc_norm.weight") &&
        gguf.find_tensor("output_hc_down.weight") &&
        gguf.find_tensor("output_hc_up.weight")) {
        weights_.has_output_hc  = true;
        weights_.output_hc_norm = upload_vec_fp16("output_hc_norm.weight", cfg.hc_count * cfg.hidden_size, 1.0f);
        weights_.output_hc_down = upload_matrix("output_hc_down.weight");
        weights_.output_hc_up   = upload_matrix("output_hc_up.weight");
        weights_.active_weight_bytes_per_token +=
            weights_.output_hc_down.total_bytes() + weights_.output_hc_up.total_bytes();
    }
    weights_.active_weight_bytes_per_token += weights_.lm_head.total_bytes();

    // 2. Transformer Layers (Dense, Qwen3-MoE, or Qwen4 Hybrid GDN+QSA)
    weights_.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = weights_.layers[l];
        lw.type = cfg.layer_type(l);
        const std::string p = "blk." + std::to_string(l) + ".";

        lw.input_layernorm = upload_vec_fp16(
            gguf.find_tensor(p + "attn_norm.weight") ? (p + "attn_norm.weight") : (p + "hc_attn_norm.weight"),
            cfg.hidden_size, cfg.zero_centered_norm ? 0.0f : 1.0f);
        lw.post_attn_layernorm = upload_vec_fp16(
            gguf.find_tensor(p + "ffn_norm.weight") ? (p + "ffn_norm.weight") : (p + "hc_ffn_norm.weight"),
            cfg.hidden_size, cfg.zero_centered_norm ? 0.0f : 1.0f);

        // Qwen4 Hyper-Connections (4-branch GR): supports separate down+inject OR fused down_inject [hc_dim, hc_lr + hc]
        if (gguf.find_tensor(p + "hc_attn_up.weight") &&
            (gguf.find_tensor(p + "hc_attn_down.weight") || gguf.find_tensor(p + "hc_attn_down_inject.weight"))) {
            const int hc_dim = cfg.hc_count * cfg.hidden_size;
            auto load_trunk_hc_di = [&](const std::string& pref, PackedWeightMatrix& out_down, PackedWeightMatrix& out_inj) -> bool {
                if (gguf.find_tensor(pref + "_down.weight") && gguf.find_tensor(pref + "_inject.weight")) {
                    out_down = upload_matrix(pref + "_down.weight");
                    out_inj  = upload_matrix(pref + "_inject.weight");
                    return true;
                }
                const auto* fused = gguf.find_tensor(pref + "_down_inject.weight");
                if (fused && fused->dims.size() >= 2 &&
                    static_cast<int>(fused->dims[0]) == hc_dim &&
                    static_cast<int>(fused->dims[1]) == cfg.hc_lowrank + cfg.hc_count) {
                    // Keep fused [hc_lowrank + hc_count, hc_dim] in out_down (out_inject empty)
                    // so down + inject execute in a single GEMV/GEMM pass over buf_hc_xn_!
                    const uint8_t* raw = gguf.tensor_data(*fused);
                    auto rep_fused = repack_gguf_matrix_to_b60(
                        raw, fused->type, cfg.hc_lowrank + cfg.hc_count, hc_dim, pref + "_down_inject.weight");
                    out_down = rep_fused.upload_to_arena(weights_.weight_arena);
                    out_inj  = PackedWeightMatrix{};
                    weights_.total_weight_bytes += out_down.total_bytes();
                    return true;
                }
                return false;
            };
            if (load_trunk_hc_di(p + "hc_attn", lw.hc_attn_down, lw.hc_attn_inject) &&
                load_trunk_hc_di(p + "hc_ffn",  lw.hc_ffn_down,  lw.hc_ffn_inject)) {
                lw.has_hc         = true;
                lw.hc_attn_norm   = upload_vec_fp16(p + "hc_attn_norm.weight", hc_dim, 1.0f);
                lw.hc_attn_up     = upload_matrix(p + "hc_attn_up.weight");
                lw.hc_ffn_norm    = upload_vec_fp16(p + "hc_ffn_norm.weight", hc_dim, 1.0f);
                lw.hc_ffn_up      = upload_matrix(p + "hc_ffn_up.weight");
                weights_.active_weight_bytes_per_token +=
                    lw.hc_attn_down.total_bytes() + lw.hc_attn_up.total_bytes() + lw.hc_attn_inject.total_bytes() +
                    lw.hc_ffn_down.total_bytes()  + lw.hc_ffn_up.total_bytes()  + lw.hc_ffn_inject.total_bytes();
            }
        }

        // Qwen4 Per-Layer N-Gram Embedding (PLE) at blk.1
        if (gguf.find_tensor(p + "ple_key.weight") && gguf.find_tensor(p + "ple_value.weight")) {
            lw.has_ple        = true;
            lw.ple_key        = upload_matrix(p + "ple_key.weight");
            lw.ple_value      = upload_matrix(p + "ple_value.weight");
            lw.ple_norm_key   = upload_vec_fp32(p + "ple_norm_key.weight");
            lw.ple_norm_query = upload_vec_fp32(p + "ple_norm_query.weight");
            lw.ple_norm_conv  = upload_vec_fp32(p + "ple_norm_conv.weight");
            lw.ple_conv1d     = upload_vec_fp32(p + "ple_conv1d.weight");
            weights_.active_weight_bytes_per_token += lw.ple_key.total_bytes() + lw.ple_value.total_bytes();
        }

        // Attention or GDN projections (supports separate attn_qkv+attn_gate OR Unsloth fused attn_qkv_gate + ssm_beta_alpha)
        const auto* t_qkv      = gguf.find_tensor(p + "attn_qkv.weight");
        const auto* t_qkv_gate = gguf.find_tensor(p + "attn_qkv_gate.weight");
        if (t_qkv || t_qkv_gate) {
            lw.has_fused_qkv = true;
            if (t_qkv) {
                lw.w_qkv = upload_matrix(p + "attn_qkv.weight");
                if (lw.type == LayerType::GATED_DELTANET) {
                    lw.w_gdn_gate = upload_matrix(p + "attn_gate.weight");
                }
            } else {
                // Keep Unsloth fused attn_qkv_gate [K, qkv_n + gate_n] fused!
                // Eliminates 30 separate attn_gate GEMM launches & 30 buf_x_norm_ reads per step;
                // qwen4_gdn_step_full reads qkv from [0..qkv_n) and z from [qkv_n..qkv_n+gate_n) strided.
                lw.w_qkv = upload_matrix(p + "attn_qkv_gate.weight");
                lw.w_gdn_gate = PackedWeightMatrix{};
            }
            lw.w_o = upload_matrix(gguf.find_tensor(p + "ssm_out.weight") ? (p + "ssm_out.weight") : (p + "attn_output.weight"));
            weights_.active_weight_bytes_per_token += lw.w_qkv.total_bytes() + lw.w_o.total_bytes();
            if (lw.type == LayerType::GATED_DELTANET) {
                // Fuse ssm_beta + ssm_alpha into one [2*N_v, H] FP16 matrix (halves narrow launches & doubles N!)
                const auto* t_al = gguf.find_tensor(p + "ssm_alpha.weight");
                const auto* t_be = gguf.find_tensor(p + "ssm_beta.weight");
                const auto* t_ba = gguf.find_tensor(p + "ssm_beta_alpha.weight");
                auto deq_rows_to_f16 = [](const uint8_t* src_ptr, GGMLType dtype, int rows, int cols, half_t* dst_h) {
                    std::vector<float> row_f32(cols);
                    const size_t row_bytes = ggml_matrix_slice_bytes(dtype, 1, cols);
                    for (int r = 0; r < rows; ++r) {
                        const uint8_t* rp = src_ptr + static_cast<size_t>(r) * row_bytes;
                        if (dtype == GGMLType::Q8_0) {
                            dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(rp), row_f32.data(), cols);
                        } else if (dtype == GGMLType::Q4_K) {
                            dequantize_row_q4_k(reinterpret_cast<const BlockQ4K*>(rp), row_f32.data(), cols);
                        } else if (dtype == GGMLType::Q6_K) {
                            dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(rp), row_f32.data(), cols);
                        } else if (dtype == GGMLType::F16) {
                            const auto* h = reinterpret_cast<const half_t*>(rp);
                            for (int k = 0; k < cols; ++k) row_f32[k] = h[k].to_float();
                        } else if (dtype == GGMLType::BF16) {
                            const auto* bf = reinterpret_cast<const uint16_t*>(rp);
                            for (int k = 0; k < cols; ++k) row_f32[k] = bf16_to_float(bf[k]);
                        } else {
                            std::memcpy(row_f32.data(), reinterpret_cast<const float*>(rp), static_cast<size_t>(cols) * sizeof(float));
                        }
                        for (int k = 0; k < cols; ++k) dst_h[static_cast<size_t>(r) * cols + k] = half_t::from_float(row_f32[k]);
                    }
                };
                if (t_ba && t_ba->dims.size() >= 2) {
                    const int K_ba = static_cast<int>(t_ba->dims[0]);
                    const int N_ba = static_cast<int>(t_ba->dims[1]);
                    RepackedTensorHost rep;
                    rep.name = p + "ssm_beta_alpha.weight"; rep.format = QuantFormat::F16;
                    rep.N = N_ba; rep.K = K_ba; rep.orig_N = N_ba; rep.orig_K = K_ba; rep.group_size = 1;
                    rep.data.resize(static_cast<size_t>(N_ba) * K_ba * sizeof(half_t));
                    deq_rows_to_f16(gguf.tensor_data(*t_ba), t_ba->type, N_ba, K_ba,
                                    reinterpret_cast<half_t*>(rep.data.data()));
                    lw.w_ssm_beta_alpha = rep.upload_to_arena(weights_.weight_arena);
                    weights_.total_weight_bytes += lw.w_ssm_beta_alpha.total_bytes();
                } else if (t_al && t_be && t_al->dims.size() >= 2 && t_be->dims.size() >= 2 &&
                           t_al->dims[1] < 64 && t_be->dims[1] == t_al->dims[1] && t_be->dims[0] == t_al->dims[0]) {
                    const int K_ba = static_cast<int>(t_be->dims[0]);
                    const int N_v  = static_cast<int>(t_be->dims[1]);
                    RepackedTensorHost rep;
                    rep.name = p + "ssm_beta_alpha.weight"; rep.format = QuantFormat::F16;
                    rep.N = 2 * N_v; rep.K = K_ba; rep.orig_N = 2 * N_v; rep.orig_K = K_ba; rep.group_size = 1;
                    rep.data.resize(static_cast<size_t>(2 * N_v) * K_ba * sizeof(half_t));
                    auto* dst_h = reinterpret_cast<half_t*>(rep.data.data());
                    deq_rows_to_f16(gguf.tensor_data(*t_be), t_be->type, N_v, K_ba, dst_h);
                    deq_rows_to_f16(gguf.tensor_data(*t_al), t_al->type, N_v, K_ba, dst_h + static_cast<size_t>(N_v) * K_ba);
                    lw.w_ssm_beta_alpha = rep.upload_to_arena(weights_.weight_arena);
                    weights_.total_weight_bytes += lw.w_ssm_beta_alpha.total_bytes();
                } else if (t_al && t_be) {
                    lw.w_ssm_alpha = upload_matrix(p + "ssm_alpha.weight");
                    lw.w_ssm_beta  = upload_matrix(p + "ssm_beta.weight");
                }
                lw.ssm_conv1d  = upload_vec_fp32(p + "ssm_conv1d.weight");
                lw.ssm_a       = upload_vec_fp32(p + "ssm_a");
                lw.ssm_dt_bias = upload_vec_fp32(p + "ssm_dt.bias");
                lw.ssm_norm    = upload_vec_fp32(p + "ssm_norm.weight");
                weights_.active_weight_bytes_per_token +=
                    lw.w_gdn_gate.total_bytes() + lw.w_ssm_beta_alpha.total_bytes() +
                    lw.w_ssm_alpha.total_bytes() + lw.w_ssm_beta.total_bytes();
            }
        } else {
            lw.has_fused_qkv = false;
            lw.w_q = upload_matrix(p + "attn_q.weight", upload_opt_bias(p + "attn_q.bias"));
            lw.w_k = upload_matrix(p + "attn_k.weight", upload_opt_bias(p + "attn_k.bias"));
            lw.w_v = upload_matrix(p + "attn_v.weight", upload_opt_bias(p + "attn_v.bias"));
            lw.w_o = upload_matrix(p + "attn_output.weight");
            weights_.active_weight_bytes_per_token +=
                lw.w_q.total_bytes() + lw.w_k.total_bytes() + lw.w_v.total_bytes() + lw.w_o.total_bytes();
        }

        if (cfg.has_qk_norm) {
            if (gguf.find_tensor(p + "attn_q_norm.weight")) {
                lw.q_norm = upload_vec_fp16(p + "attn_q_norm.weight", cfg.head_dim, cfg.zero_centered_norm ? 0.0f : 1.0f);
            }
            if (gguf.find_tensor(p + "attn_k_norm.weight")) {
                lw.k_norm = upload_vec_fp16(p + "attn_k_norm.weight", cfg.head_dim, cfg.zero_centered_norm ? 0.0f : 1.0f);
            }
        }

        // FFN / MoE projections
        const auto* t_ge = gguf.find_tensor(p + "ffn_gate_exps.weight");
        const auto* t_ue = gguf.find_tensor(p + "ffn_up_exps.weight");
        const auto* t_de = gguf.find_tensor(p + "ffn_down_exps.weight");
        if (cfg.num_experts > 0 && t_ge && t_ue && t_de && t_ge->dims.size() == 3) {
            lw.w_router = upload_matrix(p + "ffn_gate_inp.weight");
            weights_.active_weight_bytes_per_token += lw.w_router.total_bytes();

            const int K_gu = static_cast<int>(t_ge->dims[0]);
            const int N_gu = static_cast<int>(t_ge->dims[1]);
            const int K_dn = static_cast<int>(t_de->dims[0]);
            const int N_dn = static_cast<int>(t_de->dims[1]);
            const size_t stride_g = ggml_matrix_slice_bytes(t_ge->type, N_gu, K_gu);
            const size_t stride_u = ggml_matrix_slice_bytes(t_ue->type, N_gu, K_gu);
            const size_t stride_d = ggml_matrix_slice_bytes(t_de->type, N_dn, K_dn);

            const uint8_t* base_g = gguf.tensor_data(*t_ge);
            const uint8_t* base_u = gguf.tensor_data(*t_ue);
            const uint8_t* base_d = gguf.tensor_data(*t_de);

            lw.experts_gate_up.resize(cfg.num_experts);
            lw.experts_down.resize(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; ++e) {
                auto rep_gu = repack_gguf_swiglu_to_b60(
                    base_g + static_cast<size_t>(e) * stride_g, t_ge->type,
                    base_u + static_cast<size_t>(e) * stride_u, t_ue->type,
                    N_gu, K_gu);
                auto rep_dn = repack_gguf_matrix_to_b60(
                    base_d + static_cast<size_t>(e) * stride_d, t_de->type,
                    N_dn, K_dn);
                lw.experts_gate_up[e] = rep_gu.upload_to_arena(weights_.weight_arena);
                lw.experts_down[e]    = rep_dn.upload_to_arena(weights_.weight_arena);
                weights_.total_weight_bytes += lw.experts_gate_up[e].total_bytes() + lw.experts_down[e].total_bytes();
            }
            weights_.active_weight_bytes_per_token +=
                static_cast<size_t>(cfg.num_experts_per_tok) *
                (lw.experts_gate_up[0].total_bytes() + lw.experts_down[0].total_bytes());

            const auto* t_sg = gguf.find_tensor(p + "ffn_gate_shexp.weight");
            const auto* t_su = gguf.find_tensor(p + "ffn_up_shexp.weight");
            const auto* t_sd = gguf.find_tensor(p + "ffn_down_shexp.weight");
            if (t_sg && t_su && t_sd) {
                auto rep_sgu = repack_gguf_swiglu_to_b60(
                    gguf.tensor_data(*t_sg), t_sg->type,
                    gguf.tensor_data(*t_su), t_su->type,
                    static_cast<int>(t_sg->dims[1]), static_cast<int>(t_sg->dims[0]));
                lw.shared_gate_up = rep_sgu.upload_to_arena(weights_.weight_arena);
                // Match shared_down format to routed experts_down so all 9 experts bundle into 1 grouped kernel
                // (handles Q8_0, Q6_K, Q5_K, IQ4_NL, F16, BF16, F32 under Q4_K_S / Q4_K_M)!
                if (lw.experts_down[0].format == QuantFormat::W4_B60_VNNI2_G32 &&
                    t_sd->type != GGMLType::Q4_K && static_cast<int>(t_sd->dims[0]) % 256 == 0) {
                    const int K_sd = static_cast<int>(t_sd->dims[0]);
                    const int N_sd = static_cast<int>(t_sd->dims[1]);
                    const int nb_sd = K_sd / 256;
                    std::vector<float> row_f32(K_sd);
                    std::vector<BlockQ4K> q4_sd(static_cast<size_t>(N_sd) * nb_sd);
                    const uint8_t* raw_sd = gguf.tensor_data(*t_sd);
                    const size_t row_bytes = ggml_matrix_slice_bytes(t_sd->type, 1, K_sd);
                    for (int r = 0; r < N_sd; ++r) {
                        const uint8_t* rp = raw_sd + static_cast<size_t>(r) * row_bytes;
                        if (t_sd->type == GGMLType::Q8_0) {
                            dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(rp), row_f32.data(), K_sd);
                        } else if (t_sd->type == GGMLType::Q6_K) {
                            dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(rp), row_f32.data(), K_sd);
                        } else if (t_sd->type == GGMLType::Q5_K) {
                            dequantize_row_q5_k(reinterpret_cast<const BlockQ5K*>(rp), row_f32.data(), K_sd);
                        } else if (t_sd->type == GGMLType::IQ4_NL) {
                            dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(rp), row_f32.data(), K_sd);
                        } else {
                            auto hv = load_gguf_vec_as_fp16(rp, t_sd->type, K_sd);
                            for (int k = 0; k < K_sd; ++k) row_f32[k] = hv[k].to_float();
                        }
                        quantize_row_q4_k(row_f32.data(), q4_sd.data() + static_cast<size_t>(r) * nb_sd, K_sd);
                    }
                    auto rep_sd = repack_q4_k_to_b60_vnni2_g32(q4_sd.data(), N_sd, K_sd, p + "ffn_down_shexp.weight");
                    lw.shared_down = rep_sd.upload_to_arena(weights_.weight_arena);
                    weights_.total_weight_bytes += lw.shared_down.total_bytes();
                } else {
                    lw.shared_down = upload_matrix(p + "ffn_down_shexp.weight");
                }
                if (gguf.find_tensor(p + "ffn_gate_inp_shexp.weight")) {
                    lw.shared_gate_inp = upload_vec_fp16(p + "ffn_gate_inp_shexp.weight", cfg.hidden_size, 0.0f);
                }
                weights_.total_weight_bytes += lw.shared_gate_up.total_bytes();
                weights_.active_weight_bytes_per_token += lw.shared_gate_up.total_bytes() + lw.shared_down.total_bytes();
            }
            build_moe_device_table(lw, cfg);
        } else {
            const auto* t_g = gguf.find_tensor(p + "ffn_gate.weight");
            const auto* t_u = gguf.find_tensor(p + "ffn_up.weight");
            if (t_g && t_u) {
                auto rep_gu = repack_gguf_swiglu_to_b60(
                    gguf.tensor_data(*t_g), t_g->type,
                    gguf.tensor_data(*t_u), t_u->type,
                    static_cast<int>(t_g->dims[1]), static_cast<int>(t_g->dims[0]));
                lw.w_gate_up_swiglu = rep_gu.upload_to_arena(weights_.weight_arena);
                weights_.total_weight_bytes += lw.w_gate_up_swiglu.total_bytes();
            }
            lw.w_down = upload_matrix(p + "ffn_down.weight");
            weights_.active_weight_bytes_per_token += lw.w_gate_up_swiglu.total_bytes() + lw.w_down.total_bytes();
        }
        if ((l + 1) % 10 == 0 || l + 1 == cfg.num_layers) {
            std::cout << "[carbide] Loaded layer " << (l + 1) << "/" << cfg.num_layers
                      << " (" << (weights_.weight_arena.used_bytes() / (1024 * 1024)) << " MiB VRAM)" << std::endl;
        }
    }

    // 3. Optional GGUF MTP Draft Head (bundled blk.<L>.* / mtp.* OR standalone --mtp-model)
    const GGUFFile& mtp_src = has_ext_mtp_gguf ? mtp_ext_gguf : gguf;
    auto mtp_upload_vec_fp16 = [&](const std::string& name, int expected_len, float default_val) -> const half_t* {
        const auto* info = mtp_src.find_tensor(name);
        if (!info) return make_ones_vec(weights_.weight_arena, expected_len, default_val);
        int len = static_cast<int>(info->dims[0]);
        auto host_v = load_gguf_vec_as_fp16(mtp_src.tensor_data(*info), info->type, len);
        if (len > expected_len) host_v.resize(expected_len);
        half_t* dev = weights_.weight_arena.alloc<half_t>(host_v.size());
        weights_.weight_arena.copy_from_host(dev, host_v.data(), host_v.size() * sizeof(half_t));
        weights_.total_weight_bytes += host_v.size() * sizeof(half_t);
        return dev;
    };
    auto mtp_upload_opt_bias = [&](const std::string& name) -> const half_t* {
        const auto* info = mtp_src.find_tensor(name);
        if (!info) return nullptr;
        int len = static_cast<int>(info->dims[0]);
        auto host_v = load_gguf_vec_as_fp16(mtp_src.tensor_data(*info), info->type, len);
        half_t* dev = weights_.weight_arena.alloc<half_t>(host_v.size());
        weights_.weight_arena.copy_from_host(dev, host_v.data(), host_v.size() * sizeof(half_t));
        weights_.total_weight_bytes += host_v.size() * sizeof(half_t);
        return dev;
    };
    auto mtp_upload_matrix = [&](const std::string& name, const half_t* bias = nullptr) -> PackedWeightMatrix {
        const auto* info = mtp_src.find_tensor(name);
        if (!info || info->dims.size() < 2) return PackedWeightMatrix{};
        int K = static_cast<int>(info->dims[0]);
        int N = static_cast<int>(info->dims[1]);
        auto rep = repack_gguf_matrix_to_b60(mtp_src.tensor_data(*info), info->type, N, K, name);
        auto m   = rep.upload_to_arena(weights_.weight_arena, bias);
        weights_.total_weight_bytes += m.total_bytes();
        return m;
    };

    const bool has_mtp_tensors =
        (mtp_src.find_tensor(mtp_blk_prefix + "attn_q.weight") != nullptr) ||
        (mtp_src.find_tensor(mtp_blk_prefix + "attn_qkv.weight") != nullptr) ||
        (mtp_src.find_tensor("mtp.fc.weight") != nullptr) ||
        (mtp_src.find_tensor(mtp_blk_prefix + "eh_proj.weight") != nullptr) ||
        (mtp_src.find_tensor(mtp_blk_prefix + "nextn.eh_proj.weight") != nullptr);

    if (has_dflash_gguf) {
        weights_.mtp_head.enabled = false;
    } else if (cfg.mtp_depth == 0) {
        if (has_mtp_tensors) {
            std::cout << "[carbide] MTP tensors present but mtp_depth=0; skipping upload to save VRAM." << std::endl;
        }
        weights_.mtp_head.enabled = false;
    } else if (!has_mtp_tensors) {
        std::cerr << "[carbide] Warning: mtp_depth=" << cfg.mtp_depth
                  << " requested, but no MTP tensors (blk." << cfg.num_layers
                  << ".attn_q.weight / mtp.fc.weight) found; disabling MTP." << std::endl;
        weights_.mtp_head.enabled = false;
    } else {
        auto& mtp = weights_.mtp_head;
        const size_t before_bytes = weights_.total_weight_bytes;
        const float norm_def = cfg.zero_centered_norm ? 0.0f : 1.0f;

        auto pick_name3 = [&](const std::string& a, const std::string& b, const std::string& c) -> std::string {
            if (mtp_src.find_tensor(a)) return a;
            if (mtp_src.find_tensor(b)) return b;
            return c;
        };

        const int mtp_hnorm_len = ((cfg.hc_count > 1) &&
            mtp_src.find_tensor(pick_name3("mtp.pre_fc_norm_hidden.weight", mtp_blk_prefix + "nextn.hnorm.weight", mtp_blk_prefix + "hnorm.weight")) &&
            mtp_src.find_tensor(pick_name3("mtp.pre_fc_norm_hidden.weight", mtp_blk_prefix + "nextn.hnorm.weight", mtp_blk_prefix + "hnorm.weight"))->dims[0] == static_cast<uint64_t>(cfg.hc_count * cfg.hidden_size))
            ? (cfg.hc_count * cfg.hidden_size)
            : cfg.hidden_size;
        mtp.enorm = mtp_upload_vec_fp16(
            pick_name3("mtp.pre_fc_norm_embedding.weight", mtp_blk_prefix + "nextn.enorm.weight", mtp_blk_prefix + "enorm.weight"),
            cfg.hidden_size, norm_def);
        mtp.hnorm = mtp_upload_vec_fp16(
            pick_name3("mtp.pre_fc_norm_hidden.weight", mtp_blk_prefix + "nextn.hnorm.weight", mtp_blk_prefix + "hnorm.weight"),
            mtp_hnorm_len, norm_def);
        mtp.eh_proj = mtp_upload_matrix(
            pick_name3("mtp.fc.weight", mtp_blk_prefix + "nextn.eh_proj.weight", mtp_blk_prefix + "eh_proj.weight"));

        if (mtp_src.find_tensor(mtp_blk_prefix + "nextn.hc_head_norm.weight") &&
            mtp_src.find_tensor(mtp_blk_prefix + "nextn.hc_head_down.weight") &&
            mtp_src.find_tensor(mtp_blk_prefix + "nextn.hc_head_up.weight")) {
            mtp.has_hc_head  = true;
            mtp.hc_head_norm = mtp_upload_vec_fp16(mtp_blk_prefix + "nextn.hc_head_norm.weight", cfg.hc_count * cfg.hidden_size, 1.0f);
            mtp.hc_head_down = mtp_upload_matrix(mtp_blk_prefix + "nextn.hc_head_down.weight");
            mtp.hc_head_up   = mtp_upload_matrix(mtp_blk_prefix + "nextn.hc_head_up.weight");
        }

        const std::string out_norm_name = pick_name3("mtp.norm.weight", mtp_blk_prefix + "shared_head.norm.weight", mtp_blk_prefix + "nextn.norm.weight");
        mtp.output_norm = mtp_src.find_tensor(out_norm_name)
                              ? mtp_upload_vec_fp16(out_norm_name, cfg.hidden_size, norm_def)
                              : weights_.final_norm;
        mtp.final_norm = mtp.output_norm;

        // Force full self-attention on the MTP transformer block (never GDN)
        auto& mlw = mtp.layer;
        mlw.type = (cfg.arch == QwenArch::QWEN4_HYBRID) ? LayerType::QWEN_SPARSE_ATTN : LayerType::STANDARD_GQA;
        mlw.input_layernorm = mtp_upload_vec_fp16(
            mtp_src.find_tensor(mtp_blk_prefix + "attn_norm.weight") ? (mtp_blk_prefix + "attn_norm.weight") : (mtp_blk_prefix + "hc_attn_norm.weight"),
            cfg.hidden_size, norm_def);
        mlw.post_attn_layernorm = mtp_upload_vec_fp16(
            mtp_src.find_tensor(mtp_blk_prefix + "ffn_norm.weight") ? (mtp_blk_prefix + "ffn_norm.weight") : (mtp_blk_prefix + "hc_ffn_norm.weight"),
            cfg.hidden_size, norm_def);

        // Load Qwen4 Hyper-Connections on the MTP layer (supports separate down+inject OR fused down_inject [8192, 260])
        if ((cfg.hc_count > 1) &&
            mtp_src.find_tensor(mtp_blk_prefix + "hc_attn_norm.weight") &&
            mtp_src.find_tensor(mtp_blk_prefix + "hc_attn_up.weight") &&
            mtp_src.find_tensor(mtp_blk_prefix + "hc_ffn_norm.weight") &&
            mtp_src.find_tensor(mtp_blk_prefix + "hc_ffn_up.weight")) {
            const int hc_dim = cfg.hc_count * cfg.hidden_size;
            auto load_hc_down_inject = [&](const std::string& prefix,
                                           PackedWeightMatrix& out_down,
                                           PackedWeightMatrix& out_inject) -> bool {
                if (mtp_src.find_tensor(prefix + "_down.weight") && mtp_src.find_tensor(prefix + "_inject.weight")) {
                    out_down   = mtp_upload_matrix(prefix + "_down.weight");
                    out_inject = mtp_upload_matrix(prefix + "_inject.weight");
                    return true;
                }
                const auto* fused = mtp_src.find_tensor(prefix + "_down_inject.weight");
                if (fused && fused->dims.size() >= 2 &&
                    static_cast<int>(fused->dims[0]) == hc_dim &&
                    static_cast<int>(fused->dims[1]) == cfg.hc_lowrank + cfg.hc_count) {
                    const uint8_t* raw = mtp_src.tensor_data(*fused);
                    auto rep_fused = repack_gguf_matrix_to_b60(
                        raw, fused->type, cfg.hc_lowrank + cfg.hc_count, hc_dim, prefix + "_down_inject.weight");
                    out_down   = rep_fused.upload_to_arena(weights_.weight_arena);
                    out_inject = PackedWeightMatrix{};
                    weights_.total_weight_bytes += out_down.total_bytes();
                    return true;
                }
                return false;
            };
            if (load_hc_down_inject(mtp_blk_prefix + "hc_attn", mlw.hc_attn_down, mlw.hc_attn_inject) &&
                load_hc_down_inject(mtp_blk_prefix + "hc_ffn",  mlw.hc_ffn_down,  mlw.hc_ffn_inject)) {
                mlw.has_hc       = true;
                mlw.hc_attn_norm = mtp_upload_vec_fp16(mtp_blk_prefix + "hc_attn_norm.weight", hc_dim, 1.0f);
                mlw.hc_attn_up   = mtp_upload_matrix(mtp_blk_prefix + "hc_attn_up.weight");
                mlw.hc_ffn_norm  = mtp_upload_vec_fp16(mtp_blk_prefix + "hc_ffn_norm.weight", hc_dim, 1.0f);
                mlw.hc_ffn_up    = mtp_upload_matrix(mtp_blk_prefix + "hc_ffn_up.weight");
                std::cout << "[carbide] Loaded Qwen4 HC weights on MTP layer (hc_count=" << cfg.hc_count
                          << ", hc_lowrank=" << cfg.hc_lowrank << ")" << std::endl;
            }
        }

        if (mtp_src.find_tensor(mtp_blk_prefix + "attn_qkv.weight")) {
            mlw.has_fused_qkv = true;
            mlw.w_qkv = mtp_upload_matrix(mtp_blk_prefix + "attn_qkv.weight");
            mlw.w_o   = mtp_upload_matrix(mtp_blk_prefix + "attn_output.weight");
        } else if (mtp_src.find_tensor(mtp_blk_prefix + "attn_q.weight")) {
            mlw.has_fused_qkv = false;
            mlw.w_q = mtp_upload_matrix(mtp_blk_prefix + "attn_q.weight", mtp_upload_opt_bias(mtp_blk_prefix + "attn_q.bias"));
            mlw.w_k = mtp_upload_matrix(mtp_blk_prefix + "attn_k.weight", mtp_upload_opt_bias(mtp_blk_prefix + "attn_k.bias"));
            mlw.w_v = mtp_upload_matrix(mtp_blk_prefix + "attn_v.weight", mtp_upload_opt_bias(mtp_blk_prefix + "attn_v.bias"));
            mlw.w_o = mtp_upload_matrix(mtp_blk_prefix + "attn_output.weight");
        }
        if (cfg.has_qk_norm) {
            if (mtp_src.find_tensor(mtp_blk_prefix + "attn_q_norm.weight")) {
                mlw.q_norm = mtp_upload_vec_fp16(mtp_blk_prefix + "attn_q_norm.weight", cfg.head_dim, norm_def);
            }
            if (mtp_src.find_tensor(mtp_blk_prefix + "attn_k_norm.weight")) {
                mlw.k_norm = mtp_upload_vec_fp16(mtp_blk_prefix + "attn_k_norm.weight", cfg.head_dim, norm_def);
            }
        }

        // MTP FFN / MoE block
        const auto* t_ge = mtp_src.find_tensor(mtp_blk_prefix + "ffn_gate_exps.weight");
        const auto* t_ue = mtp_src.find_tensor(mtp_blk_prefix + "ffn_up_exps.weight");
        const auto* t_de = mtp_src.find_tensor(mtp_blk_prefix + "ffn_down_exps.weight");
        if (cfg.num_experts > 0 && t_ge && t_ue && t_de && t_ge->dims.size() == 3) {
            mlw.w_router = mtp_upload_matrix(mtp_blk_prefix + "ffn_gate_inp.weight");
            const int K_gu = static_cast<int>(t_ge->dims[0]);
            const int N_gu = static_cast<int>(t_ge->dims[1]);
            const int K_dn = static_cast<int>(t_de->dims[0]);
            const int N_dn = static_cast<int>(t_de->dims[1]);
            const size_t stride_g = ggml_matrix_slice_bytes(t_ge->type, N_gu, K_gu);
            const size_t stride_u = ggml_matrix_slice_bytes(t_ue->type, N_gu, K_gu);
            const size_t stride_d = ggml_matrix_slice_bytes(t_de->type, N_dn, K_dn);
            const uint8_t* base_g = mtp_src.tensor_data(*t_ge);
            const uint8_t* base_u = mtp_src.tensor_data(*t_ue);
            const uint8_t* base_d = mtp_src.tensor_data(*t_de);

            mlw.experts_gate_up.resize(cfg.num_experts);
            mlw.experts_down.resize(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; ++e) {
                // Keep MTP routed experts in zero-spill W4 G32 (preserves Q4_K lossless + avoids G128 M=1 register spills)
                auto rep_gu = repack_gguf_swiglu_to_b60(
                    base_g + static_cast<size_t>(e) * stride_g, t_ge->type,
                    base_u + static_cast<size_t>(e) * stride_u, t_ue->type, N_gu, K_gu);
                RepackedTensorHost rep_dn;
                if (t_de->type == GGMLType::Q8_0 && K_dn % 256 == 0) {
                    // Quantize Q8_0 MTP down expert -> W4 G32 (~510 MiB total MTP, 2x faster & zero spill!)
                    const int nb = K_dn / 256;
                    std::vector<float> row_f32(K_dn);
                    std::vector<BlockQ4K> q4_blocks(static_cast<size_t>(N_dn) * nb);
                    const auto* b8 = reinterpret_cast<const BlockQ8_0*>(base_d + static_cast<size_t>(e) * stride_d);
                    for (int r = 0; r < N_dn; ++r) {
                        dequantize_row_q8_0(b8 + static_cast<size_t>(r) * (K_dn / 32), row_f32.data(), K_dn);
                        quantize_row_q4_k(row_f32.data(), q4_blocks.data() + static_cast<size_t>(r) * nb, K_dn);
                    }
                    rep_dn = repack_q4_k_to_b60_vnni2_g32(q4_blocks.data(), N_dn, K_dn);
                } else {
                    rep_dn = repack_gguf_matrix_to_b60(
                        base_d + static_cast<size_t>(e) * stride_d, t_de->type, N_dn, K_dn);
                }
                mlw.experts_gate_up[e] = rep_gu.upload_to_arena(weights_.weight_arena);
                mlw.experts_down[e]    = rep_dn.upload_to_arena(weights_.weight_arena);
                weights_.total_weight_bytes += mlw.experts_gate_up[e].total_bytes() + mlw.experts_down[e].total_bytes();
            }
            const auto* t_sg = mtp_src.find_tensor(mtp_blk_prefix + "ffn_gate_shexp.weight");
            const auto* t_su = mtp_src.find_tensor(mtp_blk_prefix + "ffn_up_shexp.weight");
            const auto* t_sd = mtp_src.find_tensor(mtp_blk_prefix + "ffn_down_shexp.weight");
            if (t_sg && t_su && t_sd) {
                auto rep_sgu = repack_gguf_swiglu_to_b60(
                    mtp_src.tensor_data(*t_sg), t_sg->type,
                    mtp_src.tensor_data(*t_su), t_su->type,
                    static_cast<int>(t_sg->dims[1]), static_cast<int>(t_sg->dims[0]));
                mlw.shared_gate_up = rep_sgu.upload_to_arena(weights_.weight_arena);
                // Match MTP shared_down format to routed experts_down so shared_bundled=true on MTP layer too!
                if (mlw.experts_down[0].format == QuantFormat::W4_B60_VNNI2_G32 &&
                    t_sd->type != GGMLType::Q4_K && static_cast<int>(t_sd->dims[0]) % 256 == 0) {
                    const int K_sd = static_cast<int>(t_sd->dims[0]);
                    const int N_sd = static_cast<int>(t_sd->dims[1]);
                    const int nb_sd = K_sd / 256;
                    std::vector<float> row_f32(K_sd);
                    std::vector<BlockQ4K> q4_sd(static_cast<size_t>(N_sd) * nb_sd);
                    const uint8_t* raw_sd = mtp_src.tensor_data(*t_sd);
                    const size_t row_bytes = ggml_matrix_slice_bytes(t_sd->type, 1, K_sd);
                    for (int r = 0; r < N_sd; ++r) {
                        const uint8_t* rp = raw_sd + static_cast<size_t>(r) * row_bytes;
                        if (t_sd->type == GGMLType::Q8_0) {
                            dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(rp), row_f32.data(), K_sd);
                        } else if (t_sd->type == GGMLType::Q6_K) {
                            dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(rp), row_f32.data(), K_sd);
                        } else if (t_sd->type == GGMLType::Q5_K) {
                            dequantize_row_q5_k(reinterpret_cast<const BlockQ5K*>(rp), row_f32.data(), K_sd);
                        } else if (t_sd->type == GGMLType::IQ4_NL) {
                            dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(rp), row_f32.data(), K_sd);
                        } else {
                            auto hv = load_gguf_vec_as_fp16(rp, t_sd->type, K_sd);
                            for (int k = 0; k < K_sd; ++k) row_f32[k] = hv[k].to_float();
                        }
                        quantize_row_q4_k(row_f32.data(), q4_sd.data() + static_cast<size_t>(r) * nb_sd, K_sd);
                    }
                    auto rep_sd = repack_q4_k_to_b60_vnni2_g32(q4_sd.data(), N_sd, K_sd, mtp_blk_prefix + "ffn_down_shexp.weight");
                    mlw.shared_down = rep_sd.upload_to_arena(weights_.weight_arena);
                    weights_.total_weight_bytes += mlw.shared_down.total_bytes();
                } else {
                    mlw.shared_down = mtp_upload_matrix(mtp_blk_prefix + "ffn_down_shexp.weight");
                }
                if (mtp_src.find_tensor(mtp_blk_prefix + "ffn_gate_inp_shexp.weight")) {
                    mlw.shared_gate_inp = mtp_upload_vec_fp16(mtp_blk_prefix + "ffn_gate_inp_shexp.weight", cfg.hidden_size, 0.0f);
                }
                weights_.total_weight_bytes += mlw.shared_gate_up.total_bytes();
            }
            build_moe_device_table(mlw, cfg);
        } else {
            const auto* t_g = mtp_src.find_tensor(mtp_blk_prefix + "ffn_gate.weight");
            const auto* t_u = mtp_src.find_tensor(mtp_blk_prefix + "ffn_up.weight");
            if (t_g && t_u) {
                auto rep_gu = repack_gguf_swiglu_to_b60(
                    mtp_src.tensor_data(*t_g), t_g->type,
                    mtp_src.tensor_data(*t_u), t_u->type,
                    static_cast<int>(t_g->dims[1]), static_cast<int>(t_g->dims[0]));
                mlw.w_gate_up_swiglu = rep_gu.upload_to_arena(weights_.weight_arena);
                weights_.total_weight_bytes += mlw.w_gate_up_swiglu.total_bytes();
            }
            mlw.w_down = mtp_upload_matrix(mtp_blk_prefix + "ffn_down.weight");
            mtp.ffn_gate_up = mlw.w_gate_up_swiglu;
            mtp.ffn_down    = mlw.w_down;
        }

        // FR-Spec Frequency-Ranked W4 Draft LM Head (65,536 rows = ~80 MiB VRAM):
        // Explicitly unions ALL special/EOS/chat tokens with top-64K BPE-rank tokens so
        // draft lm_head drops ~6x in weight traffic (~0.35 ms/call) with high coverage!
        mtp.has_draft_lm_head = false;
        const auto* t_lm_raw = gguf.find_tensor("output.weight");
        if (!t_lm_raw) t_lm_raw = gguf.find_tensor("token_embd.weight");
        if (t_lm_raw && cfg.vocab_size > 65536 && (cfg.hidden_size % 256 == 0)) {
            constexpr int DRAFT_V = 65536;
            const int V = cfg.vocab_size;
            const int H = cfg.hidden_size;
            std::vector<uint8_t> picked(V, 0);
            mtp.draft_to_full.clear();
            mtp.draft_to_full.reserve(DRAFT_V);

            // 1. Guarantee 100% coverage of EOS / BOS / chat / special tokens
            for (int32_t sp_id : tokenizer_.special_token_ids()) {
                if (sp_id >= 0 && sp_id < V && !picked[sp_id] && static_cast<int>(mtp.draft_to_full.size()) < DRAFT_V) {
                    picked[sp_id] = 1;
                    mtp.draft_to_full.push_back(sp_id);
                }
            }
            // 2. Fill remaining slots with lowest BPE token IDs (highest frequency merges in Qwen BPE)
            for (int32_t id = 0; id < V && static_cast<int>(mtp.draft_to_full.size()) < DRAFT_V; ++id) {
                if (!picked[id]) {
                    picked[id] = 1;
                    mtp.draft_to_full.push_back(id);
                }
            }

            const uint8_t* lm_raw = gguf.tensor_data(*t_lm_raw);
            const size_t src_row_bytes = ggml_matrix_slice_bytes(t_lm_raw->type, 1, H);
            const size_t q4_row_blocks = static_cast<size_t>(H / 256);
            std::vector<BlockQ4K> q4_rows(static_cast<size_t>(DRAFT_V) * q4_row_blocks);
            std::vector<float> fp32_row(H);
            for (int r = 0; r < DRAFT_V; ++r) {
                const uint8_t* src_row = lm_raw + static_cast<size_t>(mtp.draft_to_full[r]) * src_row_bytes;
                BlockQ4K* dst_row = q4_rows.data() + static_cast<size_t>(r) * q4_row_blocks;
                if (t_lm_raw->type == GGMLType::Q4_K) {
                    // Lossless Q4_K slice: zero dequantize->requantize drift!
                    std::memcpy(dst_row, src_row, q4_row_blocks * sizeof(BlockQ4K));
                } else {
                    if (t_lm_raw->type == GGMLType::Q6_K) {
                        dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(src_row), fp32_row.data(), H);
                    } else if (t_lm_raw->type == GGMLType::Q8_0) {
                        dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(src_row), fp32_row.data(), H);
                    } else if (t_lm_raw->type == GGMLType::Q5_K) {
                        dequantize_row_q5_k(reinterpret_cast<const BlockQ5K*>(src_row), fp32_row.data(), H);
                    } else if (t_lm_raw->type == GGMLType::IQ4_NL) {
                        dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(src_row), fp32_row.data(), H);
                    } else if (t_lm_raw->type == GGMLType::IQ4_XS) {
                        dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4XS*>(src_row), fp32_row.data(), H);
                    } else {
                        auto hvec = load_gguf_vec_as_fp16(src_row, t_lm_raw->type, H);
                        for (int k = 0; k < H; ++k) fp32_row[k] = hvec[k].to_float();
                    }
                    quantize_row_q4_k(fp32_row.data(), dst_row, H);
                }
            }
            auto rep_draft_lm = repack_q4_k_to_b60_vnni2_g32(q4_rows.data(), DRAFT_V, H, "mtp.draft_lm_head");
            mtp.draft_lm_head     = rep_draft_lm.upload_to_arena(weights_.weight_arena);
            mtp.draft_vocab_size  = DRAFT_V;
            mtp.has_draft_lm_head = true;
            weights_.total_weight_bytes += mtp.draft_lm_head.total_bytes();

            // Upload draft_to_full lookup table on GPU (256 KiB)
            int32_t* dev_d2f = weights_.weight_arena.alloc<int32_t>(DRAFT_V);
            weights_.weight_arena.copy_from_host(dev_d2f, mtp.draft_to_full.data(), static_cast<size_t>(DRAFT_V) * sizeof(int32_t));
            mtp.dev_draft_to_full = dev_d2f;
            weights_.total_weight_bytes += static_cast<size_t>(DRAFT_V) * sizeof(int32_t);

            // GPU-resident FR-Spec token_embd subset (~74 MiB compact W4 g32) so k-step MTP draft runs
            // with ZERO host-device syncs even when full token_embd lives on host!
            const auto* t_embd_raw = gguf.find_tensor("token_embd.weight");
            if (t_embd_raw && (weights_.weight_arena.capacity_bytes() - weights_.weight_arena.used_bytes()) > (96ULL * 1024ULL * 1024ULL)) {
                const uint8_t* emb_raw = gguf.tensor_data(*t_embd_raw);
                const size_t emb_row_bytes = ggml_matrix_slice_bytes(t_embd_raw->type, 1, H);
                std::vector<BlockQ4K> emb_q4(static_cast<size_t>(DRAFT_V) * q4_row_blocks);
                for (int r = 0; r < DRAFT_V; ++r) {
                    const uint8_t* src_row = emb_raw + static_cast<size_t>(mtp.draft_to_full[r]) * emb_row_bytes;
                    BlockQ4K* dst_row = emb_q4.data() + static_cast<size_t>(r) * q4_row_blocks;
                    if (t_embd_raw->type == GGMLType::Q4_K) {
                        std::memcpy(dst_row, src_row, q4_row_blocks * sizeof(BlockQ4K));
                    } else {
                        if (t_embd_raw->type == GGMLType::Q6_K) {
                            dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(src_row), fp32_row.data(), H);
                        } else if (t_embd_raw->type == GGMLType::Q8_0) {
                            dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(src_row), fp32_row.data(), H);
                        } else if (t_embd_raw->type == GGMLType::Q5_K) {
                            dequantize_row_q5_k(reinterpret_cast<const BlockQ5K*>(src_row), fp32_row.data(), H);
                        } else if (t_embd_raw->type == GGMLType::IQ4_NL) {
                            dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(src_row), fp32_row.data(), H);
                        } else if (t_embd_raw->type == GGMLType::IQ4_XS) {
                            dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4XS*>(src_row), fp32_row.data(), H);
                        } else {
                            auto hvec = load_gguf_vec_as_fp16(src_row, t_embd_raw->type, H);
                            for (int k = 0; k < H; ++k) fp32_row[k] = hvec[k].to_float();
                        }
                        quantize_row_q4_k(fp32_row.data(), dst_row, H);
                    }
                }
                auto rep_draft_emb = repack_q4_k_to_b60_vnni2_g32(emb_q4.data(), DRAFT_V, H, "mtp.draft_token_embd");
                mtp.draft_token_embd     = rep_draft_emb.upload_to_arena(weights_.weight_arena);
                mtp.has_draft_token_embd = true;
                weights_.total_weight_bytes += mtp.draft_token_embd.total_bytes();
            }

            std::cout << "[carbide] Built FR-Spec W4 draft_lm_head (" << DRAFT_V << " rows, "
                      << (mtp.draft_lm_head.total_bytes() / (1024 * 1024)) << " MiB VRAM"
                      << (mtp.has_draft_token_embd ? ", GPU draft_token_embd ENABLED" : "")
                      << ", " << tokenizer_.special_token_ids().size() << " special/EOS tokens pinned)" << std::endl;
        }

        mtp.has_full_layer = (mlw.w_q.data != nullptr || mlw.w_qkv.data != nullptr);
        mtp.enabled = (mtp.eh_proj.data != nullptr) &&
                      (mtp.has_full_layer || (mtp.ffn_gate_up.data != nullptr && mtp.ffn_down.data != nullptr));
        mtp.total_bytes = weights_.total_weight_bytes - before_bytes;
        if (mtp.enabled) {
            std::cout << "[carbide] Loaded GGUF MTP head (" << (mtp.has_full_layer ? "full attention + FFN/MoE" : "FFN-only")
                      << ", " << (mtp.total_bytes / (1024 * 1024)) << " MiB VRAM)" << std::endl;
        } else {
            std::cerr << "[carbide] Warning: incomplete MTP tensors in GGUF; disabling MTP." << std::endl;
        }
    }

    if (has_dflash_gguf) {
        auto& df = weights_.dflash2_head;
        auto& dc = df.config;
        const size_t before_bytes = weights_.total_weight_bytes;
        auto get_i = [&](const char* k, int def) {
            auto it = dflash_gguf.kv_ints.find(k);
            return (it != dflash_gguf.kv_ints.end()) ? static_cast<int>(it->second) : def;
        };
        auto get_f = [&](const char* k, float def) {
            auto it = dflash_gguf.kv_floats.find(k);
            return (it != dflash_gguf.kv_floats.end()) ? static_cast<float>(it->second) : def;
        };
        dc.num_layers        = get_i("dflash.block_count", 5);
        dc.hidden_size       = get_i("dflash.embedding_length", cfg.hidden_size);
        dc.intermediate_size = get_i("dflash.feed_forward_length", 6144);
        dc.num_q_heads       = get_i("dflash.attention.head_count", 16);
        dc.num_kv_heads      = get_i("dflash.attention.head_count_kv", 2);
        dc.head_dim          = get_i("dflash.attention.key_length", 128);
        dc.sliding_window    = get_i("dflash.attention.sliding_window", 2048);
        dc.causal           = get_i("dflash.attention.causal", 0) != 0;
        dc.block_size        = get_i("dflash.block_size", 8);
        if (dflash2_block_override_ > 0) dc.block_size = std::clamp(dflash2_block_override_, 2, dc.block_size);
        dc.vocab_size        = get_i("dflash.vocab_size", cfg.vocab_size);
        dc.mask_token_id     = get_i("tokenizer.ggml.mask_token_id", 248077);
        dc.conv_kernel_size  = get_i("dflash.conv_kernel_size", 2);
        dc.conv_group_size   = get_i("dflash.conv_group_size", 16);
        dc.selector_rank     = get_i("dflash.selector_rank", 256);
        dc.selector_top_k    = get_i("dflash.selector_top_k", 16);
        dc.rms_norm_eps      = get_f("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        dc.rope_theta        = get_f("dflash.rope.freq_base", 10000000.0f);
        if (auto it = dflash_gguf.kv_int_arrays.find("dflash.target_layers"); it != dflash_gguf.kv_int_arrays.end() && !it->second.empty()) {
            dc.target_layer_ids.clear();
            for (uint64_t v : it->second) dc.target_layer_ids.push_back(static_cast<int>(v));
        }

        auto df_upload_matrix = [&](const std::string& name) -> PackedWeightMatrix {
            const auto* info = dflash_gguf.find_tensor(name);
            if (!info || info->dims.size() < 2) return {};
            auto rep = repack_gguf_matrix_to_b60(
                dflash_gguf.tensor_data(*info), info->type,
                static_cast<int>(info->dims[1]), static_cast<int>(info->dims[0]), name);
            auto m = rep.upload_to_arena(weights_.weight_arena);
            weights_.total_weight_bytes += m.total_bytes();
            return m;
        };
        auto df_upload_vec_fp16 = [&](const std::string& name, int expected_len, float def_val) -> const half_t* {
            const auto* info = dflash_gguf.find_tensor(name);
            if (!info) return make_ones_vec(weights_.weight_arena, expected_len, def_val);
            int len = static_cast<int>(info->dims[0]);
            auto host_v = load_gguf_vec_as_fp16(dflash_gguf.tensor_data(*info), info->type, len);
            if (len > expected_len) host_v.resize(expected_len);
            half_t* dev = weights_.weight_arena.alloc<half_t>(host_v.size());
            weights_.weight_arena.copy_from_host(dev, host_v.data(), host_v.size() * sizeof(half_t));
            weights_.total_weight_bytes += host_v.size() * sizeof(half_t);
            return dev;
        };
        auto df_upload_vec_fp32 = [&](const std::string& name, size_t expected_elems) -> const float* {
            const auto* info = dflash_gguf.find_tensor(name);
            if (!info) return nullptr;
            size_t total = 1;
            for (uint64_t d : info->dims) total *= static_cast<size_t>(d);
            if (total > expected_elems) total = expected_elems;
            std::vector<float> host_f(total);
            if (info->type == GGMLType::F32) {
                std::memcpy(host_f.data(), dflash_gguf.tensor_data(*info), total * sizeof(float));
            } else if (info->type == GGMLType::BF16) {
                const auto* bp = reinterpret_cast<const uint16_t*>(dflash_gguf.tensor_data(*info));
                for (size_t i = 0; i < total; ++i) host_f[i] = bf16_to_float(bp[i]);
            } else {
                auto host_h = load_gguf_vec_as_fp16(dflash_gguf.tensor_data(*info), info->type, static_cast<int>(total));
                for (size_t i = 0; i < total; ++i) host_f[i] = host_h[i].to_float();
            }
            float* dev = weights_.weight_arena.alloc<float>(total);
            weights_.weight_arena.copy_from_host(dev, host_f.data(), total * sizeof(float));
            weights_.total_weight_bytes += total * sizeof(float);
            return dev;
        };
        auto df_upload_codebook = [&](const std::string& name) -> DFlash2Codebook {
            DFlash2Codebook cb;
            const auto* info = dflash_gguf.find_tensor(name);
            if (!info || info->dims.size() < 2) return cb;
            cb.rank       = static_cast<int>(info->dims[0]);
            cb.vocab_size = static_cast<int>(info->dims[1]);
            const uint8_t* raw = dflash_gguf.tensor_data(*info);
            if (info->type == GGMLType::Q8_0 && (cb.rank % 32 == 0)) {
                cb.is_q8_0   = true;
                cb.row_bytes = static_cast<size_t>(cb.rank / 32) * sizeof(BlockQ8_0);
                size_t total_b = static_cast<size_t>(cb.vocab_size) * cb.row_bytes;
                uint8_t* dev = weights_.weight_arena.alloc<uint8_t>(total_b);
                weights_.weight_arena.copy_from_host(dev, raw, total_b);
                cb.data = dev;
                weights_.total_weight_bytes += total_b;
            } else {
                cb.is_q8_0   = false;
                cb.row_bytes = static_cast<size_t>(cb.rank) * sizeof(half_t);
                size_t total_e = static_cast<size_t>(cb.vocab_size) * cb.rank;
                std::vector<half_t> host_h(total_e);
                if (info->type == GGMLType::BF16) {
                    const auto* bp = reinterpret_cast<const uint16_t*>(raw);
                    for (size_t i = 0; i < total_e; ++i) host_h[i] = half_t::from_float(bf16_to_float(bp[i]));
                } else if (info->type == GGMLType::F16) {
                    std::memcpy(host_h.data(), raw, total_e * sizeof(half_t));
                } else {
                    host_h = load_gguf_vec_as_fp16(raw, info->type, static_cast<int>(total_e));
                }
                half_t* dev = weights_.weight_arena.alloc<half_t>(total_e);
                weights_.weight_arena.copy_from_host(dev, host_h.data(), total_e * sizeof(half_t));
                cb.data = reinterpret_cast<const uint8_t*>(dev);
                weights_.total_weight_bytes += total_e * sizeof(half_t);
            }
            return cb;
        };

        df.fc              = df_upload_matrix("fc.weight");
        df.hidden_norm     = df_upload_vec_fp16("enc.output_norm.weight", dc.hidden_size, 1.0f);
        df.output_norm     = df_upload_vec_fp16("output_norm.weight", dc.hidden_size, 1.0f);
        df.selector_hidden = df_upload_matrix("selector_hidden.weight");
        df.selector_pred   = df_upload_codebook("selector_predecessor.weight");
        df.selector_succ   = df_upload_codebook("selector_successor.weight");

        df.layers.resize(dc.num_layers);
        for (int l = 0; l < dc.num_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& dl = df.layers[l];
            dl.attn_norm      = df_upload_vec_fp16(p + "attn_norm.weight", dc.hidden_size, 1.0f);
            dl.attn_conv_base = df_upload_vec_fp32(p + "attn_conv_base", static_cast<size_t>(4) * dc.hidden_size);
            dl.attn_conv_proj = df_upload_matrix(p + "attn_conv_proj.weight");
            dl.w_q            = df_upload_matrix(p + "attn_q.weight");
            dl.w_k            = df_upload_matrix(p + "attn_k.weight");
            dl.w_v            = df_upload_matrix(p + "attn_v.weight");
            dl.q_norm         = df_upload_vec_fp16(p + "attn_q_norm.weight", dc.head_dim, 1.0f);
            dl.k_norm         = df_upload_vec_fp16(p + "attn_k_norm.weight", dc.head_dim, 1.0f);
            dl.w_o            = df_upload_matrix(p + "attn_output.weight");
            dl.ffn_norm       = df_upload_vec_fp16(p + "ffn_norm.weight", dc.hidden_size, 1.0f);
            dl.ffn_conv_base  = df_upload_vec_fp32(p + "ffn_conv_base", static_cast<size_t>(4) * dc.hidden_size);
            dl.ffn_conv_proj  = df_upload_matrix(p + "ffn_conv_proj.weight");
            const auto* tg = dflash_gguf.find_tensor(p + "ffn_gate.weight");
            const auto* tu = dflash_gguf.find_tensor(p + "ffn_up.weight");
            if (tg && tu) {
                auto rep_gu = repack_gguf_swiglu_to_b60(
                    dflash_gguf.tensor_data(*tg), tg->type,
                    dflash_gguf.tensor_data(*tu), tu->type,
                    static_cast<int>(tg->dims[1]), static_cast<int>(tg->dims[0]));
                dl.w_gate_up_swiglu = rep_gu.upload_to_arena(weights_.weight_arena);
                weights_.total_weight_bytes += dl.w_gate_up_swiglu.total_bytes();
            }
            dl.w_down = df_upload_matrix(p + "ffn_down.weight");
        }

        // Pre-cache target token_embd[mask_token_id] on GPU for zero-sync block init
        // (populated via lookup_embeddings_to_device right after init_scratch_and_kv so all quant types work)
        half_t* mask_dev = weights_.weight_arena.alloc<half_t>(dc.hidden_size);
        df.mask_embd = mask_dev;
        weights_.total_weight_bytes += static_cast<size_t>(dc.hidden_size) * sizeof(half_t);

        df.enabled = (df.fc.data != nullptr && !df.layers.empty() && df.layers[0].w_q.data != nullptr &&
                      df.selector_hidden.data != nullptr && df.selector_pred.data != nullptr);
        const size_t df_mib = (weights_.total_weight_bytes - before_bytes) / (1024 * 1024);
        std::cout << "[carbide] Loaded DFlash2 draft model (" << dc.num_layers << " layers, B=" << dc.block_size
                  << ", D=" << dc.head_dim << ", window=" << dc.sliding_window
                  << ", causal=" << (dc.causal ? 1 : 0) << ", mask_id=" << dc.mask_token_id << ", taps=[";
        for (size_t i = 0; i < dc.target_layer_ids.size(); ++i) {
            std::cout << (i ? "," : "") << dc.target_layer_ids[i];
        }
        std::cout << "], " << df_mib << " MiB VRAM)" << std::endl;
    }

    init_scratch_and_kv();
    apply_dflash2_vocab_view();

    if (weights_.dflash2_head.enabled && weights_.dflash2_head.mask_embd != nullptr) {
        const int32_t mask_id = weights_.dflash2_head.config.mask_token_id;
        lookup_embeddings_to_device(&mask_id, 1, const_cast<half_t*>(weights_.dflash2_head.mask_embd));
        ctx_.sync();
    }

    // Stack A 24 GiB VRAM Guardrail (22.5 GiB hard threshold to prevent silent Xe PCIe paging)
    const size_t total_vram_bytes = weights_.weight_arena.used_bytes() + scratch_arena_.used_bytes();
    const double total_vram_gib   = static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
    constexpr double VRAM_GUARD_GIB = 22.5;
    if (total_vram_gib > VRAM_GUARD_GIB) {
        std::ostringstream msg;
        msg << "[carbide] VRAM GUARD WARNING: Device USM usage " << std::fixed << std::setprecision(2)
            << total_vram_gib << " GiB exceeds " << VRAM_GUARD_GIB
            << " GiB Stack A threshold on 24 GiB Arc Pro B60 (risk of silent PCIe paging).";
        std::cerr << msg.str() << std::endl;
        if (strict_vram) {
            err_out = msg.str();
            return false;
        }
    }
    return true;
}

void QwenEngine::init_scratch_and_kv() {
    const auto& cfg = weights_.config;
    const int chunk  = std::min(cfg.chunked_prefill_size, cfg.max_seq_len);
    const int H      = cfg.hidden_size;
    int qkv_d        = cfg.qkv_dim();
    int q_d          = cfg.num_q_heads * cfg.head_dim;
    const int kv_d   = cfg.num_kv_heads * cfg.head_dim;
    for (const auto& lw : weights_.layers) {
        if (lw.has_fused_qkv && lw.w_qkv.N > qkv_d) qkv_d = lw.w_qkv.N;
        if (!lw.has_fused_qkv && lw.w_q.N > q_d)    q_d   = lw.w_q.N;
    }
    if (weights_.mtp_head.enabled && weights_.mtp_head.has_full_layer) {
        const auto& mlw = weights_.mtp_head.layer;
        if (mlw.has_fused_qkv && mlw.w_qkv.N > qkv_d) qkv_d = mlw.w_qkv.N;
        if (!mlw.has_fused_qkv && mlw.w_q.N > q_d)    q_d   = mlw.w_q.N;
    }
    const int mid_d  = std::max(cfg.intermediate_size, std::max(cfg.moe_intermediate_size, cfg.shared_expert_interm));
    const size_t mlp_mid_elems = std::max(
        static_cast<size_t>(chunk) * mid_d,
        static_cast<size_t>(cfg.num_experts_per_tok + 1) * std::max(1, cfg.moe_intermediate_size));

    const int extra_kv_layers = (weights_.mtp_head.enabled && weights_.mtp_head.has_full_layer) ? 1 : 0;
    mtp_kv_layer_idx_ = extra_kv_layers ? cfg.num_kv_layers() : -1;
    mtp_kv_seq_len_   = 0;

    size_t kv_bytes  = PagedKVCache::required_bytes(cfg, cfg.max_seq_len, extra_kv_layers);
    size_t gdn_bytes = GDNStatePool::required_bytes(cfg);
    const bool any_hc = weights_.has_output_hc ||
                        (!weights_.layers.empty() && weights_.layers[0].has_hc);
    const int hc_dim  = std::max(1, cfg.hc_count) * H;
    const int hc_lr   = std::max(1, cfg.hc_lowrank);
    const int gdn_vd  = std::max(1, cfg.gdn_num_v_heads * cfg.gdn_head_dim);
    const int gdn_vh  = std::max(1, cfg.gdn_num_v_heads);
    const int gdn_ch  = std::max(1, (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim);
    const int max_k_w4a8 = std::max({H, q_d, mid_d, any_hc ? hc_dim : H, 2 * H});

    size_t qwen4_extra_bytes = 0;
    if (any_hc || cfg.arch == QwenArch::QWEN4_HYBRID) {
        const int ple_hist_rows = std::max(1, (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
        const size_t qsa_blk_cap = static_cast<size_t>(std::max(1, (cfg.max_seq_len + 3) / 4));
        const size_t qsa_bytes   = qsa_blk_cap * (128 + sizeof(half_t)) + 512 * sizeof(int32_t) + 4096;
        qwen4_extra_bytes =
            (static_cast<size_t>(chunk) * (3 * hc_dim + hc_lr + std::max(16, cfg.hc_count) + gdn_vd + 3 * gdn_vh + H + H + hc_dim + H)) * sizeof(half_t) +
            (static_cast<size_t>(std::max(chunk, MAX_VERIFY_SPEC)) * static_cast<size_t>(gdn_ch) + static_cast<size_t>(hc_dim) * (2 * ple_hist_rows + 2 * static_cast<size_t>(chunk))) * sizeof(float) +
            qsa_bytes + 65536;
    }

    // Batched MoE sorting & grouped XMX intermediate/pair_out scratch
    size_t moe_batched_bytes = 0;
    const int e_pad = std::max(256, cfg.num_experts + 16);
    const int moe_k_slots = std::max(1, cfg.num_experts_per_tok) + 1;
    if (cfg.num_experts > 0) {
        moe_batched_bytes =
            static_cast<size_t>(3 * e_pad + 1 + chunk * std::max(1, cfg.num_experts_per_tok) + 16) * sizeof(int32_t) +
            static_cast<size_t>(chunk) * moe_k_slots * (std::max(1, cfg.moe_intermediate_size) + H) * sizeof(half_t) +
            32768;
    }

    // Pre-allocated W4A8 int8 activation + scale scratch & fixed-B verification logits/params
    const size_t w4a8_bytes = static_cast<size_t>(chunk) * max_k_w4a8 * sizeof(int8_t) +
                              static_cast<size_t>(chunk) * sizeof(float) + 4096;
    const size_t verify_bytes = static_cast<size_t>(MAX_VERIFY_SPEC) * cfg.vocab_size * sizeof(half_t) +
                                static_cast<size_t>(cfg.vocab_size) * 2 +
                                static_cast<size_t>(chunk) * sizeof(int32_t) +
                                static_cast<size_t>(64) * std::max(1, cfg.hc_count) * 2 * H * sizeof(half_t) +
                                sizeof(VerifyParams) + 4ULL * 1024ULL * 1024ULL;

    size_t dflash_bytes = 0;
    if (weights_.dflash2_head.enabled) {
        const auto& dc = weights_.dflash2_head.config;
        const int num_taps = static_cast<int>(dc.target_layer_ids.size());
        const int B = dc.block_size;
        dflash_bytes = DFlash2SlidingKVCache::required_bytes(dc) +
            (static_cast<size_t>(chunk) * (num_taps * dc.hidden_size + dc.hidden_size + 2 * dc.kv_dim()) +
             static_cast<size_t>(B) * (3 * dc.hidden_size + dc.conv_proj_dim() + dc.q_dim() + dc.intermediate_size + dc.selector_rank)) * sizeof(half_t) +
            static_cast<size_t>(B) * dc.hidden_size * sizeof(float) +
            static_cast<size_t>(dc.hidden_size) * sizeof(half_t) +
            static_cast<size_t>(B) * ((weights_.lm_head.N + 255) / 256) * 16 * (sizeof(float) + sizeof(int32_t)) +
            static_cast<size_t>(B) * dc.selector_top_k * (sizeof(int32_t) + sizeof(float)) +
            64 * 1024;
    }

    const size_t act_bytes =
        static_cast<size_t>(chunk) * sizeof(int32_t) +
        (static_cast<size_t>(chunk) * (2 * H + qkv_d + q_d + 2 * kv_d + q_d + std::max(1, cfg.num_experts) + H) +
         mlp_mid_elems + cfg.vocab_size + 4 * H) * sizeof(half_t) +
        (static_cast<size_t>(chunk) * (std::max(1, cfg.num_experts_per_tok) + 1) + 16) * (sizeof(int32_t) + sizeof(float)) +
        static_cast<size_t>(gdn_vh) * 2 * sizeof(float) +
        qwen4_extra_bytes +
        moe_batched_bytes +
        w4a8_bytes +
        verify_bytes +
        dflash_bytes +
        256 * 1024;

    init_arena(scratch_arena_, kv_bytes + gdn_bytes + act_bytes);
    kv_cache_.init(scratch_arena_, cfg, cfg.max_seq_len, extra_kv_layers);
    gdn_pool_.init(scratch_arena_, cfg);

    for (int i = 0; i < 64; ++i) dflash2_tap_slot_[i] = -1;
    if (weights_.dflash2_head.enabled) {
        const auto& dc = weights_.dflash2_head.config;
        const int num_taps = static_cast<int>(dc.target_layer_ids.size());
        for (int s = 0; s < num_taps; ++s) {
            int lid = dc.target_layer_ids[s];
            if (lid >= 0 && lid < 64) dflash2_tap_slot_[lid] = s;
        }
        const int B = dc.block_size;
        dflash2_kv_.init(scratch_arena_, dc);
        buf_df_taps_        = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * num_taps * dc.hidden_size);
        buf_df_ctx_h_       = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * dc.hidden_size);
        buf_df_x_           = scratch_arena_.alloc<float>(static_cast<size_t>(B) * dc.hidden_size);
        buf_df_anchor_emb_  = scratch_arena_.alloc<half_t>(dc.hidden_size);
        buf_df_x_norm_      = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.hidden_size);
        buf_df_sub_in_      = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.hidden_size);
        buf_df_sub_out_     = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.hidden_size);
        buf_df_conv_proj_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.conv_proj_dim());
        buf_df_q_           = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.q_dim());
        buf_df_k_           = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * dc.kv_dim());
        buf_df_v_           = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * dc.kv_dim());
        buf_df_mlp_mid_     = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.intermediate_size);
        buf_df_sel_h_       = scratch_arena_.alloc<half_t>(static_cast<size_t>(B) * dc.selector_rank);
        buf_df_topk_ids_    = scratch_arena_.alloc<int32_t>(static_cast<size_t>(B) * dc.selector_top_k);
        buf_df_topk_vals_   = scratch_arena_.alloc<float>(static_cast<size_t>(B) * dc.selector_top_k);
        const size_t part_elems = static_cast<size_t>(B) * ((weights_.lm_head.N + 255) / 256) * 16;
        buf_df_part_vals_ = scratch_arena_.alloc<float>(part_elems);
        buf_df_part_idx_  = scratch_arena_.alloc<int32_t>(part_elems);
        buf_df_anchor_id_   = scratch_arena_.alloc<int32_t>(1);
        buf_df_ctx_pos_     = scratch_arena_.alloc<int32_t>(1);
        buf_df_draft_ids_   = scratch_arena_.alloc<int32_t>(B);
        buf_df_draft_confs_ = scratch_arena_.alloc<float>(B);
    }

    buf_token_ids_    = scratch_arena_.alloc<int32_t>(chunk);
    buf_x_            = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
    buf_x_norm_       = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
    buf_qkv_          = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * qkv_d);
    buf_q_tmp_        = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * q_d);
    buf_k_tmp_        = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * kv_d);
    buf_v_tmp_        = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * kv_d);
    buf_attn_out_     = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * q_d);
    buf_mlp_mid_      = scratch_arena_.alloc<half_t>(mlp_mid_elems);
    buf_logits_       = scratch_arena_.alloc<half_t>(cfg.vocab_size);
    const size_t mtp_h_elems = (cfg.hc_count > 1)
        ? (static_cast<size_t>(cfg.hc_count) * H)
        : static_cast<size_t>(H);
    buf_mtp_h_        = scratch_arena_.alloc<half_t>(mtp_h_elems);
    buf_mtp_h_ckpt_   = scratch_arena_.alloc<half_t>(mtp_h_elems);
    buf_mtp_eh_       = scratch_arena_.alloc<half_t>(static_cast<size_t>(64) * ((cfg.hc_count > 1) ? cfg.hc_count : 1) * 2 * H);
    buf_mtp_tmp_      = scratch_arena_.alloc<half_t>(mtp_h_elems);
    buf_mtp_draft_ids_= scratch_arena_.alloc<int32_t>(MAX_VERIFY_SPEC);
    buf_mtp_draft_confs_ = scratch_arena_.alloc<float>(MAX_VERIFY_SPEC);
    buf_mtp_step_pos_ = scratch_arena_.alloc<int32_t>(MAX_VERIFY_SPEC);
    if (cfg.arch == QwenArch::QWEN4_HYBRID) {
        qsa_max_blocks_ = std::max(1, (cfg.max_seq_len + 3) / 4);
        buf_qsa_k_blk_  = scratch_arena_.alloc<int8_t>(static_cast<size_t>(qsa_max_blocks_) * 128);
        buf_qsa_k_sc_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(qsa_max_blocks_));
        buf_qsa_sel_    = scratch_arena_.alloc<int32_t>(512);
    }
    buf_batch_logits_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(MAX_VERIFY_SPEC) * cfg.vocab_size);
    dev_verify_params_ = scratch_arena_.alloc<VerifyParams>(1);
    const size_t argmax_wg_cap = static_cast<size_t>(std::max(256, (cfg.vocab_size + 255) / 256));
    buf_argmax_val_        = scratch_arena_.alloc<float>(static_cast<size_t>(MAX_VERIFY_SPEC) * argmax_wg_cap);
    buf_argmax_idx_        = scratch_arena_.alloc<int32_t>(static_cast<size_t>(MAX_VERIFY_SPEC) * argmax_wg_cap);
    buf_argmax_sum_        = scratch_arena_.alloc<float>(argmax_wg_cap);
    buf_argmax_out_        = scratch_arena_.alloc<int32_t>(1);
    buf_draft_conf_        = scratch_arena_.alloc<float>(1);
    buf_verify_tokens_     = scratch_arena_.alloc<int32_t>(MAX_VERIFY_SPEC);
    buf_seen_tokens_       = scratch_arena_.alloc<uint8_t>(cfg.vocab_size);
    buf_seen_tokens_ckpt_  = scratch_arena_.alloc<uint8_t>(cfg.vocab_size);
    buf_seen_tok_tmp_      = scratch_arena_.alloc<int32_t>(chunk);

    // Pre-allocated W4A8 scratch in StaticArena (zero runtime malloc/free)
    ctx_.w4a8_cap_elems = static_cast<size_t>(chunk) * max_k_w4a8;
    ctx_.w4a8_cap_rows  = chunk;
    ctx_.w4a8_a_i8      = scratch_arena_.alloc<int8_t>(ctx_.w4a8_cap_elems);
    ctx_.w4a8_a_sc      = scratch_arena_.alloc<float>(chunk);

    moe_batched_scratch_ = MoEBatchedScratch{};
    if (cfg.num_experts > 0) {
        buf_moe_r_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * cfg.num_experts);
        buf_moe_tmp_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
        // +16 padding ensures 16-wide ESIMD block_load in moe_bucket_tokens_b60 is always in-bounds
        buf_topk_id_ = scratch_arena_.alloc<int32_t>(static_cast<size_t>(chunk) * cfg.num_experts_per_tok + 16);
        buf_topk_w_  = scratch_arena_.alloc<float>(static_cast<size_t>(chunk) * (cfg.num_experts_per_tok + 1));

        moe_batched_scratch_.expert_counts      = scratch_arena_.alloc<int32_t>(e_pad);
        moe_batched_scratch_.expert_offsets     = scratch_arena_.alloc<int32_t>(e_pad);
        moe_batched_scratch_.active_experts     = scratch_arena_.alloc<int32_t>(e_pad);
        moe_batched_scratch_.num_active_experts = scratch_arena_.alloc<int32_t>(1);
        moe_batched_scratch_.sorted_pair_idx    = scratch_arena_.alloc<int32_t>(
            static_cast<size_t>(chunk) * cfg.num_experts_per_tok + 16);
        moe_batched_scratch_.inter_buf          = scratch_arena_.alloc<half_t>(
            static_cast<size_t>(chunk) * moe_k_slots * std::max(1, cfg.moe_intermediate_size));
        moe_batched_scratch_.pair_out           = scratch_arena_.alloc<half_t>(
            static_cast<size_t>(chunk) * moe_k_slots * H);
    }
    if (cfg.arch == QwenArch::QWEN4_HYBRID && cfg.gdn_num_v_heads > 0) {
        buf_gdn_alpha_ = scratch_arena_.alloc<float>(cfg.gdn_num_v_heads);
        buf_gdn_beta_  = scratch_arena_.alloc<float>(cfg.gdn_num_v_heads);
        std::vector<float> a_init(cfg.gdn_num_v_heads, 0.95f);
        std::vector<float> b_init(cfg.gdn_num_v_heads, 0.10f);
        scratch_arena_.copy_from_host(buf_gdn_alpha_, a_init.data(), a_init.size() * sizeof(float));
        scratch_arena_.copy_from_host(buf_gdn_beta_,  b_init.data(), b_init.size() * sizeof(float));
        buf_gdn_z_    = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * gdn_vd);
        buf_gdn_al_h_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * gdn_vh);
        buf_gdn_be_h_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * 2 * gdn_vh);
        buf_gdn_conv_ = scratch_arena_.alloc<float>(static_cast<size_t>(std::max(chunk, MAX_VERIFY_SPEC)) * gdn_ch);
    }
    if (any_hc || cfg.arch == QwenArch::QWEN4_HYBRID) {
        const int ple_hist_rows = std::max(1, (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
        const int hc_lo_cap = ((hc_lr + cfg.hc_count + 15) / 16) * 16;
        buf_hc_R_      = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * hc_dim);
        buf_hc_xn_     = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * hc_dim);
        buf_hc_lo_     = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * hc_lo_cap);
        buf_hc_gate_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * hc_dim);
        buf_hc_inj_    = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * std::max(16, cfg.hc_count));
        buf_hc_rrms_   = scratch_arena_.alloc<float>(static_cast<size_t>(MAX_VERIFY_SPEC) * std::max(1, cfg.hc_count));
        buf_shexp_out_ = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
        buf_ple_emb_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
        buf_ple_key_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * hc_dim);
        buf_ple_val_   = scratch_arena_.alloc<half_t>(static_cast<size_t>(chunk) * H);
        buf_ple_hist_      = scratch_arena_.alloc<float>(static_cast<size_t>(hc_dim) * ple_hist_rows);
        buf_ple_hist_ckpt_ = scratch_arena_.alloc<float>(static_cast<size_t>(hc_dim) * ple_hist_rows);
        buf_ple_tmp_       = scratch_arena_.alloc<float>(static_cast<size_t>(chunk) * hc_dim * 2);
    }
    host_embd_buf_.resize(static_cast<size_t>(chunk) * H);
    host_ple_emb_.resize(static_cast<size_t>(chunk) * H);
    host_ple_row_.resize(std::max(1, cfg.ple_head_dim));
    if (ple_table_data_ != nullptr && cfg.ple_head_dim == 128) {
        // 1M direct-mapped slots x 264 B = ~264 MiB host RAM cache for hot PLE n-grams
        ple_row_cache_.assign(1048576, PLECacheEntry{});
    }
    ple_prefetch_count_ = 0;
    first_ple_layer_ = -1;
    for (int l = 0; l < static_cast<int>(weights_.layers.size()); ++l) {
        if (weights_.layers[l].has_ple) { first_ple_layer_ = l; break; }
    }
    decode_graph_.reset();
    for (auto& vg : verify_graphs_) vg.reset();
    for (auto& pg : verify_pre_ple_graphs_) pg.reset();
    mtp_draft_graph_.reset();
    for (auto& dg : mtp_draft_k_graphs_) dg.reset();
    dflash2_draft_graph_.reset();
    dflash2_draft_graph_tried_ = false;
    dflash2_draft_graph_ok_    = false;
    decode_graph_tried_    = false;
    decode_graph_ok_       = false;
    decode_graph_mode_     = 0;
    verify_graph_tried_.fill(false);
    verify_graph_ok_.fill(false);
    verify_graph_argmax_.fill(false);
    verify_graph_any_ok_   = false;
    mtp_draft_graph_tried_ = false;
    mtp_draft_graph_ok_    = false;
    mtp_draft_k_graph_tried_.fill(false);
    mtp_draft_k_graph_ok_.fill(false);
    // Seed empirical B60 per-M verify latency priors (updated via EMA during steady-state replays)
    verify_cost_ema_ms_ = {0.0, 12.5, 14.0, 15.2, 16.3, 17.6, 19.0, 20.5, 22.0};
    draft_cost_ema_ms_  = 0.0;
    clear_prefix_cache();
}

void QwenEngine::clear_prefix_cache() {
    cached_prompt_tokens_.clear();
    cached_prompt_logits_.clear();
    has_prefix_checkpoint_ = false;
    cached_ple_prev_[0] = -1;
    cached_ple_prev_[1] = -1;
}

void QwenEngine::reset_state() {
    kv_cache_.reset();
    gdn_pool_.reset(scratch_arena_);
    dflash2_kv_.reset();
    mtp_kv_seq_len_ = 0;
    if (buf_seen_tokens_) {
        scratch_arena_.zero_async(buf_seen_tokens_, static_cast<size_t>(weights_.config.vocab_size));
    }
    ple_prev_tokens_[0] = -1;
    ple_prev_tokens_[1] = -1;
    if (buf_ple_hist_) {
        const auto& cfg = weights_.config;
        const size_t n = static_cast<size_t>(std::max(1, cfg.hc_count)) * cfg.hidden_size *
                         std::max(1, (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
        scratch_arena_.zero(buf_ple_hist_, n * sizeof(float));
    }
}

void QwenEngine::lookup_embeddings_to_device(const int32_t* tokens, int M, half_t* dst_device) {
    if (!weights_.token_embd_on_host) {
        scratch_arena_.copy_from_host_async(buf_token_ids_, tokens, static_cast<size_t>(M) * sizeof(int32_t));
        kernels::embedding_lookup(ctx_, weights_.token_embd, buf_token_ids_, M, dst_device);
        return;
    }

    const auto& embd = weights_.token_embd;
    const int H      = embd.orig_K;
    const int K      = embd.K;
    const int G      = embd.group_size;
    if (host_embd_buf_.size() < static_cast<size_t>(M) * H) {
        host_embd_buf_.resize(static_cast<size_t>(M) * H);
    }

    for (int m = 0; m < M; ++m) {
        int tok = std::clamp(tokens[m], 0, embd.orig_N - 1);
        half_t* dst = host_embd_buf_.data() + static_cast<size_t>(m) * H;
        if (embd.format == QuantFormat::F16) {
            const auto* src = reinterpret_cast<const half_t*>(embd.data) + static_cast<size_t>(tok) * H;
            std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(half_t));
        } else if (embd.format == QuantFormat::Q8_0_B60_VNNI2) {
            const int nt = tok / 16, lane = tok % 16;
            const int k_tiles = K / 16, g_tiles = K / 32;
            const auto* d_i8 = reinterpret_cast<const int8_t*>(embd.data);
            for (int k = 0; k < H; ++k) {
                int kt = k / 16, k_in = k % 16, g = k / 32;
                float sc = embd.scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                int8_t w = d_i8[(static_cast<size_t>(nt) * k_tiles + kt) * 256 + k_in * 16 + lane];
                dst[k] = half_t::from_float(static_cast<float>(w) * sc);
            }
        } else if (embd.format == QuantFormat::Q6_K_B60_VNNI2) {
            const int nt = tok / 16, lane = tok % 16;
            const int k_tiles = K / 16;
            for (int k = 0; k < H; ++k) {
                int kt = k / 16, k_in = k % 16;
                float sc = embd.scales[(static_cast<size_t>(nt) * k_tiles + kt) * 16 + lane].to_float();
                uint8_t lo = embd.data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + (k_in / 2) * 16 + lane];
                uint8_t hi = embd.data_hi[(static_cast<size_t>(nt) * k_tiles + kt) * 64 + (k_in / 4) * 16 + lane];
                uint8_t l4 = (k_in & 1) ? (lo >> 4) : (lo & 0x0F);
                uint8_t h2 = (hi >> (2 * (k_in & 3))) & 0x03;
                int w = static_cast<int>(l4 | (h2 << 4)) - 32;
                dst[k] = half_t::from_float(static_cast<float>(w) * sc);
            }
        } else {
            const int nt = tok / 16, lane = tok % 16;
            const int k_tiles = K / 16, g_tiles = K / G;
            const int sb_tiles = K / 256;
            const bool compact_meta = (embd.data_hi != nullptr && G == 32);
            for (int k = 0; k < H; ++k) {
                int kt = k / 16, k_in = k % 16, g = k / G;
                float sc, szp;
                if (compact_meta) {
                    int sb = g >> 3;
                    float d    = embd.scales[(static_cast<size_t>(nt) * sb_tiles + sb) * 16 + lane].to_float();
                    float dmin = embd.szps[(static_cast<size_t>(nt) * sb_tiles + sb) * 16 + lane].to_float();
                    const uint8_t* mp = embd.data_hi + (static_cast<size_t>(nt) * g_tiles + g) * 32;
                    sc  = d    * static_cast<float>(mp[lane]);
                    szp = dmin * static_cast<float>(mp[16 + lane]);
                } else {
                    sc  = embd.scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                    szp = embd.szps[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                }
                uint8_t b = embd.data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + (k_in / 2) * 16 + lane];
                uint8_t w = (k_in & 1) ? (b >> 4) : (b & 0x0F);
                dst[k] = half_t::from_float(static_cast<float>(w) * sc + szp);
            }
        }
    }
    scratch_arena_.copy_from_host_async(dst_device, host_embd_buf_.data(), static_cast<size_t>(M) * H * sizeof(half_t));
}

void QwenEngine::compute_ple_row_into(int32_t tok, int32_t prev0, int32_t prev1, half_t* dst_m) {
    const auto& cfg = weights_.config;
    const int ngram_n   = cfg.ple_ngram_size;       // 3
    const int h_per_ng  = cfg.ple_heads_per_ngram;  // 8
    const int h_dim     = cfg.ple_head_dim;         // 128
    const size_t row_bytes = (ple_table_type_ == GGMLType::IQ4_NL)
        ? (static_cast<size_t>(h_dim / 32) * sizeof(BlockIQ4NL))
        : (static_cast<size_t>(h_dim) * 2);

    int64_t ctx[4] = {0, 0, 0, 0};
    ctx[0] = tok;
    int32_t hist[2] = {prev0, prev1};
    bool cut = false;
    for (int s = 1; s < ngram_n; ++s) {
        int32_t t = cut ? -1 : hist[2 - s];
        cut = cut || (t < 0) || (t == cfg.ple_eos_token_id);
        ctx[s] = cut ? cfg.ple_eos_token_id : t;
    }

    float local_row[256];
    const bool use_cache = (ple_table_type_ == GGMLType::IQ4_NL && h_dim == 128 && !ple_row_cache_.empty());
    const size_t cache_mask = ple_row_cache_.size() - 1;

    for (int n = 2; n <= ngram_n; ++n) {
        uint64_t mixed = 0;
        for (int k = 0; k < n; ++k) {
            mixed ^= static_cast<uint64_t>(ctx[k]) * cfg.ple_multipliers[k];
        }
        int base = (n - 2) * h_per_ng;
        for (int g = 0; g < h_per_ng; ++g) {
            int h = base + g;
            uint64_t row_idx = (mixed % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h];
            if (row_idx >= ple_table_rows_) row_idx = 0;

            if (use_cache) {
                const size_t slot_idx = static_cast<size_t>((row_idx * 2654435761ULL) >> 17) & cache_mask;
                auto& stripe_lk = ple_cache_locks_[slot_idx & (PLE_CACHE_STRIPES - 1)];
                auto& entry = ple_row_cache_[slot_idx];
                {
                    std::lock_guard<std::mutex> g_lk(stripe_lk);
                    if (entry.row_idx == row_idx) {
                        std::memcpy(dst_m + h * h_dim, entry.vals, static_cast<size_t>(h_dim) * sizeof(half_t));
                        continue;
                    }
                }
                const uint8_t* row_ptr = ple_table_data_ + row_idx * row_bytes;
                dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(row_ptr), local_row, h_dim);
                half_t tmp_h[128];
                for (int d = 0; d < h_dim; ++d) {
                    tmp_h[d] = half_t::from_float(local_row[d]);
                    dst_m[h * h_dim + d] = tmp_h[d];
                }
                {
                    std::lock_guard<std::mutex> g_lk(stripe_lk);
                    std::memcpy(entry.vals, tmp_h, static_cast<size_t>(h_dim) * sizeof(half_t));
                    entry.row_idx = row_idx;
                }
            } else {
                const uint8_t* row_ptr = ple_table_data_ + row_idx * row_bytes;
                if (ple_table_type_ == GGMLType::IQ4_NL) {
                    dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(row_ptr), local_row, h_dim);
                    for (int d = 0; d < h_dim; ++d) dst_m[h * h_dim + d] = half_t::from_float(local_row[d]);
                } else {
                    auto v = load_gguf_vec_as_fp16(row_ptr, ple_table_type_, h_dim);
                    std::memcpy(dst_m + h * h_dim, v.data(), static_cast<size_t>(h_dim) * sizeof(half_t));
                }
            }
        }
    }
}

void QwenEngine::start_ple_prefetch_slot(int slot, int32_t tok, int32_t prev0, int32_t prev1) {
    if (!ple_table_data_ || !buf_ple_emb_ || slot < 0 || slot >= MAX_VERIFY_SPEC) return;
    const auto& cfg = weights_.config;
    const int H = cfg.hidden_size;
    half_t* ple_base = ple_host_ptr(static_cast<size_t>(MAX_VERIFY_SPEC) * H);
    if (!ple_pool_started_) start_ple_worker();
    ple_prefetch_toks_[slot] = tok;
    half_t* dst = ple_base + static_cast<size_t>(slot) * H;
    {
        std::unique_lock<std::mutex> lk(ple_mu_);
        ple_cv_done_.wait(lk, [this]() { return ple_jobs_queued_ < PLE_QUEUE_CAP; });
        ple_jobs_[ple_jobs_tail_] = PLEJob{tok, prev0, prev1, dst};
        ple_jobs_tail_ = (ple_jobs_tail_ + 1) % PLE_QUEUE_CAP;
        ++ple_jobs_queued_;
        ++ple_jobs_inflight_;
    }
    ple_cv_in_.notify_one();
    if (slot + 1 > ple_prefetch_count_) ple_prefetch_count_ = slot + 1;
}

void QwenEngine::prepare_ple_embeddings(const int32_t* tokens, int M) {
    if (!ple_table_data_ || !buf_ple_emb_) return;
    const auto& cfg = weights_.config;
    const int ngram_n   = cfg.ple_ngram_size;       // 3
    const int h_per_ng  = cfg.ple_heads_per_ngram;  // 8
    const int n_heads   = (ngram_n - 1) * h_per_ng; // 16
    const int H         = cfg.hidden_size;          // 2048
    if (static_cast<int>(cfg.ple_multipliers.size()) < ngram_n ||
        static_cast<int>(cfg.ple_head_vocab_sizes.size()) < n_heads ||
        static_cast<int>(cfg.ple_head_offsets.size()) < n_heads) {
        return;
    }

    half_t* ple_base = ple_host_ptr(static_cast<size_t>(std::max(M, MAX_VERIFY_SPEC)) * H);

    // Check if async PLE prefetch slots from MTP drafting match tokens[0..M-1]
    bool prefetch_hit = (ple_prefetch_count_ == M && M <= MAX_VERIFY_SPEC);
    if (prefetch_hit) {
        for (int m = 0; m < M; ++m) {
            if (ple_prefetch_toks_[m] != tokens[m]) { prefetch_hit = false; break; }
        }
    }
    if (prefetch_hit) {
        drain_ple_worker();
        for (int m = 0; m < M; ++m) {
            ple_prev_tokens_[0] = ple_prev_tokens_[1];
            ple_prev_tokens_[1] = tokens[m];
        }
        ple_prefetch_count_ = 0;
        scratch_arena_.copy_from_host_async(buf_ple_emb_, ple_base, static_cast<size_t>(M) * H * sizeof(half_t));
        return;
    }
    // Drain any unused prefetch jobs before overwriting ple_base
    drain_ple_worker();
    ple_prefetch_count_ = 0;

    if (M == 1) {
        compute_ple_row_into(tokens[0], ple_prev_tokens_[0], ple_prev_tokens_[1], ple_base);
        ple_prev_tokens_[0] = ple_prev_tokens_[1];
        ple_prev_tokens_[1] = tokens[0];
    } else {
        if (!ple_pool_started_) start_ple_worker();
        std::vector<PLEJob> batch_jobs(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            batch_jobs[m] = PLEJob{tokens[m], ple_prev_tokens_[0], ple_prev_tokens_[1],
                                   ple_base + static_cast<size_t>(m) * H};
            ple_prev_tokens_[0] = ple_prev_tokens_[1];
            ple_prev_tokens_[1] = tokens[m];
        }
#if defined(__linux__)
        // Issue upfront MADV_WILLNEED across cache-missed PLE pages to turn serial QD=1 faults into parallel readahead
        if (M >= 2 && ple_table_type_ == GGMLType::IQ4_NL && cfg.ple_head_dim == 128) {
            const size_t row_bytes = static_cast<size_t>(cfg.ple_head_dim / 32) * sizeof(BlockIQ4NL);
            const size_t cache_mask = ple_row_cache_.empty() ? 0 : (ple_row_cache_.size() - 1);
            for (int m = 0; m < M; ++m) {
                int64_t ctx_w[4] = {batch_jobs[m].tok, 0, 0, 0};
                int32_t hist[2]  = {batch_jobs[m].prev0, batch_jobs[m].prev1};
                bool cut = false;
                for (int s = 1; s < ngram_n; ++s) {
                    int32_t t = cut ? -1 : hist[2 - s];
                    cut = cut || (t < 0) || (t == cfg.ple_eos_token_id);
                    ctx_w[s] = cut ? cfg.ple_eos_token_id : t;
                }
                for (int n = 2; n <= ngram_n; ++n) {
                    uint64_t mixed = 0;
                    for (int k = 0; k < n; ++k) mixed ^= static_cast<uint64_t>(ctx_w[k]) * cfg.ple_multipliers[k];
                    int base = (n - 2) * h_per_ng;
                    for (int g = 0; g < h_per_ng; ++g) {
                        int h = base + g;
                        uint64_t ridx = (mixed % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h];
                        if (ridx >= ple_table_rows_) ridx = 0;
                        if (cache_mask > 0 && ple_row_cache_[static_cast<size_t>((ridx * 2654435761ULL) >> 17) & cache_mask].row_idx == ridx) {
                            continue;
                        }
                        uintptr_t addr = reinterpret_cast<uintptr_t>(ple_table_data_ + ridx * row_bytes);
                        uintptr_t page = addr & ~static_cast<uintptr_t>(4095);
                        ::madvise(reinterpret_cast<void*>(page), 4096, MADV_WILLNEED);
                    }
                }
            }
        }
#endif
        for (int m = 0; m < M; ++m) {
            std::unique_lock<std::mutex> lk(ple_mu_);
            ple_cv_done_.wait(lk, [this]() { return ple_jobs_queued_ < PLE_QUEUE_CAP; });
            ple_jobs_[ple_jobs_tail_] = batch_jobs[m];
            ple_jobs_tail_ = (ple_jobs_tail_ + 1) % PLE_QUEUE_CAP;
            ++ple_jobs_queued_;
            ++ple_jobs_inflight_;
        }
        ple_cv_in_.notify_all();
        drain_ple_worker();
    }
    scratch_arena_.copy_from_host_async(buf_ple_emb_, ple_base, static_cast<size_t>(M) * H * sizeof(half_t));
}

namespace {

struct ScopedDiagOp {
    bool               active;
    const ExecContext& ctx;
    DiagnoseReport&    rep;
    DiagPhase          phase;
    DiagOp             op;
    std::chrono::steady_clock::time_point t0;

    ScopedDiagOp(bool en, const ExecContext& c, DiagnoseReport& r, DiagPhase p, DiagOp o)
        : active(en), ctx(c), rep(r), phase(p), op(o) {
        if (active) {
            ctx.sync();
            t0 = std::chrono::steady_clock::now();
        }
    }
    ~ScopedDiagOp() {
        if (active) {
            ctx.sync();
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            rep.record_op(phase, op, ms);
        }
    }
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

} // namespace

void QwenEngine::run_layer_weights(
    const TransformerLayerWeights& lw, int gdn_idx, int kv_layer_idx,
    int start_pos, int M, const int32_t* dev_start_pos,
    const uint32_t* gdn_src_slots, const uint32_t* gdn_dst_slots) {
    const auto& cfg = weights_.config;
    const int H      = cfg.hidden_size;
    const int q_dim  = cfg.num_q_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int qkv_d  = cfg.qkv_dim();
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);

    // 0. Qwen4 Per-Layer N-Gram Embedding (PLE) residual injection at start of blk.1
    if (lw.has_ple && lw.has_hc && ple_table_data_ != nullptr) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::PLE_POSTOPS);
        kernels::linear_forward(ctx_, buf_ple_emb_, lw.ple_key,   nullptr, buf_ple_key_, M);
        kernels::linear_forward(ctx_, buf_ple_emb_, lw.ple_value, nullptr, buf_ple_val_, M);
        kernels::qwen4_ple_postops(
            ctx_, buf_hc_R_, buf_ple_key_, buf_ple_val_,
            lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv, lw.ple_conv1d,
            buf_ple_hist_, buf_ple_tmp_,
            M, H, cfg.hc_count, cfg.ple_conv_kernel, cfg.ple_ngram_size, cfg.rms_norm_eps);
    }

    // 1. Pre-Attention RMSNorm (or Qwen4 4-branch Hyper-Connection Read — fused silu+up+mix)
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::HC_PRE_ATTN);
        if (lw.has_hc) {
            if (!lw.hc_attn_inject.data) {
                kernels::qwen4_hc_pre_mix(
                    ctx_, buf_hc_R_, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                    buf_hc_xn_, buf_hc_rrms_, buf_hc_lo_, buf_x_norm_, buf_hc_gate_,
                    M, H, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps);
            } else {
                kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, lw.hc_attn_norm, buf_hc_xn_, M, H, cfg.hc_count, cfg.rms_norm_eps);
                kernels::linear_forward(ctx_, buf_hc_xn_, lw.hc_attn_down, nullptr, buf_hc_lo_, M);
                kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, lw.hc_attn_up, buf_x_norm_, buf_hc_gate_, M, H, cfg.hc_count, cfg.hc_lowrank, lw.hc_attn_down.N);
                kernels::linear_forward(ctx_, buf_hc_xn_, lw.hc_attn_inject, nullptr, buf_hc_inj_, M);
            }
        } else {
            kernels::fused_rmsnorm(
                ctx_, buf_x_, lw.input_layernorm, buf_x_norm_, nullptr, nullptr,
                M, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
        }
    }

    // 2. QKV Linear Projection (supports standard GQA, Qwen4 GDN, and Qwen4 gated-Q QSA)
    const bool is_qsa_gated = (!lw.has_fused_qkv && lw.w_q.N == 2 * q_dim);
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::QKV_PROJ);
        if (lw.has_fused_qkv) {
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_qkv, nullptr, buf_qkv_, M);
        } else if (is_qsa_gated) {
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_q, nullptr, buf_q_tmp_, M);
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_k, nullptr, buf_k_tmp_, M);
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_v, nullptr, buf_v_tmp_, M);
            kernels::qwen4_qsa_unpack_qkv(ctx_, buf_q_tmp_, buf_k_tmp_, buf_v_tmp_, buf_qkv_, M, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim);
        } else if (M == 1 && lw.w_q.N == q_dim) {
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_q, nullptr, buf_qkv_,                  1);
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_k, nullptr, buf_qkv_ + q_dim,          1);
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_v, nullptr, buf_qkv_ + q_dim + kv_dim, 1);
        } else {
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_q, nullptr, buf_q_tmp_, M);
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_k, nullptr, buf_k_tmp_, M);
            kernels::linear_forward(ctx_, buf_x_norm_, lw.w_v, nullptr, buf_v_tmp_, M);
            kernels::pack_qkv_rows(ctx_, buf_q_tmp_, buf_k_tmp_, buf_v_tmp_, buf_qkv_, M, q_dim, kv_dim);
        }
    }

    // 3 & 4. Attention or Qwen4 Gated DeltaNet (GDN)
    if (lw.type == LayerType::GATED_DELTANET) {
        const bool use_spec_slots = (gdn_src_slots != nullptr && gdn_dst_slots != nullptr);
        float* state_ptr = use_spec_slots
            ? gdn_pool_.layer_state_base(gdn_idx)
            : gdn_pool_.layer_state(gdn_idx, gdn_pool_.committed_slot);
        float* conv_ptr = use_spec_slots
            ? gdn_pool_.layer_conv_state_base(gdn_idx)
            : gdn_pool_.layer_conv_state(gdn_idx, gdn_pool_.committed_slot);

        const int gdn_qkv_n = 2 * cfg.gdn_num_k_heads * cfg.gdn_head_dim + cfg.gdn_num_v_heads * cfg.gdn_head_dim;
        const int gdn_v_n   = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
        const bool fused_qkv_gate = (lw.w_gdn_gate.data == nullptr && lw.has_fused_qkv && lw.w_qkv.N >= gdn_qkv_n + gdn_v_n);

        const bool has_fused_ba = (lw.w_ssm_beta_alpha.data != nullptr);
        if (lw.ssm_conv1d != nullptr && lw.ssm_a != nullptr && lw.ssm_dt_bias != nullptr &&
            lw.ssm_norm != nullptr && (lw.w_gdn_gate.data != nullptr || fused_qkv_gate) &&
            (has_fused_ba || (lw.w_ssm_alpha.data != nullptr && lw.w_ssm_beta.data != nullptr))) {
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::GDN_PROJ);
                if (!fused_qkv_gate) {
                    kernels::linear_forward(ctx_, buf_x_norm_, lw.w_gdn_gate, nullptr, buf_gdn_z_, M);
                }
                if (has_fused_ba) {
                    kernels::linear_forward(ctx_, buf_x_norm_, lw.w_ssm_beta_alpha, nullptr, buf_gdn_be_h_, M);
                } else {
                    kernels::linear_forward(ctx_, buf_x_norm_, lw.w_ssm_alpha, nullptr, buf_gdn_al_h_, M);
                    kernels::linear_forward(ctx_, buf_x_norm_, lw.w_ssm_beta,  nullptr, buf_gdn_be_h_, M);
                }
            }
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::GDN_RECURRENCE);
                const half_t* z_ptr  = fused_qkv_gate ? (buf_qkv_ + gdn_qkv_n) : buf_gdn_z_;
                const int qkv_stride = fused_qkv_gate ? lw.w_qkv.N : gdn_qkv_n;
                const int z_stride   = fused_qkv_gate ? lw.w_qkv.N : gdn_v_n;
                const half_t* al_ptr = has_fused_ba ? (buf_gdn_be_h_ + cfg.gdn_num_v_heads) : buf_gdn_al_h_;
                const half_t* be_ptr = buf_gdn_be_h_;
                const int ab_stride  = has_fused_ba ? lw.w_ssm_beta_alpha.N : cfg.gdn_num_v_heads;
                const bool pass_specla = use_spec_slots && gdn_pool_.use_specla && dev_verify_params_ != nullptr;
                kernels::qwen4_gdn_step_full(
                    ctx_, buf_qkv_, z_ptr, al_ptr, be_ptr,
                    lw.ssm_conv1d, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm,
                    conv_ptr, buf_gdn_conv_, state_ptr, buf_attn_out_,
                    M, cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_head_dim, cfg.gdn_conv_kernel, cfg.rms_norm_eps,
                    use_spec_slots ? gdn_src_slots : nullptr,
                    use_spec_slots ? gdn_dst_slots : nullptr,
                    gdn_pool_.state_slot_stride(),
                    gdn_pool_.conv_slot_stride(),
                    qkv_stride, z_stride,
                    pass_specla ? gdn_pool_.layer_specla_k(gdn_idx) : nullptr,
                    pass_specla ? gdn_pool_.layer_specla_delta(gdn_idx) : nullptr,
                    pass_specla ? gdn_pool_.layer_specla_dec(gdn_idx) : nullptr,
                    pass_specla ? &dev_verify_params_->gdn_commit_count : nullptr,
                    pass_specla ? &dev_verify_params_->gdn_specla_bank : nullptr,
                    pass_specla ? gdn_pool_.specla_k_bank_stride() : 0,
                    ab_stride);
            }
        } else {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::GDN_RECURRENCE);
            int gdn_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
            if (gdn_dim < q_dim) {
                scratch_arena_.zero_async(buf_attn_out_, static_cast<size_t>(M) * q_dim * sizeof(half_t));
            }
            if (M == 1 && !use_spec_slots) {
                kernels::qwen4_gdn_decode_step(
                    ctx_, buf_qkv_, buf_qkv_, buf_qkv_,
                    buf_gdn_alpha_, buf_gdn_beta_, buf_qkv_,
                    state_ptr, buf_attn_out_,
                    cfg.gdn_num_v_heads, cfg.gdn_head_dim);
            } else {
                int gdn_in_stride = lw.has_fused_qkv ? lw.w_qkv.N : qkv_d;
                kernels::qwen4_gdn_prefill_chunk(
                    ctx_, buf_qkv_, gdn_in_stride,
                    buf_gdn_alpha_, buf_gdn_beta_,
                    state_ptr, buf_attn_out_, q_dim,
                    M, cfg.gdn_num_v_heads, cfg.gdn_head_dim,
                    use_spec_slots ? gdn_src_slots : nullptr,
                    use_spec_slots ? gdn_dst_slots : nullptr,
                    gdn_pool_.state_slot_stride());
            }
        }
    } else {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::QSA_ATTN);
        kernels::fused_qknorm_rope_kv_write(
            ctx_, buf_qkv_, lw.q_norm, lw.k_norm, kv_cache_, kv_layer_idx, start_pos, M, cfg, dev_start_pos);

        // Read strided Q directly from buf_qkv_ (q_row_stride = qkv_d) with ZERO copy!
        // For Qwen4 QSA layers past seq_len > 2560, select top-512 4-token blocks via qwen4_qsa_indexer_topk
        // to cap attention KV bandwidth at O(1) (~2048 tokens) regardless of context length.
        const int total_kv_cur = start_pos + M;
        const int num_qsa_blocks = (total_kv_cur + 3) / 4;
        if (lw.type == LayerType::QWEN_SPARSE_ATTN && M == 1 && !dev_start_pos &&
            total_kv_cur > 2560 && buf_qsa_sel_ != nullptr && num_qsa_blocks <= qsa_max_blocks_) {
            constexpr int QSA_TOP_K_BLOCKS = 512;
            kernels::qwen4_qsa_build_block_summaries(
                ctx_, kv_cache_, kv_layer_idx, num_qsa_blocks, 4, cfg, buf_qsa_k_blk_, buf_qsa_k_sc_);
            kernels::qwen4_qsa_indexer_topk(
                ctx_, buf_qkv_, buf_qsa_k_blk_, buf_qsa_k_sc_,
                num_qsa_blocks, QSA_TOP_K_BLOCKS, buf_qsa_sel_);
            kernels::gqa_attention_forward(
                ctx_, buf_qkv_, kv_cache_, kv_layer_idx, start_pos, M, buf_attn_out_, cfg,
                qkv_d, dev_start_pos, buf_qsa_sel_, QSA_TOP_K_BLOCKS, 4);
        } else {
            kernels::gqa_attention_forward(
                ctx_, buf_qkv_, kv_cache_, kv_layer_idx, start_pos, M, buf_attn_out_, cfg, qkv_d, dev_start_pos);
        }

        if (is_qsa_gated) {
            kernels::qwen4_qsa_apply_gate(ctx_, buf_attn_out_, buf_q_tmp_, M, cfg.num_q_heads, cfg.head_dim);
        }
    }

    // 5. O_proj + Residual Add (or Fused Qwen4 Hyper-Connection Write)
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::O_PROJ_HC_WRITE);
        if (lw.has_hc) {
            const half_t* inj_ptr = lw.hc_attn_inject.data ? buf_hc_inj_ : (buf_hc_lo_ + cfg.hc_lowrank);
            const int inj_stride  = lw.hc_attn_inject.data ? lw.hc_attn_inject.N : lw.hc_attn_down.N;
            kernels::linear_hc_write_forward(ctx_, buf_attn_out_, lw.w_o, buf_x_, buf_hc_R_, inj_ptr, M, H, cfg.hc_count, inj_stride);
        } else {
            kernels::linear_forward(ctx_, buf_attn_out_, lw.w_o, buf_x_, buf_x_, M);
        }
    }

    // 6. Post-Attention RMSNorm (or Qwen4 Hyper-Connection Read for FFN — zero host sync!)
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::HC_PRE_FFN);
        if (lw.has_hc) {
            if (!lw.hc_ffn_inject.data) {
                kernels::qwen4_hc_pre_mix(
                    ctx_, buf_hc_R_, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                    buf_hc_xn_, buf_hc_rrms_, buf_hc_lo_, buf_x_norm_, buf_hc_gate_,
                    M, H, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps);
            } else {
                kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, lw.hc_ffn_norm, buf_hc_xn_, M, H, cfg.hc_count, cfg.rms_norm_eps);
                kernels::linear_forward(ctx_, buf_hc_xn_, lw.hc_ffn_down, nullptr, buf_hc_lo_, M);
                kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, lw.hc_ffn_up, buf_x_norm_, buf_hc_gate_, M, H, cfg.hc_count, cfg.hc_lowrank, lw.hc_ffn_down.N);
                kernels::linear_forward(ctx_, buf_hc_xn_, lw.hc_ffn_inject, nullptr, buf_hc_inj_, M);
            }
        } else {
            kernels::fused_rmsnorm(
                ctx_, buf_x_, lw.post_attn_layernorm, buf_x_norm_, nullptr, nullptr,
                M, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
        }
    }

    // 7. FFN / MoE Block
    bool fused_ffn_hc_write = false;
    if (cfg.num_experts > 0 && !lw.experts_gate_up.empty()) {
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MOE_ROUTER);
            kernels::moe_router_gemv_topk(
                ctx_, buf_x_norm_, lw.w_router, buf_moe_r_,
                buf_topk_id_, buf_topk_w_, M, cfg.num_experts, cfg.num_experts_per_tok, true,
                lw.moe_table.shared_gated ? lw.shared_gate_inp : nullptr, H);
        }

        const bool extra_shared = (cfg.has_shared_expert && !lw.moe_table.shared_bundled && lw.shared_gate_up.data != nullptr);
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MOE_EXPERTS);
            if (M == 1) {
                // Zero-sync Grouped MoE Decode (bundles all 8 routed + 1 gated shared expert into 2 launches!)
                kernels::moe_grouped_decode_forward(
                    ctx_, buf_x_norm_, lw.moe_table,
                    buf_topk_id_, buf_topk_w_,
                    buf_mlp_mid_, buf_x_,
                    cfg.num_experts, cfg.num_experts_per_tok,
                    H, cfg.moe_intermediate_size,
                    !lw.has_hc);
            } else {
                const bool fuse_hc = (lw.has_hc && !extra_shared);
                const half_t* inj_ptr = lw.hc_ffn_inject.data ? buf_hc_inj_ : (buf_hc_lo_ + cfg.hc_lowrank);
                const int inj_stride  = lw.hc_ffn_inject.data ? lw.hc_ffn_inject.N : lw.hc_ffn_down.N;
                // Expert-Grouped Batched MoE (SLM bucket sort + XMX DPAS SwiGLU/Down + fused HC reduce!)
                kernels::moe_grouped_batched_forward(
                    ctx_, buf_x_norm_, lw.moe_table,
                    buf_topk_id_, buf_topk_w_,
                    moe_batched_scratch_, buf_x_,
                    M, cfg.num_experts, cfg.num_experts_per_tok,
                    H, cfg.moe_intermediate_size,
                    !lw.has_hc,
                    fuse_hc ? buf_hc_R_ : nullptr,
                    fuse_hc ? inj_ptr   : nullptr,
                    fuse_hc ? cfg.hc_count : 0,
                    fuse_hc ? inj_stride   : 0,
                    fuse_hc ? df_epilogue_tap_dst_ : nullptr,
                    static_cast<int>(weights_.dflash2_head.config.target_layer_ids.size()) * H);
                fused_ffn_hc_write = fuse_hc;
                if (fuse_hc && df_epilogue_tap_dst_ != nullptr) df_tap_done_ = true;
            }
        }

        if (extra_shared) {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MOE_SHARED_EXTRA);
            kernels::fused_swiglu_forward(ctx_, buf_x_norm_, lw.shared_gate_up, buf_mlp_mid_, M);
            if (lw.shared_gate_inp != nullptr) {
                kernels::linear_forward(ctx_, buf_mlp_mid_, lw.shared_down, nullptr, buf_shexp_out_, M);
                kernels::qwen4_shared_expert_gate_add(ctx_, buf_x_norm_, lw.shared_gate_inp, buf_shexp_out_, buf_x_, M, H);
            } else {
                kernels::linear_forward(ctx_, buf_mlp_mid_, lw.shared_down, buf_x_, buf_x_, M);
            }
        }
    } else {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::DENSE_FFN);
        kernels::fused_swiglu_forward(ctx_, buf_x_norm_, lw.w_gate_up_swiglu, buf_mlp_mid_, M);
        kernels::linear_forward(ctx_, buf_mlp_mid_, lw.w_down, lw.has_hc ? nullptr : buf_x_, buf_x_, M);
    }

    if (lw.has_hc && !fused_ffn_hc_write) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::HC_POST_FFN_WRITE);
        const half_t* inj_ptr = lw.hc_ffn_inject.data ? buf_hc_inj_ : (buf_hc_lo_ + cfg.hc_lowrank);
        const int inj_stride  = lw.hc_ffn_inject.data ? lw.hc_ffn_inject.N : lw.hc_ffn_down.N;
        kernels::qwen4_hc_write(ctx_, buf_hc_R_, buf_x_, inj_ptr, M, H, cfg.hc_count, inj_stride);
    }
}

void QwenEngine::run_layer(
    int layer_idx, int kv_layer_idx, int start_pos, int M,
    const int32_t* dev_start_pos,
    const uint32_t* gdn_src_slots, const uint32_t* gdn_dst_slots) {
    // DFlash2 taps the pre-layer input hidden state (hc_stream_mean(R) before layer_idx) for
    // target_layer_ids = [20, 24, 28, 32, 36]. When layer_idx-1 ended in the batched-MoE HC
    // reduce, that epilogue already wrote the tap; otherwise a standalone tap kernel runs here.
    if (dflash2_enabled() && layer_idx >= 0 && layer_idx < 64 && dflash2_tap_slot_[layer_idx] >= 0) {
        if (!df_tap_done_) {
            const int num_taps = static_cast<int>(weights_.dflash2_head.config.target_layer_ids.size());
            const bool has_hc  = weights_.layers[layer_idx].has_hc && weights_.config.hc_count > 1;
            kernels::dflash2_tap_hc_hidden(
                ctx_,
                has_hc ? buf_hc_R_ : buf_x_,
                buf_df_taps_,
                dflash2_tap_slot_[layer_idx],
                num_taps, M, weights_.config.hidden_size,
                has_hc ? weights_.config.hc_count : 1);
        }
    }
    df_tap_done_ = false;
    const int nxt = layer_idx + 1;
    df_epilogue_tap_dst_ =
        (dflash2_enabled() && nxt < 64 && nxt < static_cast<int>(weights_.layers.size()) &&
         dflash2_tap_slot_[nxt] >= 0 && weights_.config.hc_count > 1 && weights_.layers[nxt].has_hc)
            ? buf_df_taps_ + static_cast<size_t>(dflash2_tap_slot_[nxt]) * weights_.config.hidden_size
            : nullptr;
    run_layer_weights(
        weights_.layers[layer_idx], layer_idx - kv_layer_idx, kv_layer_idx,
        start_pos, M, dev_start_pos, gdn_src_slots, gdn_dst_slots);
    df_epilogue_tap_dst_ = nullptr;
}

void QwenEngine::run_decode_m1_body(
    int start_pos, const int32_t* dev_start_pos, int sample_mode,
    const SamplingConfig* sampling, uint32_t rng_seed,
    const MutableDecodeArgs* dev_args) {
    const auto& cfg = weights_.config;
    const int H     = cfg.hidden_size;
    const bool use_hc = !weights_.layers.empty() && weights_.layers[0].has_hc;
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);

    if (use_hc) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::HC_BROADCAST);
        kernels::qwen4_hc_broadcast(ctx_, buf_x_, buf_hc_R_, 1, H, cfg.hc_count);
    }
    const uint32_t* dev_gdn_slot = (dev_args && cfg.arch == QwenArch::QWEN4_HYBRID)
        ? reinterpret_cast<const uint32_t*>(&dev_args->spec_state_slot)
        : nullptr;
    int kv_layer_idx = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        run_layer(l, kv_layer_idx, start_pos, 1, dev_start_pos, dev_gdn_slot, dev_gdn_slot);
        if (weights_.layers[l].type != LayerType::GATED_DELTANET) {
            ++kv_layer_idx;
        }
    }
    if (weights_.has_output_hc) {
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
            kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, weights_.output_hc_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
            kernels::linear_forward(ctx_, buf_hc_xn_, weights_.output_hc_down, nullptr, buf_hc_lo_, 1);
            kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, weights_.output_hc_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
        }
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
            if (sample_mode == 2) {
                kernels::linear_argmax_forward(
                    ctx_, buf_x_norm_, weights_.lm_head, buf_logits_,
                    1, cfg.vocab_size, buf_argmax_val_, buf_argmax_idx_, buf_argmax_out_);
            } else {
                kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
            }
        }
    } else {
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
            kernels::fused_rmsnorm(
                ctx_, buf_x_, weights_.final_norm, buf_x_norm_, nullptr, nullptr,
                1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
        }
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
            if (sample_mode == 2) {
                kernels::linear_argmax_forward(
                    ctx_, buf_x_norm_, weights_.lm_head, buf_logits_,
                    1, cfg.vocab_size, buf_argmax_val_, buf_argmax_idx_, buf_argmax_out_);
            } else {
                kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
            }
        }
    }
    if (sample_mode == 3) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::ARGMAX_SAMPLE);
        const float temp  = sampling ? sampling->temperature : 0.7f;
        const int   top_k = sampling ? sampling->top_k : 20;
        const float top_p = sampling ? sampling->top_p : 0.8f;
        const float pen   = sampling ? sampling->presence_penalty : 0.0f;
        kernels::sample_token_f16(
            ctx_, buf_logits_, cfg.vocab_size,
            temp, top_k, top_p, rng_seed,
            buf_argmax_val_, buf_argmax_idx_, buf_argmax_out_,
            dev_args ? &dev_args->temperature      : nullptr,
            dev_args ? &dev_args->top_k            : nullptr,
            dev_args ? &dev_args->top_p            : nullptr,
            dev_args ? &dev_args->rng_seed         : nullptr,
            buf_seen_tokens_,
            pen,
            dev_args ? &dev_args->presence_penalty : nullptr);
        if (buf_seen_tokens_) {
            kernels::mark_seen_tokens(ctx_, buf_seen_tokens_, cfg.vocab_size, buf_argmax_out_, 1);
        }
    }
}

void QwenEngine::flush_pending_gdn_specla() {
    if (!gdn_pool_.use_specla || gdn_pool_.pending_commit_count <= 0) return;
    const auto& cfg = weights_.config;
    const int read_bank = 1 - (gdn_pool_.specla_bank & 1);
    for (int l = 0; l < gdn_pool_.num_gdn_layers; ++l) {
        kernels::qwen4_gdn_specla_commit(
            ctx_,
            gdn_pool_.layer_state(l, 0),
            gdn_pool_.layer_specla_k(l),
            gdn_pool_.layer_specla_delta(l),
            gdn_pool_.layer_specla_dec(l),
            gdn_pool_.pending_commit_count,
            read_bank,
            gdn_pool_.specla_k_bank_stride(),
            cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_head_dim);
    }
    gdn_pool_.pending_commit_count = 0;
}

void QwenEngine::mark_seen_host_tokens(const int32_t* tokens, int count) {
    if (!buf_seen_tokens_ || !buf_seen_tok_tmp_ || !tokens || count <= 0) return;
    const int chunk = weights_.config.chunked_prefill_size;
    for (int off = 0; off < count; off += chunk) {
        int n = std::min(chunk, count - off);
        scratch_arena_.copy_from_host_async(buf_seen_tok_tmp_, tokens + off, static_cast<size_t>(n) * sizeof(int32_t));
        kernels::mark_seen_tokens(ctx_, buf_seen_tokens_, weights_.config.vocab_size, buf_seen_tok_tmp_, n);
    }
}

int32_t QwenEngine::forward_decode_greedy(int32_t token_id, int pos) {
    flush_pending_gdn_specla();
    const bool diag_on  = (diagnose_level_ != DiagnoseLevel::OFF);
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);
    diag_phase_ = DiagPhase::DECODE;

    MutableDecodeArgs args{};
    args.token_id        = token_id;
    args.seq_pos         = pos;
    args.spec_state_slot = static_cast<int32_t>(gdn_pool_.committed_slot);
    decode_graph_.update_args(args);

    auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::EMBD_LOOKUP);
        lookup_embeddings_to_device(&token_id, 1, buf_x_);
    }
    if (diag_on) { diag_report_.m1_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (ple_table_data_ != nullptr) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::PLE_HOST_LOOKUP);
        prepare_ple_embeddings(&token_id, 1);
    }
    if (diag_on) { diag_report_.m1_ple_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (ops_diag) {
        run_decode_m1_body(pos, nullptr, 2);
    } else if (!decode_graph_tried_ || decode_graph_mode_ != 2) {
        decode_graph_.reset();
        decode_graph_tried_ = true;
        decode_graph_mode_  = 2;
        decode_graph_ok_ = decode_graph_.capture([&]() {
            run_decode_m1_body(pos, decode_graph_.device_seq_pos_ptr(), 2, nullptr, 42, decode_graph_.device_args_ptr());
        });
        std::cout << "[carbide] DecodeGraphCapture(greedy): "
                  << (decode_graph_ok_ ? "ENABLED (single-submit replay)" : "FALLBACK (direct submit)")
                  << std::endl;
        if (decode_graph_ok_) {
            decode_graph_.replay_async();
        } else {
            run_decode_m1_body(pos, nullptr, 2);
        }
    } else if (decode_graph_ok_) {
        decode_graph_.replay_async();
    } else {
        run_decode_m1_body(pos, nullptr, 2);
    }
    if (diag_on) { diag_report_.m1_exec_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    kv_cache_.seq_len = pos + 1;
    int32_t best_tok = 0;
    scratch_arena_.copy_to_host(&best_tok, buf_argmax_out_, sizeof(int32_t));
    if (diag_on) {
        diag_report_.m1_d2h_ms += elapsed_ms(t0);
        diag_report_.m1_steps += 1;
    }
    return best_tok;
}

int32_t QwenEngine::forward_decode_sampled(
    int32_t token_id, int pos, const SamplingConfig& sampling, uint64_t& rng_state) {
    flush_pending_gdn_specla();
    const bool diag_on  = (diagnose_level_ != DiagnoseLevel::OFF);
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);
    diag_phase_ = DiagPhase::DECODE;

    // Advance host xorshift64 seed once per step so every token gets a fresh GPU seed
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    uint32_t step_seed = static_cast<uint32_t>((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
    if (step_seed == 0) step_seed = 1;

    MutableDecodeArgs args{};
    args.token_id         = token_id;
    args.seq_pos          = pos;
    args.spec_state_slot  = static_cast<int32_t>(gdn_pool_.committed_slot);
    args.rng_seed         = step_seed;
    args.temperature      = sampling.temperature;
    args.top_p            = sampling.top_p;
    args.top_k            = sampling.top_k;
    args.presence_penalty = sampling.presence_penalty;
    decode_graph_.update_args(args);

    auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::EMBD_LOOKUP);
        lookup_embeddings_to_device(&token_id, 1, buf_x_);
    }
    if (diag_on) { diag_report_.m1_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (ple_table_data_ != nullptr) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::PLE_HOST_LOOKUP);
        prepare_ple_embeddings(&token_id, 1);
    }
    if (diag_on) { diag_report_.m1_ple_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (ops_diag) {
        run_decode_m1_body(pos, nullptr, 3, &sampling, step_seed, nullptr);
    } else if (!decode_graph_tried_ || decode_graph_mode_ != 3) {
        decode_graph_.reset();
        decode_graph_tried_ = true;
        decode_graph_mode_  = 3;
        decode_graph_ok_ = decode_graph_.capture([&]() {
            run_decode_m1_body(pos, decode_graph_.device_seq_pos_ptr(), 3, &sampling, step_seed, decode_graph_.device_args_ptr());
        });
        if (decode_graph_ok_) {
            decode_graph_.replay_async();
        } else {
            run_decode_m1_body(pos, nullptr, 3, &sampling, step_seed, nullptr);
        }
    } else if (decode_graph_ok_) {
        decode_graph_.replay_async();
    } else {
        run_decode_m1_body(pos, nullptr, 3, &sampling, step_seed, nullptr);
    }
    if (diag_on) { diag_report_.m1_exec_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    kv_cache_.seq_len = pos + 1;
    int32_t chosen_tok = 0;
    scratch_arena_.copy_to_host(&chosen_tok, buf_argmax_out_, sizeof(int32_t));
    if (diag_on) {
        diag_report_.m1_d2h_ms += elapsed_ms(t0);
        diag_report_.m1_steps += 1;
    }
    return chosen_tok;
}

std::vector<float> QwenEngine::forward(const std::vector<int32_t>& tokens, int start_pos) {
    flush_pending_gdn_specla();
    const auto& cfg = weights_.config;
    const int total_m  = static_cast<int>(tokens.size());
    const int chunk_sz = std::min(cfg.chunked_prefill_size, cfg.max_seq_len);
    const int H        = cfg.hidden_size;
    const bool diag_on  = (diagnose_level_ != DiagnoseLevel::OFF);
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);

    if (total_m == 1) {
        MutableDecodeArgs args{};
        args.token_id        = tokens[0];
        args.seq_pos         = start_pos;
        args.spec_state_slot = static_cast<int32_t>(gdn_pool_.committed_slot);
        decode_graph_.update_args(args);
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::EMBD_LOOKUP);
            lookup_embeddings_to_device(tokens.data(), 1, buf_x_);
        }
        if (ple_table_data_ != nullptr) {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::PLE_HOST_LOOKUP);
            prepare_ple_embeddings(tokens.data(), 1);
        }

        if (ops_diag) {
            run_decode_m1_body(start_pos, nullptr, 1);
        } else if (!decode_graph_tried_ || decode_graph_mode_ != 1) {
            decode_graph_.reset();
            decode_graph_tried_ = true;
            decode_graph_mode_  = 1;
            decode_graph_ok_ = decode_graph_.capture([&]() {
                run_decode_m1_body(start_pos, decode_graph_.device_seq_pos_ptr(), 1, nullptr, 42, decode_graph_.device_args_ptr());
            });
            if (decode_graph_ok_) {
                decode_graph_.replay_async();
            } else {
                run_decode_m1_body(start_pos, nullptr, 1);
            }
        } else if (decode_graph_ok_) {
            decode_graph_.replay_async();
        } else {
            run_decode_m1_body(start_pos, nullptr, 1);
        }
        kv_cache_.seq_len = start_pos + 1;
    } else {
        const bool use_hc = !weights_.layers.empty() && weights_.layers[0].has_hc;
        for (int offset = 0; offset < total_m; offset += chunk_sz) {
            int M = std::min(chunk_sz, total_m - offset);
            if (diag_on) diag_report_.prefill_chunks += 1;

            auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::EMBD_LOOKUP);
                lookup_embeddings_to_device(tokens.data() + offset, M, buf_x_);
            }
            if (diag_on) { diag_report_.prefill_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

            if (ple_table_data_ != nullptr) {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::PLE_HOST_LOOKUP);
                prepare_ple_embeddings(tokens.data() + offset, M);
            }
            if (diag_on) { diag_report_.prefill_ple_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

            if (use_hc) {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::HC_BROADCAST);
                kernels::qwen4_hc_broadcast(ctx_, buf_x_, buf_hc_R_, M, H, cfg.hc_count);
            }

            int kv_layer_idx = 0;
            for (int l = 0; l < cfg.num_layers; ++l) {
                run_layer(l, kv_layer_idx, start_pos + offset, M, nullptr);
                if (weights_.layers[l].type != LayerType::GATED_DELTANET) {
                    ++kv_layer_idx;
                }
            }
            kv_cache_.seq_len = start_pos + offset + M;
            if (diag_on) {
                if (diagnose_level_ == DiagnoseLevel::SUMMARY) ctx_.sync();
                diag_report_.prefill_trunk_ms += elapsed_ms(t0);
                t0 = std::chrono::steady_clock::now();
            }

            if (offset + M == total_m) {
                if (weights_.has_output_hc) {
                    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * H;
                    const half_t* last_R = buf_hc_R_ + static_cast<size_t>(M - 1) * hc_dim;
                    {
                        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
                        kernels::qwen4_hc_stream_rmsnorm(ctx_, last_R, weights_.output_hc_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                        kernels::linear_forward(ctx_, buf_hc_xn_, weights_.output_hc_down, nullptr, buf_hc_lo_, 1);
                        kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, weights_.output_hc_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
                    }
                    if (weights_.mtp_head.layer.has_hc) {
                        scratch_arena_.copy_device_to_device_async(buf_mtp_h_, last_R, hc_dim * sizeof(half_t));
                    } else {
                        scratch_arena_.copy_device_to_device_async(buf_mtp_h_, buf_x_norm_, static_cast<size_t>(H) * sizeof(half_t));
                    }
                    {
                        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
                        kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
                    }
                } else {
                    const half_t* last_h = buf_x_ + static_cast<size_t>(M - 1) * H;
                    scratch_arena_.copy_device_to_device_async(buf_mtp_h_, last_h, static_cast<size_t>(H) * sizeof(half_t));
                    {
                        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
                        kernels::fused_rmsnorm(
                            ctx_, last_h, weights_.final_norm, buf_x_norm_, nullptr, nullptr,
                            1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                    }
                    {
                        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
                        kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
                    }
                }
                if (diag_on) {
                    if (diagnose_level_ == DiagnoseLevel::SUMMARY) ctx_.sync();
                    diag_report_.prefill_output_head_ms += elapsed_ms(t0);
                    t0 = std::chrono::steady_clock::now();
                }
            }

            // Prefill MTP attention KV cache for prompt positions [start_pos + offset .. start_pos + offset + m_mtp - 1]
            if (weights_.mtp_head.enabled && weights_.mtp_head.has_full_layer && mtp_kv_layer_idx_ >= 0) {
                const int m_mtp = (offset + M == total_m) ? (M - 1) : M;
                if (m_mtp > 0) {
                    ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MTP_KV_PREFILL);
                    const auto& mtp = weights_.mtp_head;
                    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * H;
                    if ((cfg.hc_count > 1) && mtp.layer.has_hc) {
                        // Fully batched MTP KV prefill (replaces m_mtp sequential per-token launches with 64-tok mini-batches!)
                        scratch_arena_.copy_device_to_device_async(
                            buf_hc_gate_, buf_hc_R_, static_cast<size_t>(m_mtp) * hc_dim * sizeof(half_t));
                        lookup_embeddings_to_device(tokens.data() + offset + 1, m_mtp, buf_x_);
                        kernels::fused_rmsnorm(ctx_, buf_x_, mtp.enorm, buf_x_, nullptr, nullptr, m_mtp, H, cfg.rms_norm_eps, false);
                        kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_gate_, mtp.hnorm, buf_hc_xn_, m_mtp, H, cfg.hc_count, cfg.rms_norm_eps);
                        constexpr int EH_BATCH = 64;
                        for (int t0_b = 0; t0_b < m_mtp; t0_b += EH_BATCH) {
                            const int nb = std::min(EH_BATCH, m_mtp - t0_b);
                            kernels::qwen4_mtp_concat_eh(
                                ctx_,
                                buf_x_     + static_cast<size_t>(t0_b) * H,
                                buf_hc_xn_ + static_cast<size_t>(t0_b) * hc_dim,
                                buf_mtp_eh_, nb, H, cfg.hc_count);
                            kernels::linear_forward(
                                ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr,
                                buf_hc_R_ + static_cast<size_t>(t0_b) * hc_dim,
                                nb * cfg.hc_count);
                        }
                        run_layer_weights(mtp.layer, -1, mtp_kv_layer_idx_, start_pos + offset, m_mtp, nullptr, nullptr, nullptr);
                    } else {
                        lookup_embeddings_to_device(tokens.data() + offset + 1, m_mtp, buf_x_norm_);
                        kernels::fused_rmsnorm(ctx_, buf_x_norm_, mtp.enorm, buf_x_norm_, nullptr, nullptr, m_mtp, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                        kernels::fused_rmsnorm(ctx_, buf_x_, mtp.hnorm, buf_moe_tmp_, nullptr, nullptr, m_mtp, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                        constexpr int EH_BATCH = 64;
                        for (int t0_b = 0; t0_b < m_mtp; t0_b += EH_BATCH) {
                            const int nb = std::min(EH_BATCH, m_mtp - t0_b);
                            kernels::qwen4_mtp_concat_eh(
                                ctx_,
                                buf_x_norm_  + static_cast<size_t>(t0_b) * H,
                                buf_moe_tmp_ + static_cast<size_t>(t0_b) * H,
                                buf_mtp_eh_, nb, H, 1);
                            kernels::linear_forward(
                                ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr,
                                buf_x_ + static_cast<size_t>(t0_b) * H, nb);
                        }
                        run_layer_weights(mtp.layer, -1, mtp_kv_layer_idx_, start_pos + offset, m_mtp, nullptr, nullptr, nullptr);
                    }
                    mtp_kv_seq_len_ = start_pos + offset + m_mtp;
                    if (diag_on) {
                        if (diagnose_level_ == DiagnoseLevel::SUMMARY) ctx_.sync();
                        diag_report_.prefill_mtp_kv_ms += elapsed_ms(t0);
                    }
                }
            }
            // Append target layer taps from this prefill chunk into DFlash2 sliding-window KV cache
            if (dflash2_enabled()) {
                dflash2_append_context(M);
            }
        }
    }

    // Single host readback at the very end of forward() for logits
    auto td2h = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<half_t> host_logits(cfg.vocab_size);
    scratch_arena_.copy_to_host(host_logits.data(), buf_logits_, static_cast<size_t>(cfg.vocab_size) * sizeof(half_t));

    std::vector<float> logits(cfg.vocab_size);
    for (int i = 0; i < cfg.vocab_size; ++i) {
        logits[i] = host_logits[i].to_float();
    }
    if (diag_on && diag_phase_ == DiagPhase::PREFILL) {
        diag_report_.prefill_logits_d2h_ms += elapsed_ms(td2h);
    }
    return logits;
}

void QwenEngine::run_verify_body(
    int start_pos, int M, const int32_t* dev_start_pos,
    const uint32_t* gdn_src_slots, const uint32_t* gdn_dst_slots,
    bool gpu_argmax, int layer_beg, int layer_end, bool run_head) {

    const auto& cfg = weights_.config;
    const int H = cfg.hidden_size;
    const bool use_hc = !weights_.layers.empty() && weights_.layers[0].has_hc;
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);
    const int l_end = (layer_end < 0 || layer_end > cfg.num_layers) ? cfg.num_layers : layer_end;

    if (use_hc && layer_beg == 0) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::HC_BROADCAST);
        kernels::qwen4_hc_broadcast(ctx_, buf_x_, buf_hc_R_, M, H, cfg.hc_count);
    }

    int kv_layer_idx = 0;
    for (int l = 0; l < layer_beg; ++l) {
        if (weights_.layers[l].type != LayerType::GATED_DELTANET) ++kv_layer_idx;
    }
    df_tap_done_ = false; // split bodies are captured separately: never rely on a fused tap across them
    for (int l = layer_beg; l < l_end; ++l) {
        run_layer(l, kv_layer_idx, start_pos, M, dev_start_pos, gdn_src_slots, gdn_dst_slots);
        if (weights_.layers[l].type != LayerType::GATED_DELTANET) {
            ++kv_layer_idx;
        }
    }
    if (!run_head) return;

    // Batched final norm + single lm_head GEMM over all M verification tokens
    if (weights_.has_output_hc) {
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
            kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, weights_.output_hc_norm, buf_hc_xn_, M, H, cfg.hc_count, cfg.rms_norm_eps);
            kernels::linear_forward(ctx_, buf_hc_xn_, weights_.output_hc_down, nullptr, buf_hc_lo_, M);
            kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, weights_.output_hc_up, buf_x_norm_, buf_hc_gate_, M, H, cfg.hc_count, cfg.hc_lowrank);
        }
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
            if (gpu_argmax && buf_verify_tokens_ != nullptr) {
                kernels::linear_argmax_forward(
                    ctx_, buf_x_norm_, weights_.lm_head, buf_batch_logits_,
                    M, cfg.vocab_size, buf_argmax_val_, buf_argmax_idx_, buf_verify_tokens_);
            } else {
                kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_batch_logits_, M);
            }
        }
    } else {
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
            kernels::fused_rmsnorm(
                ctx_, buf_x_, weights_.final_norm, buf_x_norm_, nullptr, nullptr,
                M, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
        }
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
            if (gpu_argmax && buf_verify_tokens_ != nullptr) {
                kernels::linear_argmax_forward(
                    ctx_, buf_x_norm_, weights_.lm_head, buf_batch_logits_,
                    M, cfg.vocab_size, buf_argmax_val_, buf_argmax_idx_, buf_verify_tokens_);
            } else {
                kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_batch_logits_, M);
            }
        }
    }
}

std::vector<int32_t> QwenEngine::forward_batch_sampled(
    const std::vector<int32_t>& tokens, int start_pos,
    const SamplingConfig& sampling, uint64_t& rng_state,
    bool use_spec_slots) {
    const auto& cfg = weights_.config;
    const int M = static_cast<int>(tokens.size());
    const bool is_greedy_no_pen = (sampling.temperature <= 1e-5f || sampling.top_k == 1) &&
                                  (sampling.presence_penalty <= 0.0f);
    const bool diag_on  = (diagnose_level_ != DiagnoseLevel::OFF);
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);
    diag_phase_ = DiagPhase::DECODE;

    if (M < 1 || M > MAX_VERIFY_SPEC || dev_verify_params_ == nullptr || buf_verify_tokens_ == nullptr) {
        auto all_logits = forward_batch_logits(tokens, start_pos, use_spec_slots);
        std::vector<int32_t> out(M);
        std::vector<int32_t> empty_hist;
        for (int m = 0; m < M; ++m) out[m] = sample_token(all_logits[m], empty_hist, sampling, rng_state);
        return out;
    }

    auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::EMBD_LOOKUP);
        lookup_embeddings_to_device(tokens.data(), M, buf_x_);
    }
    if (diag_on) { diag_report_.mtp_verify_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    const bool split_ple = (!ops_diag && ple_table_data_ != nullptr && first_ple_layer_ > 0 &&
                            M >= 1 && M <= VERIFY_GRAPH_CACHE_MAX);

    if (!split_ple && ple_table_data_ != nullptr) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::PLE_HOST_LOOKUP);
        prepare_ple_embeddings(tokens.data(), M);
    }
    if (!split_ple && diag_on) { diag_report_.mtp_verify_ple_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    const bool chain_gdn = use_spec_slots &&
                           (cfg.arch == QwenArch::QWEN4_HYBRID) &&
                           (gdn_pool_.ring_size > 1);
    if (!chain_gdn) flush_pending_gdn_specla();
    VerifyParams& vp = host_verify_params_;
    vp = VerifyParams{};
    vp.pos_base         = start_pos;
    vp.committed_slot   = gdn_pool_.committed_slot;
    vp.gdn_commit_count = (chain_gdn && gdn_pool_.use_specla) ? gdn_pool_.pending_commit_count : 0;
    vp.gdn_specla_bank  = (chain_gdn && gdn_pool_.use_specla) ? gdn_pool_.specla_bank : 0;
    if (chain_gdn && gdn_pool_.use_specla) {
        gdn_pool_.specla_bank ^= 1;
        gdn_pool_.pending_commit_count = 0;
    }
    for (int m = 0; m < M; ++m) {
        if (chain_gdn) {
            vp.src_slots[m] = (m == 0) ? gdn_pool_.committed_slot : gdn_pool_.spec_slot(static_cast<uint32_t>(m - 1));
            vp.dst_slots[m] = gdn_pool_.spec_slot(static_cast<uint32_t>(m));
        } else {
            vp.src_slots[m] = gdn_pool_.committed_slot;
            vp.dst_slots[m] = gdn_pool_.committed_slot;
        }
    }
    scratch_arena_.copy_from_host_async(dev_verify_params_, &host_verify_params_, sizeof(VerifyParams));

    const uint32_t* dev_src_slots = (cfg.arch == QwenArch::QWEN4_HYBRID) ? dev_verify_params_->src_slots : nullptr;
    const uint32_t* dev_dst_slots = (cfg.arch == QwenArch::QWEN4_HYBRID) ? dev_verify_params_->dst_slots : nullptr;

    if (ops_diag || M < 1 || M > VERIFY_GRAPH_CACHE_MAX) {
        run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, is_greedy_no_pen);
    } else if (split_ple) {
        if (!verify_graph_tried_[M] || verify_graph_argmax_[M] != is_greedy_no_pen) {
            verify_pre_ple_graphs_[M].reset();
            verify_graphs_[M].reset();
            verify_graph_tried_[M]  = true;
            verify_graph_argmax_[M] = is_greedy_no_pen;
            bool ok_pre = verify_pre_ple_graphs_[M].capture([&]() {
                run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots,
                                is_greedy_no_pen, 0, first_ple_layer_, false);
            });
            bool ok_post = verify_graphs_[M].capture([&]() {
                run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots,
                                is_greedy_no_pen, first_ple_layer_, cfg.num_layers, true);
            });
            verify_graph_ok_[M] = ok_pre && ok_post;
            if (verify_graph_ok_[M]) verify_graph_any_ok_ = true;
            if (diag_on) { diag_report_.mtp_verify_capture_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }
            std::cout << "[carbide] VerifyGraphCapture(M=" << M << ", " << (is_greedy_no_pen ? "argmax" : "logits")
                      << ", ple_split=" << first_ple_layer_ << "): "
                      << (verify_graph_ok_[M] ? "ENABLED (overlapped PLE)" : "FALLBACK") << std::endl;
        }
        // Launch layers [0 .. first_ple_layer_) on GPU immediately, then finish host PLE lookup + H2D in parallel!
        if (verify_graph_ok_[M]) {
            verify_pre_ple_graphs_[M].replay_async();
        } else {
            run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots,
                            is_greedy_no_pen, 0, first_ple_layer_, false);
        }
        auto tple0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        prepare_ple_embeddings(tokens.data(), M);
        if (diag_on) { diag_report_.mtp_verify_ple_ms += elapsed_ms(tple0); t0 = std::chrono::steady_clock::now(); }
        if (verify_graph_ok_[M]) {
            verify_graphs_[M].replay_async();
        } else {
            run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots,
                            is_greedy_no_pen, first_ple_layer_, cfg.num_layers, true);
        }
    } else if (!verify_graph_tried_[M] || verify_graph_argmax_[M] != is_greedy_no_pen) {
        verify_graphs_[M].reset();
        verify_graph_tried_[M]  = true;
        verify_graph_argmax_[M] = is_greedy_no_pen;
        verify_graph_ok_[M] = verify_graphs_[M].capture([&]() {
            run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, is_greedy_no_pen);
        });
        if (verify_graph_ok_[M]) verify_graph_any_ok_ = true;
        if (diag_on) { diag_report_.mtp_verify_capture_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }
        std::cout << "[carbide] VerifyGraphCapture(M=" << M << ", " << (is_greedy_no_pen ? "argmax" : "logits")
                  << "): " << (verify_graph_ok_[M] ? "ENABLED (single-submit replay)" : "FALLBACK") << std::endl;
        if (verify_graph_ok_[M]) {
            verify_graphs_[M].replay_async();
        } else {
            run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, is_greedy_no_pen);
        }
    } else if (verify_graph_ok_[M]) {
        verify_graphs_[M].replay_async();
    } else {
        run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, is_greedy_no_pen);
    }
    if (diag_on) { diag_report_.mtp_verify_exec_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (!is_greedy_no_pen) {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::ARGMAX_SAMPLE);
        for (int m = 0; m < M; ++m) {
            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            uint32_t step_seed = static_cast<uint32_t>((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
            if (step_seed == 0) step_seed = 1;
            kernels::sample_token_f16(
                ctx_,
                buf_batch_logits_ + static_cast<size_t>(m) * cfg.vocab_size,
                cfg.vocab_size,
                sampling.temperature, sampling.top_k, sampling.top_p, step_seed,
                buf_argmax_val_, buf_argmax_idx_,
                buf_verify_tokens_ + m,
                nullptr, nullptr, nullptr, nullptr,
                buf_seen_tokens_, sampling.presence_penalty, nullptr);
        }
    }
    if (diag_on) { diag_report_.mtp_verify_sample_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    kv_cache_.seq_len = start_pos + M;

    // Tiny M * 4 byte readback (16 bytes for M=4 instead of 2.0 MB FP16 logits!)
    std::vector<int32_t> sampled(M, 0);
    scratch_arena_.copy_to_host(sampled.data(), buf_verify_tokens_, static_cast<size_t>(M) * sizeof(int32_t));
    if (diag_on) {
        diag_report_.mtp_verify_d2h_ms += elapsed_ms(t0);
        diag_report_.mtp_verify_calls += 1;
    }
    return sampled;
}

std::vector<std::vector<float>> QwenEngine::forward_batch_logits(
    const std::vector<int32_t>& tokens, int start_pos, bool use_spec_slots) {
    const auto& cfg = weights_.config;
    const int M = static_cast<int>(tokens.size());
    const int H = cfg.hidden_size;

    lookup_embeddings_to_device(tokens.data(), M, buf_x_);
    if (ple_table_data_ != nullptr) {
        prepare_ple_embeddings(tokens.data(), M);
    }

    if (M >= 1 && M <= MAX_VERIFY_SPEC && dev_verify_params_ != nullptr) {
        const bool chain_gdn = use_spec_slots &&
                               (cfg.arch == QwenArch::QWEN4_HYBRID) &&
                               (gdn_pool_.ring_size > 1);
        if (!chain_gdn) flush_pending_gdn_specla();
        VerifyParams& vp = host_verify_params_;
        vp = VerifyParams{};
        vp.pos_base         = start_pos;
        vp.committed_slot   = gdn_pool_.committed_slot;
        vp.gdn_commit_count = (chain_gdn && gdn_pool_.use_specla) ? gdn_pool_.pending_commit_count : 0;
        vp.gdn_specla_bank  = (chain_gdn && gdn_pool_.use_specla) ? gdn_pool_.specla_bank : 0;
        if (chain_gdn && gdn_pool_.use_specla) {
            gdn_pool_.specla_bank ^= 1;
            gdn_pool_.pending_commit_count = 0;
        }
        for (int m = 0; m < M; ++m) {
            if (chain_gdn) {
                vp.src_slots[m] = (m == 0) ? gdn_pool_.committed_slot : gdn_pool_.spec_slot(static_cast<uint32_t>(m - 1));
                vp.dst_slots[m] = gdn_pool_.spec_slot(static_cast<uint32_t>(m));
            } else {
                vp.src_slots[m] = gdn_pool_.committed_slot;
                vp.dst_slots[m] = gdn_pool_.committed_slot;
            }
        }
        scratch_arena_.copy_from_host_async(dev_verify_params_, &host_verify_params_, sizeof(VerifyParams));

        const uint32_t* dev_src_slots = (cfg.arch == QwenArch::QWEN4_HYBRID) ? dev_verify_params_->src_slots : nullptr;
        const uint32_t* dev_dst_slots = (cfg.arch == QwenArch::QWEN4_HYBRID) ? dev_verify_params_->dst_slots : nullptr;

        if (M >= 1 && M <= VERIFY_GRAPH_CACHE_MAX) {
            if (!verify_graph_tried_[M] || verify_graph_argmax_[M]) {
                verify_graphs_[M].reset();
                verify_graph_tried_[M]  = true;
                verify_graph_argmax_[M] = false;
                verify_graph_ok_[M] = verify_graphs_[M].capture([&]() {
                    run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, false);
                });
                if (verify_graph_ok_[M]) verify_graph_any_ok_ = true;
                if (verify_graph_ok_[M]) {
                    verify_graphs_[M].replay_async();
                } else {
                    run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, false);
                }
            } else if (verify_graph_ok_[M]) {
                verify_graphs_[M].replay_async();
            } else {
                run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, false);
            }
        } else {
            run_verify_body(start_pos, M, &dev_verify_params_->pos_base, dev_src_slots, dev_dst_slots, false);
        }

        kv_cache_.seq_len = start_pos + M;

        std::vector<half_t> host_batch(static_cast<size_t>(M) * cfg.vocab_size);
        scratch_arena_.copy_to_host(host_batch.data(), buf_batch_logits_, host_batch.size() * sizeof(half_t));

        std::vector<std::vector<float>> all_logits(M, std::vector<float>(cfg.vocab_size));
        for (int m = 0; m < M; ++m) {
            const half_t* src_m = host_batch.data() + static_cast<size_t>(m) * cfg.vocab_size;
            for (int i = 0; i < cfg.vocab_size; ++i) all_logits[m][i] = src_m[i].to_float();
        }
        return all_logits;
    }

    // Fallback for M > MAX_VERIFY_SPEC
    const bool use_hc = !weights_.layers.empty() && weights_.layers[0].has_hc;
    if (use_hc) {
        kernels::qwen4_hc_broadcast(ctx_, buf_x_, buf_hc_R_, M, H, cfg.hc_count);
    }

    int kv_layer_idx = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        run_layer(l, kv_layer_idx, start_pos, M, nullptr);
        if (weights_.layers[l].type != LayerType::GATED_DELTANET) {
            ++kv_layer_idx;
        }
    }
    kv_cache_.seq_len = start_pos + M;

    std::vector<std::vector<float>> all_logits(M, std::vector<float>(cfg.vocab_size));
    std::vector<half_t> host_logits(cfg.vocab_size);
    for (int m = 0; m < M; ++m) {
        if (weights_.has_output_hc) {
            const half_t* R_m = buf_hc_R_ + static_cast<size_t>(m) * cfg.hc_count * H;
            kernels::qwen4_hc_stream_rmsnorm(ctx_, R_m, weights_.output_hc_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
            kernels::linear_forward(ctx_, buf_hc_xn_, weights_.output_hc_down, nullptr, buf_hc_lo_, 1);
            kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, weights_.output_hc_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
            kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
        } else {
            const half_t* h_m = buf_x_ + static_cast<size_t>(m) * H;
            kernels::fused_rmsnorm(
                ctx_, h_m, weights_.final_norm, buf_x_norm_, nullptr, nullptr,
                1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            kernels::linear_forward(ctx_, buf_x_norm_, weights_.lm_head, nullptr, buf_logits_, 1);
        }
        scratch_arena_.copy_to_host(host_logits.data(), buf_logits_, static_cast<size_t>(cfg.vocab_size) * sizeof(half_t));
        for (int i = 0; i < cfg.vocab_size; ++i) all_logits[m][i] = host_logits[i].to_float();
    }
    return all_logits;
}

int32_t QwenEngine::mtp_draft_next(int32_t token_id, int mtp_pos, half_t* h_state_inout, float* out_max_prob) {
    const auto& cfg = weights_.config;
    const auto& mtp = weights_.mtp_head;
    const int H = cfg.hidden_size;
    const bool diag_on  = (diagnose_level_ != DiagnoseLevel::OFF);
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);
    const DiagPhase prev_phase = diag_phase_;
    diag_phase_ = DiagPhase::MTP_DRAFT;

    auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::EMBD_LOOKUP);
        lookup_embeddings_to_device(&token_id, 1, buf_mtp_tmp_);
    }
    if (diag_on) { diag_report_.mtp_draft_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    const PackedWeightMatrix& draft_head = mtp.has_draft_lm_head ? mtp.draft_lm_head : weights_.lm_head;
    const int draft_vocab                = mtp.has_draft_lm_head ? mtp.draft_vocab_size : cfg.vocab_size;

    auto run_draft_body = [&](const int32_t* dev_pos) {
        if (mtp.has_full_layer && mtp_kv_layer_idx_ >= 0 && (cfg.hc_count > 1) && mtp.layer.has_hc) {
            // Qwen4 4-stream HC NextN MTP block:
            //   enorm(emb) [H] + stream_rmsnorm(h_state_inout [4*H], hnorm [4*H]) -> eh_proj (M=4) -> buf_hc_R_ [4*H]
            //   -> full HC attention + MoE layer (dedicated KV layer) -> hc_head_norm/down/up -> lm_head
            const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * H;
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MTP_EH_PROJ);
                kernels::fused_rmsnorm(ctx_, buf_mtp_tmp_, mtp.enorm, buf_mtp_tmp_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, false);
                kernels::qwen4_hc_stream_rmsnorm(ctx_, h_state_inout, mtp.hnorm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                kernels::qwen4_mtp_eh_concat(ctx_, buf_mtp_tmp_, buf_hc_xn_, buf_mtp_eh_, H, cfg.hc_count);
                kernels::linear_forward(ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr, buf_hc_R_, cfg.hc_count);
            }
            run_layer_weights(mtp.layer, -1, mtp_kv_layer_idx_, mtp_pos, 1, dev_pos, nullptr, nullptr);
            kernels::copy_half_device(ctx_, h_state_inout, buf_hc_R_, hc_dim);

            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
                if (mtp.has_hc_head) {
                    kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, mtp.hc_head_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                    kernels::linear_forward(ctx_, buf_hc_xn_, mtp.hc_head_down, nullptr, buf_hc_lo_, 1);
                    kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, mtp.hc_head_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
                } else {
                    kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, weights_.output_hc_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                    kernels::linear_forward(ctx_, buf_hc_xn_, weights_.output_hc_down, nullptr, buf_hc_lo_, 1);
                    kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, weights_.output_hc_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
                }
            }
        } else if (mtp.has_full_layer && mtp_kv_layer_idx_ >= 0) {
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MTP_EH_PROJ);
                kernels::fused_rmsnorm(ctx_, buf_mtp_tmp_, mtp.enorm, buf_mtp_eh_,     nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::fused_rmsnorm(ctx_, h_state_inout, mtp.hnorm, buf_mtp_eh_ + H, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::linear_forward(ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr, buf_x_, 1);
            }
            run_layer_weights(mtp.layer, -1, mtp_kv_layer_idx_, mtp_pos, 1, dev_pos, nullptr, nullptr);
            kernels::copy_half_device(ctx_, h_state_inout, buf_x_, static_cast<size_t>(H));
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
                const half_t* out_nw = mtp.output_norm ? mtp.output_norm : weights_.final_norm;
                kernels::fused_rmsnorm(ctx_, buf_x_, out_nw, buf_x_norm_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            }
        } else {
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::MTP_EH_PROJ);
                kernels::fused_rmsnorm(ctx_, buf_mtp_tmp_, mtp.enorm, buf_mtp_eh_,     nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::fused_rmsnorm(ctx_, h_state_inout, mtp.hnorm, buf_mtp_eh_ + H, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::linear_forward(ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr, h_state_inout, 1);
                kernels::fused_rmsnorm(ctx_, h_state_inout, mtp.final_norm, buf_x_norm_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            }
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::DENSE_FFN);
                kernels::fused_swiglu_forward(ctx_, buf_x_norm_, mtp.ffn_gate_up, buf_mlp_mid_, 1);
                kernels::linear_forward(ctx_, buf_mlp_mid_, mtp.ffn_down, h_state_inout, h_state_inout, 1);
            }
            {
                ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::OUTPUT_HC);
                const half_t* out_nw = mtp.output_norm ? mtp.output_norm : weights_.final_norm;
                kernels::fused_rmsnorm(ctx_, h_state_inout, out_nw, buf_x_norm_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            }
        }
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::LM_HEAD);
            kernels::linear_argmax_forward(
                ctx_, buf_x_norm_, draft_head, buf_logits_,
                1, draft_vocab, buf_argmax_val_, buf_argmax_idx_, buf_argmax_out_,
                buf_argmax_sum_, buf_draft_conf_);
        }
    };

    if (ops_diag) {
        run_draft_body(nullptr);
    } else if (h_state_inout == buf_mtp_h_) {
        MutableDecodeArgs dargs{};
        dargs.token_id = token_id;
        dargs.seq_pos  = mtp_pos;
        mtp_draft_graph_.update_args(dargs);
        if (!mtp_draft_graph_tried_) {
            mtp_draft_graph_.reset();
            mtp_draft_graph_tried_ = true;
            mtp_draft_graph_ok_ = mtp_draft_graph_.capture([&]() {
                run_draft_body(mtp_draft_graph_.device_seq_pos_ptr());
            });
            if (diag_on) { diag_report_.mtp_draft_capture_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }
            std::cout << "[carbide] MTPDraftGraphCapture: "
                      << (mtp_draft_graph_ok_ ? "ENABLED (single-submit replay)" : "FALLBACK") << std::endl;
            if (mtp_draft_graph_ok_) {
                mtp_draft_graph_.replay_async();
            } else {
                run_draft_body(nullptr);
            }
        } else if (mtp_draft_graph_ok_) {
            mtp_draft_graph_.replay_async();
        } else {
            run_draft_body(nullptr);
        }
    } else {
        run_draft_body(nullptr);
    }
    if (diag_on) { diag_report_.mtp_draft_exec_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (mtp.has_full_layer && mtp_kv_layer_idx_ >= 0) {
        mtp_kv_seq_len_ = mtp_pos + 1;
    }

    int32_t best = 0;
    scratch_arena_.copy_to_host(&best, buf_argmax_out_, sizeof(int32_t));
    if (out_max_prob != nullptr && buf_draft_conf_ != nullptr) {
        float conf = 1.0f;
        scratch_arena_.copy_to_host(&conf, buf_draft_conf_, sizeof(float));
        *out_max_prob = conf;
    }
    if (diag_on) {
        diag_report_.mtp_draft_d2h_ms += elapsed_ms(t0);
        diag_report_.mtp_draft_calls += 1;
    }
    diag_phase_ = prev_phase;
    if (mtp.has_draft_lm_head && best >= 0 && best < static_cast<int32_t>(mtp.draft_to_full.size())) {
        return mtp.draft_to_full[best];
    }
    return best;
}

std::vector<int32_t> QwenEngine::mtp_draft_k(
    int32_t first_token_id, int start_pos, int k_draft, half_t* h_state_inout,
    std::vector<float>* out_confs) {
    const auto& cfg = weights_.config;
    const auto& mtp = weights_.mtp_head;
    const int H = cfg.hidden_size;
    const bool diag_on = (diagnose_level_ != DiagnoseLevel::OFF);
    const DiagPhase prev_phase = diag_phase_;
    diag_phase_ = DiagPhase::MTP_DRAFT;

    const PackedWeightMatrix& draft_head = mtp.has_draft_lm_head ? mtp.draft_lm_head : weights_.lm_head;
    const int draft_vocab                = mtp.has_draft_lm_head ? mtp.draft_vocab_size : cfg.vocab_size;
    const PackedWeightMatrix& step_embd  = (mtp.has_draft_lm_head && mtp.has_draft_token_embd)
                                            ? mtp.draft_token_embd : weights_.token_embd;

    auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    lookup_embeddings_to_device(&first_token_id, 1, buf_mtp_tmp_);
    int32_t step_positions[MAX_VERIFY_SPEC];
    for (int d = 0; d < k_draft; ++d) step_positions[d] = start_pos + d;
    scratch_arena_.copy_from_host_async(buf_mtp_step_pos_, step_positions, static_cast<size_t>(k_draft) * sizeof(int32_t));
    if (diag_on) { diag_report_.mtp_draft_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    auto run_k_body = [&]() {
        for (int d = 0; d < k_draft; ++d) {
            if (d > 0) {
                kernels::embedding_lookup(ctx_, step_embd, buf_mtp_draft_ids_ + (d - 1), 1, buf_mtp_tmp_);
            }
            const int32_t* dev_pos = buf_mtp_step_pos_ + d;
            if (mtp.has_full_layer && mtp_kv_layer_idx_ >= 0 && (cfg.hc_count > 1) && mtp.layer.has_hc) {
                const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * H;
                kernels::fused_rmsnorm(ctx_, buf_mtp_tmp_, mtp.enorm, buf_mtp_tmp_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, false);
                kernels::qwen4_hc_stream_rmsnorm(ctx_, h_state_inout, mtp.hnorm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                kernels::qwen4_mtp_eh_concat(ctx_, buf_mtp_tmp_, buf_hc_xn_, buf_mtp_eh_, H, cfg.hc_count);
                kernels::linear_forward(ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr, buf_hc_R_, cfg.hc_count);
                run_layer_weights(mtp.layer, -1, mtp_kv_layer_idx_, start_pos + d, 1, dev_pos, nullptr, nullptr);
                kernels::copy_half_device(ctx_, h_state_inout, buf_hc_R_, hc_dim);
                if (mtp.has_hc_head) {
                    kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, mtp.hc_head_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                    kernels::linear_forward(ctx_, buf_hc_xn_, mtp.hc_head_down, nullptr, buf_hc_lo_, 1);
                    kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, mtp.hc_head_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
                } else {
                    kernels::qwen4_hc_stream_rmsnorm(ctx_, buf_hc_R_, weights_.output_hc_norm, buf_hc_xn_, 1, H, cfg.hc_count, cfg.rms_norm_eps);
                    kernels::linear_forward(ctx_, buf_hc_xn_, weights_.output_hc_down, nullptr, buf_hc_lo_, 1);
                    kernels::qwen4_hc_silu_up_mix(ctx_, buf_hc_xn_, buf_hc_lo_, weights_.output_hc_up, buf_x_norm_, buf_hc_gate_, 1, H, cfg.hc_count, cfg.hc_lowrank);
                }
            } else if (mtp.has_full_layer && mtp_kv_layer_idx_ >= 0) {
                kernels::fused_rmsnorm(ctx_, buf_mtp_tmp_, mtp.enorm, buf_mtp_eh_,     nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::fused_rmsnorm(ctx_, h_state_inout, mtp.hnorm, buf_mtp_eh_ + H, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::linear_forward(ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr, buf_x_, 1);
                run_layer_weights(mtp.layer, -1, mtp_kv_layer_idx_, start_pos + d, 1, dev_pos, nullptr, nullptr);
                kernels::copy_half_device(ctx_, h_state_inout, buf_x_, static_cast<size_t>(H));
                const half_t* out_nw = mtp.output_norm ? mtp.output_norm : weights_.final_norm;
                kernels::fused_rmsnorm(ctx_, buf_x_, out_nw, buf_x_norm_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            } else {
                kernels::fused_rmsnorm(ctx_, buf_mtp_tmp_, mtp.enorm, buf_mtp_eh_,     nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::fused_rmsnorm(ctx_, h_state_inout, mtp.hnorm, buf_mtp_eh_ + H, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::linear_forward(ctx_, buf_mtp_eh_, mtp.eh_proj, nullptr, h_state_inout, 1);
                kernels::fused_rmsnorm(ctx_, h_state_inout, mtp.final_norm, buf_x_norm_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
                kernels::fused_swiglu_forward(ctx_, buf_x_norm_, mtp.ffn_gate_up, buf_mlp_mid_, 1);
                kernels::linear_forward(ctx_, buf_mlp_mid_, mtp.ffn_down, h_state_inout, h_state_inout, 1);
                const half_t* out_nw = mtp.output_norm ? mtp.output_norm : weights_.final_norm;
                kernels::fused_rmsnorm(ctx_, h_state_inout, out_nw, buf_x_norm_, nullptr, nullptr, 1, H, cfg.rms_norm_eps, cfg.zero_centered_norm);
            }
            kernels::linear_argmax_forward(
                ctx_, buf_x_norm_, draft_head, buf_logits_,
                1, draft_vocab, buf_argmax_val_, buf_argmax_idx_, buf_mtp_draft_ids_ + d,
                buf_argmax_sum_, buf_mtp_draft_confs_ ? (buf_mtp_draft_confs_ + d) : nullptr);
        }
    };

    if (h_state_inout == buf_mtp_h_ && k_draft >= 1 && k_draft < VERIFY_GRAPH_CACHE_MAX) {
        if (!mtp_draft_k_graph_tried_[k_draft]) {
            mtp_draft_k_graphs_[k_draft].reset();
            mtp_draft_k_graph_tried_[k_draft] = true;
            mtp_draft_k_graph_ok_[k_draft] = mtp_draft_k_graphs_[k_draft].capture(run_k_body);
            if (diag_on) { diag_report_.mtp_draft_capture_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }
            std::cout << "[carbide] MTPDraftKGraphCapture(k=" << k_draft << "): "
                      << (mtp_draft_k_graph_ok_[k_draft] ? "ENABLED (single-submit k-step)" : "FALLBACK") << std::endl;
            if (mtp_draft_k_graph_ok_[k_draft]) {
                mtp_draft_k_graphs_[k_draft].replay_async();
            } else {
                run_k_body();
            }
        } else if (mtp_draft_k_graph_ok_[k_draft]) {
            mtp_draft_k_graphs_[k_draft].replay_async();
        } else {
            run_k_body();
        }
    } else {
        run_k_body();
    }
    if (diag_on) { diag_report_.mtp_draft_exec_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    if (mtp.has_full_layer && mtp_kv_layer_idx_ >= 0) {
        mtp_kv_seq_len_ = start_pos + k_draft;
    }

    int32_t raw_ids[MAX_VERIFY_SPEC];
    scratch_arena_.copy_to_host(raw_ids, buf_mtp_draft_ids_, static_cast<size_t>(k_draft) * sizeof(int32_t));
    if (out_confs != nullptr) {
        float raw_confs[MAX_VERIFY_SPEC];
        if (buf_mtp_draft_confs_ != nullptr) {
            scratch_arena_.copy_to_host(raw_confs, buf_mtp_draft_confs_, static_cast<size_t>(k_draft) * sizeof(float));
        } else {
            for (int d = 0; d < k_draft; ++d) raw_confs[d] = 1.0f;
        }
        out_confs->assign(raw_confs, raw_confs + k_draft);
    }
    if (diag_on) {
        diag_report_.mtp_draft_d2h_ms += elapsed_ms(t0);
        diag_report_.mtp_draft_calls += k_draft;
    }
    diag_phase_ = prev_phase;

    std::vector<int32_t> drafted(k_draft);
    for (int d = 0; d < k_draft; ++d) {
        int32_t best = raw_ids[d];
        if (mtp.has_draft_lm_head && best >= 0 && best < static_cast<int32_t>(mtp.draft_to_full.size())) {
            drafted[d] = mtp.draft_to_full[best];
        } else {
            drafted[d] = best;
        }
    }
    return drafted;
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

    float cum = 0.0f;
    int cutoff = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= sampling.top_p) { cutoff = i + 1; break; }
    }
    float renorm = 0.0f;
    for (int i = 0; i < cutoff; ++i) renorm += probs[i];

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

void QwenEngine::init_synthetic_dflash2(uint32_t seed) {
    const auto& cfg = weights_.config;
    const int H     = cfg.hidden_size;
    auto& df        = weights_.dflash2_head;
    df              = DFlash2HeadWeights{};
    df.enabled      = true;
    auto& dcfg      = df.config;
    dcfg.num_layers        = 2;
    dcfg.hidden_size       = H;
    dcfg.intermediate_size = std::max(64, H * 2);
    dcfg.num_q_heads       = cfg.num_q_heads;
    dcfg.num_kv_heads      = cfg.num_kv_heads;
    dcfg.head_dim          = cfg.head_dim;
    dcfg.sliding_window    = 64;
    dcfg.causal           = true;
    dcfg.block_size        = (dflash2_block_override_ > 0) ? std::clamp(dflash2_block_override_, 2, 4) : 4;
    dcfg.vocab_size        = cfg.vocab_size;
    dcfg.mask_token_id     = std::min(1, cfg.vocab_size - 1);
    dcfg.conv_kernel_size  = 2;
    dcfg.conv_group_size   = std::min(16, H);
    dcfg.selector_rank     = 32;
    dcfg.selector_top_k    = std::min(8, cfg.vocab_size);
    dcfg.rms_norm_eps      = cfg.rms_norm_eps;
    dcfg.rope_theta        = cfg.rope_theta;
    dcfg.target_layer_ids.clear();
    int n_taps = std::min(2, cfg.num_layers);
    for (int i = 0; i < n_taps; ++i) {
        dcfg.target_layer_ids.push_back(cfg.num_layers - n_taps + i);
    }

    const int n_taps_i = static_cast<int>(dcfg.target_layer_ids.size());
    const int q_dim    = dcfg.q_dim();
    const int kv_dim   = dcfg.kv_dim();
    const int conv_dim = dcfg.conv_proj_dim();
    const int rank     = dcfg.selector_rank;

    auto fill_f16 = [&](int n, float val) -> const half_t* {
        std::vector<half_t> v(static_cast<size_t>(n), half_t::from_float(val));
        half_t* ptr = weights_.weight_arena.alloc<half_t>(n);
        weights_.weight_arena.copy_from_host(ptr, v.data(), static_cast<size_t>(n) * sizeof(half_t));
        return ptr;
    };
    auto make_mat = [&](int N, int K, uint32_t s) -> PackedWeightMatrix {
        std::vector<float> fp(static_cast<size_t>(N) * K);
        uint32_t x = s ? s : 1;
        for (size_t i = 0; i < fp.size(); ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            fp[i] = (static_cast<float>(x & 0xFFFF) / 32768.0f - 1.0f) * 0.04f;
        }
        auto rep = repack_gguf_matrix_to_b60(reinterpret_cast<const uint8_t*>(fp.data()), GGMLType::F32, N, K);
        return rep.upload_to_arena(weights_.weight_arena);
    };

    df.fc              = make_mat(H, n_taps_i * H, seed + 1);
    df.hidden_norm     = fill_f16(H, 1.0f);
    df.output_norm     = fill_f16(H, 1.0f);
    df.mask_embd       = fill_f16(H, 0.01f);
    df.selector_hidden = make_mat(rank, H, seed + 2);

    auto make_cb = [&](uint32_t s) -> DFlash2Codebook {
        DFlash2Codebook cb;
        cb.is_q8_0    = false;
        cb.vocab_size = dcfg.vocab_size;
        cb.rank       = rank;
        cb.row_bytes  = static_cast<size_t>(rank) * sizeof(half_t);
        std::vector<half_t> h(static_cast<size_t>(dcfg.vocab_size) * rank);
        uint32_t x = s ? s : 1;
        for (size_t i = 0; i < h.size(); ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            h[i] = half_t::from_float((static_cast<float>(x & 0xFFFF) / 32768.0f - 1.0f) * 0.05f);
        }
        uint8_t* ptr = weights_.weight_arena.alloc<uint8_t>(h.size() * sizeof(half_t));
        weights_.weight_arena.copy_from_host(ptr, h.data(), h.size() * sizeof(half_t));
        cb.data = ptr;
        return cb;
    };
    df.selector_pred = make_cb(seed + 3);
    df.selector_succ = make_cb(seed + 4);

    df.layers.resize(dcfg.num_layers);
    std::vector<float> conv_base(static_cast<size_t>(4) * H, 0.0f);
    for (int h = 0; h < H; ++h) {
        conv_base[0 * H + h] = 1.0f; // in tap 0
        conv_base[2 * H + h] = 1.0f; // out tap 0
    }
    for (int l = 0; l < dcfg.num_layers; ++l) {
        auto& lw = df.layers[l];
        uint32_t ls = seed + 100u + static_cast<uint32_t>(l) * 17u;
        lw.attn_norm = fill_f16(H, 1.0f);
        float* ab = weights_.weight_arena.alloc<float>(static_cast<size_t>(4) * H);
        weights_.weight_arena.copy_from_host(ab, conv_base.data(), conv_base.size() * sizeof(float));
        lw.attn_conv_base = ab;
        lw.attn_conv_proj = make_mat(conv_dim, H, ls + 1);
        lw.w_q            = make_mat(q_dim, H, ls + 2);
        lw.w_k            = make_mat(kv_dim, H, ls + 3);
        lw.w_v            = make_mat(kv_dim, H, ls + 4);
        lw.q_norm         = fill_f16(dcfg.head_dim, 1.0f);
        lw.k_norm         = fill_f16(dcfg.head_dim, 1.0f);
        lw.w_o            = make_mat(H, q_dim, ls + 5);

        lw.ffn_norm = fill_f16(H, 1.0f);
        float* fb = weights_.weight_arena.alloc<float>(static_cast<size_t>(4) * H);
        weights_.weight_arena.copy_from_host(fb, conv_base.data(), conv_base.size() * sizeof(float));
        lw.ffn_conv_base  = fb;
        lw.ffn_conv_proj  = make_mat(conv_dim, H, ls + 6);
        std::vector<float> gate_fp(static_cast<size_t>(dcfg.intermediate_size) * H, 0.01f);
        std::vector<float> up_fp(static_cast<size_t>(dcfg.intermediate_size) * H, 0.01f);
        auto rep_gu = repack_gguf_swiglu_to_b60(
            reinterpret_cast<const uint8_t*>(gate_fp.data()), GGMLType::F32,
            reinterpret_cast<const uint8_t*>(up_fp.data()), GGMLType::F32,
            dcfg.intermediate_size, H);
        lw.w_gate_up_swiglu = rep_gu.upload_to_arena(weights_.weight_arena);
        lw.w_down         = make_mat(H, dcfg.intermediate_size, ls + 7);
    }

    if (weights_.config.mtp_depth < dcfg.block_size - 1) {
        weights_.config.mtp_depth = dcfg.block_size - 1;
    }
    init_scratch_and_kv();
    apply_dflash2_vocab_view();
}

void QwenEngine::apply_dflash2_vocab_view() {
    df_lm_head_view_ = weights_.lm_head;
    if (!dflash2_enabled() || dflash2_vocab_limit_ <= 0 || dflash2_vocab_limit_ >= weights_.lm_head.N) return;
    // Prefix view: packed weights are n-tile-major, so the first n rows keep the same pointers.
    const int n = std::max(16, (dflash2_vocab_limit_ / 16) * 16);
    df_lm_head_view_.N = df_lm_head_view_.orig_N = n;
    std::cout << "[carbide] DFlash2 draft vocab trimmed to " << n << " of " << weights_.lm_head.N << " ids" << std::endl;
}

void QwenEngine::dflash2_append_context(int M_ctx) {
    if (!dflash2_enabled() || M_ctx <= 0) return;
    const auto& df   = weights_.dflash2_head;
    const auto& dcfg = df.config;
    const int H      = dcfg.hidden_size;
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);

    ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::DFLASH_CTX_PROJ);
    // Project concatenated [M_ctx, num_taps * H] target hidden states -> [M_ctx, H] + RMSNorm
    kernels::linear_forward(ctx_, buf_df_taps_, df.fc, nullptr, buf_df_ctx_h_, M_ctx);
    kernels::fused_rmsnorm(ctx_, buf_df_ctx_h_, df.hidden_norm, buf_df_ctx_h_, nullptr, nullptr,
                           M_ctx, H, dcfg.rms_norm_eps, false);

    // Project target context K/V for each DFlash2 layer and append into sliding-window ring KV
    const int start_pos = dflash2_kv_.seq_len;
    for (int l = 0; l < dcfg.num_layers; ++l) {
        const auto& lw = df.layers[l];
        kernels::linear_forward(ctx_, buf_df_ctx_h_, lw.w_k, nullptr, buf_df_k_, M_ctx);
        kernels::linear_forward(ctx_, buf_df_ctx_h_, lw.w_v, nullptr, buf_df_v_, M_ctx);
        kernels::dflash2_kv_append_and_rope(
            ctx_, buf_df_k_, buf_df_v_, lw.k_norm,
            dflash2_kv_.layer_k(l), dflash2_kv_.layer_v(l),
            M_ctx, start_pos, nullptr,
            dcfg.sliding_window, dcfg.num_kv_heads, dcfg.head_dim,
            dcfg.rope_theta, dcfg.rms_norm_eps);
    }
    dflash2_kv_.seq_len += M_ctx;
}

std::vector<int32_t> QwenEngine::dflash2_draft_block(
    int32_t anchor_token_id, int ctx_pos, std::vector<float>* out_confs) {
    const auto& df   = weights_.dflash2_head;
    const auto& dcfg = df.config;
    const int B      = dcfg.block_size;
    const int M_draft = B - 1;
    const int H      = dcfg.hidden_size;
    const bool diag_on  = (diagnose_level_ != DiagnoseLevel::OFF);
    const bool ops_diag = (diagnose_level_ == DiagnoseLevel::OPS);

    auto t0 = diag_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Stage anchor embedding plus anchor_id & ctx_pos scalars on device
    lookup_embeddings_to_device(&anchor_token_id, 1, buf_df_anchor_emb_);
    scratch_arena_.copy_from_host_async(buf_df_anchor_id_, &anchor_token_id, sizeof(int32_t));
    scratch_arena_.copy_from_host_async(buf_df_ctx_pos_,   &ctx_pos,         sizeof(int32_t));
    if (diag_on) { diag_report_.mtp_draft_embd_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    auto run_body = [&](const int32_t* dev_cpos) {
        kernels::dflash2_init_block_f32(ctx_, buf_df_anchor_emb_, df.mask_embd, buf_df_x_, B, H);

        // 5-layer parallel block-diffusion backbone
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::DFLASH_BACKBONE);
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const auto& lw = df.layers[l];
                // Attention sublayer wrapped by 2-tap grouped dynamic causal conv
                kernels::dflash2_rmsnorm_f32_to_f16(
                    ctx_, buf_df_x_, lw.attn_norm, buf_df_x_norm_, B, H, dcfg.rms_norm_eps);
                kernels::linear_forward(ctx_, buf_df_x_norm_, lw.attn_conv_proj, nullptr, buf_df_conv_proj_, B);
                kernels::dflash2_grouped_dynamic_conv_prepare(
                    ctx_, buf_df_x_norm_, lw.attn_conv_base, buf_df_conv_proj_, buf_df_sub_in_,
                    B, H, dcfg.conv_group_size);
                kernels::linear_forward(ctx_, buf_df_sub_in_, lw.w_q, nullptr, buf_df_q_, B);
                kernels::linear_forward(ctx_, buf_df_sub_in_, lw.w_k, nullptr, buf_df_k_, B);
                kernels::linear_forward(ctx_, buf_df_sub_in_, lw.w_v, nullptr, buf_df_v_, B);
                kernels::dflash2_sliding_gqa_attention(
                    ctx_, buf_df_q_, buf_df_k_, buf_df_v_, lw.q_norm, lw.k_norm,
                    dflash2_kv_.layer_k(l), dflash2_kv_.layer_v(l),
                    buf_df_q_, B, ctx_pos, dev_cpos,
                    dcfg.sliding_window, dcfg.num_q_heads, dcfg.num_kv_heads, dcfg.head_dim, dcfg.causal,
                    dcfg.rope_theta, dcfg.rms_norm_eps);
                kernels::linear_forward(ctx_, buf_df_q_, lw.w_o, nullptr, buf_df_sub_out_, B);
                kernels::dflash2_grouped_dynamic_conv_finish(
                    ctx_, buf_df_sub_out_, lw.attn_conv_base, buf_df_conv_proj_, buf_df_x_,
                    B, H, dcfg.conv_group_size);

                // MLP sublayer wrapped by 2-tap grouped dynamic causal conv
                kernels::dflash2_rmsnorm_f32_to_f16(
                    ctx_, buf_df_x_, lw.ffn_norm, buf_df_x_norm_, B, H, dcfg.rms_norm_eps);
                kernels::linear_forward(ctx_, buf_df_x_norm_, lw.ffn_conv_proj, nullptr, buf_df_conv_proj_, B);
                kernels::dflash2_grouped_dynamic_conv_prepare(
                    ctx_, buf_df_x_norm_, lw.ffn_conv_base, buf_df_conv_proj_, buf_df_sub_in_,
                    B, H, dcfg.conv_group_size);
                kernels::fused_swiglu_forward(ctx_, buf_df_sub_in_, lw.w_gate_up_swiglu, buf_df_mlp_mid_, B);
                kernels::linear_forward(ctx_, buf_df_mlp_mid_, lw.w_down, nullptr, buf_df_sub_out_, B);
                kernels::dflash2_grouped_dynamic_conv_finish(
                    ctx_, buf_df_sub_out_, lw.ffn_conv_base, buf_df_conv_proj_, buf_df_x_,
                    B, H, dcfg.conv_group_size);
            }
            // Output RMSNorm over the M_draft = B - 1 masked positions (rows 1 .. B-1)
            kernels::dflash2_rmsnorm_f32_to_f16(
                ctx_, buf_df_x_ + H, df.output_norm, buf_df_x_norm_, M_draft, H, dcfg.rms_norm_eps);
        }

        // Unary logits via target lm_head + top-K extraction
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::DFLASH_LM_HEAD);
            kernels::dflash2_lm_head_topk(
                ctx_, buf_df_x_norm_, df_lm_head_view_, buf_batch_logits_,
                buf_df_part_vals_, buf_df_part_idx_,
                buf_df_topk_ids_, buf_df_topk_vals_,
                M_draft, df_lm_head_view_.N, dcfg.selector_top_k);
        }

        // Rank-256 CandidateSelector sequential path walk
        {
            ScopedDiagOp _t(ops_diag, ctx_, diag_report_, diag_phase_, DiagOp::DFLASH_SELECTOR);
            kernels::linear_forward(ctx_, buf_df_x_norm_, df.selector_hidden, nullptr, buf_df_sel_h_, M_draft);
            kernels::dflash2_candidate_selector(
                ctx_, buf_df_topk_ids_, buf_df_topk_vals_, buf_df_sel_h_,
                df.selector_pred.data, df.selector_pred.is_q8_0,
                df.selector_succ.data, df.selector_succ.is_q8_0,
                buf_df_anchor_id_, buf_df_draft_ids_, buf_df_draft_confs_,
                M_draft, dcfg.selector_top_k, weights_.config.vocab_size, dcfg.selector_rank);
        }
    };

    if (ops_diag) {
        run_body(buf_df_ctx_pos_);
    } else if (!dflash2_draft_graph_tried_) {
        dflash2_draft_graph_.reset();
        dflash2_draft_graph_tried_ = true;
        dflash2_draft_graph_ok_ = dflash2_draft_graph_.capture([&]() {
            run_body(buf_df_ctx_pos_);
        });
        if (diag_on) { diag_report_.mtp_draft_capture_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }
        std::cout << "[carbide] DFlash2DraftGraphCapture(B=" << B << "): "
                  << (dflash2_draft_graph_ok_ ? "ENABLED (single-submit replay)" : "FALLBACK") << std::endl;
        if (dflash2_draft_graph_ok_) {
            dflash2_draft_graph_.replay_async();
        } else {
            run_body(buf_df_ctx_pos_);
        }
    } else if (dflash2_draft_graph_ok_) {
        dflash2_draft_graph_.replay_async();
    } else {
        run_body(buf_df_ctx_pos_);
    }
    if (diag_on) { diag_report_.mtp_draft_exec_ms += elapsed_ms(t0); t0 = std::chrono::steady_clock::now(); }

    std::vector<int32_t> drafted(M_draft, 0);
    scratch_arena_.copy_to_host(drafted.data(), buf_df_draft_ids_, static_cast<size_t>(M_draft) * sizeof(int32_t));
    if (out_confs) {
        out_confs->assign(M_draft, 1.0f);
        scratch_arena_.copy_to_host(out_confs->data(), buf_df_draft_confs_, static_cast<size_t>(M_draft) * sizeof(float));
    }
    if (dflash2_probe_) {
        dflash2_probe_ = false;
        const int K = dcfg.selector_top_k;
        std::vector<int32_t> ids(static_cast<size_t>(M_draft) * K), pick(M_draft);
        std::vector<float> vals(static_cast<size_t>(M_draft) * K), conf(M_draft);
        scratch_arena_.copy_to_host(ids.data(), buf_df_topk_ids_, ids.size() * sizeof(int32_t));
        scratch_arena_.copy_to_host(vals.data(), buf_df_topk_vals_, vals.size() * sizeof(float));
        scratch_arena_.copy_to_host(pick.data(), buf_df_draft_ids_, pick.size() * sizeof(int32_t));
        scratch_arena_.copy_to_host(conf.data(), buf_df_draft_confs_, conf.size() * sizeof(float));
        std::cout << "[dflash2-probe] anchor=" << anchor_token_id << " pos=" << ctx_pos << "\n";
        for (int t = 0; t < M_draft; ++t) {
            std::cout << "[dflash2-probe] t=" << (t + 1) << " top16=[";
            for (int k = 0; k < K; ++k) {
                std::cout << (k ? "," : "") << ids[t * K + k] << ":" << std::fixed << std::setprecision(3) << vals[t * K + k];
            }
            std::cout << "] pick=" << pick[t] << " conf=" << conf[t] << "\n";
        }
        std::cout.unsetf(std::ios::floatfield);
        std::cout << std::flush;
    }
    if (diag_on) {
        diag_report_.mtp_draft_d2h_ms += elapsed_ms(t0);
        diag_report_.mtp_draft_calls  += 1;
    }
    return drafted;
}

std::vector<int32_t> QwenEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    int max_new_tokens,
    const SamplingConfig& sampling) {

    GenerationStats unused_stats;
    return generate_with_stats(prompt_tokens, max_new_tokens, sampling, unused_stats, 0);
}

std::vector<int32_t> QwenEngine::generate_with_stats(
    const std::vector<int32_t>& prompt_tokens,
    int max_new_tokens,
    const SamplingConfig& sampling,
    GenerationStats& stats_out,
    int mtp_depth_override,
    std::function<void(int32_t)> on_token) {

    using clock = std::chrono::steady_clock;
    stats_out = GenerationStats{};
    stats_out.prompt_tokens = static_cast<int>(prompt_tokens.size());

    const bool diag_on = (diagnose_level_ != DiagnoseLevel::OFF);
    if (diag_on) {
        diag_report_.reset(diagnose_level_);
    }
    diag_phase_ = DiagPhase::PREFILL;

    int eff_mtp = (mtp_depth_override >= 0) ? mtp_depth_override : weights_.config.mtp_depth;
    if (dflash2_enabled() && mtp_depth_override < 0) {
        eff_mtp = std::max(eff_mtp, weights_.dflash2_head.config.block_size - 1);
    }
    if (dflash2_enabled() && eff_mtp > weights_.dflash2_head.config.block_size - 1) {
        eff_mtp = weights_.dflash2_head.config.block_size - 1;
    }
    if (weights_.config.arch == QwenArch::QWEN4_HYBRID && eff_mtp > 0) {
        // Verify batch of M = k_draft + 1 needs ring_size >= k_draft + 2 so
        // dst_slots[k_draft] never wraps onto committed_slot or spec_slot(0).
        const int max_gdn_mtp = (gdn_pool_.ring_size > 2) ? static_cast<int>(gdn_pool_.ring_size - 2) : 0;
        if (eff_mtp > max_gdn_mtp) eff_mtp = max_gdn_mtp;
    }
    const bool use_dflash2 = (eff_mtp > 0 && dflash2_enabled() && max_new_tokens > 1);
    const bool use_mtp     = (!use_dflash2 && eff_mtp > 0 && weights_.mtp_head.enabled && max_new_tokens > 1);
    const bool use_spec    = use_dflash2 || use_mtp;
    stats_out.mtp_depth    = use_spec ? eff_mtp : 0;

    // 1. Prefill prompt (with single-user multi-turn prefix reuse + GDN checkpoint restore)
    std::vector<int32_t> out = prompt_tokens;
    uint64_t rng_state = sampling.seed ? sampling.seed : 42;

    const int cached_len = static_cast<int>(cached_prompt_tokens_.size());
    const bool prefix_hit = has_prefix_checkpoint_ && cached_len > 0 &&
                            static_cast<int>(prompt_tokens.size()) >= cached_len &&
                            std::equal(cached_prompt_tokens_.begin(), cached_prompt_tokens_.end(), prompt_tokens.begin());
    if (diag_on) diag_report_.prefix_cache_hit = prefix_hit;

    auto tp0 = clock::now();
    std::vector<float> logits;
    if (prefix_hit) {
        ++prefix_cache_hits_;
        kv_cache_.truncate(cached_len);
        mtp_kv_seq_len_ = cached_len;
        if (dflash2_enabled()) {
            dflash2_kv_.restore_checkpoint(scratch_arena_, cached_len);
        }
        gdn_pool_.restore_checkpoint(scratch_arena_);
        ple_prev_tokens_[0] = cached_ple_prev_[0];
        ple_prev_tokens_[1] = cached_ple_prev_[1];
        if (buf_ple_hist_ && buf_ple_hist_ckpt_) {
            const auto& cfg = weights_.config;
            const size_t n = static_cast<size_t>(std::max(1, cfg.hc_count)) * cfg.hidden_size *
                             std::max(1, (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
            scratch_arena_.copy_device_to_device_async(buf_ple_hist_, buf_ple_hist_ckpt_, n * sizeof(float));
        }
        if (buf_mtp_h_ && buf_mtp_h_ckpt_) {
            const size_t mtp_h_elems = (weights_.config.hc_count > 1)
                ? (static_cast<size_t>(weights_.config.hc_count) * weights_.config.hidden_size)
                : static_cast<size_t>(weights_.config.hidden_size);
            scratch_arena_.copy_device_to_device_async(
                buf_mtp_h_, buf_mtp_h_ckpt_, mtp_h_elems * sizeof(half_t));
        }
        if (buf_seen_tokens_ && buf_seen_tokens_ckpt_) {
            scratch_arena_.copy_device_to_device_async(
                buf_seen_tokens_, buf_seen_tokens_ckpt_, static_cast<size_t>(weights_.config.vocab_size));
        }
        if (static_cast<int>(prompt_tokens.size()) == cached_len) {
            logits = cached_prompt_logits_;
        } else {
            std::vector<int32_t> suffix(prompt_tokens.begin() + cached_len, prompt_tokens.end());
            logits = forward(suffix, cached_len);
            mark_seen_host_tokens(suffix.data(), static_cast<int>(suffix.size()));
        }
    } else {
        reset_state();
        logits = forward(prompt_tokens, 0);
        mark_seen_host_tokens(prompt_tokens.data(), static_cast<int>(prompt_tokens.size()));
    }

    // Save prompt-end checkpoint for multi-turn prefix reuse
    auto tckpt0 = diag_on ? clock::now() : clock::time_point{};
    cached_prompt_tokens_  = prompt_tokens;
    cached_prompt_logits_  = logits;
    has_prefix_checkpoint_ = true;
    flush_pending_gdn_specla();
    gdn_pool_.save_checkpoint(scratch_arena_);
    if (dflash2_enabled()) {
        dflash2_kv_.save_checkpoint(scratch_arena_);
    }
    cached_ple_prev_[0] = ple_prev_tokens_[0];
    cached_ple_prev_[1] = ple_prev_tokens_[1];
    if (buf_ple_hist_ && buf_ple_hist_ckpt_) {
        const auto& cfg = weights_.config;
        const size_t n = static_cast<size_t>(std::max(1, cfg.hc_count)) * cfg.hidden_size *
                         std::max(1, (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
        scratch_arena_.copy_device_to_device_async(buf_ple_hist_ckpt_, buf_ple_hist_, n * sizeof(float));
    }
    if (buf_mtp_h_ && buf_mtp_h_ckpt_) {
        const size_t mtp_h_elems = (weights_.config.hc_count > 1)
            ? (static_cast<size_t>(weights_.config.hc_count) * weights_.config.hidden_size)
            : static_cast<size_t>(weights_.config.hidden_size);
        scratch_arena_.copy_device_to_device_async(
            buf_mtp_h_ckpt_, buf_mtp_h_, mtp_h_elems * sizeof(half_t));
    }
    if (buf_seen_tokens_ && buf_seen_tokens_ckpt_) {
        scratch_arena_.copy_device_to_device_async(
            buf_seen_tokens_ckpt_, buf_seen_tokens_, static_cast<size_t>(weights_.config.vocab_size));
    }
    if (diag_on) {
        if (diagnose_level_ == DiagnoseLevel::OPS) ctx_.sync();
        diag_report_.prefill_checkpoint_ms += elapsed_ms(tckpt0);
    }
    auto tp1 = clock::now();
    stats_out.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    diag_phase_ = DiagPhase::DECODE;

    int pos = static_cast<int>(prompt_tokens.size());
    int generated = 0;

    auto td0 = clock::now();
    if (!use_spec) {
        // Standard M=1 autoregressive decode (ALWAYS uses GPU argmax/sampling + DecodeGraphCapture, including presence_penalty!)
        const bool greedy_gpu = (sampling.temperature <= 1e-5f || sampling.top_k == 1) &&
                                (sampling.presence_penalty <= 0.0f);
        int32_t next_tok = sample_token(logits, out, sampling, rng_state);
        for (int step = 0; step < max_new_tokens; ++step) {
            out.push_back(next_tok);
            ++generated;
            if (on_token) on_token(next_tok);
            if (step == 0 && sampling.presence_penalty > 0.0f) {
                mark_seen_host_tokens(&next_tok, 1);
            }
            if (tokenizer_.is_bpe() && tokenizer_.is_eos(next_tok)) break;
            if (generated < max_new_tokens) {
                if (greedy_gpu) {
                    next_tok = forward_decode_greedy(next_tok, pos);
                } else {
                    next_tok = forward_decode_sampled(next_tok, pos, sampling, rng_state);
                }
                ++pos;
            }
        }
    } else {
        // Native W4A16 MTP Speculative Decoding + Zero-Recompute GDN Rollback
        int32_t cur_tok = sample_token(logits, out, sampling, rng_state);
        out.push_back(cur_tok);
        ++generated;
        if (on_token) on_token(cur_tok);
        if (sampling.presence_penalty > 0.0f) {
            mark_seen_host_tokens(&cur_tok, 1);
        }

        const int H = weights_.config.hidden_size;
        while (generated < max_new_tokens) {
            if (tokenizer_.is_bpe() && tokenizer_.is_eos(cur_tok)) break;
            int k_draft = std::min(eff_mtp, max_new_tokens - generated - 1);
            if (k_draft <= 0) {
                logits = forward({cur_tok}, pos);
                ++pos;
                cur_tok = sample_token(logits, out, sampling, rng_state);
                out.push_back(cur_tok);
                ++generated;
                if (on_token) on_token(cur_tok);
                break;
            }

            // Draft k_draft speculative tokens with the 1-layer W4A16 MTP head
            // Overlap host PLE n-gram lookups on background threads while GPU executes mtp_draft_next!
            auto t_dr0 = clock::now();
            std::vector<int32_t> verify_batch;
            verify_batch.reserve(k_draft + 1);
            verify_batch.push_back(cur_tok);
            int32_t pf_p0 = ple_prev_tokens_[0];
            int32_t pf_p1 = ple_prev_tokens_[1];
            if (ple_table_data_ != nullptr) {
                ple_prefetch_count_ = 0;
                start_ple_prefetch_slot(0, cur_tok, pf_p0, pf_p1);
                pf_p0 = pf_p1;
                pf_p1 = cur_tok;
            }
            const auto& mtp = weights_.mtp_head;
            const bool can_use_k_graph =
                !use_dflash2 &&
                !force_mtp_mismatch_ &&
                (diagnose_level_ != DiagnoseLevel::OPS) &&
                (k_draft >= 2) &&
                (k_draft < VERIFY_GRAPH_CACHE_MAX) &&
                ((mtp.has_draft_lm_head && mtp.has_draft_token_embd) || (!weights_.token_embd_on_host && !mtp.has_draft_lm_head));

            if (use_dflash2) {
                const bool want_trim = (mtp_evict_alpha_ > 0.0f) || (mtp_conf_threshold_ > 0.0f);
                const bool dr_was_tried = dflash2_draft_graph_tried_;
                std::vector<float> draft_confs;
                auto drafted = dflash2_draft_block(cur_tok, pos, want_trim ? &draft_confs : nullptr);
                if (force_mtp_mismatch_) {
                    for (int d = 0; d < static_cast<int>(drafted.size()); ++d) {
                        drafted[d] = (drafted[d] + 1 + d) % weights_.config.vocab_size;
                    }
                }
                double cur_dr_ms = std::chrono::duration<double, std::milli>(clock::now() - t_dr0).count();
                if (dr_was_tried && diagnose_level_ != DiagnoseLevel::OPS) {
                    if (draft_cost_ema_ms_ <= 0.0) draft_cost_ema_ms_ = cur_dr_ms;
                    else draft_cost_ema_ms_ = 0.85 * draft_cost_ema_ms_ + 0.15 * cur_dr_ms;
                }
                int k_eff = std::min(k_draft, static_cast<int>(drafted.size()));
                if (mtp_evict_alpha_ > 0.0f && static_cast<int>(draft_confs.size()) >= k_eff) {
                    const double t_dr = (draft_cost_ema_ms_ > 0.0) ? draft_cost_ema_ms_ : 3.5;
                    double best_rate = -1.0;
                    double exp_tok = 1.0;
                    double cum_p   = 1.0;
                    const int k_lim = k_eff;
                    for (int k = 1; k <= k_lim; ++k) {
                        double q = std::clamp(static_cast<double>(draft_confs[k - 1]), 1e-4, 1.0);
                        cum_p *= std::pow(q, static_cast<double>(mtp_evict_alpha_));
                        exp_tok += cum_p;
                        double c_ver = (k + 1 <= VERIFY_GRAPH_CACHE_MAX) ? verify_cost_ema_ms_[k + 1] : (14.0 + 1.2 * k);
                        double rate = exp_tok / (t_dr + c_ver);
                        if (rate > best_rate) {
                            best_rate = rate;
                            k_eff = k;
                        }
                    }
                } else if (mtp_conf_threshold_ > 0.0f && static_cast<int>(draft_confs.size()) >= k_eff) {
                    const int k_lim = k_eff;
                    k_eff = 1;
                    for (int d = 0; d < k_lim; ++d) {
                        if (draft_confs[d] < mtp_conf_threshold_) {
                            k_eff = std::max(1, d);
                            break;
                        }
                        k_eff = d + 1;
                    }
                }
                for (int d = 0; d < k_eff; ++d) {
                    int32_t d_tok = drafted[d];
                    verify_batch.push_back(d_tok);
                    if (ple_table_data_ != nullptr) {
                        start_ple_prefetch_slot(d + 1, d_tok, pf_p0, pf_p1);
                        pf_p0 = pf_p1;
                        pf_p1 = d_tok;
                    }
                }
            } else if (can_use_k_graph) {
                const bool want_trim = (mtp_evict_alpha_ > 0.0f) || (mtp_conf_threshold_ > 0.0f);
                const bool dr_was_tried = mtp_draft_k_graph_tried_[k_draft];
                std::vector<float> draft_confs;
                auto drafted = mtp_draft_k(cur_tok, pos, k_draft, buf_mtp_h_, want_trim ? &draft_confs : nullptr);
                double cur_dr_ms = std::chrono::duration<double, std::milli>(clock::now() - t_dr0).count();
                if (dr_was_tried) {
                    if (draft_cost_ema_ms_ <= 0.0) draft_cost_ema_ms_ = cur_dr_ms;
                    else draft_cost_ema_ms_ = 0.85 * draft_cost_ema_ms_ + 0.15 * cur_dr_ms;
                }
                int k_eff = k_draft;
                if (mtp_evict_alpha_ > 0.0f && static_cast<int>(draft_confs.size()) == k_draft) {
                    // EVICT cost-aware prefix trimming: maximize E[T(k)] / (T_draft(k_max) + C_verify(k + 1))
                    const double t_dr = (draft_cost_ema_ms_ > 0.0) ? draft_cost_ema_ms_ : (0.52 * k_draft);
                    double best_rate = -1.0;
                    double exp_tok = 1.0;
                    double cum_p   = 1.0;
                    for (int k = 1; k <= k_draft; ++k) {
                        double q = std::clamp(static_cast<double>(draft_confs[k - 1]), 1e-4, 1.0);
                        cum_p *= std::pow(q, static_cast<double>(mtp_evict_alpha_));
                        exp_tok += cum_p;
                        double c_ver = (k + 1 <= VERIFY_GRAPH_CACHE_MAX) ? verify_cost_ema_ms_[k + 1] : (14.0 + 1.2 * k);
                        double rate = exp_tok / (t_dr + c_ver);
                        if (rate > best_rate) {
                            best_rate = rate;
                            k_eff = k;
                        }
                    }
                } else if (mtp_conf_threshold_ > 0.0f && static_cast<int>(draft_confs.size()) == k_draft) {
                    // Post-draft static threshold trimming (single-submit graph, minimum k_eff = 1)
                    k_eff = 1;
                    for (int d = 0; d < k_draft; ++d) {
                        if (draft_confs[d] < mtp_conf_threshold_) {
                            k_eff = std::max(1, d);
                            break;
                        }
                        k_eff = d + 1;
                    }
                }
                for (int d = 0; d < k_eff; ++d) {
                    int32_t d_tok = drafted[d];
                    verify_batch.push_back(d_tok);
                    if (ple_table_data_ != nullptr) {
                        start_ple_prefetch_slot(d + 1, d_tok, pf_p0, pf_p1);
                        pf_p0 = pf_p1;
                        pf_p1 = d_tok;
                    }
                }
            } else {
                int32_t d_tok = cur_tok;
                for (int d = 0; d < k_draft; ++d) {
                    float draft_conf = 1.0f;
                    d_tok = mtp_draft_next(d_tok, pos + d, buf_mtp_h_, (mtp_conf_threshold_ > 0.0f) ? &draft_conf : nullptr);
                    if (force_mtp_mismatch_) {
                        d_tok = (d_tok + 1 + d) % weights_.config.vocab_size;
                    }
                    verify_batch.push_back(d_tok);
                    if (ple_table_data_ != nullptr) {
                        start_ple_prefetch_slot(d + 1, d_tok, pf_p0, pf_p1);
                        pf_p0 = pf_p1;
                        pf_p1 = d_tok;
                    }
                    if (mtp_conf_threshold_ > 0.0f && draft_conf < mtp_conf_threshold_) {
                        break;
                    }
                }
            }
            k_draft = static_cast<int>(verify_batch.size()) - 1;
            auto t_dr1 = clock::now();
            stats_out.mtp_steps += 1;
            stats_out.mtp_drafted += k_draft;

            // Batched target verification over M = k_draft + 1 tokens in ONE forward pass
            // Always samples on GPU (including presence_penalty) and reads back only M * 4 bytes (16 bytes for M=4)!
            const int M_ver = k_draft + 1;
            const bool ver_was_tried = (M_ver >= 1 && M_ver <= VERIFY_GRAPH_CACHE_MAX) ? verify_graph_tried_[M_ver] : false;
            int accepted = 0;
            int32_t next_tok = 0;
            {
                auto target_toks = forward_batch_sampled(verify_batch, pos, sampling, rng_state, true);
                int32_t committed_batch[MAX_VERIFY_SPEC];
                int num_committed = 0;
                for (int d = 0; d < k_draft; ++d) {
                    int32_t target_tok = target_toks[d];
                    if (!force_mtp_mismatch_ && target_tok == verify_batch[d + 1]) {
                        out.push_back(target_tok);
                        committed_batch[num_committed++] = target_tok;
                        ++generated;
                        ++accepted;
                        if (on_token) on_token(target_tok);
                        if (tokenizer_.is_bpe() && tokenizer_.is_eos(target_tok)) {
                            next_tok = target_tok;
                            break;
                        }
                    } else {
                        next_tok = target_tok;
                        break;
                    }
                }
                stats_out.mtp_accepted += accepted;
                if (generated < max_new_tokens && !(tokenizer_.is_bpe() && !out.empty() && tokenizer_.is_eos(out.back()))) {
                    if (accepted == k_draft) {
                        next_tok = target_toks[k_draft];
                    }
                    out.push_back(next_tok);
                    committed_batch[num_committed++] = next_tok;
                    ++generated;
                    if (on_token) on_token(next_tok);
                }
                if (sampling.presence_penalty > 0.0f && num_committed > 0) {
                    mark_seen_host_tokens(committed_batch, num_committed);
                }
            }
            auto t_vf1 = clock::now();
            double dr_ms = std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
            double vf_ms = std::chrono::duration<double, std::milli>(t_vf1 - t_dr1).count();
            if (ver_was_tried && M_ver >= 1 && M_ver <= VERIFY_GRAPH_CACHE_MAX && diagnose_level_ != DiagnoseLevel::OPS) {
                verify_cost_ema_ms_[M_ver] = 0.85 * verify_cost_ema_ms_[M_ver] + 0.15 * vf_ms;
            }
            if (stats_out.mtp_steps <= 3) {
                std::cout << "[carbide] MTP step " << stats_out.mtp_steps
                          << ": draft=" << std::fixed << std::setprecision(2) << dr_ms
                          << " ms | verify=" << vf_ms << " ms | accepted=" << accepted << "/" << k_draft;
                if (use_dflash2) {
                    std::cout << " | draft=[";
                    for (int d = 0; d < std::min(k_draft, 4); ++d) std::cout << verify_batch[d + 1] << (d + 1 < std::min(k_draft, 4) ? "," : "");
                    std::cout << "] tgt0=" << next_tok;
                }
                std::cout << std::endl;
            }

            // Promote committed hidden state & roll back KV cache + GDN ring buffer to exact accepted position
            auto t_pr0 = diag_on ? clock::now() : clock::time_point{};
            if (use_dflash2) {
                dflash2_append_context(accepted + 1);
            } else {
                const size_t hc_dim = static_cast<size_t>(weights_.config.hc_count) * H;
                if ((weights_.config.hc_count > 1) && weights_.mtp_head.layer.has_hc) {
                    const half_t* committed_R = buf_hc_R_ + static_cast<size_t>(accepted) * hc_dim;
                    scratch_arena_.copy_device_to_device_async(buf_mtp_h_, committed_R, hc_dim * sizeof(half_t));
                } else {
                    const half_t* committed_h = weights_.has_output_hc
                        ? (buf_x_norm_ + static_cast<size_t>(accepted) * H)
                        : (buf_x_      + static_cast<size_t>(accepted) * H);
                    scratch_arena_.copy_device_to_device_async(buf_mtp_h_, committed_h, static_cast<size_t>(H) * sizeof(half_t));
                }
            }
            pos += (accepted + 1);
            kv_cache_.seq_len = pos;
            mtp_kv_seq_len_   = pos;
            if (weights_.config.arch == QwenArch::QWEN4_HYBRID) {
                gdn_pool_.committed_slot = gdn_pool_.spec_slot(static_cast<uint32_t>(accepted));
                if (gdn_pool_.use_specla) {
                    gdn_pool_.pending_commit_count = accepted + 1;
                }
            }
            // Restore exact committed rolling 2-token PLE history (prevents rejected drafts from corrupting next step!)
            if (ple_table_data_ != nullptr && out.size() >= 2) {
                ple_prev_tokens_[0] = (out.size() >= 3) ? out[out.size() - 3] : -1;
                ple_prev_tokens_[1] = out[out.size() - 2];
            }
            if (diag_on) {
                double pr_ms = elapsed_ms(t_pr0);
                diag_report_.mtp_draft_total_ms  += dr_ms;
                diag_report_.mtp_verify_total_ms += vf_ms;
                diag_report_.mtp_promote_ms      += pr_ms;
                int bin = std::clamp(accepted, 0, 8);
                diag_report_.mtp_accept_hist[bin] += 1;
                if (M_ver >= 1 && M_ver < 16) {
                    diag_report_.mtp_verify_m_hist[M_ver] += 1;
                    diag_report_.mtp_verify_m_ms[M_ver]   += vf_ms;
                }
                if (diag_report_.step_traces.size() < 32) {
                    diag_report_.step_traces.push_back(
                        DiagMTPStepTrace{stats_out.mtp_steps, k_draft, accepted, dr_ms, vf_ms, pr_ms});
                }
            }
            cur_tok = out.back();
            if (tokenizer_.is_bpe() && tokenizer_.is_eos(cur_tok)) break;
        }
        flush_pending_gdn_specla();
    }
    auto td1 = clock::now();
    stats_out.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    stats_out.completion_tokens = generated;

    if (diag_on) {
        bool any_mtp_k_ok = mtp_draft_graph_ok_ || dflash2_draft_graph_ok_;
        for (bool ok : mtp_draft_k_graph_ok_) any_mtp_k_ok = any_mtp_k_ok || ok;
        diag_report_.decode_graph_ok    = decode_graph_ok_;
        diag_report_.verify_graph_ok    = verify_graph_any_ok_;
        diag_report_.mtp_draft_graph_ok = any_mtp_k_ok;
        std::cout << diag_report_.format_text(stats_out, estimated_decode_roofline_tok_s()) << std::flush;
    }
    return out;
}

double QwenEngine::estimated_decode_roofline_tok_s() const {
    double active_gb = static_cast<double>(weights_.active_weight_bytes_per_token) / (1024.0 * 1024.0 * 1024.0);
    double eff_bw_gbs = b60::PEAK_BW_GBS * 0.82;
    return (active_gb > 0.0) ? (eff_bw_gbs / active_gb) : 0.0;
}

std::string QwenEngine::vram_and_roofline_report() const {
    const auto& cfg = weights_.config;
    double total_gb  = static_cast<double>(weights_.total_weight_bytes) / (1024.0 * 1024.0 * 1024.0);
    double active_gb = static_cast<double>(weights_.active_weight_bytes_per_token) / (1024.0 * 1024.0 * 1024.0);
    double kv_mb_1k  = (cfg.kv_bytes_per_token() * 1024.0) / (1024.0 * 1024.0);
    double eff_bw_gbs = b60::PEAK_BW_GBS * 0.82; // 82% bus efficiency = 374 GB/s
    double est_tok_s = (active_gb > 0.0) ? (eff_bw_gbs / active_gb) : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "=== Carbide Arc Pro B60 Roofline & VRAM Report ===\n"
        << "  Model:           " << cfg.name << " (" << qwen_arch_name(cfg.arch) << ")\n"
        << "  Quant Profile:   " << quant_profile_name(cfg.quant_profile) << "\n"
        << "  Resident Arena:  " << (static_cast<double>(weights_.total_weight_bytes) / (1024.0 * 1024.0)) << " MiB (" << total_gb << " GiB)\n"
        << "  Active / Token:  " << (static_cast<double>(weights_.active_weight_bytes_per_token) / (1024.0 * 1024.0)) << " MiB (" << active_gb << " GiB)\n"
        << "  KV Cost / 1K:    " << kv_mb_1k << " MiB (mode="
        << (cfg.kv_quant == KVQuantMode::FP16 ? "FP16" : (cfg.kv_quant == KVQuantMode::K8V4 ? "K8V4" : "K8V8")) << ")\n"
        << "  B60 Target BW:   " << eff_bw_gbs << " GB/s (82% of 456 GB/s GDDR6)\n"
        << "  Est. Decode:     " << est_tok_s << " tok/s (M=1 active-weight roofline)\n";
    return oss.str();
}

} // namespace carbide
