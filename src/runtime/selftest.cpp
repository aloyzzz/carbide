#include "carbide/engine.hpp"

#include <cmath>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>

namespace carbide {

namespace {

void compare_fp32_vs_half(
    const std::vector<float>& ref,
    const std::vector<half_t>& got,
    double& max_abs_err,
    double& cosine_sim) {

    max_abs_err = 0.0;
    double dot = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i];
        double g = got[i].to_float();
        max_abs_err = std::max(max_abs_err, std::fabs(r - g));
        dot   += r * g;
        n_ref += r * r;
        n_got += g * g;
    }
    cosine_sim = (n_ref > 0.0 && n_got > 0.0) ? (dot / (std::sqrt(n_ref) * std::sqrt(n_got))) : 1.0;
}

} // namespace

std::string SelfTestReport::summary() const {
    std::ostringstream oss;
    oss << "=== Carbide B60 Startup Self-Test (intel/llvm#21741 Guard) ===\n";
    for (const auto& c : checks) {
        oss << "  [" << (c.passed ? "PASS" : "FAIL") << "] "
            << std::left << std::setw(38) << c.name
            << " max_abs_err=" << std::scientific << std::setprecision(3) << c.max_abs_err
            << " cosine_sim=" << std::fixed << std::setprecision(6) << c.cosine_sim << "\n";
    }
    oss << "Overall: " << (all_passed ? "PASSED" : "FAILED") << "\n";
    return oss.str();
}

SelfTestReport run_startup_selftest(ExecContext& ctx) {
    SelfTestReport report;
    report.all_passed = true;

#ifdef CARBIDE_USE_SYCL
    std::unique_ptr<sycl::queue> local_q;
    if (!ctx.queue) {
        local_q = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        ctx.queue = local_q.get();
    }
#endif

    StaticArena arena;
#ifdef CARBIDE_USE_SYCL
    arena.init_device(*ctx.queue, 96ULL * 1024ULL * 1024ULL);
#else
    arena.init_host(96ULL * 1024ULL * 1024ULL);
#endif

    // Pre-allocate W4A8 scratch in arena for zero-alloc linear_forward
    auto saved_i8  = ctx.w4a8_a_i8;
    auto saved_sc  = ctx.w4a8_a_sc;
    auto saved_cap = ctx.w4a8_cap_elems;
    auto saved_r   = ctx.w4a8_cap_rows;
    ctx.w4a8_cap_elems = 64ULL * 512ULL;
    ctx.w4a8_cap_rows  = 64;
    ctx.w4a8_a_i8      = arena.alloc<int8_t>(ctx.w4a8_cap_elems);
    ctx.w4a8_a_sc      = arena.alloc<float>(ctx.w4a8_cap_rows);

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const int M = 16;
    const int N = 64;
    const int K = 512; // Multiple of 256 (Q4_K / Q6_K superblock) and 128 (W4_G128)

    std::vector<float>  A_f32(M * K);
    std::vector<half_t> A_h(M * K);
    for (int i = 0; i < M * K; ++i) {
        A_f32[i] = dist(rng);
        A_h[i]   = half_t::from_float(A_f32[i]);
    }
    half_t* A_dev = arena.alloc<half_t>(M * K);
    arena.copy_from_host(A_dev, A_h.data(), static_cast<size_t>(M) * K * sizeof(half_t));
    half_t* Out_dev = arena.alloc<half_t>(M * N);

    std::vector<float> W_f32(N * K);
    for (float& v : W_f32) v = dist(rng) * 0.25f;

    auto readback = [&](int count) {
        std::vector<half_t> host_out(count);
        arena.copy_to_host(host_out.data(), Out_dev, static_cast<size_t>(count) * sizeof(half_t));
        return host_out;
    };

    // 1. Lossless Q4_K -> W4_B60_VNNI2_G32 (M=1 Decode & M=16 Prefill)
    {
        const int nb = K / 256;
        std::vector<BlockQ4K> blocks(N * nb);
        std::vector<float> deq_w(N * K);
        for (int r = 0; r < N; ++r) {
            quantize_row_q4_k(W_f32.data() + r * K, blocks.data() + r * nb, K);
            dequantize_row_q4_k(blocks.data() + r * nb, deq_w.data() + r * K, K);
        }
        auto repacked = repack_q4_k_to_b60_vnni2_g32(blocks.data(), N, K, "test_q4k");
        auto view = repacked.upload_to_arena(arena);

        std::vector<float> ref_m1(N, 0.0f);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) ref_m1[n] += A_h[k].to_float() * deq_w[n * K + k];
        }
        kernels::linear_forward(ctx, A_dev, view, nullptr, Out_dev, 1);
        auto got_m1 = readback(N);

        KernelCheckResult res{"Q4_K -> W4_B60_VNNI2_G32 (M=1)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref_m1, got_m1, res.max_abs_err, res.cosine_sim);
        res.passed = (res.cosine_sim >= 0.9995);
        report.all_passed &= res.passed;
        report.checks.push_back(res);

        // Multi-row prefill M=16
        std::vector<float> ref_m16(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref_m16[m * N + n] += A_h[m * K + k].to_float() * deq_w[n * K + k];
        kernels::linear_forward(ctx, A_dev, view, nullptr, Out_dev, M);
        auto got_m16 = readback(M * N);

        KernelCheckResult res16{"Q4_K -> W4_B60_VNNI2_G32 (M=16)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref_m16, got_m16, res16.max_abs_err, res16.cosine_sim);
        res16.passed = (res16.cosine_sim >= 0.9995);
        report.all_passed &= res16.passed;
        report.checks.push_back(res16);
    }

    // 2. Lossless Q4_K Fused Gate+Up+SwiGLU -> W4_B60_SWIGLU_VNNI2_G32
    {
        const int nb = K / 256;
        std::vector<float> W_up_f32(N * K);
        for (float& v : W_up_f32) v = dist(rng) * 0.25f;

        std::vector<BlockQ4K> bg(N * nb), bu(N * nb);
        std::vector<float> deq_g(N * K), deq_u(N * K);
        for (int r = 0; r < N; ++r) {
            quantize_row_q4_k(W_f32.data()    + r * K, bg.data() + r * nb, K);
            quantize_row_q4_k(W_up_f32.data() + r * K, bu.data() + r * nb, K);
            dequantize_row_q4_k(bg.data() + r * nb, deq_g.data() + r * K, K);
            dequantize_row_q4_k(bu.data() + r * nb, deq_u.data() + r * K, K);
        }
        auto repacked = repack_q4_k_swiglu_b60_vnni2_g32(bg.data(), bu.data(), N, K, "test_swiglu");
        auto view = repacked.upload_to_arena(arena);

        std::vector<float> ref(N, 0.0f);
        for (int n = 0; n < N; ++n) {
            float g = 0.0f, u = 0.0f;
            for (int k = 0; k < K; ++k) {
                float x = A_h[k].to_float();
                g += x * deq_g[n * K + k];
                u += x * deq_u[n * K + k];
            }
            ref[n] = (g / (1.0f + std::exp(-g))) * u;
        }
        kernels::fused_swiglu_forward(ctx, A_dev, view, Out_dev, 1);
        auto got = readback(N);

        KernelCheckResult res{"Q4_K Fused Gate+Up+SwiGLU (M=1)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref, got, res.max_abs_err, res.cosine_sim);
        res.passed = (res.cosine_sim >= 0.9995);
        report.all_passed &= res.passed;
        report.checks.push_back(res);
    }

    // 3. Lossless Q6_K -> Q6_K_B60_VNNI2 (Q4_K_M & Q4_K_L sensitive layers)
    {
        const int nb = K / 256;
        std::vector<BlockQ6K> blocks(N * nb);
        std::vector<float> deq_w(N * K);
        for (int r = 0; r < N; ++r) {
            quantize_row_q6_k(W_f32.data() + r * K, blocks.data() + r * nb, K);
            dequantize_row_q6_k(blocks.data() + r * nb, deq_w.data() + r * K, K);
        }
        auto repacked = repack_q6_k_to_b60_vnni2(blocks.data(), N, K, "test_q6k");
        auto view = repacked.upload_to_arena(arena);

        std::vector<float> ref(N, 0.0f);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) ref[n] += A_h[k].to_float() * deq_w[n * K + k];
        kernels::linear_forward(ctx, A_dev, view, nullptr, Out_dev, 1);
        auto got = readback(N);

        KernelCheckResult res{"Q6_K -> Q6_K_B60_VNNI2 (Lossless)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref, got, res.max_abs_err, res.cosine_sim);
        res.passed = (res.cosine_sim >= 0.9999);
        report.all_passed &= res.passed;
        report.checks.push_back(res);
    }

    // 4. Lossless Q8_0 -> Q8_0_B60_VNNI2 (Q4_K_L embd/lm_head & Qwen4 GDN)
    {
        const int nb = K / 32;
        std::vector<BlockQ8_0> blocks(N * nb);
        std::vector<float> deq_w(N * K);
        for (int r = 0; r < N; ++r) {
            quantize_row_q8_0(W_f32.data() + r * K, blocks.data() + r * nb, K);
            dequantize_row_q8_0(blocks.data() + r * nb, deq_w.data() + r * K, K);
        }
        auto repacked = repack_q8_0_to_b60_vnni2(blocks.data(), N, K, "test_q8_0");
        auto view = repacked.upload_to_arena(arena);

        std::vector<float> ref(N, 0.0f);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) ref[n] += A_h[k].to_float() * deq_w[n * K + k];
        kernels::linear_forward(ctx, A_dev, view, nullptr, Out_dev, 1);
        auto got = readback(N);

        KernelCheckResult res{"Q8_0 -> Q8_0_B60_VNNI2 (Lossless)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref, got, res.max_abs_err, res.cosine_sim);
        res.passed = (res.cosine_sim >= 0.9999);
        report.all_passed &= res.passed;
        report.checks.push_back(res);
    }

    // 5. W4A8 VNNI-4 s8 DPAS Prefill Path (M=16)
    {
        const int G = 32;
        const int ng = K / G;
        std::vector<int8_t> w_i4(N * K);
        std::vector<half_t> w_sc(N * ng);
        std::vector<float>  deq_w(N * K);
        for (int r = 0; r < N; ++r) {
            for (int g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < G; ++i) amax = std::max(amax, std::fabs(W_f32[r * K + g * G + i]));
                float sc = std::max(amax / 7.0f, 1e-6f);
                w_sc[r * ng + g] = half_t::from_float(sc);
                float sc_eff = w_sc[r * ng + g].to_float();
                for (int i = 0; i < G; ++i) {
                    int q = std::clamp<int>(static_cast<int>(std::nearbyint(W_f32[r * K + g * G + i] / sc_eff)), -7, 7);
                    w_i4[r * K + g * G + i] = static_cast<int8_t>(q);
                    deq_w[r * K + g * G + i] = static_cast<float>(q) * sc_eff;
                }
            }
        }
        auto repacked = repack_w4_to_b60_vnni4(w_i4.data(), w_sc.data(), N, K, G, "test_w4a8");
        auto view = repacked.upload_to_arena(arena);

        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref[m * N + n] += A_h[m * K + k].to_float() * deq_w[n * K + k];
        kernels::linear_forward(ctx, A_dev, view, nullptr, Out_dev, M);
        auto got = readback(M * N);

        KernelCheckResult res{"W4A8_B60_VNNI4_G32 (s8 DPAS)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref, got, res.max_abs_err, res.cosine_sim);
        res.passed = (res.cosine_sim >= 0.9990);
        report.all_passed &= res.passed;
        report.checks.push_back(res);
    }

    // 6. Expert-Grouped Batched MoE Parity (M = 1, 3, 8, 64) vs FP32 exact dequantized reference
    {
        const int E = 8, K_top = 2, H_m = 256, N_ff = 256;
        const int nb_h = H_m / 256;
        const int nb_f = N_ff / 256;
        const int max_m = 64;

        std::vector<std::vector<float>> deq_g(E + 1, std::vector<float>(N_ff * H_m));
        std::vector<std::vector<float>> deq_u(E + 1, std::vector<float>(N_ff * H_m));
        std::vector<std::vector<float>> deq_d(E + 1, std::vector<float>(H_m * N_ff));
        std::vector<PackedWeightMatrix> gu_mats(E + 1), dn_mats(E + 1);

        std::normal_distribution<float> wdist(0.0f, 0.04f);
        for (int e = 0; e <= E; ++e) {
            std::vector<float> fg(N_ff * H_m), fu(N_ff * H_m), fd(H_m * N_ff);
            for (float& v : fg) v = wdist(rng);
            for (float& v : fu) v = wdist(rng);
            for (float& v : fd) v = wdist(rng);

            std::vector<BlockQ4K> bg(N_ff * nb_h), bu(N_ff * nb_h), bd(H_m * nb_f);
            for (int r = 0; r < N_ff; ++r) {
                quantize_row_q4_k(fg.data() + r * H_m, bg.data() + r * nb_h, H_m);
                quantize_row_q4_k(fu.data() + r * H_m, bu.data() + r * nb_h, H_m);
                dequantize_row_q4_k(bg.data() + r * nb_h, deq_g[e].data() + r * H_m, H_m);
                dequantize_row_q4_k(bu.data() + r * nb_h, deq_u[e].data() + r * H_m, H_m);
            }
            for (int r = 0; r < H_m; ++r) {
                quantize_row_q4_k(fd.data() + r * N_ff, bd.data() + r * nb_f, N_ff);
                dequantize_row_q4_k(bd.data() + r * nb_f, deq_d[e].data() + r * N_ff, N_ff);
            }
            gu_mats[e] = repack_q4_k_swiglu_b60_vnni2_g32(bg.data(), bu.data(), N_ff, H_m).upload_to_arena(arena);
            dn_mats[e] = repack_q4_k_to_b60_vnni2_g32(bd.data(), H_m, N_ff).upload_to_arena(arena);
        }

        MoELayerDeviceTable tbl;
        tbl.gu_format      = QuantFormat::W4_B60_SWIGLU_VNNI2_G32;
        tbl.down_format    = QuantFormat::W4_B60_VNNI2_G32;
        tbl.group_size     = 32;
        tbl.shared_bundled = true;
        tbl.shared_gated   = false;

        std::vector<const uint8_t*> gu_d(E + 1), gu_h(E + 1, nullptr), dn_d(E + 1), dn_h(E + 1, nullptr);
        std::vector<const half_t*> gu_s(E + 1), gu_z(E + 1), dn_s(E + 1), dn_z(E + 1);
        for (int e = 0; e <= E; ++e) {
            gu_d[e] = gu_mats[e].data; gu_h[e] = gu_mats[e].data_hi; gu_s[e] = gu_mats[e].scales; gu_z[e] = gu_mats[e].szps;
            dn_d[e] = dn_mats[e].data; dn_h[e] = dn_mats[e].data_hi; dn_s[e] = dn_mats[e].scales; dn_z[e] = dn_mats[e].szps;
        }
        auto up_ptrs = [&](auto& vec) {
            using P = typename std::decay_t<decltype(vec)>::value_type;
            P* p = arena.alloc<P>(vec.size());
            arena.copy_from_host(p, vec.data(), vec.size() * sizeof(P));
            return p;
        };
        tbl.gu_data = up_ptrs(gu_d); tbl.gu_hi = gu_h[0] ? up_ptrs(gu_h) : nullptr; tbl.gu_scales = up_ptrs(gu_s); tbl.gu_szps = up_ptrs(gu_z);
        tbl.dn_data = up_ptrs(dn_d); tbl.dn_hi = dn_h[0] ? up_ptrs(dn_h) : nullptr; tbl.dn_scales = up_ptrs(dn_s); tbl.dn_szps = up_ptrs(dn_z);
        tbl.sh_gu_data = gu_mats[E].data; tbl.sh_gu_hi = gu_mats[E].data_hi; tbl.sh_gu_scales = gu_mats[E].scales; tbl.sh_gu_szps = gu_mats[E].szps;
        tbl.sh_dn_data = dn_mats[E].data; tbl.sh_dn_hi = dn_mats[E].data_hi; tbl.sh_dn_scales = dn_mats[E].scales; tbl.sh_dn_szps = dn_mats[E].szps;

        MoEBatchedScratch mbs;
        const int e_pad = 256;
        mbs.expert_counts      = arena.alloc<int32_t>(e_pad);
        mbs.expert_offsets     = arena.alloc<int32_t>(e_pad);
        mbs.active_experts     = arena.alloc<int32_t>(e_pad);
        mbs.num_active_experts = arena.alloc<int32_t>(1);
        mbs.sorted_pair_idx    = arena.alloc<int32_t>(max_m * K_top + 16);
        mbs.inter_buf          = arena.alloc<half_t>(static_cast<size_t>(max_m) * (K_top + 1) * N_ff);
        mbs.pair_out           = arena.alloc<half_t>(static_cast<size_t>(max_m) * (K_top + 1) * H_m);

        std::vector<half_t> x_host(static_cast<size_t>(max_m) * H_m);
        std::vector<half_t> res_host(static_cast<size_t>(max_m) * H_m);
        for (size_t i = 0; i < x_host.size(); ++i) {
            x_host[i]   = half_t::from_float(dist(rng) * 0.5f);
            res_host[i] = half_t::from_float(dist(rng) * 0.1f);
        }
        std::vector<int32_t> ids_host(max_m * K_top + 16, 0);
        std::vector<float>   wts_host(max_m * K_top, 0.0f);
        for (int m = 0; m < max_m; ++m) {
            ids_host[m * K_top + 0] = (m * 3) % E;
            ids_host[m * K_top + 1] = (m * 3 + 5) % E;
            wts_host[m * K_top + 0] = 0.65f;
            wts_host[m * K_top + 1] = 0.35f;
        }

        half_t*  x_dev   = arena.alloc<half_t>(x_host.size());
        half_t*  res_dev = arena.alloc<half_t>(res_host.size());
        int32_t* ids_dev = arena.alloc<int32_t>(ids_host.size());
        float*   wts_dev = arena.alloc<float>(wts_host.size());
        arena.copy_from_host(x_dev, x_host.data(), x_host.size() * sizeof(half_t));
        arena.copy_from_host(ids_dev, ids_host.data(), ids_host.size() * sizeof(int32_t));
        arena.copy_from_host(wts_dev, wts_host.data(), wts_host.size() * sizeof(float));

        for (int tm : {1, 3, 8, 64}) {
            arena.copy_from_host(res_dev, res_host.data(), static_cast<size_t>(tm) * H_m * sizeof(half_t));
            kernels::moe_grouped_batched_forward(
                ctx, x_dev, tbl, ids_dev, wts_dev, mbs, res_dev, tm, E, K_top, H_m, N_ff, true);

            std::vector<half_t> got(static_cast<size_t>(tm) * H_m);
            arena.copy_to_host(got.data(), res_dev, got.size() * sizeof(half_t));

            // FP32 exact reference
            std::vector<float> ref(static_cast<size_t>(tm) * H_m, 0.0f);
            for (int m = 0; m < tm; ++m) {
                for (int h = 0; h < H_m; ++h) ref[m * H_m + h] = res_host[m * H_m + h].to_float();
                for (int slot = 0; slot <= K_top; ++slot) {
                    int e = (slot < K_top) ? ids_host[m * K_top + slot] : E;
                    float rw = (slot < K_top) ? wts_host[m * K_top + slot] : 1.0f;
                    std::vector<float> mid(N_ff, 0.0f);
                    for (int n = 0; n < N_ff; ++n) {
                        float g = 0.0f, u = 0.0f;
                        for (int k = 0; k < H_m; ++k) {
                            float xv = x_host[m * H_m + k].to_float();
                            g += xv * deq_g[e][n * H_m + k];
                            u += xv * deq_u[e][n * H_m + k];
                        }
                        mid[n] = (g / (1.0f + std::exp(-g))) * u;
                    }
                    for (int h = 0; h < H_m; ++h) {
                        float acc = 0.0f;
                        for (int n = 0; n < N_ff; ++n) acc += mid[n] * deq_d[e][h * N_ff + n];
                        ref[m * H_m + h] += rw * acc;
                    }
                }
            }

            KernelCheckResult res{"Batched MoE Grouped (M=" + std::to_string(tm) + ")", false, 0.0, 0.0};
            compare_fp32_vs_half(ref, got, res.max_abs_err, res.cosine_sim);
            res.passed = (res.cosine_sim >= 0.9998 && res.max_abs_err < 1e-2);
            report.all_passed &= res.passed;
            report.checks.push_back(res);
        }

        // DFlash2 tap fused into the HC reduce epilogue must be bit-identical to the standalone tap kernel
        {
            const int tm = 8, hc = 4;
            std::vector<half_t> r_host(static_cast<size_t>(tm) * hc * H_m), inj_host(static_cast<size_t>(tm) * hc);
            for (auto& v : r_host)   v = half_t::from_float(dist(rng) * 0.3f);
            for (auto& v : inj_host) v = half_t::from_float(dist(rng));
            half_t* r_dev    = arena.alloc<half_t>(r_host.size());
            half_t* inj_dev  = arena.alloc<half_t>(inj_host.size());
            half_t* tap_f    = arena.alloc<half_t>(static_cast<size_t>(tm) * H_m);
            half_t* tap_s    = arena.alloc<half_t>(static_cast<size_t>(tm) * H_m);
            arena.copy_from_host(r_dev, r_host.data(), r_host.size() * sizeof(half_t));
            arena.copy_from_host(inj_dev, inj_host.data(), inj_host.size() * sizeof(half_t));
            kernels::moe_grouped_batched_forward(
                ctx, x_dev, tbl, ids_dev, wts_dev, mbs, res_dev, tm, E, K_top, H_m, N_ff, false,
                r_dev, inj_dev, hc, hc, tap_f, H_m);
            kernels::dflash2_tap_hc_hidden(ctx, r_dev, tap_s, 0, 1, tm, H_m, hc);
            ctx.sync();
            std::vector<half_t> a(static_cast<size_t>(tm) * H_m), b(a.size());
            arena.copy_to_host(a.data(), tap_f, a.size() * sizeof(half_t));
            arena.copy_to_host(b.data(), tap_s, b.size() * sizeof(half_t));
            KernelCheckResult res{"DFlash2 Fused HC Tap (M=8, hc=4)", false, 0.0, 1.0};
            for (size_t i = 0; i < a.size(); ++i) {
                res.max_abs_err = std::max(res.max_abs_err, static_cast<double>(std::fabs(a[i].to_float() - b[i].to_float())));
            }
            res.passed = (std::memcmp(a.data(), b.data(), a.size() * sizeof(half_t)) == 0);
            report.all_passed &= res.passed;
            report.checks.push_back(res);
        }
    }

    // Fused Q6_K M=8 draft top-16 and M=8 verify argmax.
    {
        const int N_head = 16384, K_head = 512, M_head = 8, top_k = 16;
        const int nb = K_head / 256;
        std::vector<BlockQ6K> blocks(static_cast<size_t>(N_head) * nb);
        std::vector<float> deq_w(static_cast<size_t>(N_head) * K_head);
        std::vector<float> row(K_head);
        for (int n = 0; n < N_head; ++n) {
            for (float& v : row) v = dist(rng) * 0.25f;
            quantize_row_q6_k(row.data(), blocks.data() + static_cast<size_t>(n) * nb, K_head);
            dequantize_row_q6_k(blocks.data() + static_cast<size_t>(n) * nb,
                                deq_w.data() + static_cast<size_t>(n) * K_head, K_head);
        }
        auto packed = repack_q6_k_to_b60_vnni2(blocks.data(), N_head, K_head, "test_q6k_topk16");
        auto view = packed.upload_to_arena(arena);
        const int num_wgs = ((N_head + 15) / 16 + 15) / 16;
        const size_t partial_elems = static_cast<size_t>(M_head) * num_wgs * 16;
        float* pv = arena.alloc<float>(partial_elems);
        int32_t* pi = arena.alloc<int32_t>(partial_elems);
        half_t* logits = arena.alloc<half_t>(static_cast<size_t>(M_head) * N_head);
        int32_t* top_ids = arena.alloc<int32_t>(static_cast<size_t>(M_head) * top_k);
        float* top_vals = arena.alloc<float>(static_cast<size_t>(M_head) * top_k);
        std::vector<float> ref(static_cast<size_t>(M_head) * N_head, 0.0f);
        for (int m = 0; m < M_head; ++m) {
            for (int n = 0; n < N_head; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K_head; ++k) {
                    acc += A_h[static_cast<size_t>(m) * K_head + k].to_float() *
                           deq_w[static_cast<size_t>(n) * K_head + k];
                }
                ref[static_cast<size_t>(m) * N_head + n] = acc;
            }
        }

        kernels::dflash2_lm_head_topk(
            ctx, A_dev, view, logits, pv, pi, top_ids, top_vals, M_head, N_head, top_k);
        std::vector<int32_t> got_ids(static_cast<size_t>(M_head) * top_k);
        std::vector<float> got_vals(static_cast<size_t>(M_head) * top_k);
        arena.copy_to_host(got_ids.data(), top_ids, got_ids.size() * sizeof(int32_t));
        arena.copy_to_host(got_vals.data(), top_vals, got_vals.size() * sizeof(float));

        KernelCheckResult topk_res{"Q6_K Fused Top-16 (M=8, N=16384)", true, 0.0, 0.0};
        topk_res.cosine_sim = 1.0;
        for (int m = 0; m < M_head; ++m) {
            std::vector<float> sorted(ref.begin() + static_cast<size_t>(m) * N_head,
                                      ref.begin() + static_cast<size_t>(m + 1) * N_head);
            std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });
            const float cutoff = sorted[top_k - 1];
            double dot = 0.0, norm_ref = 0.0, norm_got = 0.0;
            for (int k = 0; k < top_k; ++k) {
                const size_t out_idx = static_cast<size_t>(m) * top_k + k;
                const int32_t id = got_ids[out_idx];
                if (id < 0 || id >= N_head) {
                    topk_res.passed = false;
                    continue;
                }
                const float expected = ref[static_cast<size_t>(m) * N_head + id];
                if (expected < cutoff - 0.05f) topk_res.passed = false;
                const double actual = got_vals[out_idx];
                dot += actual * expected;
                norm_ref += expected * expected;
                norm_got += actual * actual;
                topk_res.max_abs_err = std::max(topk_res.max_abs_err, std::fabs(actual - expected));
            }
            const double cosine = (norm_ref > 0.0 && norm_got > 0.0)
                ? dot / (std::sqrt(norm_ref) * std::sqrt(norm_got)) : 0.0;
            topk_res.cosine_sim = std::min(topk_res.cosine_sim, cosine);
            if (cosine < 0.9995) topk_res.passed = false;
        }
        report.all_passed &= topk_res.passed;
        report.checks.push_back(topk_res);
        int32_t* argmax_ids = arena.alloc<int32_t>(M_head);
        kernels::linear_argmax_forward(
            ctx, A_dev, view, logits, M_head, N_head, pv, pi, argmax_ids, nullptr, nullptr);
        std::vector<int32_t> got_argmax(M_head);
        arena.copy_to_host(got_argmax.data(), argmax_ids, got_argmax.size() * sizeof(int32_t));
        KernelCheckResult argmax_res{"Q6_K Fused Argmax (M=8, N=16384)", true, 0.0, 1.0};
        for (int m = 0; m < M_head; ++m) {
            float ref_max = -1e30f;
            for (int n = 0; n < N_head; ++n) {
                ref_max = std::max(ref_max, ref[static_cast<size_t>(m) * N_head + n]);
            }
            const int32_t id = got_argmax[m];
            if (id < 0 || id >= N_head) {
                argmax_res.passed = false;
                continue;
            }
            const float selected = ref[static_cast<size_t>(m) * N_head + id];
            const double error = ref_max - selected;
            argmax_res.max_abs_err = std::max(argmax_res.max_abs_err, std::fabs(error));
            if (error > 0.05f) argmax_res.passed = false;
        }
        report.all_passed &= argmax_res.passed;
        report.checks.push_back(argmax_res);
    }

    ctx.w4a8_a_i8      = saved_i8;
    ctx.w4a8_a_sc      = saved_sc;
    ctx.w4a8_cap_elems = saved_cap;
    ctx.w4a8_cap_rows  = saved_r;

#ifdef CARBIDE_USE_SYCL
    if (local_q) ctx.queue = nullptr;
#endif
    return report;
}

} // namespace carbide
