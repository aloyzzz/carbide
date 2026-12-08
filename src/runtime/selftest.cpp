#include "carbide/engine.hpp"

#include <cmath>
#include <iomanip>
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
    std::vector<float> W_f32(N * K);
    for (float& v : W_f32) v = dist(rng) * 0.25f;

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
        auto view = repacked.view();

        std::vector<float> ref_m1(N, 0.0f);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) ref_m1[n] += A_h[k].to_float() * deq_w[n * K + k];
        }
        std::vector<half_t> got_m1(N);
        kernels::linear_forward(ctx, A_h.data(), view, nullptr, got_m1.data(), 1);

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
        std::vector<half_t> got_m16(M * N);
        kernels::linear_forward(ctx, A_h.data(), view, nullptr, got_m16.data(), M);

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
        auto view = repacked.view();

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
        std::vector<half_t> got(N);
        kernels::fused_swiglu_forward(ctx, A_h.data(), view, got.data(), 1);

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
        auto view = repacked.view();

        std::vector<float> ref(N, 0.0f);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) ref[n] += A_h[k].to_float() * deq_w[n * K + k];
        std::vector<half_t> got(N);
        kernels::linear_forward(ctx, A_h.data(), view, nullptr, got.data(), 1);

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
        auto view = repacked.view();

        std::vector<float> ref(N, 0.0f);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) ref[n] += A_h[k].to_float() * deq_w[n * K + k];
        std::vector<half_t> got(N);
        kernels::linear_forward(ctx, A_h.data(), view, nullptr, got.data(), 1);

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
        auto view = repacked.view();

        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref[m * N + n] += A_h[m * K + k].to_float() * deq_w[n * K + k];
        std::vector<half_t> got(M * N);
        kernels::linear_forward(ctx, A_h.data(), view, nullptr, got.data(), M);

        KernelCheckResult res{"W4A8_B60_VNNI4_G32 (s8 DPAS)", false, 0.0, 0.0};
        compare_fp32_vs_half(ref, got, res.max_abs_err, res.cosine_sim);
        res.passed = (res.cosine_sim >= 0.9990);
        report.all_passed &= res.passed;
        report.checks.push_back(res);
    }

    return report;
}

} // namespace carbide
