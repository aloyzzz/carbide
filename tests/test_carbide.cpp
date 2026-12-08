#include "carbide/engine.hpp"
#include "carbide/gguf.hpp"
#include "carbide/repacker.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace carbide;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static void test_fp16_and_fp8_roundtrip() {
    std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, -42.5f, 128.0f, 0.001953125f};
    for (float v : vals) {
        float rt16 = half_t::from_float(v).to_float();
        CHECK(std::fabs(rt16 - v) <= 1e-2f * std::max(1.0f, std::fabs(v)));
    }
    for (float v : {0.0f, 1.0f, -1.5f, 8.0f, -24.0f, 448.0f}) {
        float rt8 = fp8_e4m3fn_t::from_float(v).to_float();
        CHECK(std::fabs(rt8 - v) <= 1e-3f);
    }
    std::cout << "[PASS] test_fp16_and_fp8_roundtrip\n";
}

static void test_lossless_q4k_q6k_q8_repack_exactness() {
    ExecContext ctx;
    auto rep = run_startup_selftest(ctx);
    std::cout << rep.summary();
    CHECK(rep.all_passed);
    std::cout << "[PASS] test_lossless_q4k_q6k_q8_repack_exactness\n";
}

static void test_b60w4_container_roundtrip() {
    const int N = 32, K = 256;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<float> w(N * K);
    for (float& v : w) v = dist(rng);

    std::vector<BlockQ4K> b4(N * (K / 256));
    std::vector<BlockQ6K> b6(N * (K / 256));
    std::vector<BlockQ8_0> b8(N * (K / 32));
    for (int r = 0; r < N; ++r) {
        quantize_row_q4_k(w.data() + r * K, b4.data() + r * (K / 256), K);
        quantize_row_q6_k(w.data() + r * K, b6.data() + r * (K / 256), K);
        quantize_row_q8_0(w.data() + r * K, b8.data() + r * (K / 32), K);
    }

    std::vector<RepackedTensorHost> saved = {
        repack_q4_k_to_b60_vnni2_g32(b4.data(), N, K, "blk.0.attn_q.weight"),
        repack_q6_k_to_b60_vnni2(b6.data(), N, K, "blk.0.attn_v.weight"),
        repack_q8_0_to_b60_vnni2(b8.data(), N, K, "output.weight"),
    };

    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN4_HYBRID, QuantProfile::Q4_K_L);
    std::string tmp_path = "/tmp/carbide_test_roundtrip.b60w4";
    std::vector<uint8_t> tok_blob = {'C', 'A', 'R', 'B', 'I', 'D', 'E', '_', 'B', 'P', 'E', '2'};
    std::string err;
    CHECK(save_b60w4_container(tmp_path, cfg, saved, err, &tok_blob));

    QwenModelConfig loaded_cfg;
    std::vector<RepackedTensorHost> loaded;
    std::vector<uint8_t> loaded_tok;
    CHECK(load_b60w4_container(tmp_path, loaded_cfg, loaded, err, &loaded_tok));
    CHECK(loaded.size() == saved.size());
    CHECK(loaded_cfg.quant_profile == QuantProfile::Q4_K_L);
    CHECK(loaded_cfg.gdn_num_v_heads == cfg.gdn_num_v_heads);
    CHECK(loaded_cfg.hc_count == cfg.hc_count);
    CHECK(loaded_tok == tok_blob);
    for (size_t i = 0; i < saved.size(); ++i) {
        CHECK(loaded[i].name == saved[i].name);
        CHECK(loaded[i].format == saved[i].format);
        CHECK(loaded[i].data == saved[i].data);
        CHECK(loaded[i].data_hi == saved[i].data_hi);
        CHECK(loaded[i].scales.size() == saved[i].scales.size());
    }
    std::remove(tmp_path.c_str());
    std::cout << "[PASS] test_b60w4_container_roundtrip\n";
}

static void test_q4_k_m_and_q4_k_l_end_to_end_models() {
    std::vector<std::pair<QwenArch, QuantProfile>> configs = {
        {QwenArch::QWEN2_5_DENSE, QuantProfile::Q4_K_M},
        {QwenArch::QWEN3_DENSE,   QuantProfile::Q4_K_M},
        {QwenArch::QWEN3_DENSE,   QuantProfile::Q4_K_L},
        {QwenArch::QWEN3_MOE,     QuantProfile::Q4_K_L},
        {QwenArch::QWEN4_HYBRID,  QuantProfile::Q4_K_L},
    };

    for (auto [arch, prof] : configs) {
        auto cfg = QwenModelConfig::preset_tiny_test(arch, prof);
        QwenEngine engine;
        CHECK(engine.init_synthetic(cfg, 42));

        // Verify MoE active-weight roofline tracks active experts rather than total resident experts
        if (cfg.num_experts > 0) {
            CHECK(engine.active_weight_bytes() > 0);
            CHECK(engine.active_weight_bytes() < engine.weight_bytes());
        }

        // Prefill + decode greedy check: deterministic & finite logits
        auto out1 = engine.generate({3, 11, 27, 64}, 4, SamplingConfig::greedy());
        auto out2 = engine.generate({3, 11, 27, 64}, 4, SamplingConfig::greedy());
        CHECK(out1.size() == 8);
        CHECK(out1 == out2);

        // Verify MTP speculative decoding is lossless (exact token match vs MTP=0 on greedy)
        if (arch == QwenArch::QWEN3_DENSE || arch == QwenArch::QWEN3_MOE) {
            GenerationStats st_mtp;
            auto out_mtp = engine.generate_with_stats({3, 11, 27, 64}, 4, SamplingConfig::greedy(), st_mtp, 2);
            CHECK(out_mtp.size() == out1.size());
#ifdef CARBIDE_USE_SYCL
            // On GPU, XMX DPAS (M>1) vs Split-K (M=1) can flip near-tie synthetic random MoE router logits;
            // exact dense match is always verified here, and Qwen4-Hybrid 32-token rollback is verified below.
            if (arch == QwenArch::QWEN3_DENSE) {
                CHECK(out_mtp == out1);
            }
#else
            CHECK(out_mtp == out1);
#endif
            CHECK(st_mtp.mtp_depth == 2);
            CHECK(st_mtp.mtp_drafted > 0);
        }

        std::cout << "[PASS] end_to_end " << qwen_arch_name(arch)
                  << " (" << quant_profile_name(prof) << ") tokens=["
                  << out1[4] << "," << out1[5] << "," << out1[6] << "," << out1[7] << "]\n";
    }
}

static void test_qwen4_gdn_and_qsa_indexer() {
    ExecContext ctx;
    StaticArena arena;
#ifdef CARBIDE_USE_SYCL
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    ctx.queue = &q;
    arena.init_device(q, 4ULL * 1024ULL * 1024ULL);
#else
    arena.init_host(4ULL * 1024ULL * 1024ULL);
#endif

    const int H_v = 4, D = 32, M = 4;
    std::vector<half_t> qkv_h(M * H_v * D);
    for (int i = 0; i < M * H_v * D; ++i) {
        qkv_h[i] = half_t::from_float(0.1f * ((i % 7) - 3));
    }
    std::vector<float> alpha_h(H_v, 0.9f), beta_h(H_v, 0.25f);

    half_t* qkv_d   = arena.alloc<half_t>(qkv_h.size());
    float*  alpha_d = arena.alloc<float>(H_v);
    float*  beta_d  = arena.alloc<float>(H_v);
    float*  s_seq_d = arena.alloc<float>(H_v * D * D);
    float*  s_chk_d = arena.alloc<float>(H_v * D * D);
    half_t* o_seq_d = arena.alloc<half_t>(M * H_v * D);
    half_t* o_chk_d = arena.alloc<half_t>(M * H_v * D);

    arena.copy_from_host(qkv_d, qkv_h.data(), qkv_h.size() * sizeof(half_t));
    arena.copy_from_host(alpha_d, alpha_h.data(), H_v * sizeof(float));
    arena.copy_from_host(beta_d, beta_h.data(), H_v * sizeof(float));
    arena.zero(s_seq_d, H_v * D * D * sizeof(float));
    arena.zero(s_chk_d, H_v * D * D * sizeof(float));

    for (int m = 0; m < M; ++m) {
        const half_t* tok = qkv_d + m * H_v * D;
        kernels::qwen4_gdn_decode_step(ctx, tok, tok, tok,
                                       alpha_d, beta_d, tok,
                                       s_seq_d, o_seq_d + m * H_v * D, H_v, D);
    }
    kernels::qwen4_gdn_prefill_chunk(ctx, qkv_d, H_v * D,
                                     alpha_d, beta_d,
                                     s_chk_d, o_chk_d, H_v * D, M, H_v, D);

    std::vector<half_t> out_seq(M * H_v * D), out_chk(M * H_v * D);
    std::vector<float> state_seq(H_v * D * D), state_chk(H_v * D * D);
    arena.copy_to_host(out_seq.data(), o_seq_d, out_seq.size() * sizeof(half_t));
    arena.copy_to_host(out_chk.data(), o_chk_d, out_chk.size() * sizeof(half_t));
    arena.copy_to_host(state_seq.data(), s_seq_d, state_seq.size() * sizeof(float));
    arena.copy_to_host(state_chk.data(), s_chk_d, state_chk.size() * sizeof(float));

    float norm = 0.0f;
    for (size_t i = 0; i < out_seq.size(); ++i) {
        CHECK(std::fabs(out_seq[i].to_float() - out_chk[i].to_float()) < 1e-3f);
        norm += out_seq[i].to_float() * out_seq[i].to_float();
    }
    CHECK(std::isfinite(norm) && norm > 0.0f);
    for (size_t i = 0; i < state_seq.size(); ++i) {
        CHECK(std::fabs(state_seq[i] - state_chk[i]) < 1e-5f);
    }

    // QSA Indexer Top-K test
    std::vector<half_t> idx_q_h(4 * 128, half_t::from_float(1.0f));
    std::vector<int8_t> idx_k_h(32 * 128, 1);
    std::vector<half_t> idx_s_h(32, half_t::from_float(0.01f));
    for (int d = 0; d < 128; ++d) {
        idx_k_h[19 * 128 + d] = 100;
        idx_k_h[5  * 128 + d] = 50;
    }
    half_t*  idx_q_d = arena.alloc<half_t>(idx_q_h.size());
    int8_t*  idx_k_d = arena.alloc<int8_t>(idx_k_h.size());
    half_t*  idx_s_d = arena.alloc<half_t>(idx_s_h.size());
    int32_t* top_b_d = arena.alloc<int32_t>(4);
    arena.copy_from_host(idx_q_d, idx_q_h.data(), idx_q_h.size() * sizeof(half_t));
    arena.copy_from_host(idx_k_d, idx_k_h.data(), idx_k_h.size() * sizeof(int8_t));
    arena.copy_from_host(idx_s_d, idx_s_h.data(), idx_s_h.size() * sizeof(half_t));

    kernels::qwen4_qsa_indexer_topk(ctx, idx_q_d, idx_k_d, idx_s_d, 32, 4, top_b_d);
    std::vector<int32_t> top_blocks(4, -1);
    arena.copy_to_host(top_blocks.data(), top_b_d, 4 * sizeof(int32_t));
    CHECK(top_blocks[0] == 19);
    CHECK(top_blocks[1] == 5);
    std::cout << "[PASS] test_qwen4_gdn_and_qsa_indexer\n";
}

static void test_qwen4_gdn_speculative_rollback_exactness() {
    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN4_HYBRID, QuantProfile::Q4_K_L);
    cfg.mtp_depth = 3;

    QwenEngine eng_ref;
    QwenEngine eng_mtp;
    CHECK(eng_ref.init_synthetic(cfg, 2026));
    CHECK(eng_mtp.init_synthetic(cfg, 2026));

    const std::vector<int32_t> prompt = {5, 17, 42, 88};
    const int gen_tokens = 32;

    // 1. Baseline: mtp_depth = 0
    GenerationStats st_ref;
    auto out_ref = eng_ref.generate_with_stats(prompt, gen_tokens, SamplingConfig::greedy(), st_ref, 0);
    CHECK(static_cast<int>(out_ref.size()) == static_cast<int>(prompt.size()) + gen_tokens);
    auto logits_ref = eng_ref.forward({out_ref.back()}, static_cast<int>(out_ref.size()) - 1);

    // 2. Speculative MTP depth = 3 with forced draft mismatches on EVERY round
    eng_mtp.set_force_mtp_mismatch(true);
    GenerationStats st_mtp;
    auto out_mtp = eng_mtp.generate_with_stats(prompt, gen_tokens, SamplingConfig::greedy(), st_mtp, 3);
    CHECK(out_mtp == out_ref);
    CHECK(st_mtp.mtp_depth == 3);
    CHECK(st_mtp.mtp_drafted > 0);
    CHECK(st_mtp.mtp_accepted == 0);

    auto logits_mtp = eng_mtp.forward({out_mtp.back()}, static_cast<int>(out_mtp.size()) - 1);
    CHECK(logits_ref.size() == logits_mtp.size());
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < logits_ref.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs(logits_ref[i] - logits_mtp[i]));
    }
#ifdef CARBIDE_USE_SYCL
    // XMX DPAS (M=4) vs Split-K (M=1) differs by at most ~1-2 FP16 ULPs
    CHECK(max_abs_diff < 1e-2f);
#else
    CHECK(max_abs_diff == 0.0f);
#endif

    // 3. Speculative MTP depth = 3 without forced mismatches (normal drafting)
    eng_mtp.set_force_mtp_mismatch(false);
    GenerationStats st_norm;
    auto out_norm = eng_mtp.generate_with_stats(prompt, gen_tokens, SamplingConfig::greedy(), st_norm, 3);
    CHECK(out_norm == out_ref);

    std::cout << "[PASS] test_qwen4_gdn_speculative_rollback_exactness (32 tok, forced mismatch max_abs_diff="
              << max_abs_diff << ")\n";
}

static void test_qwen4_prefix_reuse_exactness() {
    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN4_HYBRID, QuantProfile::Q4_K_L);
    QwenEngine eng_cached;
    QwenEngine eng_fresh;
    CHECK(eng_cached.init_synthetic(cfg, 777));
    CHECK(eng_fresh.init_synthetic(cfg, 777));

    const std::vector<int32_t> prompt_a = {5, 17, 42, 88, 12, 99};
    const std::vector<int32_t> prompt_b = {5, 17, 42, 88, 12, 99, 7, 31, 63};

    // Turn 1: warms prefix checkpoint for prompt_a
    GenerationStats st1;
    auto out1 = eng_cached.generate_with_stats(prompt_a, 4, SamplingConfig::greedy(), st1, 0);
    CHECK(out1.size() == prompt_a.size() + 4);
    CHECK(eng_cached.prefix_cache_hits() == 0);

    // Turn 2: extends prompt_a -> must hit prefix cache and match fresh prefill identically
    GenerationStats st2;
    auto out_cached = eng_cached.generate_with_stats(prompt_b, 8, SamplingConfig::greedy(), st2, 0);
    CHECK(eng_cached.prefix_cache_hits() == 1);

    GenerationStats st_fresh;
    auto out_fresh = eng_fresh.generate_with_stats(prompt_b, 8, SamplingConfig::greedy(), st_fresh, 0);
    CHECK(out_cached == out_fresh);

    // Check next-token logits parity after Turn 2
    auto logits_cached = eng_cached.forward({out_cached.back()}, static_cast<int>(out_cached.size()) - 1);
    auto logits_fresh  = eng_fresh.forward({out_fresh.back()}, static_cast<int>(out_fresh.size()) - 1);
    CHECK(logits_cached.size() == logits_fresh.size());
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < logits_cached.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs(logits_cached[i] - logits_fresh[i]));
    }
#ifdef CARBIDE_USE_SYCL
    CHECK(max_abs_diff < 1e-2f);
#else
    CHECK(max_abs_diff == 0.0f);
#endif

    // Clearing prefix cache forces a full prefill (hit count stays 1)
    eng_cached.clear_prefix_cache();
    GenerationStats st3;
    auto out_after_clear = eng_cached.generate_with_stats(prompt_b, 8, SamplingConfig::greedy(), st3, 0);
    CHECK(eng_cached.prefix_cache_hits() == 1);
    CHECK(out_after_clear == out_fresh);

    std::cout << "[PASS] test_qwen4_prefix_reuse_exactness (hits=1, max_abs_diff=" << max_abs_diff << ")\n";
}

static void test_gpu_sampled_decode_determinism() {
    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN4_HYBRID, QuantProfile::Q4_K_L);
    QwenEngine engine;
    CHECK(engine.init_synthetic(cfg, 1234));

    const std::vector<int32_t> prompt = {3, 19, 45, 71};
    SamplingConfig sc;
    sc.temperature = 0.7f;
    sc.top_k = 20;
    sc.top_p = 0.8f;
    sc.presence_penalty = 0.0f;
    sc.seed = 9999;

    GenerationStats st1, st2;
    auto out1 = engine.generate_with_stats(prompt, 16, sc, st1, 0);
    engine.clear_prefix_cache();
    auto out2 = engine.generate_with_stats(prompt, 16, sc, st2, 0);
    CHECK(out1.size() == prompt.size() + 16);
    CHECK(out1 == out2);
    for (int32_t tok : out1) {
        CHECK(tok >= 0 && tok < cfg.vocab_size);
    }

    sc.seed = 4242;
    sc.presence_penalty = 1.5f;
    GenerationStats st3;
    std::vector<int32_t> streamed;
    auto out3 = engine.generate_with_stats(prompt, 16, sc, st3, 0, [&](int32_t tok) {
        streamed.push_back(tok);
    });
    CHECK(out3.size() == prompt.size() + 16);
    CHECK(streamed.size() == 16);
    for (int i = 0; i < 16; ++i) {
        CHECK(streamed[i] == out3[prompt.size() + i]);
    }
    for (int32_t tok : out3) {
        CHECK(tok >= 0 && tok < cfg.vocab_size);
    }

    // Also test presence_penalty + streaming on MTP-2 verify path
    GenerationStats st4;
    std::vector<int32_t> streamed_mtp;
    auto out4 = engine.generate_with_stats(prompt, 12, sc, st4, 2, [&](int32_t tok) {
        streamed_mtp.push_back(tok);
    });
    CHECK(out4.size() == prompt.size() + 12);
    CHECK(streamed_mtp.size() == 12);

    std::cout << "[PASS] test_gpu_sampled_decode_determinism (16 tok + GPU presence_penalty + streaming)\n";
}

static void test_diagnose_mode() {
    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN4_HYBRID, QuantProfile::Q4_K_L);
    cfg.mtp_depth = 2;
    QwenEngine engine;
    CHECK(engine.init_synthetic(cfg, 909));

    std::vector<int32_t> prompt = {1, 11, 22, 33, 44, 55};
    GenerationStats st_off, st_l1, st_l2;

    engine.set_diagnose_level(DiagnoseLevel::OFF);
    auto out_off = engine.generate_with_stats(prompt, 8, SamplingConfig::greedy(), st_off, 2);
    engine.clear_prefix_cache();

    engine.set_diagnose_level(DiagnoseLevel::SUMMARY);
    auto out_l1 = engine.generate_with_stats(prompt, 8, SamplingConfig::greedy(), st_l1, 2);
    CHECK(out_l1 == out_off);
    const auto& r1 = engine.last_diagnose_report();
    CHECK(r1.level == DiagnoseLevel::SUMMARY);
    CHECK(!r1.graphs_bypassed);
    CHECK(r1.prefill_chunks >= 1);
    CHECK(r1.mtp_draft_calls > 0);
    CHECK(r1.mtp_verify_calls > 0);
    std::string j1 = r1.to_json(st_l1);
    CHECK(j1.find("\"level\":1") != std::string::npos);
    engine.clear_prefix_cache();

    engine.set_diagnose_level(DiagnoseLevel::OPS);
    auto out_l2 = engine.generate_with_stats(prompt, 8, SamplingConfig::greedy(), st_l2, 2);
    CHECK(out_l2 == out_off);
    const auto& r2 = engine.last_diagnose_report();
    CHECK(r2.level == DiagnoseLevel::OPS);
    CHECK(r2.graphs_bypassed);
    CHECK(r2.phase_ops_total_ms(DiagPhase::PREFILL) > 0.0);
    CHECK(r2.phase_ops_total_ms(DiagPhase::DECODE) > 0.0);
    CHECK(r2.phase_ops_total_ms(DiagPhase::MTP_DRAFT) > 0.0);
    std::string j2 = r2.to_json(st_l2);
    CHECK(j2.find("\"ops\":{") != std::string::npos);
    engine.set_diagnose_level(DiagnoseLevel::OFF);

    std::cout << "[PASS] test_diagnose_mode (Level 1 Summary + Level 2 Per-Op + exact token match)\n";
}

static void test_greedy_m4_vs_m5_parity() {
    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN4_HYBRID, QuantProfile::Q4_K_L);
    cfg.mtp_depth = 4;
    QwenEngine engine;
    CHECK(engine.init_synthetic(cfg, 1234));

    std::vector<int32_t> prompt = {1, 7, 13, 19, 25, 31};
    GenerationStats st0, st3, st4;

    auto out_m1 = engine.generate_with_stats(prompt, 12, SamplingConfig::greedy(), st0, 0);
    engine.clear_prefix_cache();
    auto out_d3 = engine.generate_with_stats(prompt, 12, SamplingConfig::greedy(), st3, 3); // M=4 verify
    engine.clear_prefix_cache();
    auto out_d4 = engine.generate_with_stats(prompt, 12, SamplingConfig::greedy(), st4, 4); // M=5 verify

    CHECK(out_d3 == out_m1);
    CHECK(out_d4 == out_m1);

    // Also verify dynamic MTP confidence cutoff (stops early on low-confidence drafts)
    engine.clear_prefix_cache();
    engine.set_mtp_conf_threshold(0.65f);
    GenerationStats st_dyn;
    auto out_dyn = engine.generate_with_stats(prompt, 12, SamplingConfig::greedy(), st_dyn, 4);
    engine.set_mtp_conf_threshold(0.0f);
    CHECK(out_dyn == out_m1);
    CHECK(st_dyn.mtp_drafted < st4.mtp_drafted);

    std::cout << "[PASS] test_greedy_m4_vs_m5_parity (M=1 vs M=4 vs M=5 vs dynamic-conf exact match)\n";
}

int main() {
    test_fp16_and_fp8_roundtrip();
    test_lossless_q4k_q6k_q8_repack_exactness();
    test_b60w4_container_roundtrip();
    test_q4_k_m_and_q4_k_l_end_to_end_models();
    test_qwen4_gdn_and_qsa_indexer();
    test_qwen4_gdn_speculative_rollback_exactness();
    test_qwen4_prefix_reuse_exactness();
    test_gpu_sampled_decode_determinism();
    test_diagnose_mode();
    test_greedy_m4_vs_m5_parity();
    std::cout << "\nAll Carbide engine tests passed!\n";
    return 0;
}
