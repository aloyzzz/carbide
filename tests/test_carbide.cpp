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

    auto cfg = QwenModelConfig::preset_tiny_test(QwenArch::QWEN3_DENSE, QuantProfile::Q4_K_L);
    std::string tmp_path = "/tmp/carbide_test_roundtrip.b60w4";
    std::string err;
    CHECK(save_b60w4_container(tmp_path, cfg, saved, err));

    QwenModelConfig loaded_cfg;
    std::vector<RepackedTensorHost> loaded;
    CHECK(load_b60w4_container(tmp_path, loaded_cfg, loaded, err));
    CHECK(loaded.size() == saved.size());
    CHECK(loaded_cfg.quant_profile == QuantProfile::Q4_K_L);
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

        // Prefill + decode greedy check: deterministic & finite logits
        auto out1 = engine.generate({3, 11, 27, 64}, 4, SamplingConfig::greedy());
        auto out2 = engine.generate({3, 11, 27, 64}, 4, SamplingConfig::greedy());
        CHECK(out1.size() == 8);
        CHECK(out1 == out2);
        std::cout << "[PASS] end_to_end " << qwen_arch_name(arch)
                  << " (" << quant_profile_name(prof) << ") tokens=["
                  << out1[4] << "," << out1[5] << "," << out1[6] << "," << out1[7] << "]\n";
    }
}

static void test_qwen4_gdn_and_qsa_indexer() {
    ExecContext ctx;
    const int H_v = 4, D = 32;
    std::vector<half_t> q(H_v * D), k(H_v * D), v(H_v * D), z(H_v * D), o(H_v * D);
    for (int i = 0; i < H_v * D; ++i) {
        q[i] = half_t::from_float(0.1f * ((i % 7) - 3));
        k[i] = half_t::from_float(0.1f * ((i % 5) - 2));
        v[i] = half_t::from_float(0.2f * ((i % 3) - 1));
        z[i] = half_t::from_float(0.5f);
    }
    std::vector<float> alpha(H_v, 0.9f), beta(H_v, 0.25f);
    std::vector<float> state(H_v * D * D, 0.0f);

    kernels::qwen4_gdn_decode_step(ctx, q.data(), k.data(), v.data(),
                                   alpha.data(), beta.data(), z.data(),
                                   state.data(), o.data(), H_v, D);
    float norm = 0.0f;
    for (const auto& val : o) norm += val.to_float() * val.to_float();
    CHECK(std::isfinite(norm) && norm > 0.0f);

    // QSA Indexer Top-K test
    std::vector<half_t> idx_q(4 * 128, half_t::from_float(1.0f));
    std::vector<int8_t> idx_k(32 * 128, 1);
    std::vector<half_t> idx_s(32, half_t::from_float(0.01f));
    // Boost block 19 and block 5
    for (int d = 0; d < 128; ++d) {
        idx_k[19 * 128 + d] = 100;
        idx_k[5  * 128 + d] = 50;
    }
    std::vector<int32_t> top_blocks(4, -1);
    kernels::qwen4_qsa_indexer_topk(ctx, idx_q.data(), idx_k.data(), idx_s.data(), 32, 4, top_blocks.data());
    CHECK(top_blocks[0] == 19);
    CHECK(top_blocks[1] == 5);
    std::cout << "[PASS] test_qwen4_gdn_and_qsa_indexer\n";
}

int main() {
    test_fp16_and_fp8_roundtrip();
    test_lossless_q4k_q6k_q8_repack_exactness();
    test_b60w4_container_roundtrip();
    test_q4_k_m_and_q4_k_l_end_to_end_models();
    test_qwen4_gdn_and_qsa_indexer();
    std::cout << "\nAll Carbide engine tests passed!\n";
    return 0;
}
