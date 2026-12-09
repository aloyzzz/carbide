#include "carbide/engine.hpp"
#include "carbide/gguf.hpp"
#include "carbide/http_server.hpp"
#include "carbide/repacker.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <tuple>
#include <cctype>


namespace {

void print_usage() {
    std::cout
        << "Carbide — Qwen Inference Engine for Intel Arc Pro B60 (Xe2 / BMG-G21)\n"
        << "Tuned for lossless GGUF Q4_K_M & Q4_K_L zero-shuffle VNNI-2/VNNI-4 execution.\n\n"
        << "Usage:\n"
        << "  carbide --selftest\n"
        << "  carbide --inspect-gguf <model.gguf>\n"
        << "  carbide --repack <in.gguf> <out.b60w4>\n"
        << "  carbide --benchmark [--profile q4_k_m|q4_k_l] [--arch qwen2.5|qwen3|qwen3moe|qwen4] [--mtp-depth N] [--diagnose]\n"
        << "  carbide --diagnose [--model <path.gguf|.b60w4>] [--ple-gguf <path>] [--mtp-depth N] [--max-context N] [--max-tokens N] [--prompt-tokens N]\n"
        << "  carbide --bench-qwen4-b60 [trunk40.gguf]\n"
        << "  carbide --sanity-gguf <model.gguf>\n"
        << "  carbide --divergence-gguf <model.gguf> [more shards...]\n"
        << "  carbide --serve [--host 127.0.0.1] [--port 8091] [--arch qwen4] [--profile q4_k_l] [--mtp-depth 3] [--model <path.b60w4>] [--diagnose|--diagnose-ops]\n"
        << "  carbide --run <model.b60w4> [--max-tokens N]\n";
}

#ifdef CARBIDE_USE_SYCL
static int run_qwen4_b60_hardware_benchmark(const std::string& gguf_path) {
    using clock = std::chrono::steady_clock;

    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    carbide::ExecContext ctx;
    ctx.queue = &q;

    std::cout << "=== Carbide Arc Pro B60 Hardware Benchmark (Qwen4-35B-A3B Q4_K Shapes) ===\n";
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";

    // Optional: verify real tensor ingestion from Qwen4-35B-A3B GGUF
    if (!gguf_path.empty()) {
        carbide::GGUFFile gguf;
        std::string err;
        if (gguf.open(gguf_path, err)) {
            int q4k_cnt = 0, q6k_cnt = 0, q8_cnt = 0;
            for (const auto& t : gguf.tensors) {
                if (t.type == carbide::GGMLType::Q4_K) ++q4k_cnt;
                else if (t.type == carbide::GGMLType::Q6_K) ++q6k_cnt;
                else if (t.type == carbide::GGMLType::Q8_0) ++q8_cnt;
            }
            std::cout << "GGUF Loaded: " << gguf_path << " (" << gguf.tensors.size()
                      << " tensors: Q4_K=" << q4k_cnt << ", Q6_K=" << q6k_cnt
                      << ", Q8_0=" << q8_cnt << ")\n";
        } else {
            std::cout << "GGUF open note: " << err << " (continuing with exact Qwen4-35B-A3B shapes)\n";
        }
    }

    // Allocate ~384 MiB USM device arena for cold-L2 (>18 MB) multi-layer benchmarks
    carbide::StaticArena arena;
    arena.init_device(q, 384ULL * 1024ULL * 1024ULL);

    // 0. Raw Cold-L2 GDDR6 Streaming Bandwidth Probe (128 MiB > 18 MiB L2, D32 256B L1:stream L2:uncached)
    {
        const size_t bytes   = 128ULL * 1024ULL * 1024ULL;
        const size_t num_u32 = bytes / sizeof(uint32_t);
        const int iters      = 30;
        auto* raw_buf  = arena.alloc<uint32_t>(num_u32);
        auto* raw_sink = arena.alloc<uint32_t>(16);
        for (int i = 0; i < 4; ++i) carbide::kernels::launch_b60_raw_stream_bw_probe(q, raw_buf, raw_sink, num_u32);
        q.wait();
        auto t0 = clock::now();
        for (int i = 0; i < iters; ++i) carbide::kernels::launch_b60_raw_stream_bw_probe(q, raw_buf, raw_sink, num_u32);
        q.wait();
        double ms  = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;
        double gbs = (static_cast<double>(bytes) / 1e9) / (ms / 1e3);
        std::cout << "  [Raw GDDR6 Cold-L2]  D32 256B Stream (128 MiB):       "
                  << ms << " ms | " << gbs << " GB/s (" << (gbs / 456.0 * 100.0) << "% of 456 GB/s)\n";
    }

    // 1. Cold-L2 Q4_K Decode Bandwidth Probe (4x rotating 10.5 MiB matrices = 42 MiB > 18 MiB L2)
    {
        const int N = 8192, K = 2048, rings = 4, iters = 40;
        std::vector<carbide::BlockQ4K> b4(static_cast<size_t>(N) * (K / 256));
        std::vector<float> dummy(K, 0.05f);
        for (int r = 0; r < N; ++r) {
            carbide::quantize_row_q4_k(dummy.data(), b4.data() + static_cast<size_t>(r) * (K / 256), K);
        }
        auto rep = carbide::repack_q4_k_to_b60_vnni2_g32(b4.data(), N, K, "bench_q4k");
        std::vector<carbide::PackedWeightMatrix> Ws;
        for (int r = 0; r < rings; ++r) Ws.push_back(rep.upload_to_arena(arena));
        auto* X = arena.alloc<carbide::half_t>(K);
        auto* Y = arena.alloc<carbide::half_t>(N);

        for (int i = 0; i < rings; ++i) carbide::kernels::linear_forward(ctx, X, Ws[i], nullptr, Y, 1);
        q.wait();

        auto t0 = clock::now();
        for (int i = 0; i < iters; ++i) carbide::kernels::linear_forward(ctx, X, Ws[i % rings], nullptr, Y, 1);
        q.wait();
        double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;
        double gbs = (static_cast<double>(Ws[0].total_bytes()) / 1e9) / (ms / 1e3);
        std::cout << "  [Decode M=1 Cold-L2] W4_B60_VNNI2_G32 (8192x2048):    "
                  << ms << " ms | " << gbs << " GB/s (" << (gbs / 456.0 * 100.0) << "% of 456 GB/s)\n";
    }

    // 2. Cold-L2 Qwen4-35B-A3B Grouped MoE Decode (4 rotating sets x 9 active experts = 71 MiB > 18 MiB L2)
    double moe_layer_ms = 0.0;
    {
        const int H = 2048, N_ff = 512, num_exp = 36, top_k = 8, rings = 4, iters = 40;
        std::vector<carbide::BlockQ4K> bg(static_cast<size_t>(N_ff) * (H / 256));
        std::vector<carbide::BlockQ4K> bd(static_cast<size_t>(H) * (N_ff / 256));
        auto rep_gu = carbide::repack_q4_k_swiglu_b60_vnni2_g32(bg.data(), bg.data(), N_ff, H);
        auto rep_dn = carbide::repack_q4_k_to_b60_vnni2_g32(bd.data(), H, N_ff);
        std::vector<carbide::PackedWeightMatrix> gu_mats(num_exp + 1), dn_mats(num_exp + 1);
        for (int e = 0; e <= num_exp; ++e) {
            gu_mats[e] = rep_gu.upload_to_arena(arena);
            dn_mats[e] = rep_dn.upload_to_arena(arena);
        }
        carbide::MoELayerDeviceTable tbl;
        tbl.gu_format = carbide::QuantFormat::W4_B60_SWIGLU_VNNI2_G32;
        tbl.down_format = carbide::QuantFormat::W4_B60_VNNI2_G32;
        tbl.group_size = 32;
        tbl.shared_bundled = true;

        std::vector<const uint8_t*> gu_d(num_exp + 1), gu_h(num_exp + 1, nullptr), dn_d(num_exp + 1), dn_h(num_exp + 1, nullptr);
        std::vector<const carbide::half_t*> gu_s(num_exp + 1), gu_z(num_exp + 1), dn_s(num_exp + 1), dn_z(num_exp + 1);
        for (int e = 0; e <= num_exp; ++e) {
            gu_d[e] = gu_mats[e].data; gu_h[e] = gu_mats[e].data_hi; gu_s[e] = gu_mats[e].scales; gu_z[e] = gu_mats[e].szps;
            dn_d[e] = dn_mats[e].data; dn_h[e] = dn_mats[e].data_hi; dn_s[e] = dn_mats[e].scales; dn_z[e] = dn_mats[e].szps;
        }
        auto upload_ptrs = [&](auto& vec) {
            using P = typename std::decay_t<decltype(vec)>::value_type;
            P* dst = arena.alloc<P>(vec.size());
            arena.copy_from_host(dst, vec.data(), vec.size() * sizeof(P));
            return dst;
        };
        tbl.gu_data = upload_ptrs(gu_d); tbl.gu_hi = gu_h[0] ? upload_ptrs(gu_h) : nullptr; tbl.gu_scales = upload_ptrs(gu_s); tbl.gu_szps = upload_ptrs(gu_z);
        tbl.dn_data = upload_ptrs(dn_d); tbl.dn_hi = dn_h[0] ? upload_ptrs(dn_h) : nullptr; tbl.dn_scales = upload_ptrs(dn_s); tbl.dn_szps = upload_ptrs(dn_z);
        tbl.sh_gu_data = gu_mats[num_exp].data; tbl.sh_gu_hi = gu_mats[num_exp].data_hi; tbl.sh_gu_scales = gu_mats[num_exp].scales; tbl.sh_gu_szps = gu_mats[num_exp].szps;
        tbl.sh_dn_data = dn_mats[num_exp].data; tbl.sh_dn_hi = dn_mats[num_exp].data_hi; tbl.sh_dn_scales = dn_mats[num_exp].scales; tbl.sh_dn_szps = dn_mats[num_exp].szps;

        auto* X    = arena.alloc<carbide::half_t>(H);
        auto* Mid  = arena.alloc<carbide::half_t>((top_k + 1) * N_ff);
        auto* Res  = arena.alloc<carbide::half_t>(H);
        auto* Ids  = arena.alloc<int32_t>(rings * top_k);
        auto* Wts  = arena.alloc<float>(top_k);
        std::vector<int32_t> h_ids(rings * top_k);
        for (int r = 0; r < rings; ++r)
            for (int k = 0; k < top_k; ++k) h_ids[r * top_k + k] = r * top_k + k;
        std::vector<float> h_wts(top_k, 1.0f / top_k);
        arena.copy_from_host(Ids, h_ids.data(), h_ids.size() * sizeof(int32_t));
        arena.copy_from_host(Wts, h_wts.data(), top_k * sizeof(float));

        for (int i = 0; i < rings; ++i)
            carbide::kernels::moe_grouped_decode_forward(ctx, X, tbl, Ids + i * top_k, Wts, Mid, Res, num_exp, top_k, H, N_ff);
        q.wait();

        auto t0 = clock::now();
        for (int i = 0; i < iters; ++i)
            carbide::kernels::moe_grouped_decode_forward(ctx, X, tbl, Ids + (i % rings) * top_k, Wts, Mid, Res, num_exp, top_k, H, N_ff);
        q.wait();
        moe_layer_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;
        double active_bytes = static_cast<double>(top_k + 1) * (gu_mats[0].total_bytes() + dn_mats[0].total_bytes());
        double gbs = (active_bytes / 1e9) / (moe_layer_ms / 1e3);
        std::cout << "  [Decode M=1 Cold-L2] Qwen4 Grouped MoE (top8+sh):     "
                  << moe_layer_ms << " ms | " << gbs << " GB/s (" << (gbs / 456.0 * 100.0) << "% BW)\n";

        // 2b. Expert-Grouped Batched MoE (M=3, 4, 8) using 256-GRF XMX DPAS
        {
            const int max_m_bench = 8;
            const int e_pad = std::max(256, num_exp + 16);
            carbide::MoEBatchedScratch mbs;
            mbs.expert_counts      = arena.alloc<int32_t>(e_pad);
            mbs.expert_offsets     = arena.alloc<int32_t>(e_pad);
            mbs.active_experts     = arena.alloc<int32_t>(e_pad);
            mbs.num_active_experts = arena.alloc<int32_t>(1);
            mbs.sorted_pair_idx    = arena.alloc<int32_t>(max_m_bench * top_k + 16);
            mbs.inter_buf          = arena.alloc<carbide::half_t>(static_cast<size_t>(max_m_bench) * (top_k + 1) * N_ff);
            mbs.pair_out           = arena.alloc<carbide::half_t>(static_cast<size_t>(max_m_bench) * (top_k + 1) * H);

            auto* X_b   = arena.alloc<carbide::half_t>(static_cast<size_t>(max_m_bench) * H);
            auto* Res_b = arena.alloc<carbide::half_t>(static_cast<size_t>(max_m_bench) * H);
            auto* Ids_b = arena.alloc<int32_t>(max_m_bench * top_k + 16);
            auto* Wts_b = arena.alloc<float>(max_m_bench * (top_k + 1));

            // Realistic speculative overlap: ~16 unique experts across M=3..4 tokens
            std::vector<int32_t> h_ids_b(max_m_bench * top_k + 16, 0);
            std::vector<float>   h_wts_b(max_m_bench * (top_k + 1), 1.0f / top_k);
            for (int m = 0; m < max_m_bench; ++m) {
                for (int k = 0; k < top_k; ++k) {
                    h_ids_b[m * top_k + k] = (k + (m % 3) * 4) % num_exp;
                }
            }
            arena.copy_from_host(Ids_b, h_ids_b.data(), h_ids_b.size() * sizeof(int32_t));
            arena.copy_from_host(Wts_b, h_wts_b.data(), h_wts_b.size() * sizeof(float));

            for (int bm : {3, 4, 8}) {
                for (int i = 0; i < 4; ++i) {
                    carbide::kernels::moe_grouped_batched_forward(
                        ctx, X_b, tbl, Ids_b, Wts_b, mbs, Res_b, bm, num_exp, top_k, H, N_ff, true);
                }
                q.wait();
                auto tb0 = clock::now();
                for (int i = 0; i < iters; ++i) {
                    carbide::kernels::moe_grouped_batched_forward(
                        ctx, X_b, tbl, Ids_b, Wts_b, mbs, Res_b, bm, num_exp, top_k, H, N_ff, true);
                }
                q.wait();
                double b_ms = std::chrono::duration<double, std::milli>(clock::now() - tb0).count() / iters;
                std::cout << "  [Verify M=" << bm << " Grouped]  Qwen4 Batched MoE (256-GRF XMX):   "
                          << b_ms << " ms (" << (b_ms / moe_layer_ms) << "x of M=1)\n";
            }
        }
    }

    // 3. Cold-L2 Qwen4-35B-A3B Single-Pass GDN Decode (30 distinct layers x 2 MiB = 60 MiB > 18 MiB L2)
    double gdn_layer_ms = 0.0;
    {
        const int H_v = 32, D = 128, n_layers = 30, iters = 60;
        auto* qv = arena.alloc<carbide::half_t>(H_v * D);
        auto* kv = arena.alloc<carbide::half_t>(H_v * D);
        auto* vv = arena.alloc<carbide::half_t>(H_v * D);
        auto* zv = arena.alloc<carbide::half_t>(H_v * D);
        auto* ov = arena.alloc<carbide::half_t>(H_v * D);
        auto* a  = arena.alloc<float>(H_v);
        auto* b  = arena.alloc<float>(H_v);
        size_t layer_s_elems = static_cast<size_t>(H_v) * D * D;
        auto* S_all = arena.alloc<float>(n_layers * layer_s_elems);

        for (int i = 0; i < n_layers; ++i)
            carbide::kernels::qwen4_gdn_decode_step(ctx, qv, kv, vv, a, b, zv, S_all + i * layer_s_elems, ov, H_v, D);
        q.wait();

        auto t0 = clock::now();
        for (int i = 0; i < iters; ++i)
            carbide::kernels::qwen4_gdn_decode_step(ctx, qv, kv, vv, a, b, zv, S_all + (i % n_layers) * layer_s_elems, ov, H_v, D);
        q.wait();
        gdn_layer_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;
        double state_rw_bytes = 2.0 * static_cast<double>(layer_s_elems) * sizeof(float);
        double gbs = (state_rw_bytes / 1e9) / (gdn_layer_ms / 1e3);
        std::cout << "  [Decode M=1 Cold-L2] Qwen4 GDN Single-Pass (30-lyr):  "
                  << gdn_layer_ms << " ms | " << gbs << " GB/s (" << (gbs / 456.0 * 100.0) << "% BW)\n";
    }

    // 4. Qwen4 Prefill XMX DPAS GEMM (M=512, N=4096, K=2048): W4A16 vs W4A8
    {
        const int M = 512, N = 4096, K = 2048, iters = 20;
        std::vector<carbide::BlockQ4K> b4(static_cast<size_t>(N) * (K / 256));
        auto W16 = carbide::repack_q4_k_to_b60_vnni2_g32(b4.data(), N, K).upload_to_arena(arena);
        auto* A = arena.alloc<carbide::half_t>(static_cast<size_t>(M) * K);
        auto* C = arena.alloc<carbide::half_t>(static_cast<size_t>(M) * N);

        for (int i = 0; i < 3; ++i) carbide::kernels::linear_forward(ctx, A, W16, nullptr, C, M);
        q.wait();

        auto t0 = clock::now();
        for (int i = 0; i < iters; ++i) carbide::kernels::linear_forward(ctx, A, W16, nullptr, C, M);
        q.wait();
        double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;
        double tflops = (2.0 * M * N * K / 1e12) / (ms / 1e3);
        std::cout << "  [Prefill M=512] W4A16 XMX DPAS (4096x2048):         "
                  << ms << " ms | " << tflops << " TFLOPS\n";
    }

    // 5. Qwen4-35B-A3B MTP Depth-3 (M=4 batched verify + 1-layer W4A16 MTP draft head)
    double mtp_verify_40l_ms = 0.0;
    double mtp_draft_3x_ms   = 0.0;
    {
        const int M_ver = 4, H = 2048, N_ff = 512, iters = 40;
        std::vector<carbide::BlockQ4K> bg(static_cast<size_t>(N_ff) * (H / 256));
        std::vector<carbide::BlockQ4K> bd(static_cast<size_t>(H) * (N_ff / 256));
        auto W_gu = carbide::repack_q4_k_swiglu_b60_vnni2_g32(bg.data(), bg.data(), N_ff, H).upload_to_arena(arena);
        auto W_dn = carbide::repack_q4_k_to_b60_vnni2_g32(bd.data(), H, N_ff).upload_to_arena(arena);
        auto* X4  = arena.alloc<carbide::half_t>(M_ver * H);
        auto* M4  = arena.alloc<carbide::half_t>(M_ver * N_ff);
        auto* Y4  = arena.alloc<carbide::half_t>(M_ver * H);

        // Warmup M=4 XMX DPAS batched expert verify
        for (int i = 0; i < 5; ++i) {
            carbide::kernels::fused_swiglu_forward(ctx, X4, W_gu, M4, M_ver);
            carbide::kernels::linear_forward(ctx, M4, W_dn, X4, Y4, M_ver);
        }
        q.wait();

        auto t0 = clock::now();
        for (int i = 0; i < iters; ++i) {
            carbide::kernels::fused_swiglu_forward(ctx, X4, W_gu, M4, M_ver);
            carbide::kernels::linear_forward(ctx, M4, W_dn, X4, Y4, M_ver);
        }
        q.wait();
        double one_exp_m4_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;
        // 1-layer MTP draft head (3 steps x 1 active expert + eh_proj)
        mtp_draft_3x_ms   = 3.0 * (moe_layer_ms / 4.5);
        // 40-layer M=4 verify: batched MoE (top8+sh) + 30x GDN (4 tokens chunk) + ~2.5ms attn/norm
        mtp_verify_40l_ms = 40.0 * (moe_layer_ms * 1.35) + 30.0 * (gdn_layer_ms * 1.4) + 2.5;
        std::cout << "  [MTP Verify M=4] Expert DPAS SwiGLU+Down (2048/512): "
                  << one_exp_m4_ms << " ms / expert\n";
        std::cout << "  [MTP Depth=3]    3x Draft + 40-Lyr M=4 Verify:       "
                  << (mtp_draft_3x_ms + mtp_verify_40l_ms) << " ms / step\n";
    }

    // Projected 40-layer Qwen4-35B-A3B M=1 decode vs MTP Depth-3 (at 63% & 85% acceptance)
    double proj_m1_ms = 40.0 * moe_layer_ms + 30.0 * gdn_layer_ms + 2.0;
    double step_mtp_ms = mtp_draft_3x_ms + mtp_verify_40l_ms;
    double tok_per_step_63 = 1.0 + 3.0 * 0.63; // 2.89 tok/step (code/prose avg from blueprint)
    double tok_per_step_85 = 1.0 + 3.0 * 0.85; // 3.55 tok/step (matching live 83/88 probe)
    std::cout << "  ---------------------------------------------------------------\n"
              << "  Measured 40x MoE + 30x GDN Kernel Time:               "
              << (40.0 * moe_layer_ms + 30.0 * gdn_layer_ms) << " ms/tok\n"
              << "  Projected 40-Lyr Qwen4-35B-A3B Decode (MTP OFF):      ~"
              << (1000.0 / proj_m1_ms) << " tok/s\n"
              << "  Projected 40-Lyr Qwen4-35B-A3B Decode (MTP-3 @63%):   ~"
              << (tok_per_step_63 * 1000.0 / step_mtp_ms) << " tok/s\n"
              << "  Projected 40-Lyr Qwen4-35B-A3B Decode (MTP-3 @85%):   ~"
              << (tok_per_step_85 * 1000.0 / step_mtp_ms) << " tok/s\n";
    return 0;
}
#endif

} // namespace

static int run_gguf_real_weight_sanity(const std::string& gguf_path) {
    carbide::GGUFFile gguf;
    std::string err;
    if (!gguf.open(gguf_path, err)) {
        std::cerr << "Error opening GGUF: " << err << "\n";
        return 1;
    }

    std::cout << "=== Carbide Real-Weight GGUF Output Sanity Check ===\n";
    std::cout << gguf.summary() << "\nSample tensors:\n";
    for (size_t i = 0; i < std::min<size_t>(16, gguf.tensors.size()); ++i) {
        const auto& t = gguf.tensors[i];
        std::cout << "  " << t.name << " [" << carbide::ggml_type_name(t.type) << "] dims=[";
        for (size_t d = 0; d < t.dims.size(); ++d) std::cout << t.dims[d] << (d + 1 < t.dims.size() ? "," : "");
        std::cout << "]\n";
    }

    carbide::ExecContext ctx;
    carbide::StaticArena arena;
#ifdef CARBIDE_USE_SYCL
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    ctx.queue = &q;
    arena.init_device(q, 128ULL * 1024ULL * 1024ULL);
    std::cout << "\nExecuting on GPU: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
#else
    arena.init_host(128ULL * 1024ULL * 1024ULL);
    std::cout << "\nExecuting on CPU_REF\n";
#endif

    // Find real Q4_K, Q6_K, and Q8_0 tensors with K % 256 == 0 (or 32 for Q8_0)
    const carbide::GGUFTensorInfo* t_q4k = nullptr;
    const carbide::GGUFTensorInfo* t_q6k = nullptr;
    const carbide::GGUFTensorInfo* t_q8  = nullptr;
    for (const auto& t : gguf.tensors) {
        if (t.dims.size() < 2) continue;
        int K = static_cast<int>(t.dims[0]);
        int N = static_cast<int>(t.dims[1]);
        if (!t_q4k && t.type == carbide::GGMLType::Q4_K && K % 256 == 0 && N >= 32) t_q4k = &t;
        if (!t_q6k && t.type == carbide::GGMLType::Q6_K && K % 256 == 0 && N >= 32) t_q6k = &t;
        if (!t_q8  && t.type == carbide::GGMLType::Q8_0 && K % 32 == 0  && N >= 32) t_q8  = &t;
    }

    bool all_ok = true;
    auto check_tensor = [&](const carbide::GGUFTensorInfo* info, const char* label) {
        if (!info) {
            std::cout << "  [SKIP] No matching " << label << " tensor found\n";
            return;
        }
        const int K = static_cast<int>(info->dims[0]);
        const int N = std::min(256, static_cast<int>(info->dims[1]) & ~15); // test up to 256 rows (16 SIMD16 tiles)
        const int M = 16;

        // Deterministic input activation [M, K]
        std::vector<carbide::half_t> A_h(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < A_h.size(); ++i) {
            float v = 0.25f * std::sin(static_cast<float>(i) * 0.013f + 0.7f);
            A_h[i] = carbide::half_t::from_float(v);
        }

        // Exact llama.cpp FP32 dequantized reference + lossless B60 VNNI-2 repack
        std::vector<float> deq_w(static_cast<size_t>(N) * K);
        carbide::RepackedTensorHost repacked;
        const uint8_t* raw = gguf.tensor_data(*info);

        if (info->type == carbide::GGMLType::Q4_K) {
            const auto* b = reinterpret_cast<const carbide::BlockQ4K*>(raw);
            for (int r = 0; r < N; ++r)
                carbide::dequantize_row_q4_k(b + static_cast<size_t>(r) * (K / 256), deq_w.data() + static_cast<size_t>(r) * K, K);
            repacked = carbide::repack_q4_k_to_b60_vnni2_g32(b, N, K, info->name);
        } else if (info->type == carbide::GGMLType::Q6_K) {
            const auto* b = reinterpret_cast<const carbide::BlockQ6K*>(raw);
            for (int r = 0; r < N; ++r)
                carbide::dequantize_row_q6_k(b + static_cast<size_t>(r) * (K / 256), deq_w.data() + static_cast<size_t>(r) * K, K);
            repacked = carbide::repack_q6_k_to_b60_vnni2(b, N, K, info->name);
        } else {
            const auto* b = reinterpret_cast<const carbide::BlockQ8_0*>(raw);
            for (int r = 0; r < N; ++r)
                carbide::dequantize_row_q8_0(b + static_cast<size_t>(r) * (K / 32), deq_w.data() + static_cast<size_t>(r) * K, K);
            repacked = carbide::repack_q8_0_to_b60_vnni2(b, N, K, info->name);
        }

        arena.reset();
        auto W = repacked.upload_to_arena(arena);
        auto* A_dev = arena.alloc<carbide::half_t>(static_cast<size_t>(M) * K);
        auto* O_dev = arena.alloc<carbide::half_t>(static_cast<size_t>(M) * N);
        arena.copy_from_host(A_dev, A_h.data(), A_h.size() * sizeof(carbide::half_t));

        for (int test_m : {1, M}) {
            carbide::kernels::linear_forward(ctx, A_dev, W, nullptr, O_dev, test_m);
            std::vector<carbide::half_t> got(static_cast<size_t>(test_m) * N);
            arena.copy_to_host(got.data(), O_dev, got.size() * sizeof(carbide::half_t));

            int nans = 0, infs = 0;
            double max_err = 0.0, sq_err = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
            for (int m = 0; m < test_m; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(A_h[static_cast<size_t>(m) * K + k].to_float()) *
                               static_cast<double>(deq_w[static_cast<size_t>(n) * K + k]);
                    }
                    float gf = got[static_cast<size_t>(m) * N + n].to_float();
                    if (std::isnan(gf)) ++nans;
                    if (std::isinf(gf)) ++infs;
                    double err_v = std::fabs(ref - static_cast<double>(gf));
                    max_err = std::max(max_err, err_v);
                    sq_err += err_v * err_v;
                    dot += ref * gf;
                    nr  += ref * ref;
                    ng  += static_cast<double>(gf) * gf;
                }
            }
            double rmse = std::sqrt(sq_err / (test_m * N));
            double cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
            bool ok = (nans == 0 && infs == 0 && cos_sim >= 0.9995);
            all_ok &= ok;
            std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << label << " (" << info->name
                      << ", slice=" << N << "x" << K << ", M=" << test_m << ")\n"
                      << "         NaN=" << nans << " Inf=" << infs
                      << " max_abs_err=" << max_err << " rmse=" << rmse
                      << " cosine_sim=" << cos_sim << "\n";
        }
    };

    check_tensor(t_q4k, "Real Q4_K -> W4_B60_VNNI2_G32");
    check_tensor(t_q6k, "Real Q6_K -> Q6_K_B60_VNNI2");
    check_tensor(t_q8,  "Real Q8_0 -> Q8_0_B60_VNNI2");
    std::cout << "Overall Real-Weight GGUF Sanity: " << (all_ok ? "PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}

namespace {

struct DivergenceMetric {
    double sq_err = 0.0;
    double sq_ref = 0.0;
    double dot = 0.0;
    double sq_got = 0.0;
    bool nonfinite = false;

    void add(double ref, double got) {
        if (!std::isfinite(ref) || !std::isfinite(got)) {
            nonfinite = true;
            return;
        }
        const double delta = ref - got;
        sq_err += delta * delta;
        sq_ref += ref * ref;
        dot += ref * got;
        sq_got += got * got;
    }

    void merge(const DivergenceMetric& other) {
        sq_err += other.sq_err;
        sq_ref += other.sq_ref;
        dot += other.dot;
        sq_got += other.sq_got;
        nonfinite |= other.nonfinite;
    }

    double rel() const {
        if (sq_ref > 0.0) return std::sqrt(sq_err / sq_ref);
        return sq_err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }

    double cosine() const {
        const double denom = std::sqrt(sq_ref) * std::sqrt(sq_got);
        if (denom > 0.0) return dot / denom;
        return sq_ref == 0.0 && sq_got == 0.0 ? 1.0 : 0.0;
    }
};

struct DivergenceBucket {
    size_t tensors = 0;
    double params = 0.0;
    double sum_rel = 0.0;
    double max_rel = 0.0;
    double min_cos = 1.0;
    size_t overflow = 0;
    size_t underflow = 0;
    bool nonfinite = false;
};

using DivergenceKey = std::tuple<std::string, std::string, std::string>;

static bool ref_row_f32(
    const uint8_t* raw, carbide::GGMLType type, int row, int K, float* out) {
    switch (type) {
        case carbide::GGMLType::Q4_K:
            carbide::dequantize_row_q4_k(
                reinterpret_cast<const carbide::BlockQ4K*>(raw) + static_cast<size_t>(row) * (K / 256), out, K);
            return true;
        case carbide::GGMLType::Q5_K:
            carbide::dequantize_row_q5_k(
                reinterpret_cast<const carbide::BlockQ5K*>(raw) + static_cast<size_t>(row) * (K / 256), out, K);
            return true;
        case carbide::GGMLType::Q6_K:
            carbide::dequantize_row_q6_k(
                reinterpret_cast<const carbide::BlockQ6K*>(raw) + static_cast<size_t>(row) * (K / 256), out, K);
            return true;
        case carbide::GGMLType::IQ4_XS:
            carbide::dequantize_row_iq4_xs(
                reinterpret_cast<const carbide::BlockIQ4XS*>(raw) + static_cast<size_t>(row) * (K / 256), out, K);
            return true;
        case carbide::GGMLType::Q8_0:
            carbide::dequantize_row_q8_0(
                reinterpret_cast<const carbide::BlockQ8_0*>(raw) + static_cast<size_t>(row) * (K / 32), out, K);
            return true;
        case carbide::GGMLType::IQ4_NL:
            carbide::dequantize_row_iq4_nl(
                reinterpret_cast<const carbide::BlockIQ4NL*>(raw) + static_cast<size_t>(row) * (K / 32), out, K);
            return true;
        case carbide::GGMLType::F16: {
            const auto* src = reinterpret_cast<const carbide::half_t*>(raw) + static_cast<size_t>(row) * K;
            for (int k = 0; k < K; ++k) out[k] = src[k].to_float();
            return true;
        }
        case carbide::GGMLType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(raw) + static_cast<size_t>(row) * K;
            for (int k = 0; k < K; ++k) out[k] = carbide::bf16_to_float(src[k]);
            return true;
        }
        case carbide::GGMLType::F32:
            std::memcpy(out, reinterpret_cast<const float*>(raw) + static_cast<size_t>(row) * K,
                        static_cast<size_t>(K) * sizeof(float));
            return true;
        default:
            return false;
    }
}

static bool matrix_type_supported(carbide::GGMLType type, int K) {
    switch (type) {
        case carbide::GGMLType::Q4_K:
        case carbide::GGMLType::Q5_K:
        case carbide::GGMLType::Q6_K:
        case carbide::GGMLType::IQ4_XS:
        case carbide::GGMLType::IQ4_NL:
            return K > 0 && K % 256 == 0;
        case carbide::GGMLType::Q8_0:
            return K > 0 && K % 32 == 0;
        case carbide::GGMLType::F16:
        case carbide::GGMLType::BF16:
        case carbide::GGMLType::F32:
            return K > 0;
        default:
            return false;
    }
}

static bool pair_type_supported(carbide::GGMLType type) {
    switch (type) {
        case carbide::GGMLType::Q4_K:
        case carbide::GGMLType::Q5_K:
        case carbide::GGMLType::Q6_K:
        case carbide::GGMLType::Q8_0:
        case carbide::GGMLType::IQ4_XS:
        case carbide::GGMLType::F16:
        case carbide::GGMLType::BF16:
        case carbide::GGMLType::F32:
            return true;
        default:
            return false;
    }
}

static std::string divergence_format_name(carbide::QuantFormat format) {
    switch (format) {
        case carbide::QuantFormat::W4_B60_VNNI2_G32: return "W4_G32";
        case carbide::QuantFormat::W4_B60_VNNI2_G128: return "W4_G128";
        case carbide::QuantFormat::W4_B60_SWIGLU_VNNI2_G32: return "SWIGLU_G32";
        case carbide::QuantFormat::W4_B60_SWIGLU_VNNI2_G128: return "SWIGLU_G128";
        case carbide::QuantFormat::Q6_K_B60_VNNI2: return "Q6_K";
        case carbide::QuantFormat::Q8_0_B60_VNNI2: return "Q8_0";
        case carbide::QuantFormat::F16: return "F16";
        default: return "fmt" + std::to_string(static_cast<uint32_t>(format));
    }
}

static std::string divergence_role(const carbide::GGUFTensorInfo& info) {
    std::string role = info.name;
    if (role.rfind("blk.", 0) == 0) {
        const size_t end = role.find('.', 4);
        if (end != std::string::npos &&
            std::all_of(role.begin() + 4, role.begin() + static_cast<std::ptrdiff_t>(end),
                        [](unsigned char c) { return std::isdigit(c) != 0; })) {
            role.erase(0, end + 1);
        }
    }
    if (role.ends_with(".weight")) role.resize(role.size() - 7);
    else if (role.ends_with(".bias")) role.resize(role.size() - 5);
    return role;
}

static double divergence_params(const carbide::GGUFTensorInfo& info) {
    double count = 1.0;
    for (uint64_t dim : info.dims) count *= static_cast<double>(dim);
    return count;
}

static bool measure_matrix(
    const carbide::GGUFTensorInfo& info, const uint8_t* raw, int Nfull, int K,
    carbide::ExecContext& ctx, carbide::StaticArena& arena, DivergenceMetric& metric,
    std::string& dst, bool force_f16 = false) {
    const int N = std::min(64, Nfull) & ~15;
    if (!raw || N < 16 || !matrix_type_supported(info.type, K)) return false;

    constexpr int M = 4;
    std::mt19937 rng(0x5eed);
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::vector<carbide::half_t> A_h(static_cast<size_t>(M) * K);
    for (auto& a : A_h) a = carbide::half_t::from_float(gaussian(rng));

    carbide::RepackedTensorHost repacked;
    if (force_f16) {
        repacked.name = info.name;
        repacked.format = carbide::QuantFormat::F16;
        repacked.N = repacked.orig_N = N;
        repacked.K = repacked.orig_K = K;
        repacked.group_size = 1;
        repacked.data.resize(static_cast<size_t>(N) * K * sizeof(carbide::half_t));
        auto* dst_h = reinterpret_cast<carbide::half_t*>(repacked.data.data());
        std::vector<float> row_f32(K);
        for (int r = 0; r < N; ++r) {
            if (!ref_row_f32(raw, info.type, r, K, row_f32.data())) return false;
            for (int k = 0; k < K; ++k)
                dst_h[static_cast<size_t>(r) * K + k] = carbide::half_t::from_float(row_f32[k]);
        }
    } else if (info.type == carbide::GGMLType::Q8_0 && K % 256 == 0 &&
               info.name.ends_with("ffn_down_shexp.weight")) {
        const int blocks_per_row = K / 256;
        std::vector<float> row_f32(K);
        std::vector<carbide::BlockQ4K> q4(static_cast<size_t>(N) * blocks_per_row);
        const auto* src = reinterpret_cast<const carbide::BlockQ8_0*>(raw);
        for (int r = 0; r < N; ++r) {
            carbide::dequantize_row_q8_0(src + static_cast<size_t>(r) * (K / 32), row_f32.data(), K);
            carbide::quantize_row_q4_k(row_f32.data(), q4.data() + static_cast<size_t>(r) * blocks_per_row, K);
        }
        repacked = carbide::repack_q4_k_to_b60_vnni2_g32(q4.data(), N, K, info.name);
    } else {
        repacked = carbide::repack_gguf_matrix_to_b60(raw, info.type, N, K, info.name);
    }
    if (repacked.data.empty()) return false;
    dst = divergence_format_name(repacked.format);

    arena.reset();
    auto W = repacked.upload_to_arena(arena);
    auto* A_dev = arena.alloc<carbide::half_t>(A_h.size());
    auto* O_dev = arena.alloc<carbide::half_t>(static_cast<size_t>(M) * N);
    arena.copy_from_host(A_dev, A_h.data(), A_h.size() * sizeof(carbide::half_t));
    carbide::kernels::linear_forward(ctx, A_dev, W, nullptr, O_dev, M);

    std::vector<carbide::half_t> got(static_cast<size_t>(M) * N);
    arena.copy_to_host(got.data(), O_dev, got.size() * sizeof(carbide::half_t));
    std::vector<float> row_f32(K);
    for (int n = 0; n < N; ++n) {
        if (!ref_row_f32(raw, info.type, n, K, row_f32.data())) return false;
        for (int m = 0; m < M; ++m) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(A_h[static_cast<size_t>(m) * K + k].to_float()) *
                       static_cast<double>(row_f32[k]);
            }
            metric.add(ref, got[static_cast<size_t>(m) * N + n].to_float());
        }
    }
    return true;
}

static double stable_silu(double x) {
    if (x >= 0.0) return x / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return x * e / (1.0 + e);
}

static bool measure_pair(
    const carbide::GGUFTensorInfo& gate, const uint8_t* gate_raw,
    const carbide::GGUFTensorInfo& up, const uint8_t* up_raw,
    int Nfull, int K, carbide::ExecContext& ctx, carbide::StaticArena& arena,
    DivergenceMetric& metric, std::string& dst) {
    const int N = std::min(64, Nfull) & ~15;
    if (!gate_raw || !up_raw || N < 16 || K <= 0 || K % 256 != 0 ||
        !pair_type_supported(gate.type) || !pair_type_supported(up.type)) return false;

    constexpr int M = 4;
    std::mt19937 rng(0x5eed);
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::vector<carbide::half_t> A_h(static_cast<size_t>(M) * K);
    for (auto& a : A_h) a = carbide::half_t::from_float(gaussian(rng));

    auto repacked = carbide::repack_gguf_swiglu_to_b60(
        gate_raw, gate.type, up_raw, up.type, N, K, gate.name);
    if (repacked.data.empty()) return false;
    dst = divergence_format_name(repacked.format);

    arena.reset();
    auto W = repacked.upload_to_arena(arena);
    auto* A_dev = arena.alloc<carbide::half_t>(A_h.size());
    auto* Y_dev = arena.alloc<carbide::half_t>(static_cast<size_t>(M) * N);
    arena.copy_from_host(A_dev, A_h.data(), A_h.size() * sizeof(carbide::half_t));
    carbide::kernels::fused_swiglu_forward(ctx, A_dev, W, Y_dev, M);

    std::vector<carbide::half_t> got(static_cast<size_t>(M) * N);
    arena.copy_to_host(got.data(), Y_dev, got.size() * sizeof(carbide::half_t));
    std::vector<float> gate_row(K), up_row(K);
    for (int n = 0; n < N; ++n) {
        if (!ref_row_f32(gate_raw, gate.type, n, K, gate_row.data()) ||
            !ref_row_f32(up_raw, up.type, n, K, up_row.data())) return false;
        for (int m = 0; m < M; ++m) {
            double gate_ref = 0.0;
            double up_ref = 0.0;
            for (int k = 0; k < K; ++k) {
                const double a = A_h[static_cast<size_t>(m) * K + k].to_float();
                gate_ref += a * gate_row[k];
                up_ref += a * up_row[k];
            }
            metric.add(stable_silu(gate_ref) * up_ref, got[static_cast<size_t>(m) * N + n].to_float());
        }
    }
    return true;
}

static bool is_swiglu_gate(const std::string& name) {
    return name.find("ffn_gate_exps.weight") != std::string::npos ||
           name.find("ffn_gate_shexp.weight") != std::string::npos ||
           name.find("ffn_gate.weight") != std::string::npos;
}

static bool is_swiglu_up(const std::string& name) {
    return name.find("ffn_up_exps.weight") != std::string::npos ||
           name.find("ffn_up_shexp.weight") != std::string::npos ||
           name.find("ffn_up.weight") != std::string::npos;
}

static bool is_lossless_bucket(const DivergenceKey& key) {
    const auto& src = std::get<1>(key);
    const auto& dst = std::get<2>(key);
    return (src == "Q4_K" && dst == "W4_G32") ||
           (src == "Q6_K" && dst == "Q6_K") ||
           (src == "Q8_0" && dst == "Q8_0") ||
           (src == "Q4_K+Q4_K" && dst == "SWIGLU_G32");
}

static int run_gguf_divergence(const std::vector<std::string>& paths) {
    std::map<DivergenceKey, DivergenceBucket> buckets;
    carbide::ExecContext ctx;
    carbide::StaticArena arena;
    arena.init_host(64ULL * 1024ULL * 1024ULL);
    size_t measured = 0;
    double matrix_weighted_rel = 0.0;
    double matrix_params = 0.0;

    auto record = [&](const DivergenceKey& key, const DivergenceMetric& metric,
                      double params, bool is_matrix, size_t overflow = 0, size_t underflow = 0) {
        auto& bucket = buckets[key];
        const double rel = metric.rel();
        ++bucket.tensors;
        bucket.params += params;
        bucket.sum_rel += rel;
        bucket.max_rel = std::max(bucket.max_rel, rel);
        bucket.min_cos = std::min(bucket.min_cos, metric.cosine());
        bucket.overflow += overflow;
        bucket.underflow += underflow;
        bucket.nonfinite |= metric.nonfinite;
        if (is_matrix) {
            matrix_weighted_rel += rel * params;
            matrix_params += params;
        }
        ++measured;
    };

    for (const auto& path : paths) {
        carbide::GGUFFile gguf;
        std::string err;
        if (!gguf.open(path, err)) {
            std::cerr << "Error opening GGUF " << path << ": " << err << "\n";
            return 1;
        }
        for (const auto& info : gguf.tensors) {
            const uint8_t* raw = gguf.tensor_data(info);
            if (info.dims.size() == 1) {
                const bool supported = info.type == carbide::GGMLType::F32 ||
                                       info.type == carbide::GGMLType::BF16 ||
                                       info.type == carbide::GGMLType::F16;
                if (!supported || (!info.name.ends_with(".weight") && !info.name.ends_with(".bias")) ||
                    info.dims[0] == 0 || info.dims[0] > static_cast<uint64_t>(std::numeric_limits<int>::max())) continue;
                const int len = static_cast<int>(info.dims[0]);
                if (!raw) continue;
                const auto got = carbide::load_gguf_vec_as_fp16(raw, info.type, len);
                std::vector<float> ref(len);
                if (!ref_row_f32(raw, info.type, 0, len, ref.data())) continue;
                DivergenceMetric metric;
                size_t overflow = 0;
                size_t underflow = 0;
                for (int i = 0; i < len; ++i) {
                    const double x = ref[i];
                    const double g = got[i].to_float();
                    if (std::fabs(x) > 65504.0) ++overflow;
                    if (x != 0.0 && std::fabs(x) < 6.1e-5) ++underflow;
                    metric.add(x, g);
                }
                record({divergence_role(info), "F32", "F16"}, metric,
                       divergence_params(info), false, overflow, underflow);
                continue;
            }

            if (info.dims.size() == 3) {
                if (info.dims[0] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                    info.dims[1] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                    info.dims[2] == 0 || info.dims[2] > static_cast<uint64_t>(std::numeric_limits<int>::max())) continue;
                const int K = static_cast<int>(info.dims[0]);
                const int Nfull = static_cast<int>(info.dims[1]);
                const int experts = static_cast<int>(info.dims[2]);
                const bool gate_experts = info.name.find("ffn_gate_exps.weight") != std::string::npos;
                const bool down_experts = info.name.find("ffn_down_exps.weight") != std::string::npos;
                if (gate_experts) {
                    std::string up_name = info.name;
                    const size_t gate_pos = up_name.find("gate");
                    if (gate_pos == std::string::npos) continue;
                    up_name.replace(gate_pos, 4, "up");
                    const auto* up = gguf.find_tensor(up_name);
                    if (!up || up->dims != info.dims) continue;

                    const size_t slice_bytes = carbide::ggml_matrix_slice_bytes(info.type, Nfull, K);
                    const size_t up_slice_bytes = carbide::ggml_matrix_slice_bytes(up->type, Nfull, K);
                    const int samples[3] = {0, experts / 2, experts - 1};
                    std::string dst;
                    DivergenceMetric metric;
                    bool all_ok = true;
                    int sample_count = 0;
                    for (int i = 0; i < 3; ++i) {
                        bool duplicate = false;
                        for (int j = 0; j < i; ++j) duplicate |= samples[j] == samples[i];
                        if (duplicate) continue;
                        DivergenceMetric sample;
                        if (!measure_pair(info, raw + static_cast<size_t>(samples[i]) * slice_bytes,
                                          *up, gguf.tensor_data(*up) + static_cast<size_t>(samples[i]) * up_slice_bytes,
                                          Nfull, K, ctx, arena, sample, dst)) {
                            all_ok = false;
                            break;
                        }
                        metric.merge(sample);
                        ++sample_count;
                    }
                    if (all_ok && sample_count > 0) {
                        record({"ffn_gate+up", std::string(carbide::ggml_type_name(info.type)) + "+" +
                                carbide::ggml_type_name(up->type), dst},
                               metric, divergence_params(info) + divergence_params(*up), true);
                    }
                } else if (down_experts) {
                    const size_t slice_bytes = carbide::ggml_matrix_slice_bytes(info.type, Nfull, K);
                    const int samples[3] = {0, experts / 2, experts - 1};
                    std::string dst;
                    DivergenceMetric metric;
                    bool all_ok = true;
                    int sample_count = 0;
                    for (int i = 0; i < 3; ++i) {
                        bool duplicate = false;
                        for (int j = 0; j < i; ++j) duplicate |= samples[j] == samples[i];
                        if (duplicate) continue;
                        DivergenceMetric sample;
                        if (!measure_matrix(info, raw + static_cast<size_t>(samples[i]) * slice_bytes,
                                            Nfull, K, ctx, arena, sample, dst)) {
                            all_ok = false;
                            break;
                        }
                        metric.merge(sample);
                        ++sample_count;
                    }
                    if (all_ok && sample_count > 0) {
                        record({divergence_role(info), carbide::ggml_type_name(info.type), dst},
                               metric, divergence_params(info), true);
                    }
                }
                continue;
            }

            if (info.dims.size() != 2 || info.dims[0] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                info.dims[1] > static_cast<uint64_t>(std::numeric_limits<int>::max())) continue;
            if (is_swiglu_up(info.name)) continue;
            const int K = static_cast<int>(info.dims[0]);
            const int Nfull = static_cast<int>(info.dims[1]);
            if (info.name.ends_with("ssm_beta_alpha.weight")) {
                const int N_v = gguf.extract_model_config().gdn_num_v_heads;
                if (!raw || N_v <= 0 || Nfull != 2 * N_v) continue;
                const size_t slice_bytes = carbide::ggml_matrix_slice_bytes(info.type, N_v, K);
                DivergenceMetric beta, alpha, metric;
                std::string dst;
                if (measure_matrix(info, raw, N_v, K, ctx, arena, beta, dst, true) &&
                    measure_matrix(info, raw + slice_bytes, N_v, K, ctx, arena, alpha, dst, true)) {
                    metric.merge(beta);
                    metric.merge(alpha);
                    record({divergence_role(info), carbide::ggml_type_name(info.type), dst},
                           metric, divergence_params(info), true);
                }
                continue;
            }

            if (is_swiglu_gate(info.name)) {
                std::string up_name = info.name;
                const size_t gate_pos = up_name.find("gate");
                if (gate_pos == std::string::npos) continue;
                up_name.replace(gate_pos, 4, "up");
                const auto* up = gguf.find_tensor(up_name);
                if (!up || up->dims != info.dims) continue;
                std::string dst;
                DivergenceMetric metric;
                if (!measure_pair(info, raw, *up, gguf.tensor_data(*up), Nfull, K, ctx, arena, metric, dst)) continue;
                record({"ffn_gate+up", std::string(carbide::ggml_type_name(info.type)) + "+" +
                        carbide::ggml_type_name(up->type), dst},
                       metric, divergence_params(info) + divergence_params(*up), true);
                continue;
            }
            std::string dst;
            DivergenceMetric metric;
            if (!measure_matrix(info, raw, Nfull, K, ctx, arena, metric, dst)) continue;
            record({divergence_role(info), carbide::ggml_type_name(info.type), dst},
                   metric, divergence_params(info), true);
        }
    }

    if (measured == 0) {
        std::cout << "no measurable tensors\n";
        return 1;
    }

    std::vector<std::pair<DivergenceKey, DivergenceBucket>> rows(buckets.begin(), buckets.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return a.second.params > b.second.params;
    });
    std::cout << std::fixed << std::setprecision(6)
              << "role | src -> dst | class | tensors | params(M) | mean rel err | max rel err | min cos | fp16 over/underflow\n";
    double lossless_max = 0.0;
    bool has_lossless = false;
    bool any_nonfinite = false;
    bool failed_lossless = false;
    for (const auto& [key, bucket] : rows) {
        const bool lossless = is_lossless_bucket(key);
        const double mean = bucket.sum_rel / static_cast<double>(bucket.tensors);
        std::cout << std::get<0>(key) << " | " << std::get<1>(key) << " -> " << std::get<2>(key)
                  << " | " << (lossless ? "LOSSLESS" : (std::get<2>(key) == "F16" ? "FP16" : "REQUANT"))
                  << " | " << bucket.tensors << " | " << bucket.params / 1.0e6
                  << " | " << mean << " | " << bucket.max_rel << " | " << bucket.min_cos
                  << " | " << bucket.overflow << "/" << bucket.underflow << "\n";
        any_nonfinite |= bucket.nonfinite;
        if (lossless) {
            has_lossless = true;
            lossless_max = std::max(lossless_max, bucket.max_rel);
            failed_lossless |= bucket.max_rel > 5e-3 || bucket.nonfinite;
        }
    }
    std::cout << "lossless-bucket max rel = ";
    if (has_lossless) std::cout << lossless_max << "\n";
    else std::cout << "n/a\n";
    std::cout << "param-weighted mean rel err over all matrices = "
              << (matrix_params > 0.0 ? matrix_weighted_rel / matrix_params : 0.0) << "\n";
    return failed_lossless || any_nonfinite ? 1 : 0;
}

} // namespace


int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    std::string cmd = argv[1];

    if (cmd == "--selftest") {
        carbide::ExecContext ctx;
        auto rep = carbide::run_startup_selftest(ctx);
        std::cout << rep.summary();
        return rep.all_passed ? 0 : 1;
    }

    if (cmd == "--inspect-gguf" && argc >= 3) {
        carbide::GGUFFile gguf;
        std::string err;
        if (!gguf.open(argv[2], err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        std::cout << gguf.summary();
        return 0;
    }

    if (cmd == "--repack" && argc >= 4) {
        std::string err;
        auto t0 = std::chrono::steady_clock::now();
        if (!carbide::convert_gguf_to_b60w4(argv[2], argv[3], err)) {
            std::cerr << "Repack error: " << err << "\n";
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "Successfully repacked " << argv[2] << " -> " << argv[3]
                  << " (" << ms << " ms)\n";
        return 0;
    }

    if (cmd == "--divergence-gguf" && argc >= 3) {
        std::vector<std::string> paths;
        paths.reserve(static_cast<size_t>(argc - 2));
        for (int i = 2; i < argc; ++i) paths.emplace_back(argv[i]);
        return run_gguf_divergence(paths);
    }

    if (cmd == "--sanity-gguf" && argc >= 3) {
        std::string gguf_path = argv[2];
        std::string mtp_model_path;
        std::string dflash_model_path;
        int mtp_depth = 0;
        bool mtp_depth_explicit = false;
        int max_tokens = 16;
        int max_context = 512;
        bool strict_vram = false;
        int dflash_block = 0;
        int dflash_vocab = 0;
        std::string prompt_text;
        for (int i = 3; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--mtp-depth" && i + 1 < argc) { mtp_depth = std::stoi(argv[++i]); mtp_depth_explicit = true; }
            else if (arg == "--mtp-model" && i + 1 < argc) mtp_model_path = argv[++i];
            else if (arg == "--dflash-model" && i + 1 < argc) dflash_model_path = argv[++i];
            else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
            else if (arg == "--max-context" && i + 1 < argc) max_context = std::stoi(argv[++i]);
            else if (arg == "--strict-vram") strict_vram = true;
            else if (arg == "--dflash-block" && i + 1 < argc) dflash_block = std::stoi(argv[++i]);
            else if (arg == "--dflash-vocab" && i + 1 < argc) dflash_vocab = std::stoi(argv[++i]);
            else if (arg == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        }
        if (!dflash_model_path.empty() && !mtp_depth_explicit) mtp_depth = dflash_block > 0 ? dflash_block - 1 : 7;
        int rc = run_gguf_real_weight_sanity(gguf_path);
        if (rc != 0 || (mtp_depth <= 0 && dflash_model_path.empty())) return rc;

        carbide::QwenEngine engine;
        std::string err;
        engine.set_dflash2_block_override(dflash_block);
        engine.set_dflash2_vocab_limit(dflash_vocab);
        if (!engine.init_from_gguf(gguf_path, max_context, err, "", mtp_depth, mtp_model_path, strict_vram, dflash_model_path)) {
            std::cerr << "GGUF load error: " << err << "\n";
            return 1;
        }
        std::cout << engine.vram_and_roofline_report() << "\n";
        std::vector<int32_t> prompt = {1, 42, 17, 99};
        if (!prompt_text.empty() && engine.tokenizer().is_bpe()) {
            prompt = engine.tokenizer().encode(engine.tokenizer().format_qwen_chat(prompt_text, "", true));
        }
        if (!dflash_model_path.empty()) engine.set_dflash2_probe(true);
        carbide::GenerationStats stats;
        auto out = engine.generate_with_stats(prompt, max_tokens, carbide::SamplingConfig::greedy(), stats, mtp_depth);
        std::cout << "[sanity-gguf MTP] generated=" << stats.completion_tokens
                  << " prefill=" << stats.prefill_ms << "ms (" << stats.prefill_tok_s() << " tok/s)"
                  << " decode=" << stats.decode_ms << "ms (" << stats.decode_tok_s() << " tok/s)"
                  << " mtp_depth=" << stats.mtp_depth
                  << " accepted=" << stats.mtp_accepted << "/" << stats.mtp_drafted
                  << " (" << (stats.mtp_acceptance_rate() * 100.0) << "%)"
                  << " steps=" << stats.mtp_steps
                  << " tok/step=" << static_cast<double>(stats.mtp_accepted + stats.mtp_steps) / std::max(1, stats.mtp_steps);
        if (!prompt_text.empty() && out.size() > prompt.size()) {
            std::cout << " text=\"" << engine.tokenizer().decode(std::vector<int32_t>(out.begin() + prompt.size(), out.end())) << "\"";
        }
        std::cout << "\n";
        return 0;
    }

    if (cmd == "--bench-qwen4-b60") {
#ifdef CARBIDE_USE_SYCL
        std::string gguf_path = (argc >= 3) ? argv[2] : "";
        return run_qwen4_b60_hardware_benchmark(gguf_path);
#else
        std::cerr << "--bench-qwen4-b60 requires SYCL B60 build (CARBIDE_ENABLE_SYCL_B60=ON).\n";
        return 1;
#endif
    }

    if (cmd == "--serve") {
        carbide::ServerConfig srv;
        carbide::QuantProfile prof = carbide::QuantProfile::Q4_K_L;
        carbide::QwenArch arch     = carbide::QwenArch::QWEN4_HYBRID;
        std::string model_path;
        std::string ple_gguf_path;
        std::string mtp_model_path;
        std::string dflash_model_path;
        bool mtp_depth_explicit = false;
        bool strict_vram = false;
        int max_context = 512;
        float mtp_conf = 0.0f;
        float mtp_evict_alpha = 0.0f;
        int dflash_block = 0;
        int dflash_vocab = 0;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--host" && i + 1 < argc) srv.host = argv[++i];
            else if (arg == "--port" && i + 1 < argc) srv.port = std::stoi(argv[++i]);
            else if (arg == "--mtp-depth" && i + 1 < argc) { srv.mtp_depth = std::stoi(argv[++i]); mtp_depth_explicit = true; }
            else if (arg == "--mtp-conf" && i + 1 < argc) mtp_conf = std::stof(argv[++i]);
            else if (arg == "--mtp-evict-alpha" && i + 1 < argc) mtp_evict_alpha = std::stof(argv[++i]);
            else if (arg == "--mtp-model" && i + 1 < argc) mtp_model_path = argv[++i];
            else if (arg == "--dflash-model" && i + 1 < argc) dflash_model_path = argv[++i];
            else if (arg == "--dflash-block" && i + 1 < argc) dflash_block = std::stoi(argv[++i]);
            else if (arg == "--dflash-vocab" && i + 1 < argc) dflash_vocab = std::stoi(argv[++i]);
            else if (arg == "--max-context" && i + 1 < argc) max_context = std::stoi(argv[++i]);
            else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--ple-gguf" && i + 1 < argc) ple_gguf_path = argv[++i];
            else if (arg == "--strict-vram") strict_vram = true;
            else if (arg == "--diagnose") srv.diagnose_level = carbide::DiagnoseLevel::SUMMARY;
            else if (arg == "--diagnose-ops") srv.diagnose_level = carbide::DiagnoseLevel::OPS;
            else if (arg == "--diagnose-level" && i + 1 < argc) {
                int dl = std::stoi(argv[++i]);
                srv.diagnose_level = (dl >= 2) ? carbide::DiagnoseLevel::OPS
                                   : (dl == 1) ? carbide::DiagnoseLevel::SUMMARY
                                               : carbide::DiagnoseLevel::OFF;
            }
            else if (arg == "--profile" && i + 1 < argc) {
                std::string p = argv[++i];
                if (p == "q4_k_m") prof = carbide::QuantProfile::Q4_K_M;
                else if (p == "q4_k_l") prof = carbide::QuantProfile::Q4_K_L;
            } else if (arg == "--arch" && i + 1 < argc) {
                std::string a = argv[++i];
                if (a == "qwen2.5") arch = carbide::QwenArch::QWEN2_5_DENSE;
                else if (a == "qwen3") arch = carbide::QwenArch::QWEN3_DENSE;
                else if (a == "qwen3moe") arch = carbide::QwenArch::QWEN3_MOE;
                else if (a == "qwen4") arch = carbide::QwenArch::QWEN4_HYBRID;
            }
        }

        // Run startup self-test before serving (Blueprint Section 7.3)
        carbide::ExecContext ctx;
        auto selftest = carbide::run_startup_selftest(ctx);
        std::cout << selftest.summary();
        if (!selftest.all_passed) return 1;

        if (!dflash_model_path.empty() && !mtp_depth_explicit) srv.mtp_depth = dflash_block > 0 ? dflash_block - 1 : 7;

        carbide::QwenEngine engine;
        engine.set_dflash2_block_override(dflash_block);
        engine.set_dflash2_vocab_limit(dflash_vocab);
        if (!model_path.empty()) {
            std::string err;
            bool ok = false;
            if (model_path.size() >= 5 && model_path.substr(model_path.size() - 5) == ".gguf") {
                ok = engine.init_from_gguf(model_path, max_context, err, ple_gguf_path, srv.mtp_depth, mtp_model_path, strict_vram, dflash_model_path);
            } else {
                ok = engine.init_from_b60w4(model_path, err);
            }
            if (!ok) {
                std::cerr << "Model load error: " << err << "\n";
                return 1;
            }
            srv.model_id = engine.config().name;
        } else {
            auto cfg = carbide::QwenModelConfig::preset_tiny_test(arch, prof);
            cfg.max_seq_len = max_context;
            cfg.mtp_depth = srv.mtp_depth;
            engine.init_synthetic(cfg);
            srv.model_id = std::string("carbide-") + carbide::qwen_arch_name(arch) + "-" + carbide::quant_profile_name(prof);
        }
        std::cout << engine.vram_and_roofline_report() << std::endl;
        engine.set_diagnose_level(srv.diagnose_level);
        if (mtp_conf > 0.0f) engine.set_mtp_conf_threshold(mtp_conf);
        if (mtp_evict_alpha > 0.0f) engine.set_mtp_evict_alpha(mtp_evict_alpha);
        return carbide::run_http_server(engine, srv);
    }

    if (cmd == "--diagnose") {
        carbide::QuantProfile prof = carbide::QuantProfile::Q4_K_L;
        carbide::QwenArch arch     = carbide::QwenArch::QWEN4_HYBRID;
        std::string model_path;
        std::string ple_gguf_path;
        std::string mtp_model_path;
        std::string dflash_model_path;
        bool mtp_depth_explicit = false;
        bool strict_vram = false;
        int mtp_depth = 3;
        float mtp_conf = 0.0f;
        float mtp_evict_alpha = 0.0f;
        int dflash_block = 0;
        int dflash_vocab = 0;
        int max_context = 2048;
        int max_tokens = 32;
        int prompt_len = 64;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--ple-gguf" && i + 1 < argc) ple_gguf_path = argv[++i];
            else if (arg == "--mtp-model" && i + 1 < argc) mtp_model_path = argv[++i];
            else if (arg == "--dflash-model" && i + 1 < argc) dflash_model_path = argv[++i];
            else if (arg == "--dflash-block" && i + 1 < argc) dflash_block = std::stoi(argv[++i]);
            else if (arg == "--dflash-vocab" && i + 1 < argc) dflash_vocab = std::stoi(argv[++i]);
            else if (arg == "--mtp-depth" && i + 1 < argc) { mtp_depth = std::stoi(argv[++i]); mtp_depth_explicit = true; }
            else if (arg == "--mtp-conf" && i + 1 < argc) mtp_conf = std::stof(argv[++i]);
            else if (arg == "--mtp-evict-alpha" && i + 1 < argc) mtp_evict_alpha = std::stof(argv[++i]);
            else if (arg == "--max-context" && i + 1 < argc) max_context = std::stoi(argv[++i]);
            else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
            else if (arg == "--prompt-tokens" && i + 1 < argc) prompt_len = std::stoi(argv[++i]);
            else if (arg == "--strict-vram") strict_vram = true;
            else if (arg == "--profile" && i + 1 < argc) {
                std::string p = argv[++i];
                if (p == "q4_k_m") prof = carbide::QuantProfile::Q4_K_M;
                else if (p == "q4_k_l") prof = carbide::QuantProfile::Q4_K_L;
            } else if (arg == "--arch" && i + 1 < argc) {
                std::string a = argv[++i];
                if (a == "qwen2.5") arch = carbide::QwenArch::QWEN2_5_DENSE;
                else if (a == "qwen3") arch = carbide::QwenArch::QWEN3_DENSE;
                else if (a == "qwen3moe") arch = carbide::QwenArch::QWEN3_MOE;
                else if (a == "qwen4") arch = carbide::QwenArch::QWEN4_HYBRID;
            }
        }

        if (!dflash_model_path.empty() && !mtp_depth_explicit) mtp_depth = dflash_block > 0 ? dflash_block - 1 : 7;

        carbide::QwenEngine engine;
        engine.set_dflash2_block_override(dflash_block);
        engine.set_dflash2_vocab_limit(dflash_vocab);
        if (!model_path.empty()) {
            std::string err;
            bool ok = (model_path.size() >= 5 && model_path.substr(model_path.size() - 5) == ".gguf")
                ? engine.init_from_gguf(model_path, max_context, err, ple_gguf_path, mtp_depth, mtp_model_path, strict_vram, dflash_model_path)
                : engine.init_from_b60w4(model_path, err);
            if (!ok) {
                std::cerr << "Model load error: " << err << "\n";
                return 1;
            }
        } else {
            auto cfg = carbide::QwenModelConfig::preset_tiny_test(arch, prof);
            cfg.max_seq_len = std::max(cfg.max_seq_len, max_context);
            cfg.mtp_depth = mtp_depth;
            engine.init_synthetic(cfg);
        }
        std::cout << engine.vram_and_roofline_report() << std::endl;
        if (mtp_conf > 0.0f) engine.set_mtp_conf_threshold(mtp_conf);
        if (mtp_evict_alpha > 0.0f) engine.set_mtp_evict_alpha(mtp_evict_alpha);

        std::vector<int32_t> prompt;
        prompt.reserve(prompt_len);
        for (int i = 0; i < prompt_len; ++i) {
            prompt.push_back(1 + ((i * 37 + 13) % std::max(16, engine.config().vocab_size - 2)));
        }

        // Warmup graph capture
        carbide::GenerationStats warm_stats;
        engine.set_diagnose_level(carbide::DiagnoseLevel::OFF);
        engine.generate_with_stats(prompt, 8, carbide::SamplingConfig::greedy(), warm_stats, mtp_depth);
        engine.clear_prefix_cache();

        // Pass 1: Level 1 (Graph-preserving production breakdown)
        std::cout << "\n>>> DIAGNOSE PASS 1/2: Production (Graphs ON, Level 1 Summary) <<<\n";
        carbide::GenerationStats s1;
        engine.set_diagnose_level(carbide::DiagnoseLevel::SUMMARY);
        engine.generate_with_stats(prompt, max_tokens, carbide::SamplingConfig::greedy(), s1, mtp_depth);
        engine.clear_prefix_cache();

        // Pass 2: Level 2 (Per-op GPU-synchronized breakdown)
        std::cout << "\n>>> DIAGNOSE PASS 2/2: Deep Per-Op GPU Timing (Graphs Bypassed, Level 2 Ops) <<<\n";
        carbide::GenerationStats s2;
        engine.set_diagnose_level(carbide::DiagnoseLevel::OPS);
        int ops_toks = std::min(max_tokens, 16);
        engine.generate_with_stats(prompt, ops_toks, carbide::SamplingConfig::greedy(), s2, mtp_depth);
        engine.set_diagnose_level(carbide::DiagnoseLevel::OFF);
        return 0;
    }

    if (cmd == "--benchmark") {
        carbide::QuantProfile prof = carbide::QuantProfile::Q4_K_L;
        carbide::QwenArch arch     = carbide::QwenArch::QWEN3_DENSE;
        int mtp_depth = 0;
        bool diagnose = false;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--profile" && i + 1 < argc) {
                std::string p = argv[++i];
                if (p == "q4_k_m") prof = carbide::QuantProfile::Q4_K_M;
                else if (p == "q4_k_l") prof = carbide::QuantProfile::Q4_K_L;
                else if (p == "g128") prof = carbide::QuantProfile::AUTOROUND_W4_G128;
            } else if (arg == "--arch" && i + 1 < argc) {
                std::string a = argv[++i];
                if (a == "qwen2.5") arch = carbide::QwenArch::QWEN2_5_DENSE;
                else if (a == "qwen3") arch = carbide::QwenArch::QWEN3_DENSE;
                else if (a == "qwen3moe") arch = carbide::QwenArch::QWEN3_MOE;
                else if (a == "qwen4") arch = carbide::QwenArch::QWEN4_HYBRID;
            } else if (arg == "--mtp-depth" && i + 1 < argc) {
                mtp_depth = std::stoi(argv[++i]);
            } else if (arg == "--diagnose") {
                diagnose = true;
            }
        }

        // Always run startup self-test first (Blueprint Section 7.3)
        carbide::ExecContext ctx;
        auto selftest = carbide::run_startup_selftest(ctx);
        std::cout << selftest.summary();
        if (!selftest.all_passed) return 1;

        auto cfg = carbide::QwenModelConfig::preset_tiny_test(arch, prof);
        cfg.mtp_depth = mtp_depth;
        carbide::QwenEngine engine;
        engine.init_synthetic(cfg);
        std::cout << "\n" << engine.vram_and_roofline_report() << "\n";

        std::vector<int32_t> prompt = {1, 42, 17, 99, 128, 7, 55, 200};
        carbide::GenerationStats stats;
        if (diagnose) engine.set_diagnose_level(carbide::DiagnoseLevel::OPS);
        auto out = engine.generate_with_stats(prompt, 32, carbide::SamplingConfig::greedy(), stats, mtp_depth);

        std::cout << "Generated " << stats.completion_tokens << " tokens | prefill="
                  << stats.prefill_ms << " ms (" << stats.prefill_tok_s() << " tok/s) | decode="
                  << stats.decode_ms << " ms (" << stats.decode_tok_s() << " tok/s)";
        if (stats.mtp_depth > 0) {
            std::cout << " | MTP(d=" << stats.mtp_depth << ") accepted="
                      << stats.mtp_accepted << "/" << stats.mtp_drafted
                      << " (" << (stats.mtp_acceptance_rate() * 100.0) << "%)";
        }
        std::cout << "\n";
        return 0;
    }

    if (cmd == "--run" && argc >= 3) {
        int max_tokens = 16;
        for (int i = 3; i < argc; ++i) {
            if (std::string(argv[i]) == "--max-tokens" && i + 1 < argc) {
                max_tokens = std::stoi(argv[++i]);
            }
        }
        carbide::QwenEngine engine;
        std::string err;
        if (!engine.init_from_b60w4(argv[2], err)) {
            std::cerr << "Load error: " << err << "\n";
            return 1;
        }
        std::cout << engine.vram_and_roofline_report() << "\n";
        auto out = engine.generate({1, 2, 3, 4}, max_tokens, carbide::SamplingConfig::qwen_non_thinking());
        std::cout << "Output token IDs: ";
        for (int32_t t : out) std::cout << t << " ";
        std::cout << "\n";
        return 0;
    }

    print_usage();
    return 1;
}
