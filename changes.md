Inspecting `qwen_esimd_b60.cpp`, `qwen_fused_ops_b60.cpp`, and `qwen_engine.cpp` shows a strong hardware-aligned foundation (VNNI-2 zero-shuffle repacking, factored group dequantization, Split-K SLM decode), but there are several **severe runtime stalls, redundant memory passes, and prefill fallbacks** holding back both decode and prefill throughput on the Arc Pro B60.

## Tier 1: Critical Runtime & Dispatch Bottlenecks (Highest Impact)

* **Host-side MoE routing loop forces ~400 host syncs and ~720 launches/token (`qwen_engine.cpp`):** In `run_layer()`, the CPU reads `buf_topk_id_` and `buf_topk_w_` directly, dispatches 2 separate kernels per active expert (8 routed + 1 shared = 18 kernels/layer × 40 layers = 720 MoE launches/token), and accumulates `acc_h` in a scalar CPU loop after every `experts_down` call.


* **Fix:** Follow the grouped ESIMD MoE decode pattern recently proven on Intel Arc for 35B MoE models: pass device-resident `topk_ids` and `topk_weights` plus an array of expert base pointers (or contiguous `[num_experts, ...]` expert slabs) into **two grouped ESIMD kernels per layer**—one `grouped_moe_swiglu_b60` (grid dimension `y = top_k + shared`) and one `grouped_moe_down_reduce_b60` that multiplies by `topk_w` and accumulates straight into `buf_x_`. This collapses 720 launches to 80 and eliminates every mid-token CPU sync.


* **Host-allocated arenas & per-layer heap allocations (`qwen_engine.cpp`):** Both `weight_arena.init_host()` and `scratch_arena_.init_host()` allocate host memory, and `run_layer()` allocates `std::vector<half_t>` (`tmp_q`, `tmp_k`, `tmp_v`, `q_contig`) and `std::vector<float>` (`alpha`, `beta`) with `std::memcpy` inside the hot layer loop.


* **Fix:** Allocate weights and scratchpads in **USM device memory** (`sycl::malloc_device`) so kernels read at 456 GB/s GDDR6 instead of PCIe. For `M == 1` unfused QKV, write directly to `buf_qkv_`, `buf_qkv_ + q_dim`, and `buf_qkv_ + q_dim + kv_dim` with zero copies; for `M` greater than 1, keep `tmp_q/k/v` and `q_contig` pre-allocated in `scratch_arena_` and pack them with a tiny device kernel (or have attention read strided `Q` directly from `buf_qkv_`).


* **Prefill collapses to `M` sequential M=1 kernel launches (`qwen_fused_ops_b60.cpp`):** `linear_forward()` for `Q6_K_B60_VNNI2` and `Q8_0_B60_VNNI2`, `fused_swiglu_forward()`, and `run_layer()` for `GATED_DELTANET` all wrap single-token decode kernels inside `for (int m = 0; m < M; ++m)`. During a 512-token prefill chunk, every Q6_K/Q8_0/SwiGLU weight matrix and every GDN state matrix is re-read from GDDR6 **512 times**.


* **Fix:** Add batched XMX `dpas` prefill GEMMs for `Q6_K`, `Q8_0`, and `fused_swiglu` (two `dpas` accumulator sets per thread, computing `silu(gate) * up` in registers before `block_store`). For GDN prefill, switch to a chunkwise parallel WY formulation (using XMX `dpas` intra-chunk) or at minimum a single multi-token kernel that holds each head's state `S` across the chunk without writing `S` back to GDDR6 after every token.


* **Missing GPU kernels in `qwen_fused_ops_b60.cpp`:** Despite the file header listing them, `fused_qknorm_rope_kv_write`, `gqa_attention_forward`, `moe_router_topk`, and `embedding_lookup` are not implemented in `qwen_fused_ops_b60.cpp`. If those resolve to `cpu_kernels.cpp` in a SYCL build, every layer stalls the GPU pipeline for PCIe round-trips—port all four to ESIMD immediately.



---

## Tier 2: High-Impact ESIMD Kernel Optimizations (1.5×–3× Decode Gain)

| File & Kernel | Bottleneck Found in Code | Concrete Fix |
| --- | --- | --- |
| `qwen_esimd_b60.cpp` — All `*_decode_splitk_b60` kernels | Compiled inside the **Large GRF (256-GRF)** TU alongside XMX GEMMs, cutting Xe2 thread occupancy in half (4 instead of 8 threads/XVE) even though decode GEMVs only use ~25–35 GRFs.

 | Split `M == 1` decode GEMVs into a **standard 128-GRF TU** (`qwen_decode_esimd_b60.cpp`) to double GDDR6 latency-hiding occupancy. Keep `-ze-opt-large-register-file` **only** on XMX `dpas` prefill GEMMs. |
| `qwen_fused_ops_b60.cpp` — `qwen4_gdn_decode_step` | Reads `s_row` **twice** from GDDR6 (pass 1 for `S @ k`, pass 2 for update + `S @ q`) and reloads `kv`/`qv` on every row `rr`. Also missing `alpha` on `sk` (`beta * (v - sk)` instead of `beta * (v - alpha * sk)` in standard GDN).

 | At `head_dim = 128`, one row of `S` is only 512B (8 GRFs) and `k`/`q` are 4 GRFs each. Preload `k` and `q` once per thread, load `s_row` **once** into 8 `simd<float, 16>` chunks, update in registers, and store once (**33% less GDDR6 traffic on 30 of 40 layers**). |
| `qwen_esimd_b60.cpp` — `launch_qwen_q8_0_decode_splitk_b60` | Issues **16 separate 16-byte** `block_load<int8_t, 16>` calls inside the `k_in` loop per tile, wasting 75% of 64B cachelines and multiplying LSC send latency by 16×.

 | Issue **one 256-byte** `block_load<int8_t, 256>(tile_ptr)` and slice `.select<16, 1>(k_in * 16)` in registers. |
| `qwen_fused_ops_b60.cpp` — `fused_rmsnorm` | Launches `sycl::range<1>(M)`—literally **1 GPU thread total** for `M == 1` decode—and reads `x_row` 2–3 times.

 | Launch 1 workgroup of 16 threads per token (`nd_range<1>(M * 16, 16)`), keep `xv` in registers (128 elements = 16 GRFs/thread for `H=2048`), SLM-reduce `sum_sq`, fuse the preceding residual add, and emit `x_group_sums[g]` for free. |
| `qwen_esimd_b60.cpp` — `w4a16_decode_splitk` & `fused_swiglu` | Every `n_tile` workgroup recomputes `reduce<float>(x_vec, std::plus<>{})` per group, issues two 128B weight loads per `G=32` group instead of one 256B load, and processes only 1 `n_tile` (16 cols) per WG.

 | Read precomputed `x_group_sums[g]` from `fused_rmsnorm`, widen `G=32` weight loads to **256B** (`block_load<uint8_t, 256>`), and have each WG process **2–4 `n_tiles**` (32–64 outputs) to cut `X` reads by 2×–4×. |

---

## Tier 3: Xe2 / Battlemage Microarchitecture Polish

* **Add Xe2 LSC cache hints & software prefetching (`qwen_esimd_b60.cpp`):** Plain `block_load` caches single-use weights in L1/L2, evicting hot activations (`X`) and GDN states. Switch weight loads to `experimental::esimd::lsc_block_load` with `cache_hint::streaming` (L1/L2) and activation loads (`X`) to `cache_hint::cached`, plus `lsc_prefetch` 1–2 `g` iterations ahead.


* **Wire up `w4a8_gemm_b60` and add SLM tiling + `lsc_load_2d` to prefill GEMMs (`qwen_esimd_b60.cpp`, `qwen_fused_ops_b60.cpp`):**
* `launch_qwen_w4a8_gemm_b60` is implemented (targeting 197 INT8 TOPS) but **never dispatched** by `linear_forward()`. Also expand its per-thread tile from `8×16` (1 DPAS/step) to `16×32` (4 DPAS/step) to match `w4a16_gemm_b60`.


* `launch_qwen_w4a16_gemm_b60` currently uses `sycl::range<2>` with zero workgroup SLM sharing and 16 separate 32-byte `block_load` calls for `A`. Moving to an `nd_range` workgroup (e.g., `4×4` threads computing a `64×128` output tile) with SLM staging for `A`—or replacing the 16 row loads with Xe2 hardware 2D block loads (`lsc_load_2d`, which auto-zero-pads out-of-bounds rows)—dramatically cuts L2/GDDR6 traffic during prefill.




* **Vectorize the `F16` linear fallback used by `w_router` (`qwen_fused_ops_b60.cpp`):** `w_router` (`N = num_experts`, `K = H`) hits the scalar SYCL `F16` fallback (`for (int k = 0; k < W.K; ++k)`). Replacing it with a Split-K ESIMD SIMD16 `F16` GEMV (and fusing top-k softmax selection into the epilogue) cuts router latency across all 40 layers.


* **Fix the roofline estimator for MoE (`qwen_engine.cpp`):** `vram_and_roofline_report()` divides `eff_bw_gbs` by `total_weight_bytes` (all ~22 GB of experts) instead of **active weight bytes per token** (~1.8–2.0 GB), under-reporting the MoE decode roofline by ~10×.



---

## Drop-In Example: Single-Pass Register-Resident GDN Decode

Replacing the two-pass `s_row` loop in `qwen4_gdn_decode_step` (`qwen_fused_ops_b60.cpp`) keeps `k`, `q`, and each `s_row` in registers for `head_dim == 128`, eliminating 1 full GDDR6 read pass per GDN layer and vectorizing `o_out` writes:

```cpp
// Inside qwen4_gdn_decode_step (specialized for head_dim == 128, 16 threads/WG -> 8 rows/thread)
constexpr int D = 128;
constexpr int ROWS = D / 16; // 8 rows per thread

// Preload k and q ONCE per thread (4 GRFs each) instead of every row
simd<float, D> k_vec, q_vec;
#pragma unroll
for (int c = 0; c < D; c += 16) {
    k_vec.select<16, 1>(c) = block_load<sycl::half, 16>(kv + c);
    q_vec.select<16, 1>(c) = block_load<sycl::half, 16>(qv + c);
}

const int r_base = tid * ROWS;
simd<float, ROWS> v_rows = block_load<sycl::half, ROWS>(vv + r_base);
simd<float, ROWS> z_rows = block_load<sycl::half, ROWS>(zv + r_base);
simd<float, ROWS> out_rows;

#pragma unroll
for (int rr = 0; rr < ROWS; ++rr) {
    float* s_row = S_head + (r_base + rr) * D;

    // 1. Single GDDR6 read into 8 GRFs
    simd<float, D> sv;
    #pragma unroll
    for (int c = 0; c < D; c += 16) {
        sv.select<16, 1>(c) = block_load<float, 16>(s_row + c);
    }

    // 2. Decay first (verify against your Qwen4 GDN spec: S_decayed = alpha * S_{t-1})
    sv *= alpha;
    float sk = sycl::ext::intel::esimd::reduce<float>(sv * k_vec, std::plus<>{});
    float delta = beta * (v_rows[rr] - sk);

    // 3. In-register delta update, single GDDR6 store, and output dot product
    sv += delta * k_vec;
    #pragma unroll
    for (int c = 0; c < D; c += 16) {
        block_store<float, 16>(s_row + c, sv.select<16, 1>(c));
    }
    out_rows[rr] = sycl::ext::intel::esimd::reduce<float>(sv * q_vec, std::plus<>{});
}

// 4. Vectorized output gate + single block_store
simd<float, ROWS> sig_z = 1.0f / (1.0f + exp(-z_rows));
block_store<sycl::half, ROWS>(ov + r_base, simd<sycl::half, ROWS>(out_rows * sig_z));

```

Splitting the decode kernels out of the Large-GRF translation unit doubles Xe2 thread occupancy (up to 8 threads/XVE instead of 4), while replacing the per-expert CPU loop in `run_layer()` with two grouped ESIMD kernels cuts MoE decode launches from ~720 to ~80 per token and removes every mid-token host sync.

## 1. Split 128-GRF Decode vs. 256-GRF Prefill in CMake

Keep `-ze-opt-large-register-file` strictly on `qwen_esimd_b60.cpp` (only `launch_qwen_w4a16_gemm_b60` and `launch_qwen_w4a8_gemm_b60` remain there). Move all `M == 1` Split-K decode kernels and the new grouped MoE kernels into a separate TU compiled with the default 128-GRF register file:

```cmake
# In CMakeLists.txt (SYCL / Arc Pro B60 target)
if(CARBIDE_USE_SYCL)
  set(CARBIDE_PREFILL_ESIMD_SRC src/kernels/esimd/qwen_esimd_b60.cpp)
  set(CARBIDE_DECODE_ESIMD_SRCS
      src/kernels/esimd/qwen_decode_esimd_b60.cpp
      src/kernels/esimd/qwen_fused_ops_b60.cpp)

  # 256-GRF ONLY for XMX DPAS prefill/batched GEMMs
  set_source_files_properties(${CARBIDE_PREFILL_ESIMD_SRC} PROPERTIES
    COMPILE_FLAGS "-fsycl -O3 -fsycl-targets=spir64_gen -Xs \"-device bmg -options -ze-opt-large-register-file\""
  )

  # 128-GRF default for memory-bandwidth-bound M=1 decode & fused ops (2x thread occupancy)
  set_source_files_properties(${CARBIDE_DECODE_ESIMD_SRCS} PROPERTIES
    COMPILE_FLAGS "-fsycl -O3 -fsycl-targets=spir64_gen -Xs \"-device bmg\""
  )
endif()

```

---

## 2. New 128-GRF Decode TU (`src/kernels/esimd/qwen_decode_esimd_b60.cpp`)

This file contains:

* **LSC streaming/cached helpers + software prefetching** so single-use weight bursts bypass L1/L2 while `X` stays resident in L1.
* **256B-burst W4/SwiGLU/Q8_0/Q6_K/F16 decode GEMVs**, compatible with your existing `repacker.cpp` VNNI-2 layouts without changing weight files (for `G=32`, the two 128B `K_STEP_FP16` tiles are already contiguous 256B in memory).


* **Device-side ESIMD `moe_router_topk**` (softmax + top-k selection + renormalization on GPU).
* **Grouped MoE Decode Pair:**
1. `launch_qwen_moe_swiglu_decode_b60`: 2D grid `(num_n_tiles * SPLIT_K, num_active_experts)` reads `X` once from L1 across all active experts and writes `[num_active, N_ff]` to `buf_moe_mid_`.
2. `launch_qwen_moe_down_reduce_b60` (both `W4` and `Q6_K` variants for Q4_K_M mixed layers): loops over `slot = 0 .. num_active - 1` inside each `H`-tile workgroup, weights each expert by `topk_w[slot]`, performs **one** SLM reduction per tile, fuses `+ Residual`, and writes `buf_x_` once with zero atomic contention.



```cpp
// ============================================================================
// File: src/kernels/esimd/qwen_decode_esimd_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21) — Standard 128-GRF TU
//
// Compile WITHOUT -ze-opt-large-register-file to maximize thread occupancy
// (up to 8 hardware threads/XVE) for GDDR6 bandwidth-bound M=1 decode.
// ============================================================================

#ifdef CARBIDE_USE_SYCL

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "carbide/kernels.hpp"

#include <cmath>
#include <cstdint>

using namespace sycl::ext::intel::esimd;

namespace carbide::kernels {

namespace {

constexpr int K_STEP_FP16 = 16;

// Streaming LSC load for single-use weights (prevents evicting X / GDN states)
template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_stream(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::streaming>,
        alignment<Align>
    };
    return block_load<T, N>(ptr, props);
}

// Cached LSC load for reused activations (X, Bias, Residual)
template <typename T, int N, size_t Align = (sizeof(T) * N >= 64 ? 64 : 32)>
ESIMD_INLINE simd<T, N> load_cached(const T* ptr) {
    properties props{
        cache_hint_L1<cache_hint::cached>,
        cache_hint_L2<cache_hint::cached>,
        alignment<Align>
    };
    return block_load<T, N>(ptr, props);
}

// Software prefetch 256B weight chunk ahead into L2 streaming pipeline
template <int BYTES = 256>
ESIMD_INLINE void prefetch_stream(const void* ptr) {
    static_assert(BYTES % 4 == 0 && BYTES <= 256);
    properties props{
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::streaming>
    };
    prefetch<uint32_t, BYTES / 4>(static_cast<const uint32_t*>(ptr), props);
}

template <int SPLIT_K>
ESIMD_INLINE void slm_reduce_f32x16(simd<float, 16>& acc, int sk, uint32_t slm_base = 0) {
    slm_block_store<float, 16>(slm_base + sk * 64, acc);
    barrier();
    #pragma unroll
    for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
        if (sk < stride) {
            acc += slm_block_load<float, 16>(slm_base + (sk + stride) * 64);
            if (stride > 1) {
                slm_block_store<float, 16>(slm_base + sk * 64, acc);
            }
        }
        if (stride > 1) barrier();
    }
}

} // namespace

// ============================================================================
// 1. W4A16 SPLIT-K DECODE GEMV (M = 1, 256B streaming bursts, 128-GRF)
// Layout-compatible with existing repacker.cpp: 2 contiguous 128B tiles = 256B
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_packed,
    const sycl::half* Scales,
    const sycl::half* Szps,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    static_assert(GROUP_SIZE % 32 == 0);
    constexpr int PAIRS_PER_G = GROUP_SIZE / 32; // 1 for G=32, 4 for G=128

    const int num_n_tiles = N / 16;
    const int k_pairs     = K / 32;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        const uint8_t* w_row_base = W_packed + static_cast<size_t>(n_tile) * k_pairs * 256;
        const int meta_base       = n_tile * g_tiles;

        simd<float, 16> acc_total(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            if (g + 1 < g_end) {
                prefetch_stream<256>(w_row_base + static_cast<size_t>((g + 1) * PAIRS_PER_G) * 256);
            }

            simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Scales + (meta_base + g) * 16);
            simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szps   + (meta_base + g) * 16);

            simd<float, 16> acc_q(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int p = 0; p < PAIRS_PER_G; ++p) {
                const int kp = g * PAIRS_PER_G + p;

                // Single 64B cached activation load + single 256B streaming weight burst
                simd<float, 32>   x_vec = load_cached<sycl::half, 32, 64>(X + kp * 32);
                simd<uint8_t, 256> raw  = load_stream<uint8_t, 256, 64>(w_row_base + static_cast<size_t>(kp) * 256);

                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    simd<uint8_t, 16> packed_row = raw.select<16, 1>(d * 16);
                    acc_q += x_vec[2 * d]     * simd<float, 16>(packed_row & 0x0F);
                    acc_q += x_vec[2 * d + 1] * simd<float, 16>(packed_row >> 4);
                }
            }

            acc_total += acc_q * sc + x_sum * szp;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_total, sk);

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// ============================================================================
// 2. SINGLE-EXPERT / DENSE FUSED GATE+UP+SwiGLU DECODE (M = 1, 256B burst)
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_w4a16_fused_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_gu_packed,
    const sycl::half* Scales_gu,
    const sycl::half* Szps_gu,
    sycl::half*       Y_out,
    int N_ff, int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;

    const int num_n_tiles = N_ff / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t UP_SLM_BASE = SPLIT_K * 64;
        slm_init<2 * SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_gate(0.0f);
        simd<float, 16> acc_up(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            if (g + 1 < g_end) {
                const int next_kt = (g + 1) * TILES_PER_G;
                prefetch_stream<256>(W_gu_packed + static_cast<size_t>(n_tile * k_tiles + next_kt) * 256);
            }

            const int meta_off = (n_tile * g_tiles + g) * 32;
            simd<sycl::half, 32> sc_pair  = load_stream<sycl::half, 32, 64>(Scales_gu + meta_off);
            simd<sycl::half, 32> szp_pair = load_stream<sycl::half, 32, 64>(Szps_gu   + meta_off);

            simd<float, 16> sc_g  = sc_pair.select<16, 1>(0);
            simd<float, 16> sc_u  = sc_pair.select<16, 1>(16);
            simd<float, 16> szp_g = szp_pair.select<16, 1>(0);
            simd<float, 16> szp_u = szp_pair.select<16, 1>(16);

            simd<float, 16> acc_qg(0.0f), acc_qu(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt = g * TILES_PER_G + kt_in_g;

                simd<float, 16> x_vec = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                // Single 256B burst loads both Gate (0..127) and Up (128..255)
                simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                    W_gu_packed + static_cast<size_t>(n_tile * k_tiles + kt) * 256);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    simd<uint8_t, 16> pg = raw_gu.select<16, 1>(d * 16);
                    acc_qg += x_even * simd<float, 16>(pg & 0x0F);
                    acc_qg += x_odd  * simd<float, 16>(pg >> 4);

                    simd<uint8_t, 16> pu = raw_gu.select<16, 1>(128 + d * 16);
                    acc_qu += x_even * simd<float, 16>(pu & 0x0F);
                    acc_qu += x_odd  * simd<float, 16>(pu >> 4);
                }
            }

            acc_gate += acc_qg * sc_g + x_sum * szp_g;
            acc_up   += acc_qu * sc_u + x_sum * szp_u;
        }

        slm_block_store<float, 16>(sk * 64, acc_gate);
        slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_gate += slm_block_load<float, 16>((sk + stride) * 64);
                acc_up   += slm_block_load<float, 16>(UP_SLM_BASE + (sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(sk * 64, acc_gate);
                    slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
                }
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            simd<float, 16> silu_gate = acc_gate / (1.0f + exp(-acc_gate));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(silu_gate * acc_up));
        }
    });
}

// ============================================================================
// 3. GROUPED MoE FUSED GATE+UP+SwiGLU DECODE (M = 1, Zero Host Sync)
// Launches ALL top_k routed experts (+ optional shared expert if N_ff matches)
// in ONE kernel. Output layout: Y_mid[slot, N_ff].
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_moe_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half*        X,            // [K]
    const uint8_t* const*    Gu_data_ptrs, // [num_experts (+1 if shared)]
    const sycl::half* const* Gu_sc_ptrs,
    const sycl::half* const* Gu_szp_ptrs,
    const int32_t*           Topk_ids,     // [top_k] device-resident
    sycl::half*              Y_mid,        // [num_active, N_ff]
    int num_experts,
    int top_k,
    bool include_shared,
    int N_ff,
    int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    constexpr int TILES_PER_G = GROUP_SIZE / K_STEP_FP16;

    const int num_active  = top_k + (include_shared ? 1 : 0);
    const int num_n_tiles = N_ff / 16;
    const int k_tiles     = K / K_STEP_FP16;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<2> range(
        sycl::range<2>(num_n_tiles * SPLIT_K, num_active),
        sycl::range<2>(SPLIT_K, 1));

    q.parallel_for(range, [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t UP_SLM_BASE = SPLIT_K * 64;
        slm_init<2 * SPLIT_K * 64>();

        const int n_tile = item.get_group(0);
        const int slot   = item.get_group(1);
        const int sk     = item.get_local_id(0);

        const int expert_id = (slot < top_k) ? Topk_ids[slot] : num_experts;
        const uint8_t*    W_gu   = Gu_data_ptrs[expert_id];
        const sycl::half* Sc_gu  = Gu_sc_ptrs[expert_id];
        const sycl::half* Szp_gu = Gu_szp_ptrs[expert_id];

        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_gate(0.0f);
        simd<float, 16> acc_up(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            if (g + 1 < g_end) {
                const int next_kt = (g + 1) * TILES_PER_G;
                prefetch_stream<256>(W_gu + static_cast<size_t>(n_tile * k_tiles + next_kt) * 256);
            }

            const int meta_off = (n_tile * g_tiles + g) * 32;
            simd<sycl::half, 32> sc_pair  = load_stream<sycl::half, 32, 64>(Sc_gu  + meta_off);
            simd<sycl::half, 32> szp_pair = load_stream<sycl::half, 32, 64>(Szp_gu + meta_off);

            simd<float, 16> sc_g  = sc_pair.select<16, 1>(0);
            simd<float, 16> sc_u  = sc_pair.select<16, 1>(16);
            simd<float, 16> szp_g = szp_pair.select<16, 1>(0);
            simd<float, 16> szp_u = szp_pair.select<16, 1>(16);

            simd<float, 16> acc_qg(0.0f), acc_qu(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt = g * TILES_PER_G + kt_in_g;

                // X is reused across all active experts -> keep hot in L1
                simd<float, 16> x_vec = load_cached<sycl::half, 16, 32>(X + kt * K_STEP_FP16);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                simd<uint8_t, 256> raw_gu = load_stream<uint8_t, 256, 64>(
                    W_gu + static_cast<size_t>(n_tile * k_tiles + kt) * 256);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    simd<uint8_t, 16> pg = raw_gu.select<16, 1>(d * 16);
                    acc_qg += x_even * simd<float, 16>(pg & 0x0F);
                    acc_qg += x_odd  * simd<float, 16>(pg >> 4);

                    simd<uint8_t, 16> pu = raw_gu.select<16, 1>(128 + d * 16);
                    acc_qu += x_even * simd<float, 16>(pu & 0x0F);
                    acc_qu += x_odd  * simd<float, 16>(pu >> 4);
                }
            }

            acc_gate += acc_qg * sc_g + x_sum * szp_g;
            acc_up   += acc_qu * sc_u + x_sum * szp_u;
        }

        slm_block_store<float, 16>(sk * 64, acc_gate);
        slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
        barrier();

        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_gate += slm_block_load<float, 16>((sk + stride) * 64);
                acc_up   += slm_block_load<float, 16>(UP_SLM_BASE + (sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(sk * 64, acc_gate);
                    slm_block_store<float, 16>(UP_SLM_BASE + sk * 64, acc_up);
                }
            }
            if (stride > 1) barrier();
        }

        if (sk == 0) {
            simd<float, 16> silu_gate = acc_gate / (1.0f + exp(-acc_gate));
            block_store<sycl::half, 16>(
                Y_mid + static_cast<size_t>(slot) * N_ff + n_tile * 16,
                simd<sycl::half, 16>(silu_gate * acc_up));
        }
    });
}

// ============================================================================
// 4. GROUPED MoE DOWN-PROJ + WEIGHTED SUM + RESIDUAL (W4, M = 1)
// Accumulates all active experts per H-tile in registers, 1 SLM reduction,
// 0 atomic writes, deterministic reduction order, 0 host syncs.
// ============================================================================
template <int SPLIT_K, int GROUP_SIZE>
void launch_qwen_moe_down_reduce_w4_b60(
    sycl::queue& q,
    const sycl::half*        Y_mid,        // [num_active, K]
    const uint8_t* const*    Dn_data_ptrs, // [num_experts (+1 if shared)]
    const sycl::half* const* Dn_sc_ptrs,
    const sycl::half* const* Dn_szp_ptrs,
    const int32_t*           Topk_ids,     // [top_k]
    const float*             Topk_weights, // [top_k]
    const sycl::half*        Residual,     // [H] (may alias Y_out)
    sycl::half*              Y_out,        // [H]
    int num_experts,
    int top_k,
    bool include_shared,
    int H,
    int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2);
    static_assert(GROUP_SIZE % 32 == 0);
    constexpr int PAIRS_PER_G = GROUP_SIZE / 32;

    const int num_active  = top_k + (include_shared ? 1 : 0);
    const int num_n_tiles = H / 16;
    const int k_pairs     = K / 32;
    const int g_tiles     = K / GROUP_SIZE;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);
        const int meta_base = n_tile * g_tiles;

        simd<float, 16> acc_final(0.0f);

        for (int slot = 0; slot < num_active; ++slot) {
            const bool  is_shared = (slot >= top_k);
            const int   expert_id = is_shared ? num_experts : Topk_ids[slot];
            const float route_w   = is_shared ? 1.0f : Topk_weights[slot];

            const sycl::half* X_slot     = Y_mid + static_cast<size_t>(slot) * K;
            const uint8_t*    w_row_base = Dn_data_ptrs[expert_id] + static_cast<size_t>(n_tile) * k_pairs * 256;
            const sycl::half* Sc_dn      = Dn_sc_ptrs[expert_id];
            const sycl::half* Szp_dn     = Dn_szp_ptrs[expert_id];

            simd<float, 16> acc_exp(0.0f);

            for (int g = g_start; g < g_end; ++g) {
                if (g + 1 < g_end) {
                    prefetch_stream<256>(w_row_base + static_cast<size_t>((g + 1) * PAIRS_PER_G) * 256);
                }

                simd<float, 16> sc  = load_stream<sycl::half, 16, 32>(Sc_dn  + (meta_base + g) * 16);
                simd<float, 16> szp = load_stream<sycl::half, 16, 32>(Szp_dn + (meta_base + g) * 16);

                simd<float, 16> acc_q(0.0f);
                float x_sum = 0.0f;

                #pragma unroll
                for (int p = 0; p < PAIRS_PER_G; ++p) {
                    const int kp = g * PAIRS_PER_G + p;
                    simd<float, 32>    x_vec = load_cached<sycl::half, 32, 64>(X_slot + kp * 32);
                    simd<uint8_t, 256> raw   = load_stream<uint8_t, 256, 64>(w_row_base + static_cast<size_t>(kp) * 256);

                    x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        simd<uint8_t, 16> packed_row = raw.select<16, 1>(d * 16);
                        acc_q += x_vec[2 * d]     * simd<float, 16>(packed_row & 0x0F);
                        acc_q += x_vec[2 * d + 1] * simd<float, 16>(packed_row >> 4);
                    }
                }

                acc_exp += acc_q * sc + x_sum * szp;
            }

            acc_final += route_w * acc_exp;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_final, sk);

        if (sk == 0) {
            if (Residual != nullptr) {
                acc_final += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            }
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_final));
        }
    });
}

// ============================================================================
// 5. GROUPED MoE DOWN-PROJ + WEIGHTED SUM + RESIDUAL (Q6_K for Q4_K_M Layers)
// ============================================================================
template <int SPLIT_K>
void launch_qwen_moe_down_reduce_q6k_b60(
    sycl::queue& q,
    const sycl::half*        Y_mid,
    const uint8_t* const*    Dn_lo_ptrs,
    const uint8_t* const*    Dn_hi_ptrs,
    const sycl::half* const* Dn_sc_ptrs,
    const int32_t*           Topk_ids,
    const float*             Topk_weights,
    const sycl::half*        Residual,
    sycl::half*              Y_out,
    int num_experts,
    int top_k,
    bool include_shared,
    int H,
    int K) {

    const int num_active  = top_k + (include_shared ? 1 : 0);
    const int num_n_tiles = H / 16;
    const int k_tiles     = K / 16;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile     = item.get_group(0);
        const int sk         = item.get_local_id(0);
        const int kt_per_thr = (k_tiles + SPLIT_K - 1) / SPLIT_K;
        const int kt_start   = sk * kt_per_thr;
        const int kt_end     = sycl::min(kt_start + kt_per_thr, k_tiles);

        simd<float, 16> acc_final(0.0f);

        for (int slot = 0; slot < num_active; ++slot) {
            const bool  is_shared = (slot >= top_k);
            const int   expert_id = is_shared ? num_experts : Topk_ids[slot];
            const float route_w   = is_shared ? 1.0f : Topk_weights[slot];

            const sycl::half* X_slot = Y_mid + static_cast<size_t>(slot) * K;
            const uint8_t*    W_lo   = Dn_lo_ptrs[expert_id];
            const uint8_t*    W_hi   = Dn_hi_ptrs[expert_id];
            const sycl::half* Sc     = Dn_sc_ptrs[expert_id];

            simd<float, 16> acc_exp(0.0f);

            for (int kt = kt_start; kt < kt_end; ++kt) {
                const size_t tile_idx = static_cast<size_t>(n_tile) * k_tiles + kt;
                simd<float, 16>    sc     = load_stream<sycl::half, 16, 32>(Sc + tile_idx * 16);
                simd<float, 16>    x_vec  = load_cached<sycl::half, 16, 32>(X_slot + kt * 16);
                simd<uint8_t, 128> raw_lo = load_stream<uint8_t, 128, 64>(W_lo + tile_idx * 128);
                simd<uint8_t, 64>  raw_hi = load_stream<uint8_t, 64, 64>(W_hi + tile_idx * 64);

                simd<float, 16> acc_q(0.0f);
                float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                #pragma unroll
                for (int qs = 0; qs < 4; ++qs) {
                    simd<uint8_t, 16> hi  = raw_hi.select<16, 1>(qs * 16);
                    simd<uint8_t, 16> lo0 = raw_lo.select<16, 1>((2 * qs + 0) * 16);
                    simd<uint8_t, 16> lo1 = raw_lo.select<16, 1>((2 * qs + 1) * 16);

                    acc_q += x_vec[4 * qs + 0] * simd<float, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                    acc_q += x_vec[4 * qs + 1] * simd<float, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4));
                    acc_q += x_vec[4 * qs + 2] * simd<float, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                    acc_q += x_vec[4 * qs + 3] * simd<float, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4));
                }
                acc_exp += (acc_q - 32.0f * x_sum) * sc;
            }
            acc_final += route_w * acc_exp;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_final, sk);

        if (sk == 0) {
            if (Residual != nullptr) {
                acc_final += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            }
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_final));
        }
    });
}

// ============================================================================
// 6. VECTORIZED F16 SPLIT-K DECODE GEMV (Replaces scalar fallback for w_router)
// Row-major F16 weights [N, K]
// ============================================================================
template <int SPLIT_K>
void launch_qwen_f16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* W_f16,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int k_chunks = K / 16;
    sycl::nd_range<1> range(N * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * sizeof(float)>();

        const int row = item.get_group(0);
        const int sk  = item.get_local_id(0);
        const int c_per_thr = (k_chunks + SPLIT_K - 1) / SPLIT_K;
        const int c_start   = sk * c_per_thr;
        const int c_end     = sycl::min(c_start + c_per_thr, k_chunks);

        const sycl::half* w_row = W_f16 + static_cast<size_t>(row) * K;
        simd<float, 16> acc(0.0f);

        for (int c = c_start; c < c_end; ++c) {
            simd<float, 16> xv = load_cached<sycl::half, 16, 32>(X + c * 16);
            simd<float, 16> wv = load_stream<sycl::half, 16, 32>(w_row + c * 16);
            acc += xv * wv;
        }

        float partial = sycl::ext::intel::esimd::reduce<float>(acc, std::plus<>{});
        slm_block_store<float, 1>(sk * sizeof(float), simd<float, 1>(partial));
        barrier();

        if (sk == 0) {
            simd<float, SPLIT_K> parts = slm_block_load<float, SPLIT_K>(0);
            float total = sycl::ext::intel::esimd::reduce<float>(parts, std::plus<>{});
            if (Bias != nullptr)     total += static_cast<float>(Bias[row]);
            if (Residual != nullptr) total += static_cast<float>(Residual[row]);
            Y_out[row] = static_cast<sycl::half>(total);
        }
    });
}

// ============================================================================
// 7. DEVICE-SIDE ESIMD MoE ROUTER SOFTMAX + TOP-K SELECTION (M >= 1)
// Eliminates CPU readback of router logits (supports up to 512 experts).
// ============================================================================
void launch_qwen_moe_router_topk_b60(
    sycl::queue& q,
    const sycl::half* Router_logits, // [M, num_experts]
    int32_t*          Topk_ids,      // [M, top_k]
    float*            Topk_weights,  // [M, top_k]
    int M, int num_experts, int top_k, bool norm_topk_prob) {

    q.parallel_for(sycl::range<1>(M), [=](sycl::item<1> idx) SYCL_ESIMD_KERNEL {
        const int m = idx.get_id(0);
        const sycl::half* row = Router_logits + static_cast<size_t>(m) * num_experts;
        int32_t* ids_out      = Topk_ids      + static_cast<size_t>(m) * top_k;
        float*   w_out        = Topk_weights  + static_cast<size_t>(m) * top_k;

        // Pass 1: Max logit for numerical stability
        float max_l = -1e30f;
        for (int e = 0; e < num_experts; e += 16) {
            simd<float, 16> v = load_cached<sycl::half, 16, 32>(row + e);
            max_l = sycl::max(max_l, hmax<float>(v));
        }

        // Pass 2: Softmax denominator
        float sum_exp = 0.0f;
        for (int e = 0; e < num_experts; e += 16) {
            simd<float, 16> v = load_cached<sycl::half, 16, 32>(row + e);
            sum_exp += sycl::ext::intel::esimd::reduce<float>(exp(v - max_l), std::plus<>{});
        }
        const float inv_sum = 1.0f / sum_exp;

        // Pass 3: Iterative top-k selection (top_k is small: 4..8)
        float prev_max = 1e30f;
        int   prev_id  = -1;
        float topk_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            float best_val = -1e30f;
            int   best_id  = 0;

            for (int e = 0; e < num_experts; ++e) {
                float v = static_cast<float>(row[e]);
                bool already_picked = false;
                for (int p = 0; p < k; ++p) {
                    if (ids_out[p] == e) { already_picked = true; break; }
                }
                if (!already_picked && v > best_val) {
                    best_val = v;
                    best_id  = e;
                }
            }
            ids_out[k] = best_id;
            float prob = sycl::exp(best_val - max_l) * inv_sum;
            w_out[k]   = prob;
            topk_sum  += prob;
            prev_max   = best_val;
            prev_id    = best_id;
        }

        if (norm_topk_prob && topk_sum > 1e-8f) {
            const float inv_topk = 1.0f / topk_sum;
            for (int k = 0; k < top_k; ++k) {
                w_out[k] *= inv_topk;
            }
        }
    });
}

// ============================================================================
// 8. UPGRADED Q6_K & Q8_0 SPLIT-K DECODE KERNELS (256B streaming bursts)
// Fixes the 16x 16-byte LSC load penalty in Q8_0.
// ============================================================================
template <int SPLIT_K>
void launch_qwen_q6k_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const uint8_t*    W_lo,
    const uint8_t*    W_hi,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile     = item.get_group(0);
        const int sk         = item.get_local_id(0);
        const int kt_per_thr = (k_tiles + SPLIT_K - 1) / SPLIT_K;
        const int kt_start   = sk * kt_per_thr;
        const int kt_end     = sycl::min(kt_start + kt_per_thr, k_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int kt = kt_start; kt < kt_end; ++kt) {
            const size_t tile_idx = static_cast<size_t>(n_tile) * k_tiles + kt;
            if (kt + 1 < kt_end) {
                prefetch_stream<128>(W_lo + (tile_idx + 1) * 128);
            }

            simd<float, 16>    sc     = load_stream<sycl::half, 16, 32>(Scales + tile_idx * 16);
            simd<float, 16>    x_vec  = load_cached<sycl::half, 16, 32>(X + kt * 16);
            simd<uint8_t, 128> raw_lo = load_stream<uint8_t, 128, 64>(W_lo + tile_idx * 128);
            simd<uint8_t, 64>  raw_hi = load_stream<uint8_t, 64, 64>(W_hi + tile_idx * 64);

            simd<float, 16> acc_q(0.0f);
            float x_sum = sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                simd<uint8_t, 16> hi  = raw_hi.select<16, 1>(qs * 16);
                simd<uint8_t, 16> lo0 = raw_lo.select<16, 1>((2 * qs + 0) * 16);
                simd<uint8_t, 16> lo1 = raw_lo.select<16, 1>((2 * qs + 1) * 16);

                acc_q += x_vec[4 * qs + 0] * simd<float, 16>((lo0 & 0x0F) | ((hi & 0x03) << 4));
                acc_q += x_vec[4 * qs + 1] * simd<float, 16>((lo0 >> 4)   | (((hi >> 2) & 0x03) << 4));
                acc_q += x_vec[4 * qs + 2] * simd<float, 16>((lo1 & 0x0F) | (((hi >> 4) & 0x03) << 4));
                acc_q += x_vec[4 * qs + 3] * simd<float, 16>((lo1 >> 4)   | (((hi >> 6) & 0x03) << 4));
            }
            acc_total += (acc_q - 32.0f * x_sum) * sc;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_total, sk);

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

template <int SPLIT_K>
void launch_qwen_q8_0_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,
    const int8_t*     W_i8,
    const sycl::half* Scales,
    const sycl::half* Bias,
    const sycl::half* Residual,
    sycl::half*       Y_out,
    int N, int K) {

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / 16;
    const int g_tiles     = K / 32;

    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        slm_init<SPLIT_K * 64>();

        const int n_tile    = item.get_group(0);
        const int sk        = item.get_local_id(0);
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            simd<float, 16> sc    = load_stream<sycl::half, 16, 32>(Scales + (n_tile * g_tiles + g) * 16);
            simd<float, 32> x_vec = load_cached<sycl::half, 32, 64>(X + g * 32);
            simd<float, 16> acc_q(0.0f);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = g * 2 + sub;
                // Single 256B streaming burst replaces 16x 16B loads
                simd<int8_t, 256> w_tile = load_stream<int8_t, 256, 64>(
                    W_i8 + static_cast<size_t>(n_tile * k_tiles + kt) * 256);

                #pragma unroll
                for (int k_in = 0; k_in < 16; ++k_in) {
                    acc_q += x_vec[sub * 16 + k_in] * simd<float, 16>(w_tile.select<16, 1>(k_in * 16));
                }
            }
            acc_total += acc_q * sc;
        }

        slm_reduce_f32x16<SPLIT_K>(acc_total, sk);

        if (sk == 0) {
            if (Bias != nullptr)     acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Bias + n_tile * 16));
            if (Residual != nullptr) acc_total += simd<float, 16>(load_cached<sycl::half, 16, 32>(Residual + n_tile * 16));
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// Explicit instantiations
template void launch_qwen_w4a16_decode_splitk_b60<4, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<16, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_decode_splitk_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_fused_swiglu_decode_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_w4a16_fused_swiglu_decode_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_moe_swiglu_decode_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, sycl::half*, int, int, bool, int, int);
template void launch_qwen_moe_swiglu_decode_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, sycl::half*, int, int, bool, int, int);
template void launch_qwen_moe_down_reduce_w4_b60<8, 32>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, int, int);
template void launch_qwen_moe_down_reduce_w4_b60<8, 128>(sycl::queue&, const sycl::half*, const uint8_t* const*, const sycl::half* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, int, int);
template void launch_qwen_moe_down_reduce_q6k_b60<8>(sycl::queue&, const sycl::half*, const uint8_t* const*, const uint8_t* const*, const sycl::half* const*, const int32_t*, const float*, const sycl::half*, sycl::half*, int, int, bool, int, int);
template void launch_qwen_f16_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_q6k_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const uint8_t*, const uint8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);
template void launch_qwen_q8_0_decode_splitk_b60<8>(sycl::queue&, const sycl::half*, const int8_t*, const sycl::half*, const sycl::half*, const sycl::half*, sycl::half*, int, int);

} // namespace carbide::kernels

#endif // CARBIDE_USE_SYCL

```

---

## 3. Wire the Grouped MoE Table & Zero-Sync Decode Path

### A. Device Pointer Table per MoE Layer (`include/carbide/engine.hpp` & `init_*`)

Build this once at model load time inside `weight_arena` (allocated in USM device memory on SYCL builds) so `run_layer()` never touches host memory:

```cpp
struct MoELayerDeviceTable {
    const uint8_t**  gu_data   = nullptr; // [num_experts + 1] (last slot = shared if N_ff matches)
    const half_t**   gu_scales = nullptr;
    const half_t**   gu_szps   = nullptr;

    const uint8_t**  dn_data   = nullptr;
    const uint8_t**  dn_hi     = nullptr; // populated if down_format == Q6_K_B60_VNNI2
    const half_t**   dn_scales = nullptr;
    const half_t**   dn_szps   = nullptr;

    QuantFormat gu_format      = QuantFormat::W4_B60_VNNI2_G32;
    QuantFormat down_format    = QuantFormat::W4_B60_VNNI2_G32;
    int         group_size     = 32;
    bool        shared_bundled = false;   // true when has_shared && shared_expert_interm == moe_intermediate_size
};

```

Also resize `buf_mlp_mid_` in `init_scratch_and_kv()` to hold `(cfg.num_experts_per_tok + 1) * cfg.moe_intermediate_size` (or `max(chunk * mid_d, (top_k + 1) * moe_intermediate_size)`) so all active experts write their intermediate SwiGLU outputs concurrently.

### B. Replace the MoE Decode Loop in `src/runtime/qwen_engine.cpp`

In `run_layer()`, replace the scalar CPU accumulation loop for `M == 1` with the grouped GPU path (and keep `F16` routing on `launch_qwen_f16_decode_splitk_b60<8>` inside `linear_forward()`):

```cpp
// Inside QwenEngine::run_layer() section 7 (MoE block)
if (cfg.num_experts > 0) {
    kernels::linear_forward(ctx_, buf_x_norm_, lw.w_router, nullptr, buf_moe_r_, M);
    kernels::moe_router_topk(
        ctx_, buf_moe_r_, buf_topk_id_, buf_topk_w_, M, cfg.num_experts, cfg.num_experts_per_tok);

    if (M == 1) {
        // 1. Grouped Gate+Up+SwiGLU for all top_k experts (+ shared if same N_ff)
        kernels::moe_grouped_decode_forward(
            ctx_,
            buf_x_norm_,
            lw.moe_table,
            buf_topk_id_,
            buf_topk_w_,
            buf_mlp_mid_,
            buf_x_,       // Residual + output in-place
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.hidden_size,
            cfg.moe_intermediate_size);

        // 2. Only if shared expert has a different intermediate width (e.g. 1024 vs 512)
        if (cfg.has_shared_expert && !lw.moe_table.shared_bundled) {
            kernels::fused_swiglu_forward(ctx_, buf_x_norm_, lw.shared_gate_up, buf_mlp_mid_, 1);
            kernels::linear_forward(ctx_, buf_mlp_mid_, lw.shared_down, buf_x_, buf_x_, 1);
        }
    } else {
        // Prefill path (M > 1): keep existing or upgrade to token-grouped XMX MoE GEMM
        ...
    }
}

```

And inside `src/kernels/esimd/qwen_fused_ops_b60.cpp`, route `linear_forward()`'s F16 `M == 1` path to `launch_qwen_f16_decode_splitk_b60<8>`, route `moe_router_topk()` to `launch_qwen_moe_router_topk_b60`, and add the thin `moe_grouped_decode_forward()` dispatcher calling `launch_qwen_moe_swiglu_decode_b60` followed by `launch_qwen_moe_down_reduce_w4_b60` (or `q6k_b60`).

---

## 4. Quick Verification on the Arc Pro B60

1. **Remove duplicate definitions from `qwen_esimd_b60.cpp`:** Delete sections 3, 4, 6, and 7 (and their explicit template instantiations) from `qwen_esimd_b60.cpp` so only `launch_qwen_w4a16_gemm_b60` and `launch_qwen_w4a8_gemm_b60` remain in the Large-GRF TU.


2. **Confirm GRF mode & zero spill per kernel:** Build with `-Xs "-device bmg -options -ze-intel-greater-than-4GB-buffer-required"` if your contiguous weight arena exceeds 4 GB (mandatory for a ~22 GB Qwen4-35B-A3B model in a single `StaticArena`!), and inspect register pressure with `ZE_DEBUG=1` or `ocloc` disassembly—all decode kernels in `qwen_decode_esimd_b60.cpp` should report `GRF=128` and `0 bytes spill`.
3. **Confirm zero mid-token host syncs:** Run under `UR_L0_DEBUG=1` or Intel VTune / `unitrace --device-timing` for 10 decode tokens; you should see one uninterrupted Level Zero command stream per token with only a single host wait at the end of `forward()` for logits readback.
4. **Confirm USM device allocation:** Ensure `StaticArena` allocates via `sycl::malloc_device` (not `init_host` / `malloc_host`) when `CARBIDE_USE_SYCL` is defined, and check `SYCL_CACHE_PERSISTENT=0` on Xe2 if you hit stale AOT/JIT kernel cache behavior during iteration.