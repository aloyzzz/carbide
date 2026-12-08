# High-Performance Qwen Inference Engine Blueprint for Intel Arc Pro B60 (Xe2 / BMG-G21)

## Executive Summary

This document specifies the architecture, data layouts, low-level **SYCL / ESIMD** kernels, memory subsystem strategy, and runtime execution pipeline for a local LLM inference engine purpose-built for **Qwen models** (Qwen2.5, Qwen3 Dense, Qwen3 MoE, and Qwen2.5-1M long-context variants) on the **Intel Arc Pro B60 (Battlemage / Xe2-HPG)** GPU.

General-purpose cross-vendor backends (Vulkan, OpenCL, or unoptimized SYCL) routinely capture less than $35\%$ of the Arc Pro B60's memory bandwidth during decode and less than $20\%$ of its systolic compute during prefill due to irregular quantization layouts, cross-lane shuffles, register spilling, and Level Zero launch latency. This blueprint eliminates those bottlenecks by:

1. Aligning offline **INT4 (`W4A16` and `W4A8`)** weight repacking directly to Xe2's native **SIMD16** execution width and **2048-bit XMX (`DPAS`)** systolic geometry.

2. Using **zero-shuffle register dequantization** for prefill (`M` $\ge 8$) and **Split-K + Shared Local Memory (SLM) tree reduction** with factored group dequantization for single-token decode (`M` $= 1$).

3. Fusing Qwen-specific architectural blocks (**Fused QKV**, **QK-Norm + RoPE + Paged KV-Cache**, **GQA FlashDecoding**, and **Fused Gate + Up + SwiGLU**) to cut per-layer kernel dispatches and maximize effective GDDR6 utilization toward the $456\text{ GB/s}$ ceiling.

4. Capturing the steady-state decode graph via **Level Zero Immediate Command Lists** with static arena allocation to eliminate host-side dispatch overhead.

## 1. Intel Arc Pro B60 (Xe2-HPG) Hardware Deep-Dive & Roofline Model

### 1.1 Physical Architecture & Kernel Design Constraints

The Arc Pro B60 (`BMG-G21`, Device ID `0xE211`) shifts away from Alchemist's SIMD8 execution model to a **native SIMD16** architecture with **512-bit (64-byte) General Register Files (GRFs)** and **2048-bit XMX** systolic arrays, closely mirroring Intel's Xe-HPC (Ponte Vecchio) execution geometry.

| Hardware Subsystem | Intel Arc Pro B60 (`BMG-G21`) Spec | Engine & Kernel Design Implication | 
| ----- | ----- | ----- | 
| **Compute Topology** | $20$ Xe2-cores across $5$ Render Slices ($160$ XVEs, $160$ XMX engines) | $8 \times 512\text{-bit}$ Vector Engines + $8 \times 2048\text{-bit}$ XMX engines per Xe2-core. Minimum $160$ concurrent threads needed just to occupy every XVE once; target $1,024+$ threads to hide GDDR6 latency. | 
| **Clock & Peak Compute** | $2,400\text{ MHz}$ boost; $197\text{ TOPS}$ **(INT8)**, $98.5\text{ TFLOPS}$ **(FP16/BF16)**, $12.28\text{ TFLOPS}$ **(FP32)** | Prefill must route through `xmx::dpas`. Switching prefill from FP16 (`W4A16`) to INT8 (`W4A8`) doubles peak matrix throughput. | 
| **Native SIMD & GRF** | **SIMD16**, $64\text{ bytes}$ per GRF; up to $256$ **GRFs** ($16\text{ KB/thread}$) in Large GRF mode | Always compile DPAS prefill kernels with `-ze-opt-large-register-file`. Keep decode kernels under $64$–$96$ GRFs/thread to maximize thread-level memory latency hiding. | 
| **VRAM & Bandwidth** | $24\text{ GB}$ **GDDR6**, $192\text{-bit}$ bus @ $19\text{ Gbps}$ = $456\text{ GB/s}$ | $24\text{ GB}$ comfortably holds $14\text{B}$–$32\text{B}$ dense models or $30\text{B}$–$35\text{B}$ MoE models at 4-bit. Global loads must be $128\text{B}$ or $256\text{B}$ coalesced to hit $\ge 80\%$ bus efficiency ($\approx 365$–$388\text{ GB/s}$). | 
| **On-Chip Memory** | $192\text{ KB}$ unified L1 cache / SLM per Xe2-core; $18\text{ MB}$ L2 cache | Use SLM for Split-K reductions, FlashAttention tiles, and MoE token histograms. Keep activation vectors (`x`) resident in L1/L2 across fused projections. | 
| **Host & Multi-GPU Link** | **PCIe 5.0 x8** ($\approx 31.5\text{ GB/s}$ unidirectional) | Critical for dual-B60 ($48\text{ GB}$ VRAM) Tensor Parallelism; minimize AllReduce frequency via Megatron-style column/row sharding. | 
| **Power Envelope** | $120\text{ W}$–$200\text{ W}$ TBP | Sustaining $200\text{ W}$ during long-context prefill requires steady XMX occupancy without register-spill stalls. | 

### 1.2 Roofline Analysis & Theoretical Token Ceilings

The compute-to-bandwidth ridge points for the Arc Pro B60 are:

$$
\text{Ridge}_{\text{FP16 XMX}} = \frac{98.5 \times 10^{12}\text{ FLOP/s}}{456 \times 10^{9}\text{ B/s}} \approx 216.0\text{ FLOPs/byte}
$$

$$
\text{Ridge}_{\text{INT8 XMX}} = \frac{197.0 \times 10^{12}\text{ OP/s}}{456 \times 10^{9}\text{ B/s}} \approx 432.0\text{ OPs/byte}
$$

For a **W4A16** linear layer with batch/sequence dimension $M$, reading $0.5\text{ bytes}$ per weight (plus $\approx 0.031\text{ bytes}$ amortized scale/zero-point overhead at group size $G = 128$, totaling $\approx 0.531\text{ bytes/weight}$) and executing $2$ FLOPs per weight per token yields an arithmetic intensity of:

$$
\text{AI}(M) \approx \frac{2M}{0.531} \approx 3.77M\text{ FLOPs/byte}
$$

* **Memory-Bound Regime (**$M < 57$ **for FP16 XMX):** Single-token decode ($M = 1$, $\text{AI} \approx 3.77$) and small-batch/speculative decode ($M \in [2, 16]$) are strictly memory-bandwidth bound. Every optimization here must focus on **minimizing bytes read from GDDR6** (weight fusion, KV-cache quantization, no redundant activation reads) and **saturating the** $192\text{-bit}$ **bus** via Split-K thread occupancy.

* **Compute-Bound Regime (**$M \ge 64$**):** Prefill becomes XMX-compute bound. Here, maximizing `DPAS` issue rate, eliminating dequantization ALU overhead, and upgrading to `W4A8` (`s8` DPAS) directly scales time-to-first-token (TTFT).

#### Projected Single-Token Decode Ceilings ($M = 1$, Short Context, $82\%$ Bus Efficiency $\approx 374\text{ GB/s}$)

| Target Qwen Model | Active Params per Token | W4A16 Active Weight Footprint (incl. $G=128$ metadata) | Theoretical Roofline ($456\text{ GB/s}$) | Practical Engineering Target ($82\%$ eff.) | Remaining VRAM for KV & Workspace | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Qwen3-8B** | $8.2\text{B}$ | $\approx 4.6\text{ GB}$ | $\approx 99\text{ tok/s}$ | $80$**–**$85\text{ tok/s}$ | $\approx 19.4\text{ GB}$ | 
| **Qwen2.5-14B / Qwen3-14B** | $14.8\text{B}$ | $\approx 8.1\text{ GB}$ | $\approx 56\text{ tok/s}$ | $45$**–**$48\text{ tok/s}$ | $\approx 15.9\text{ GB}$ | 
| **Qwen3-30B-A3B (MoE)** | $3.3\text{B}$ active ($30.5\text{B}$ total) | $\approx 1.85\text{ GB}$ active ($\approx 16.5\text{ GB}$ resident) | $\approx 246\text{ tok/s}$ | $150$**–**$185\text{ tok/s}$ (router/MoE launch bound) | $\approx 7.5\text{ GB}$ | 
| **Qwen3-32B** | $32.8\text{B}$ | $\approx 17.8\text{ GB}$ | $\approx 25.6\text{ tok/s}$ | $20$**–**$22\text{ tok/s}$ | $\approx 6.2\text{ GB}$ | 

## 2. Research Foundation & Existing Engine Reuse Strategy

Rather than reinventing proven subsystems, the engine synthesizes findings from recent Intel GPU and Qwen systems research with selective reuse of mature XPU infrastructure.

### 2.1 Research-to-Implementation Mapping

| Source / Paper | Key Technical Contribution | Concrete Integration into B60 Qwen Engine | 
| ----- | ----- | ----- | 
| **Efficient LLM Inference Solution on Intel GPU** (*arXiv:2401.05391*) | Register-level INT4 unpacking directly into XMX systolic pipelines; avoids materializing dequantized weight matrices in VRAM or SLM. | Core pattern for `unpack_w4_to_vnni2` in our ESIMD `DPAS` prefill kernels and register-resident group dequantization. | 
| **Qwen2.5-1M Technical Report** (*arXiv:2501.15383*) | Dual Chunk Attention (DCA), Chunked Prefill, and dynamic block-sparse prefill attention yielding $3\times$–$7\times$ prefill speedups at ultra-long context. | Implements chunked prefill (chunk size $512$–$2,048$) to bound temporary activation buffers within $24\text{ GB}$ VRAM, plus optional block-sparse prefill for $>32\text{K}$ prompts. | 
| **Qwen3 Technical Report** (*arXiv:2505.09388*) | Introduces **QK-Norm** (RMSNorm applied to $Q$ and $K$ projections before RoPE), drops QKV linear biases in Qwen3 dense/MoE, and uses fine-grained $128$-expert Top-$8$ MoE without shared experts. | Parameterized model config supports both Qwen2.5 (QKV bias, no QK-Norm) and Qwen3 (no QKV bias, fused QK-Norm + RoPE kernel, grouped Top-$8$ MoE dispatch). | 
| **Xe-Forge** (*arXiv:2605.26118*) | Multi-stage automated optimization pipeline encoding Intel GPU hardware constraints for Triton-XPU kernels. | Rapid prototyping workflow for non-linear/experimental ops (e.g., sparse attention, Gated DeltaNet / linear attention blocks in hybrid Qwen3.5+ variants) before freezing hot paths into hand-tuned ESIMD. | 
| **SyclKittens** (*arXiv:2610.04277*) | Hardware-aware tile programming abstractions for Intel GPUs emphasizing L1 prefetching, register-tile balance, and SLM double-buffering. | Guides tile-size selection ($16 \times 32$ per thread for prefill), explicit LSC cache hints, and SLM bank-conflict-free staging. | 

### 2.2 Build-vs-Reuse Component Architecture

* **Compute Kernels (Custom ESIMD + Selective Library Reuse):**

  * **Write custom SYCL/ESIMD** for all bandwidth-critical quantized ops: `W4A16` / `W4A8` linear GEMM & Split-K GEMV, Fused SwiGLU, Fused QK-Norm + RoPE + Paged KV Write, GQA FlashDecoding, and Grouped MoE GEMM.

  * **Reuse `oneDNN` / `oneMKL`** strictly as fallback validation references and for FP16/BF16 `lm_head` / unquantized vision-encoder layers (if extending to Qwen-VL).

  * **Inspect/Extract from `IPEX-LLM` (`intel/ipex-llm`)**: Reference its battle-tested XPU memory-alignment conventions and Level Zero tuning flags while avoiding its heavy Python/PyTorch dispatch overhead.

* **Serving & Runtime Shell (Two Deployment Targets):**

  * **Option A — Lean Native C++20 / Level Zero Engine (Recommended for Maximum Single-User Speed):** Zero-Python executable with custom GGUF/Safetensors-to-B60-VNNI2 weight loader, static VRAM arena, OpenAI-compatible HTTP server, and Level Zero Command List capture. Ideal for saturating $150+$ tok/s on Qwen3-30B-A3B without Python GIL or scheduler jitter.

  * **Option B — vLLM Intel XPU Plugin (Recommended for Multi-User Serving):** Expose the compiled ESIMD kernels as a C++ shared library registered via `torch.library` custom ops into `vLLM`'s XPU backend to inherit continuous batching, prefix caching, and PagedAttention scheduling.

## 3. Qwen Architectural Mapping & Operator Fusion Plan

### 3.1 Supporting the Qwen Family Cleanly

A single runtime graph handles all major Qwen generations through compile-time or graph-build flags:

| Architectural Trait | Qwen2.5 (Dense) | Qwen3 (Dense) | Qwen3-MoE (e.g., 30B-A3B) | 
| ----- | ----- | ----- | ----- | 
| **Attention Projections** | GQA **with** QKV biases (`o_proj` bias-free) | GQA **without** QKV biases | GQA **without** QKV biases | 
| **QK-Norm** | None | **Per-head RMSNorm** on $Q$ and $K$ prior to RoPE | **Per-head RMSNorm** on $Q$ and $K$ prior to RoPE | 
| **Positional Encoding** | RoPE (NTK / YaRN for long context) | RoPE ($\theta = 10^6$, YaRN capable) | RoPE ($\theta = 10^6$) | 
| **FFN / MLP** | Dense SwiGLU (`gate`, `up`, `down`) | Dense SwiGLU (`gate`, `up`, `down`) | Router Linear $\rightarrow$ Softmax/Top-$K$ ($K=8$ of $128$) $\rightarrow$ Routed SwiGLU Experts | 
| **Normalization** | Pre-norm RMSNorm ($\epsilon = 10^{-6}$) | Pre-norm RMSNorm ($\epsilon = 10^{-6}$) | Pre-norm RMSNorm ($\epsilon = 10^{-6}$) | 

### 3.2 Per-Layer Fusion Pipeline (Dense Transformer Block)

A naive PyTorch/SYCL implementation issues $14$–$16$ separate kernels per transformer layer. At $64$ layers (e.g., Qwen3-32B), even $10\ \mu\text{s}$ of launch overhead per kernel costs $10\text{ ms/token}$ (capping speed below $100\text{ tok/s}$ before doing any math). We collapse each dense layer into **6 fused kernel launches**:

1. **Kernel 1 — `Fused_RMSNorm_Input` (or fused into prior residual add):** Computes `x_norm = RMSNorm(x)` once into a tiny L1-resident scratchpad buffer (`[M, H]`). For $M \ge 32$ (`W4A8` mode), simultaneously emits per-token `int8` activations and `fp32` token scales.

2. **Kernel 2 — `Fused_QKV_Linear`:** Concatenates `W_q`, `W_k`, and `W_v` along $N$ into a single packed tensor of width $N_{\text{qkv}} = (H_q + 2 H_{kv}) \cdot D_{\text{head}}$. Reads `x_norm` **once** from L1/VRAM and boosts $N$-tile parallelism. Applies optional QKV bias (Qwen2.5) in epilogue.

3. **Kernel 3 — `Fused_QKNorm_RoPE_KVCacheWrite`:** Reads raw $Q, K, V$ outputs, applies optional per-head RMSNorm to $Q$ and $K$ (Qwen3), applies interleaved/half-rotated RoPE using precomputed $\cos/\sin$ tables, and writes $K$ and $V$ directly into the **Paged KV-Cache** (optionally quantizing to INT8/FP8 on the fly).

4. **Kernel 4 — `GQA_FlashAttention_B60`:**

   * *Prefill (*$M > 1$*):* ESIMD `xmx::dpas` tiled FlashAttention-2 with causal mask and optional block-sparsity.

   * *Decode (*$M = 1$*):* Split-KV **GQA FlashDecoding** that loads each KV page once into registers/SLM and computes attention across all $G_{\text{ratio}} = H_q / H_{kv}$ grouped query heads simultaneously.

5. **Kernel 5 — `Fused_OProj_Residual_RMSNorm`:** Computes `o_proj` (`W4A16`), adds the incoming residual stream `x_res` in registers, writes updated `x_res`, and immediately computes the post-attention `RMSNorm` (for $M=1$, done via a lightweight 1-workgroup RMSNorm epilogue or fused follow-up kernel to avoid global cross-workgroup synchronization).

6. **Kernel 6 — `Fused_GateUp_SwiGLU` + Kernel 7 — `Fused_DownProj_Residual`:**

   * `Fused_GateUp_SwiGLU` reads interleaved `W_gate` and `W_up` tiles, reads `x_mlp_norm` once, computes `SiLU(gate) * up` in FP32 registers, and writes a single `[M, N_ff]` intermediate tensor (cutting intermediate MLP VRAM writes by $50\%$ and intermediate reads by $50\%$).

   * `Fused_DownProj_Residual` multiplies by `W_down` and fuses `+ x_res` directly in its store epilogue.

## 4. Quantization Strategy & Zero-Shuffle Weight Layouts

### 4.1 Avoiding the Lookup-Table (`IQ` Quant) Bottleneck

Irregular, importance-weighted lookup-table quantizations (such as `llama.cpp`'s `IQ4_XS`, `IQ3_XXS`, or non-power-of-two superblock layouts like `Q4_K` with nested 6-bit scales) degrade severely on Xe2 XMX hardware because:

* `DPAS` requires dense, contiguous `VNNI` micro-tiles in registers.

* Non-power-of-two block boundaries prevent alignment with `K_STEP = 16` (FP16) or `K_STEP = 32` (INT8).

* Gather/LUT lookups contend with the vector ALU pipeline and blow up register pressure.

**Recommended Engine Quantization Formats:**

* **Primary (Best Quality-to-Speed Ratio):** Asymmetric or Symmetric **INT4 (`W4A16`)** with power-of-two group size $G = 128$ (or $G = 64$ for higher accuracy on sensitive layers like `down_proj` and `v_proj`), stored in **VNNI-2 micro-tiled layout**.

* **Prefill Accelerator (`W4A8`):** Same 4-bit weights (or VNNI-4 packed variant) dynamically paired with per-token INT8 activations for `s8` `DPAS` when $M \ge 32$.

* **Sensitivity Guardrail:** Keep `lm_head`, embeddings, MoE router gates, and optionally Layer 0 / Final Layer `down_proj` in **Q8_0 (VNNI-4)** or **FP16** to preserve Qwen math/code perplexity with negligible VRAM cost ($<3\%$ size increase).

### 4.2 Exact Xe2 `DPAS` Matrix Geometry

On Battlemage (Xe2, native SIMD16), a single `xmx::dpas<SD, RC, ...>` instruction computes:

$$
C_{[RC \times 16]} \mathrel{+}= A_{[RC \times K_{\text{step}}]} \times B_{[K_{\text{step}} \times 16]}
$$

| Precision Mode | `SD` (Systolic Depth) | `RC` (Repeat Count) | VNNI Factor | $K_{\text{step}}$ | `B` Register Footprint | Peak B60 Rate | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **FP16 / BF16 (`W4A16`)** | $8$ | $1 \dots 8$ | $2$ (`VNNI-2`) | $16$ | $256 \times \text{fp16} = 512\text{B}$ ($8$ GRFs) | $98.5\text{ TFLOPS}$ | 
| **INT8 (`W4A8` / `W8A8`)** | $8$ | $1 \dots 8$ | $4$ (`VNNI-4`) | $32$ | $512 \times \text{int8} = 512\text{B}$ ($8$ GRFs) | $197\text{ TOPS}$ | 

In **VNNI-2** layout, element $(k, n)$ of matrix $B$ ($k \in [0, 15]$, $n \in [0, 15]$) resides at flat FP16 register index:

$$
\text{idx}_{\text{vnni2}}(k, n) = \left\lfloor \frac{k}{2} \right\rfloor \cdot 32 + 2n + (k \bmod 2)
$$

### 4.3 Byte-Level Layout Specification

#### A. Standard Linear Layout (`W4_B60_VNNI2`): `[N/16, K/16, 8, 16]` bytes

Each `[K=16, N=16]` micro-tile occupies $128\text{ bytes}$ (exactly $2$ Xe2 cache lines / $2$ GRFs):

* For depth slice $d \in [0, 7]$ and column $n \in [0, 15]$, byte offset inside the tile is `b = d * 16 + n`:

  * **Low nibble (`b & 0x0F`):** $W(k = 2d,\; n)$

  * **High nibble (`b >> 4`):** $W(k = 2d + 1,\; n)$

* **Why this is zero-shuffle on Xe2:**

  * *During Prefill (`DPAS`):* Xe2 vector ALUs natively support **destination horizontal stride 2** (`<2>:hf`). Writing `lo` to `.select<16, 2>(d * 32 + 0)` and `hi` to `.select<16, 2>(d * 32 + 1)` places `k_even` and `k_odd` directly into adjacent VNNI-2 slots with **zero shuffle instructions**.

  * *During Decode (*$M=1$ *SIMD16 FMA):* Reading 16 contiguous bytes at `d * 16` gives all $n \in [0, 15]$ weights for $k = 2d$ (low nibble) and $k = 2d+1$ (high nibble) in a single coalesced SIMD16 register—**zero transpose or permutation required** for either prefill or decode!

#### B. Interleaved Gate+Up Layout (`W4_B60_SWIGLU_VNNI2`): `[N_ff/16, K/16, 2, 8, 16]` bytes

For `Fused_GateUp_SwiGLU`, interleave each $N=16$ tile of `W_gate` (index `0`) and `W_up` (index `1`) right next to each other along $K$:

* Each `K_STEP = 16` iteration loads $256\text{ bytes}$ contiguously (`128B` Gate tile + `128B` Up tile) from a single base pointer, maximizing GDDR6 DRAM page hits and hardware prefetcher accuracy.

#### C. Structure-of-Arrays (SoA) Scales & Pre-Multiplied Zero-Points

For group size $G = 128$ ($8$ micro-tiles per group):

* Store `scales` (`fp16`) and `scaled_zps` (`fp16`, precomputed offline as $-z \cdot s$) in shape **`[N/16, K/G, 16]`** (or `[N_ff/16, K/G, 2, 16]` for interleaved Gate+Up).

* Each metadata load is a single coalesced $32\text{-byte}$ `block_load<half, 16>` reused across all $8$ micro-tiles in the group.

* Dequantization reduces to a single FMA:

$$
\hat{w}_{k, n} = q_{k, n} \cdot s_{g, n} + \text{szp}_{g, n}, \quad \text{where } \text{szp}_{g, n} = -z_{g, n} \cdot s_{g, n}
$$

### 4.4 Offline Weight Repacker (Python / NumPy Reference)

```
import numpy as np
from typing import Tuple

def repack_w4_b60_vnni2(
    w_int4: np.ndarray,
    scales: np.ndarray,
    zps: np.ndarray,
    group_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Repacks standard row-major INT4 weights into Arc Pro B60 (Xe2) VNNI-2 micro-tiles.
    Args:
      w_int4: uint8   [N, K] with unsigned 4-bit codes in [0, 15]
      scales: float16 [N, K // group_size]
      zps:    float16 [N, K // group_size]
    Returns:
      packed_w:   uint8   [N // 16, K // 16, 8, 16]     (128B per 16x16 tile)
      soa_scales: float16 [N // 16, K // group_size, 16] (32B per group)
      soa_szps:   float16 [N // 16, K // group_size, 16] (32B per group, pre-negated -zp*scale)
    """
    N, K = w_int4.shape
    assert N % 16 == 0, f"N ({N}) must be a multiple of 16 for Xe2 SIMD16"
    assert K % group_size == 0 and group_size % 16 == 0

    # [N/16, 16(n), K/16, 8(d), 2(k_pair)] -> [N/16, K/16, 8(d), 16(n), 2(k_pair)]
    w = w_int4.reshape(N // 16, 16, K // 16, 8, 2)
    w = np.transpose(w, (0, 2, 3, 1, 4))

    # Pack k_even in low nibble, k_odd in high nibble
    packed_w = (w[..., 0] & 0x0F) | ((w[..., 1] & 0x0F) << 4)

    num_g = K // group_size
    s_f32 = scales.astype(np.float32)
    z_f32 = zps.astype(np.float32)

    soa_scales = np.transpose(s_f32.reshape(N // 16, 16, num_g), (0, 2, 1)).astype(np.float16)
    soa_szps   = np.transpose((-z_f32 * s_f32).reshape(N // 16, 16, num_g), (0, 2, 1)).astype(np.float16)

    return (
        np.ascontiguousarray(packed_w, dtype=np.uint8),
        np.ascontiguousarray(soa_scales, dtype=np.float16),
        np.ascontiguousarray(soa_szps, dtype=np.float16),
    )


def repack_w4_b60_fused_swiglu(
    w_gate: np.ndarray, s_gate: np.ndarray, zp_gate: np.ndarray,
    w_up:   np.ndarray, s_up:   np.ndarray, zp_up:   np.ndarray,
    group_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interleaves Gate and Up projections at micro-tile granularity for single-pass
    Fused Gate + Up + SwiGLU kernels.
    Returns:
      packed_gu: uint8   [N_ff // 16, K // 16, 2, 8, 16] (256B per K-step: 128B gate + 128B up)
      scales_gu: float16 [N_ff // 16, K // group_size, 2, 16]
      szps_gu:   float16 [N_ff // 16, K // group_size, 2, 16]
    """
    pg, sg, zg = repack_w4_b60_vnni2(w_gate, s_gate, zp_gate, group_size)
    pu, su, zu = repack_w4_b60_vnni2(w_up,   s_up,   zp_up,   group_size)

    packed_gu = np.stack([pg, pu], axis=2)  # [N/16, K/16, 2, 8, 16]
    scales_gu = np.stack([sg, su], axis=2)  # [N/16, K/G,  2, 16]
    szps_gu   = np.stack([zg, zu], axis=2)  # [N/16, K/G,  2, 16]

    return (
        np.ascontiguousarray(packed_gu, dtype=np.uint8),
        np.ascontiguousarray(scales_gu, dtype=np.float16),
        np.ascontiguousarray(szps_gu,   dtype=np.float16),
    )

```

## 5. Core ESIMD Kernels for Arc Pro B60

### 5.1 Dispatch Matrix Across Batch / Sequence Length $M$

| Regime | $M$ Range | Kernel Path | Why It Wins on B60 | 
| ----- | ----- | ----- | ----- | 
| **Single-Token Decode** | $M = 1$ | **Split-K (**$S=8$**) + SLM Tree Reduction (Factored Group-Dequant SIMD16 FMA)** | Launches $8 \times (N/16) \ge 1,024$ threads across 160 XVEs; factors scales/zps outside the inner $K=128$ loop (8\$\\times$ fewer dequant ALU ops); zero global atomics; saturates $456\text{ GB/s}$. | 
| **Speculative / Small-Batch Decode** | $M \in [2, 7]$ | **Split-K (**$S=4$ **or** $8$**) + SLM Reduction with `xmx::dpas<8, RC>`** | Uses systolic array (`RC = M`) while keeping high XVE occupancy via Split-K. | 
| **Medium Prefill / Batched** | $M \in [8, 31]$ | **`W4A16` ESIMD `xmx::dpas<8, 8>` GEMM (**$16 \times 32$ **tile/thread)** | Balanced register usage ($<160$ GRFs in Large GRF mode); zero SLM barrier overhead. | 
| **Long-Context Prefill** | $M \ge 32$ | **`W4A8` (`s8` DPAS) ESIMD `xmx::dpas<8, 8, int32_t>` GEMM** | Doubles $K_{\text{step}}$ to $32$ (VNNI-4) and targets $197\text{ INT8 TOPS}$. | 

### 5.2 Algebraic Optimization for $M = 1$ Decode (Factored Group Dequantization)

During single-token decode, expanding every weight via $\hat{w}_{k,n} = q_{k,n} s_{g,n} + \text{szp}_{g,n}$ inside the inner loop wastes vector FMAs on every $k$. Because $s_{g,n}$ and $\text{szp}_{g,n}$ are constant across all $128$ elements of group $g$, we distribute the dot product:

$$
y_n = \sum_{g=0}^{K/G - 1} \left[ s_{g, n} \left( \sum_{k \in g} x_k \cdot q_{k, n} \right) + \text{szp}_{g, n} \left( \sum_{k \in g} x_k \right) \right]
$$

* The inner loop accumulates `acc_q += x_k * float(q_{k, n})` (1 vector FMA per $k$ instead of 2) and maintains a **single scalar** `x_sum += x_k` across the group.

* At the end of the $128$-element group ($8$ micro-tiles), only **two** vector FMAs apply `scale` and `szp`:
  `acc_total += acc_q * scale + x_sum * szp;`

* Because $q_{k, n} \in [0, 15]$ and `acc_q` is accumulated in **FP32**, this factorization is mathematically equivalent and numerically cleaner than FP16 intermediate dequantization.

### 5.3 Complete Reference C++ / SYCL ESIMD Implementation (`qwen_esimd_b60.cpp`)

> **Important Build Note:** Place this code in its own dedicated translation unit compiled with `-fsycl-targets=spir64_gen -Xs "-device bmg -options -ze-opt-large-register-file"` (see Section 7).

```
// File: qwen_esimd_b60.cpp
// Target: Intel Arc Pro B60 (Xe2-HPG / BMG-G21, native SIMD16, 2048-bit XMX)

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr int GROUP_SIZE = 128;  // 8 micro-tiles of K=16 per quantization group
constexpr int K_STEP     = 16;   // Xe2 FP16 DPAS: SD(8) * VNNI(2)
constexpr int TILES_PER_G = GROUP_SIZE / K_STEP; // 8

// ============================================================================
// 1. ZERO-SHUFFLE REGISTER DEQUANTIZER (Prefill / Batched M >= 2)
// ============================================================================
// Unpacks 128B [K=16, N=16] W4 micro-tile -> 256 fp16 VNNI-2 elements (8 GRFs)
ESIMD_INLINE simd<sycl::half, 256> unpack_w4_to_vnni2(
    const simd<uint8_t, 128>& raw,
    const simd<sycl::half, 16>& scale,
    const simd<sycl::half, 16>& szp) {

    simd<uint8_t, 128> q_lo = raw & 0x0F;
    simd<uint8_t, 128> q_hi = raw >> 4;
    simd<sycl::half, 256> b_vnni;

    // Xe2 native dst horizontal stride-2 writes directly into VNNI-2 slots
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        simd<sycl::half, 16> f_lo = q_lo.select<16, 1>(d * 16);
        simd<sycl::half, 16> f_hi = q_hi.select<16, 1>(d * 16);

        b_vnni.select<16, 2>(d * 32 + 0) = f_lo * scale + szp;
        b_vnni.select<16, 2>(d * 32 + 1) = f_hi * scale + szp;
    }
    return b_vnni;
}

// ============================================================================
// 2. PREFILL / BATCHED W4A16 LINEAR KERNEL (M >= 8, XMX DPAS 16x32 tile)
// ============================================================================
void launch_qwen_w4a16_gemm_b60(
    sycl::queue& q,
    const sycl::half* A,        // [M, K] row-major fp16 activations
    const uint8_t*    W_packed, // [N/16, K/16, 128] VNNI-2 INT4 weights
    const sycl::half* Scales,   // [N/16, K/G, 16] SoA scales
    const sycl::half* Szps,     // [N/16, K/G, 16] SoA (-zp * scale)
    const sycl::half* Bias,     // [N] optional (Qwen2.5 QKV) or nullptr
    const sycl::half* Residual, // [M, N] optional residual add or nullptr
    sycl::half*       C_out,    // [M, N] row-major fp16 output
    int M, int N, int K) {

    constexpr int N_TILE = 32; // 2x SIMD16 columns per thread
    constexpr int M_TILE = 16; // 2x RC(8) rows per thread

    sycl::range<2> global_range(N / N_TILE, (M + M_TILE - 1) / M_TILE);

    q.parallel_for(global_range, [=](sycl::item<2> idx) SYCL_ESIMD_KERNEL {
        const int n_blk   = idx.get_id(0);
        const int m_blk   = idx.get_id(1);
        const int n0_tile = n_blk * 2;
        const int n1_tile = n_blk * 2 + 1;
        const int k_tiles = K / K_STEP;
        const int g_tiles = K / GROUP_SIZE;

        // 4x FP32 accumulators (32 GRFs total)
        simd<float, 128> acc00(0.0f), acc01(0.0f);
        simd<float, 128> acc10(0.0f), acc11(0.0f);

        for (int g = 0; g < g_tiles; ++g) {
            simd<sycl::half, 16> sc0  = block_load<sycl::half, 16>(Scales + (n0_tile * g_tiles + g) * 16);
            simd<sycl::half, 16> szp0 = block_load<sycl::half, 16>(Szps   + (n0_tile * g_tiles + g) * 16);
            simd<sycl::half, 16> sc1  = block_load<sycl::half, 16>(Scales + (n1_tile * g_tiles + g) * 16);
            simd<sycl::half, 16> szp1 = block_load<sycl::half, 16>(Szps   + (n1_tile * g_tiles + g) * 16);

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP;

                // Load A tiles: [8, 16] fp16 each (8 GRFs combined)
                simd<sycl::half, 128> a0, a1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int row0 = sycl::min(m_blk * 16 + r,     M - 1);
                    int row1 = sycl::min(m_blk * 16 + r + 8, M - 1);
                    a0.select<16, 1>(r * 16) = block_load<sycl::half, 16>(A + row0 * K + k_off);
                    a1.select<16, 1>(r * 16) = block_load<sycl::half, 16>(A + row1 * K + k_off);
                }

                // Coalesced 128B loads for W4 micro-tiles
                auto raw0 = block_load<uint8_t, 128>(W_packed + (n0_tile * k_tiles + kt) * 128);
                auto raw1 = block_load<uint8_t, 128>(W_packed + (n1_tile * k_tiles + kt) * 128);

                // Zero-shuffle VNNI-2 unpack (16 GRFs combined)
                auto b0 = unpack_w4_to_vnni2(raw0, sc0, szp0);
                auto b1 = unpack_w4_to_vnni2(raw1, sc1, szp1);

                // Xe2 XMX DPAS: SD=8, RC=8, SIMD16
                acc00 = xmx::dpas<8, 8, float>(acc00, a0, b0);
                acc01 = xmx::dpas<8, 8, float>(acc01, a0, b1);
                acc10 = xmx::dpas<8, 8, float>(acc10, a1, b0);
                acc11 = xmx::dpas<8, 8, float>(acc11, a1, b1);
            }
        }

        // Epilogue: optional bias + optional residual + coalesced fp16 store
        simd<float, 16> bias0(0.0f), bias1(0.0f);
        if (Bias != nullptr) {
            bias0 = block_load<sycl::half, 16>(Bias + n0_tile * 16);
            bias1 = block_load<sycl::half, 16>(Bias + n1_tile * 16);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row0 = m_blk * 16 + r;
            int row1 = m_blk * 16 + r + 8;

            if (row0 < M) {
                simd<float, 16> v0 = acc00.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc01.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row0 * N + n0_tile * 16));
                    v1 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row0 * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + row0 * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + row0 * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
            if (row1 < M) {
                simd<float, 16> v0 = acc10.select<16, 1>(r * 16) + bias0;
                simd<float, 16> v1 = acc11.select<16, 1>(r * 16) + bias1;
                if (Residual != nullptr) {
                    v0 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row1 * N + n0_tile * 16));
                    v1 += simd<float, 16>(block_load<sycl::half, 16>(Residual + row1 * N + n1_tile * 16));
                }
                block_store<sycl::half, 16>(C_out + row1 * N + n0_tile * 16, simd<sycl::half, 16>(v0));
                block_store<sycl::half, 16>(C_out + row1 * N + n1_tile * 16, simd<sycl::half, 16>(v1));
            }
        }
    });
}

// ============================================================================
// 3. COMPANION DECODE KERNEL A: SPLIT-K + SLM LINEAR GEMV (M = 1)
//    Used for QKV_proj, O_proj, Down_proj (optional Bias + Residual fusion)
// ============================================================================
template <int SPLIT_K = 8>
void launch_qwen_w4a16_decode_splitk_b60(
    sycl::queue& q,
    const sycl::half* X,        // [K] fp16 input activation vector
    const uint8_t*    W_packed, // [N/16, K/16, 128] VNNI-2 INT4 weights
    const sycl::half* Scales,   // [N/16, K/G, 16]
    const sycl::half* Szps,     // [N/16, K/G, 16]
    const sycl::half* Bias,     // [N] or nullptr
    const sycl::half* Residual, // [N] or nullptr
    sycl::half*       Y_out,    // [N] fp16 output vector
    int N, int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2, "SPLIT_K must be power of 2");

    const int num_n_tiles = N / 16;
    const int k_tiles     = K / K_STEP;
    const int g_tiles     = K / GROUP_SIZE;

    // 1 workgroup per N=16 tile, SPLIT_K threads per workgroup
    // Example (N=4096, SPLIT_K=8): 256 workgroups * 8 = 2,048 threads across 160 XVEs
    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // Allocate SPLIT_K * 16 floats = SPLIT_K * 64 bytes of SLM (512B for SPLIT_K=8)
        constexpr uint32_t SLM_BYTES = SPLIT_K * 16 * sizeof(float);
        slm_init<SLM_BYTES>();

        const int n_tile = item.get_group(0);
        const int sk     = item.get_local_id(0);

        // Assign contiguous K-group chunks to each Split-K thread for GDDR6 row-buffer hits
        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_total(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            // Load 32B SoA metadata once per 128 K-elements
            simd<float, 16> sc  = block_load<sycl::half, 16>(Scales + (n_tile * g_tiles + g) * 16);
            simd<float, 16> szp = block_load<sycl::half, 16>(Szps   + (n_tile * g_tiles + g) * 16);

            simd<float, 16> acc_q(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP;

                // Load 16 fp16 activations (32B, hits L1/L2 across all N-tile workgroups)
                simd<float, 16> x_vec = block_load<sycl::half, 16>(X + k_off);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                // Single coalesced 128B load for the [K=16, N=16] W4 micro-tile
                const uint8_t* w_ptr = W_packed + (n_tile * k_tiles + kt) * 128;
                simd<uint8_t, 128> raw = block_load<uint8_t, 128>(w_ptr);

                // Inner dot product: zero shuffles, slice-by-slice to keep live GRFs < 48
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    simd<uint8_t, 16> packed_row = raw.select<16, 1>(d * 16);
                    simd<float, 16> q_lo = packed_row & 0x0F;
                    simd<float, 16> q_hi = packed_row >> 4;

                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    acc_q += x_even * q_lo;
                    acc_q += x_odd  * q_hi;
                }
            }

            // Factored group dequantization: 2 vector FMAs per 128 K-elements
            acc_total += acc_q * sc + x_sum * szp;
        }

        // Write thread partial sum to SLM (64-byte aligned, bank-conflict free)
        slm_block_store<float, 16>(sk * 64, acc_total);
        barrier();

        // Tree reduction in SLM for power-of-2 SPLIT_K (log2(SPLIT_K) barriers)
        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                simd<float, 16> other = slm_block_load<float, 16>((sk + stride) * 64);
                acc_total += other;
                if (stride > 1) {
                    slm_block_store<float, 16>(sk * 64, acc_total);
                }
            }
            if (stride > 1) {
                barrier();
            }
        }

        // Thread 0 executes fused epilogue and single coalesced 32B store
        if (sk == 0) {
            if (Bias != nullptr) {
                acc_total += simd<float, 16>(block_load<sycl::half, 16>(Bias + n_tile * 16));
            }
            if (Residual != nullptr) {
                acc_total += simd<float, 16>(block_load<sycl::half, 16>(Residual + n_tile * 16));
            }
            block_store<sycl::half, 16>(Y_out + n_tile * 16, simd<sycl::half, 16>(acc_total));
        }
    });
}

// ============================================================================
// 4. COMPANION DECODE KERNEL B: FUSED GATE + UP + SwiGLU (SPLIT-K + SLM, M = 1)
//    Reads X once, reads interleaved 256B Gate+Up weight pairs, fuses SiLU(g)*u
// ============================================================================
template <int SPLIT_K = 8>
void launch_qwen_w4a16_fused_swiglu_decode_b60(
    sycl::queue& q,
    const sycl::half* X,           // [K] RMSNormed input vector
    const uint8_t*    W_gu_packed, // [N_ff/16, K/16, 2, 128] interleaved Gate(0) + Up(1)
    const sycl::half* Scales_gu,   // [N_ff/16, K/G, 2, 16]
    const sycl::half* Szps_gu,     // [N_ff/16, K/G, 2, 16]
    sycl::half*       Y_out,       // [N_ff] fp16 SwiGLU output -> feeds down_proj
    int N_ff, int K) {

    static_assert((SPLIT_K & (SPLIT_K - 1)) == 0 && SPLIT_K >= 2, "SPLIT_K must be power of 2");

    const int num_n_tiles = N_ff / 16;
    const int k_tiles     = K / K_STEP;
    const int g_tiles     = K / GROUP_SIZE;

    // Example (Qwen3-14B, N_ff=17408, SPLIT_K=8): 1,088 workgroups * 8 = 8,704 threads
    sycl::nd_range<1> range(num_n_tiles * SPLIT_K, SPLIT_K);

    q.parallel_for(range, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // SLM stores Gate partials [0 .. SPLIT_K-1] and Up partials [SPLIT_K .. 2*SPLIT_K-1]
        // Total SLM = 2 * SPLIT_K * 64B = 1,024 bytes per workgroup (for SPLIT_K=8)
        constexpr uint32_t GATE_SLM_BASE = 0;
        constexpr uint32_t UP_SLM_BASE   = SPLIT_K * 64;
        constexpr uint32_t SLM_BYTES     = 2 * SPLIT_K * 64;
        slm_init<SLM_BYTES>();

        const int n_tile = item.get_group(0);
        const int sk     = item.get_local_id(0);

        const int g_per_thr = (g_tiles + SPLIT_K - 1) / SPLIT_K;
        const int g_start   = sk * g_per_thr;
        const int g_end     = sycl::min(g_start + g_per_thr, g_tiles);

        simd<float, 16> acc_gate(0.0f);
        simd<float, 16> acc_up(0.0f);

        for (int g = g_start; g < g_end; ++g) {
            // Single 64B coalesced load fetches Gate(16) + Up(16) scales together
            const int meta_off = (n_tile * g_tiles + g) * 32;
            simd<sycl::half, 32> sc_pair  = block_load<sycl::half, 32>(Scales_gu + meta_off);
            simd<sycl::half, 32> szp_pair = block_load<sycl::half, 32>(Szps_gu   + meta_off);

            simd<float, 16> sc_g  = sc_pair.select<16, 1>(0);
            simd<float, 16> sc_u  = sc_pair.select<16, 1>(16);
            simd<float, 16> szp_g = szp_pair.select<16, 1>(0);
            simd<float, 16> szp_u = szp_pair.select<16, 1>(16);

            simd<float, 16> acc_qg(0.0f);
            simd<float, 16> acc_qu(0.0f);
            float x_sum = 0.0f;

            #pragma unroll
            for (int kt_in_g = 0; kt_in_g < TILES_PER_G; ++kt_in_g) {
                const int kt    = g * TILES_PER_G + kt_in_g;
                const int k_off = kt * K_STEP;

                // Read X once and reuse for BOTH Gate and Up projections
                simd<float, 16> x_vec = block_load<sycl::half, 16>(X + k_off);
                x_sum += sycl::ext::intel::esimd::reduce<float>(x_vec, std::plus<>{});

                // Single 256B coalesced burst load: [0..127] = Gate tile, [128..255] = Up tile
                const uint8_t* w_ptr = W_gu_packed + (n_tile * k_tiles + kt) * 256;
                simd<uint8_t, 128> raw_g = block_load<uint8_t, 128>(w_ptr);
                simd<uint8_t, 128> raw_u = block_load<uint8_t, 128>(w_ptr + 128);

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float x_even = x_vec[2 * d];
                    float x_odd  = x_vec[2 * d + 1];

                    // Gate tile slice
                    simd<uint8_t, 16> pg = raw_g.select<16, 1>(d * 16);
                    acc_qg += x_even * simd<float, 16>(pg & 0x0F);
                    acc_qg += x_odd  * simd<float, 16>(pg >> 4);

                    // Up tile slice
                    simd<uint8_t, 16> pu = raw_u.select<16, 1>(d * 16);
                    acc_qu += x_even * simd<float, 16>(pu & 0x0F);
                    acc_qu += x_odd  * simd<float, 16>(pu >> 4);
                }
            }

            // Factored group dequantization for both Gate and Up
            acc_gate += acc_qg * sc_g + x_sum * szp_g;
            acc_up   += acc_qu * sc_u + x_sum * szp_u;
        }

        // Store both partial vectors to SLM
        slm_block_store<float, 16>(GATE_SLM_BASE + sk * 64, acc_gate);
        slm_block_store<float, 16>(UP_SLM_BASE   + sk * 64, acc_up);
        barrier();

        // Parallel SLM tree reduction for both Gate and Up simultaneously
        #pragma unroll
        for (int stride = SPLIT_K / 2; stride > 0; stride >>= 1) {
            if (sk < stride) {
                acc_gate += slm_block_load<float, 16>(GATE_SLM_BASE + (sk + stride) * 64);
                acc_up   += slm_block_load<float, 16>(UP_SLM_BASE   + (sk + stride) * 64);
                if (stride > 1) {
                    slm_block_store<float, 16>(GATE_SLM_BASE + sk * 64, acc_gate);
                    slm_block_store<float, 16>(UP_SLM_BASE   + sk * 64, acc_up);
                }
            }
            if (stride > 1) {
                barrier();
            }
        }

        // Thread 0 computes fused SwiGLU in FP32 registers: SiLU(gate) * up
        if (sk == 0) {
            simd<float, 16> silu_gate = acc_gate / (1.0f + exp(-acc_gate));
            simd<sycl::half, 16> out  = silu_gate * acc_up;
            block_store<sycl::half, 16>(Y_out + n_tile * 16, out);
        }
    });
}

```

### 5.4 Upgrading Long-Context Prefill to `W4A8` (`s8` DPAS)

When prompt length $M \ge 32$, switch from `W4A16` to **symmetric `W4A8`** to unlock the B60's $197\text{ INT8 TOPS}$:

1. **Activation Quantization:** Inside `Fused_RMSNorm_Input`, compute per-token dynamic max $a_{\max} = \max_k |x_{m, k}|$, set $s_a = a_{\max} / 127.0$, and write `int8_t` activations $q_{a} = \text{round}(x / s_a)$.

2. **VNNI-4 Weight Layout (`[N/16, K/32, 8, 16, 2]` bytes):** Pack 4 consecutive `K` nibbles per depth slice $d \in [0, 7]$ into 2 bytes per column $n$. Unpack directly to signed `int8_t` (shift & sign-extend) in registers—bypassing FP16 conversion entirely.

3. **Systolic Call:** Execute `xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(acc_i32, a_i8, b_i8)` (computing $K_{\text{step}} = 32$ per instruction).

4. **Group Rescaling:** After every group ($4$ steps of $K = 32$ for $G = 128$), convert `acc_i32` to FP32 and accumulate `acc_f32 += float(acc_i32) * (s_a * s_w)`.

## 6. Attention, KV-Cache, MoE & Multi-B60 Subsystems

### 6.1 GQA FlashDecoding on Xe2

Modern Qwen models use aggressive **Grouped-Query Attention (GQA)** (e.g., $H_q = 40, H_{kv} = 8$ with $G_{\text{ratio}} = 5$, or $H_q = 32, H_{kv} = 4$ with $G_{\text{ratio}} = 8$, head dimension $D = 128$).

* **Naive failure mode:** Assigning one thread group per query head loads the entire KV-cache $G_{\text{ratio}}$ times from GDDR6, wasting $80\%$–$87.5\%$ of bandwidth.

* **B60 GQA FlashDecoding Design:**

  1. **Group-Shared KV Loads:** Assign each workgroup to one **KV head** $h_{kv}$ and a **Split-KV sequence partition** $p \in [0, P-1]$ (e.g., $P = 16$ or $32$ partitions when context length $L \ge 4,096$).

  2. **Register-Resident Queries:** Load all $G_{\text{ratio}}$ query vectors (`[G_ratio, 128]`) for that KV head into registers once ($8 \times 128 \times 2\text{B} = 2\text{ KB} = 32\text{ GRFs}$).

  3. **Paged KV Streaming:** Walk the block table ($16$-token or $32$-token pages). Load each $K$ and $V$ block **once** from VRAM (dequantizing on the fly if INT8/FP8 KV-cache is active), compute dot products across all $G_{\text{ratio}}$ query heads, and update online softmax stats `(m_i, l_i, O_i)` in FP32.

  4. **Log-Sum-Exp Reduction:** A tiny second kernel merges the $P$ partial outputs via standard FlashDecoding log-sum-exp rescaling.

### 6.2 Paged KV-Cache VRAM Budgeting (24 GB B60)

KV-cache memory per token across $L_{\text{layers}}$ layers, $H_{kv}$ KV heads, and head dimension $D$:

$$
\text{Bytes/token} = 2 \cdot L_{\text{layers}} \cdot H_{kv} \cdot D \cdot b_{\text{elem}}
$$

where $b_{\text{elem}} = 2$ for FP16/BF16 and $b_{\text{elem}} \approx 1.06$ for per-head INT8/FP8 (with FP16 scale).

| Model | $L_{\text{layers}}$ | $H_{kv} \times D$ | FP16 KV Cost / $1\text{K}$ Tokens | INT8/FP8 KV Cost / $1\text{K}$ Tokens | Max Context on 24 GB B60 (FP16 KV) | Max Context on 24 GB B60 (INT8/FP8 KV) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Qwen3-8B** | $36$ | $8 \times 128$ | $144\text{ MB}$ | $\approx 76\text{ MB}$ | $\approx 128\text{K}$ | $\approx 240\text{K}$ | 
| **Qwen2.5-14B** | $48$ | $8 \times 128$ | $192\text{ MB}$ | $\approx 102\text{ MB}$ | $\approx 78\text{K}$ | $\approx 148\text{K}$ | 
| **Qwen3-30B-A3B** | $48$ | $4 \times 128$ | $96\text{ MB}$ | $\approx 51\text{ MB}$ | $\approx 72\text{K}$ | $\approx 136\text{K}$ | 
| **Qwen3-32B** | $64$ | $8 \times 128$ | $256\text{ MB}$ | $\approx 136\text{ MB}$ | $\approx 21\text{K}$ | $\approx 40\text{K}$ | 

* **Recommendation:** Default to **INT8 or FP8 E4M3** KV-cache quantization with per-head/per-page scales (`K8V8`, or `K8V4` for $>64\text{K}$ contexts on 32B models). Because `K` is more sensitive to quantization noise than `V`, keep `K` at 8-bit before compressing `V` to 4-bit.

### 6.3 Qwen3-MoE Execution Pipeline (e.g., Qwen3-30B-A3B)

Qwen3-MoE activates $K_{\text{top}} = 8$ of $128$ fine-grained experts per token (`N_ff_expert = 768`, `H = 2048`):

* **Single-Token Decode (**$M = 1$**):** Exactly $8$ experts are active. Launching $8$ separate tiny kernels causes severe dispatch overhead. Instead, build a **Single-Launch Multi-Expert Indirect ESIMD Kernel**:

  1. A tiny router kernel computes `topk_ids[8]` and `topk_weights[8]` in VRAM.

  2. Launch **one** `Fused_MoE_GateUp_SwiGLU_Decode` kernel with grid `(8, N_ff_expert / 16 * SPLIT_K)`. Workgroup dimension `0` indexes `e = topk_ids[slot]`, offsetting directly into the contiguous expert weight array `W_experts[e]`.

  3. Launch **one** `Fused_MoE_DownProj_WeightedSum` kernel that multiplies each expert's output by `topk_weights[slot]` and accumulates across the 8 experts into the residual stream (either via a tiny 8-way reduction or FP32 `atomic_add` across only 8 experts).

* **Prefill (**$M \ge 8$**):** Use **Token-Expert Sorting (Fused MoE Grouping)**:

  1. Compute an expert histogram and prefix-sum in SLM (`128` bins fit in $512\text{ bytes}$).

  2. Permute input activations into contiguous expert buckets (`[total_routed_tokens, H]`).

  3. Dispatch a **Grouped ESIMD `xmx::dpas` GEMM** reading `(expert_id, token_start, token_count)` from a device metadata table so every active expert with $\ge 4$ tokens saturates XMX systolic arrays.

### 6.4 Scaling to Dual Arc Pro B60 ($48\text{ GB}$ VRAM)

For **Qwen2.5-72B** (W4 $\approx 39\text{ GB}$) or ultra-long-context **Qwen3-32B**, deploy **Tensor Parallelism (**$TP = 2$**)** across two Arc Pro B60 cards over PCIe 5.0 x8:

* **Column-Parallel:** `QKV_proj` (split by KV heads) and `Gate + Up` (split by `N_ff / 2`). Zero inter-GPU communication.

* **Row-Parallel:** `O_proj` and `Down_proj`. Requires **2 AllReduces per layer** of just `[M, H]` FP16 bytes (for $M=1, H=8192$, only $16\text{ KB}$ **per AllReduce**).

* **Communication Path:** Use **Level Zero Peer-to-Peer IPC (`zeDeviceCanAccessPeer`)** or **oneCCL** with direct PCIe DMA copy + local add. At $16\text{ KB}$ per message, PCIe latency ($\approx 4$–$8\ \mu\text{s}$ per AllReduce) is dominant—overlap or fuse the residual add immediately after the P2P copy.

## 7. Runtime, Graph Capture, Compilation & Xe2 Pitfalls

### 7.1 Level Zero Execution & Host Overhead Elimination

During single-token decode at $150\text{ tok/s}$ ($6.6\text{ ms/token}$ across $48$ layers $\approx 137\ \mu\text{s/layer}$), standard SYCL queue submission overhead ($\approx 15$–$25\ \mu\text{s/kernel}$) would consume over $50\%$ of total wall time.

1. **Static VRAM Arena Allocator:** Pre-allocate all model weights, paged KV-cache pools, and maximum-chunk activation scratchpads at startup via `sycl::aligned_alloc_device(256, bytes, q)`. Perform **zero** allocations or frees during generation.

2. **Level Zero Immediate Command Lists:** Enable `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` to bypass batched host command-queue flushing, dropping dispatch latency to $\approx 2$–$4\ \mu\text{s}$.

3. **Command List Graph Capture (`sycl_ext_oneapi_graph` or Raw Level Zero `zeCommandListAppendLaunchKernel`):**

   * Record the entire $M = 1$ decode step (all layers + sampling) into a reusable **mutable command list / SYCL Graph**.

   * Between tokens, update only the 2–3 device-side scalar parameters (`token_id`, `seq_pos`, `kv_block_table_offset`) via a tiny device pointer buffer so the captured command list replays with **one host submission per token**.

### 7.2 B60 Compilation Flags & CMake Structure

Compile ESIMD kernels Ahead-of-Time (AOT) specifically for `bmg` to eliminate multi-minute JIT warmups and enforce Large GRF mode:

```
# 1. Compile isolated ESIMD DPAS / Split-K translation unit (Large GRF enabled)
icpx -fsycl -O3 -fPIC -std=c++20 \
  -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options -ze-opt-large-register-file" \
  -c qwen_esimd_b60.cpp -o qwen_esimd_b60.o

# 2. Compile standard SYCL / host runtime files (default GRF mode for higher occupancy)
icpx -fsycl -O3 -fPIC -std=c++20 \
  -fsycl-targets=spir64_gen \
  -Xs "-device bmg" \
  -c engine_runtime.cpp -o engine_runtime.o

# 3. Link final binary
icpx -fsycl -O3 qwen_esimd_b60.o engine_runtime.o -lze_loader -o qwen_b60_engine

```

#### Recommended Linux Runtime Environment Variables

```
# Minimize per-kernel submission latency on Level Zero
export UR_L0_USE_IMMEDIATE_COMMANDLISTS=1
# Disable persistent kernel cache while iterating on ESIMD kernels on Xe2
export SYCL_CACHE_PERSISTENT=0
# Pin execution to discrete Arc Pro B60 (avoiding integrated GPU)
export ONEAPI_DEVICE_SELECTOR="level_zero:0"

```

### 7.3 Known Xe2 / IGC Engineering Pitfalls & Guardrails

1. **ESIMD DPAS Multi-TU Miscompilation Regression (`intel/llvm#21741`):**

   * *Symptom:* On Battlemage (Xe2) drivers/IGC builds, an ESIMD `xmx::dpas` kernel that passes standalone tests can silently produce wrong outputs for work-items `>= 1` when linked inside a large multi-TU SYCL project.

   * *Mitigation:* Keep ESIMD DPAS kernels isolated in a small, dedicated `.so` / translation unit, and run an **automated startup self-test** inside the linked engine binary comparing every ESIMD kernel (`GEMM`, `Split-K Decode`, `Fused SwiGLU`, `FlashAttention`) against an FP32 CPU/oneMKL reference across multiple work-items before serving.

2. **`ext_intel_matrix` (`joint_matrix`) False-Negative Reporting:**

   * *Symptom:* Some Linux Level Zero + oneAPI toolchains report `ext_intel_matrix` aspect as `false` on BMG even though XMX hardware is active.

   * *Mitigation:* Target `sycl::ext::intel::esimd::xmx::dpas` directly rather than `joint_matrix`.

3. **Silent Register Spilling:**

   * *Symptom:* Adding one extra temporary vector inside an ESIMD loop pushes usage over $256$ GRFs, causing IGC to spill to scratch GDDR6 and collapsing throughput by $3\times$–$5\times$.

   * *Mitigation:* Inspect register counts and spill counts during CI builds using `ocloc` / IGC shader dumps (`IGC_ShaderDumpEnable=1`) and enforce **`spill_size == 0`** as a hard build gate for all hot kernels.

4. **Subgroup / Vector Alignment:**

   * Never use non-power-of-two ESIMD `simd<T, N>` widths or unaligned `block_load` addresses ($<16\text{B}$ aligned for `block_load`, $<64\text{B}$ for optimal cache-line fetches). Pad any unusual model dimension $N$ or $K$ to a multiple of $16$ (or $128$ for $K$) during offline weight repacking.

## 8. Phased Implementation Roadmap & Profiling Protocol

### Phase 0: Hardware Bring-Up & Numerical Verification Harness (Week 1)

* Verify Linux kernel `xe` driver, Level Zero V2 runtime, and `icpx` AOT compilation for `-device bmg`.

* Write a standalone C++ micro-harness that allocates USM device buffers, measures raw GDDR6 `memcpy` ceiling (verify $\approx 400$–$430\text{ GB/s}$ sustained), and implements an automated FP32 reference comparator (max absolute error and cosine similarity $\ge 0.9995$) to guard against `intel/llvm#21741`.

### Phase 1: Offline Repacker & Linear Kernel Roofline Tuning (Weeks 2–3)

* Build the Python/C++ converter from Safetensors (GPTQ/AWQ/AutoRound) or GGUF (`Q4_0` / `Q4_K` re-quantized to uniform `W4_G128`) into a memory-mapped `.b60w4` binary format storing `W4_B60_VNNI2`, `W4_B60_SWIGLU_VNNI2`, and SoA metadata aligned to $4\text{ KB}$ pages.

* Benchmark `launch_qwen_w4a16_decode_splitk_b60` and `launch_qwen_w4a16_fused_swiglu_decode_b60` across Qwen3-14B shapes (`K=5120, N=17408`). Sweep `SPLIT_K` $\in \{4, 8, 16\}$ until achieved effective bandwidth reaches $\ge 370\text{ GB/s}$ ($>81\%$ of $456\text{ GB/s}$).

* Benchmark `launch_qwen_w4a16_gemm_b60` at $M \in \{16, 64, 512, 2048\}$ and implement the `W4A8` (`s8` DPAS) path for $M \ge 32$.

### Phase 2: Fused Qwen Attention & End-to-End Dense Model (Weeks 4–6)

* Implement `Fused_RMSNorm`, `Fused_QKNorm_RoPE_KVCacheWrite` (supporting both Qwen2.5 and Qwen3), and `GQA_FlashDecoding` (with INT8/FP8 KV-cache support).

* Assemble the complete static-arena C++ forward pass and validate exact greedy token-match / KL-divergence against Hugging Face / `llama.cpp` FP16 reference on **Qwen3-8B** and **Qwen2.5-14B**.

### Phase 3: Qwen-MoE & Long-Context Scaling (Weeks 7–8)

* Implement the single-launch indirect multi-expert decode kernel and SLM-sorted grouped `DPAS` prefill kernel for **Qwen3-30B-A3B**.

* Add Chunked Prefill (chunk size $1,024$) and Dual Chunk Attention / block-sparse prefill support for $64\text{K}$–$128\text{K}+$ contexts.

### Phase 4: Level Zero Graph Capture & Production Profiling (Weeks 9–10)

* Wrap the steady-state decode loop in Level Zero mutable command lists / SYCL Graphs.

* Profile end-to-end latency breakdown using **Intel VTune Profiler (GPU Compute/Media Hotspots)** and **oneAPI Intercept Layer (`cliloader` / `ze_tracer`)**:

  * Verify inter-kernel GPU idle gaps are $<5\ \mu\text{s}$.

  * Verify **XMX Active Utilization** $>70\%$ during prefill ($M \ge 512$).

  * Verify **GDDR6 Bandwidth Utilization** $>80\%$ during decode ($M = 1$) with **zero GRF spills**.

* *(Optional)* Add Dual-B60 $TP=2$ support via Level Zero P2P IPC for 72B-class Qwen models.

Both **Qwen3.8-Flash-Next** and **Qwen4-35B-A3B** abandon standard dense-attention Qwen2.5/Qwen3 layouts in favor of the unified **Qwen4 hybrid architecture**: a **3:1 Gated DeltaNet (GDN) + Qwen Sparse Attention (QSA)** backbone, **4-branch Gated Residual (GR / Hyper-Connections)**, an offloadable **N-gram Embedding (PLE / Engram)** table, fine-grained **Sparse MoE + 1 Shared Expert**, and built-in **Multi-Token Prediction (MTP)**.

Specializing the **Intel Arc Pro B60** (20 Xe2-cores, 160 XMX engines, SIMD16, 192 KB L1/SLM per core, 24 GB GDDR6 at 456 GB/s, PCIe 5.0 x8) engine for these two models changes the bottleneck profile dramatically—shifting the primary fight from simple GEMV bandwidth to **kernel-launch elimination, recurrent-state fusion, sparse micro-block indexing, and tiered PCIe 5.0 memory orchestration**.

---

## 1. Exact Architectural Profiles vs. Arc Pro B60 Fit

| Spec | **Qwen4-35B-A3B** | **Qwen3.8-Flash-Next** | B60 Hardware Alignment |
| --- | --- | --- | --- |
| **MoE Backbone / Active** | **35B total / 3B active** | **~125B total / 6B active** | Qwen4-A3B fits **100% in 24 GB VRAM** (W4A16); Flash-Next needs tiered VRAM + DDR/NVMe streaming. |
| **N-gram Table (PLE / Engram)** | **20B params** (layer 1) | **51B params** (layer 2; 128 shards × 2.5M × 160) | Store in **FP8 E4M3FN** in host RAM / lazy-mmapped NVMe; async prefetch over PCIe 5.0 x8. |
| **Layer Stack (3:1 Hybrid)** | **40 layers** (30 GDN + 10 QSA) | **48 layers** (36 GDN + 12 QSA) | 75% of layers are fixed-state linear attention; only 25% grow KV cache. |
| **Hidden / MoE Dim** | `H=2048`, `I_moe=512` | `H=2560`, `I_moe=640` | **Exact multiples of 128 and 16**—zero padding waste for Xe2 `DPAS` + `g128` quantization. |
| **MoE Routing** | **256 experts, top-8** + shared | **512 experts, top-10** + shared (`640`) | High active-expert fragmentation requires fused persistent MoE dispatch. |
| **QSA Attention** | **16 Q / 2 KV** (8:1), `d=256` | **24 Q / 2 KV** (12:1), `d=256` | Qwen4-A3B's 8:1 GQA maps **1:1** to Xe2's `RC=8` XMX `DPAS` tile! |
| **QSA Indexer** | 4 Q / 1 KV, `d=128`, budget 2048 | 4 Q / 1 KV, `d=128`, budget 2048 (512 blocks) | Caps decode attention KV reads at 2,048 tokens even at 262K–1M context. |
| **Gated DeltaNet (GDN)** | **32 V-heads**, `d=128` | **16 K / 48 V-heads**, `d=128` | `128×128` FP16 state = **32 KB/head**—fits inside B60's 192 KB L1/SLM per Xe2-core. |
| **Hyper-Connections (GR)** | `hc_count=4`, `hc_lowrank=256` | `hc_count=4` | Supports **FP8 residual state storage** to cut memory traffic. |
| **Speculative Head** | **2B MTP** (1 layer) or **DFlash2** | **1.4B MTP** (1 layer) or **DFlash2** | Quantize MTP experts to W4A16 (~0.83 GB); use DFlash2 (`block_size=8`) for Flash-Next. |

---

## 2. Precision Map: Intel AutoRound Mixed-Precision Recipe

Blind uniform 4-bit quantization degrades Gated DeltaNet recurrent stability and QSA indexer recall. Follow the sensitivity map validated by Intel's **AutoRound** recipes for Qwen3.8-Flash-Next / Qwen4-class checkpoints:

| Tensor Group | Precision & Layout | Why on Arc Pro B60 |
| --- | --- | --- |
| **Routed MoE Experts (`gate`, `up`, `down`)** | **INT4 W4A16 `g128` symmetric (AutoRound)** in zero-shuffle **VNNI-2 `[N/16, K/16, 8, 16]**` | ~90% of model bytes; `I_moe` (512 / 640) and `H` (2048 / 2560) divide evenly by 128 and 16. |
| **GDN Projections (`in_proj_qkv`, `in_proj_z`, `out_proj`)** | **INT8 W8A16 `g128` symmetric (AutoRound)** | Prevents drift in the recurrent delta-rule state; supports **INT8 `s8` DPAS** (197 TOPS) during prefill. |
| **N-gram PLE / Engram Table** | **FP8 E4M3FN** + single global FP32 scale | Cuts host RAM / SSD size in half (~20 GB for Qwen4-A3B, ~51 GB for Flash-Next) with lossless lookup quality. |
| **MTP Routed Experts** | **INT4 W4A16 `g128` RTN** | Shrinks MTP footprint to ~0.83 GB while preserving ~60–63% draft acceptance. |
| **QSA Projections, Indexer, Shared Expert, Routers, GR/HC, `lm_head**` | **BF16 / FP16** | Tiny parameter footprint; keeping them in 16-bit preserves top-k routing and sparse block indexing accuracy. |
| **QSA KV Cache** | **Q8_0** (or asymmetric INT8) | 262K populated context adds only **~6.24 GiB** VRAM over 8K because only 10–12 layers store KV. |

---

## 3. Seven B60-Specific Performance Optimizations

### 3.1 Eliminating the "+1,000 Kernel Dispatches/Token" Tax

Real-world profiling shows Qwen4-35B-A3B issues **~1,000 more GPU kernel dispatches per token** than Qwen3.6 due to Hyper-Connections, GDN gates, QSA indexing, and MoE routing. On Level Zero, 1,000 unbatched launches burn **5–15 ms/token** purely in driver/CPU overhead.

* **Fused Hyper-Connection + Zero-Centered RMSNorm Kernel:** Both models use 4-branch **Gated Residual (GR)** (`hc_count=4`) and zero-centered RMSNorm. Store the 4-branch residual stream in **FP8** (natively supported by GR)—only `4 × 2048 = 8 KB` per token for Qwen4-A3B—and fuse the dynamic low-rank gate projection, 4-branch read/write mix, and RMSNorm into **one ESIMD kernel** before every attention/MoE block.
* **Level Zero Mutable Command Lists (Decode Graph Capture):** Record the entire 40-layer or 48-layer decode graph (including GPU-side router top-k indices so there are **zero host-device syncs**) into a reusable Level Zero Command List with `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`. Update only the token ID, RoPE position, and KV write slot pointers per step via mutable kernel arguments.

### 3.2 Fused Gated DeltaNet (GDN) Kernels + SPARE State Compression

GDN accounts for **75% of all layers** (30 in Qwen4-A3B, 36 in Flash-Next).

* **Single-Pass ESIMD Decode Kernel:** Each GDN head's recurrent state $S_t \in \mathbb{R}^{128 \times 128}$ is **32 KB in FP16** (or 16 KB in FP8). Launch **1 workgroup per head** (32 WGs for Qwen4-A3B, 48 for Flash-Next—mapping evenly across the B60's 20 Xe2-cores with 192 KB L1/SLM each):
1. Load the short-conv state, apply causal `conv1d` + SiLU, and compute decay/update gates ($\alpha_t, \beta_t$) in registers.
2. Stream $S_{t-1}$ once from GDDR6 into GRFs/SLM (8 rows per thread across 16 threads = 128 rows).
3. Execute the delta-rule update $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1}^\top k_t) k_t^\top$, compute $o_t = S_t^\top q_t$, and apply the **sigmoid output gate** before writing $S_t$ back once.


* **XMX Chunked Prefill:** During prefill, switch to **chunked parallel WY-form DeltaNet** (`chunk_size = 64`), turning the recurrence into `64 × 64` and `64 × 128` matrix multiplies that run on the B60's **160 XMX engines** via `xmx::dpas`.
* **SPARE Compact Recurrent States (*arXiv:2611.07552*, Nov 2026):** Evaluated directly on Gated DeltaNet, **SPARE** compresses recurrent state memory and decoding bandwidth by up to **4×**. Use SPARE when running concurrent sessions or multi-beam decoding so recurrent state bandwidth never competes with MoE weight reads.

### 3.3 Two-Stage Qwen Sparse Attention (QSA) Kernel

Skipping a dedicated sparse FlashAttention gather path severely throttles long-context generation in Qwen4 benchmarks. Exploit QSA's exact geometry:

1. **Stage 1 — Fused Indexer & SLM Top-K (`4 Q / 1 KV, d=128`):**
* Store indexer keys in **INT8/FP8** packed by 32-token micro-blocks.
* Compute all micro-block scores in one ESIMD pass, then run a subgroup/SLM radix Top-K to select the top **512 blocks (2,048 tokens)**. Write the 512 block indices directly to a small GPU scratch buffer (no CPU readback).


2. **Stage 2 — Hardware-Exact GQA Sparse FlashDecoding (`head_dim = 256`):**
* **Qwen4-A3B (`16 Q / 2 KV = 8:1`):** Pack all **8 query heads** per KV head into one `A[8, 16]` XMX matrix and run `xmx::dpas<8, 8>` against the gathered KV blocks. All 8 rows of the Xe2 systolic array are 100% utilized with **zero wasted lanes** while reading each Q8_0 KV block from GDDR6 only once.
* **Flash-Next (`24 Q / 2 KV = 12:1`):** Pack 12 query heads as one `RC=8` + one `RC=4` `dpas` pair sharing the same KV tile in SLM.
* Because the indexer bounds active KV tokens at **2,048**, QSA decode bandwidth stays constant from 4K all the way to 262K–1M context.



### 3.4 Async N-gram PLE / Engram Prefetching Over PCIe 5.0 x8

The 20B (Qwen4-A3B) and 51B (Flash-Next) N-gram embedding tables are explicitly engineered for host offload and asynchronous prefetching.

* **Zero-Stall Pipeline:** Because N-gram lookup keys depend solely on the raw token IDs and are injected at **Layer 1 (Qwen4-A3B)** or **Layer 2 (Flash-Next)**:
1. Maintain a tiny **64–128 MB GPU-resident hot N-gram cache** in VRAM for frequent 2/3/4-grams.
2. Keep the full **FP8 E4M3FN** table in pinned host DDR5 (or **lazy-mmapped NVMe**, which cuts server startup from ~87.5s to ~4.8s with negligible warm-cache decode impact).
3. The instant token $t$ is sampled (or drafted by MTP), the CPU hashes its local N-grams, gathers the missing FP8 rows (only a few KB per token), and fires an async Level Zero DMA transfer (`zeCommandListAppendMemoryCopy`) over PCIe 5.0 x8 (~32 GB/s) **overlapped with Embedding + Layer 0 execution**. Layer 0 takes ~0.3–0.5 ms—more than enough to completely hide the few-microsecond DMA transfer.



### 3.5 Model-Split MoE Execution: VRAM-Resident vs. Tiered Streaming

#### Path A: **Qwen4-35B-A3B** (100% VRAM-Resident on Single 24 GB B60)

* **Memory Budget (24 GB GDDR6):**
* W4A16 routed experts + W8A16 GDN + BF16 QSA/shared/routers + W4A16 MTP: **~17.5–18.5 GB**
* GDN recurrent states (30 layers × 32 heads × 32 KB × 2 for speculative rollback): **~60 MB**
* QSA Q8_0 KV cache + indexer keys (up to ~128K–200K context): **~4.5–5.5 GB**
* *Total:* Fits completely inside 24 GB with **zero expert swapping**.


* **Decode Kernel (`M = 1..4`):** Launch a **single persistent ESIMD Fused MoE kernel** per layer (`8 active routed experts + 1 shared expert`). Each workgroup reads `expert_id = topk_ids[e]` directly from GPU memory, runs Split-K over `K=2048` with interleaved `Gate+Up+SwiGLU` in registers (`I_moe=512` = 32 SIMD16 tiles), then dispatches `down_proj` weighted by router probabilities.
* **Prefill / Speculative Verify (`M >= 8`):** Bucket tokens by `expert_id` on GPU (`atomicAdd` histogram + prefix sum in SLM), then run grouped **W4A8 `s8` DPAS** (`K_STEP=32`, VNNI-4) across active experts to tap the B60's 197 INT8 TOPS.

#### Path B: **Qwen3.8-Flash-Next** (Tiered VRAM + Host RAM on Single 24 GB B60)

* Because 512 W4A16 experts across 48 layers require **~60+ GB**, use a **Strata-style tiered hot-expert cache** tailored to PCIe 5.0 x8:
* **Permanently Pinned in VRAM (~9 GB):** All 36 GDN layers, 12 QSA layers + indexers, all 48 shared experts, routers, GR/HC weights, embeddings, `lm_head`, DFlash2 draft model, and QSA KV cache.
* **GPU Hot-Expert LRU/LFU Cache (~14 GB VRAM):** Pins the ~22–25% most frequently activated routed experts in GDDR6 (expert activation is heavily skewed during coding/agentic loops).
* **Overlapped Cold-Expert Execution:** For the 10 routed experts per layer, immediately execute the **shared expert + VRAM-hit experts** on the B60 while simultaneously streaming **VRAM-miss experts** over PCIe 5.0 x8 (or computing misses on host AVX-512/AMX CPU cores and DMA-ing only the tiny `2560 × fp16` = 5 KB output vectors back to VRAM).
* *Dual-B60 (48 GB) Note:* On dual B60s (or a B60 Dual 48 GB card), a 256-expert pruned checkpoint like `Groot-65B-A6B` fits **100% VRAM-resident** with zero expert offloading.



### 3.6 Speculative Decoding: Native MTP vs. DFlash2 + GDN State Rollback

Batching verification of $k$ drafted tokens shifts the B60 from bandwidth-bound `M=1` GEMV into XMX `DPAS` batched execution—amortizing weight reads and PCIe transfers across multiple tokens.

* **Qwen4-35B-A3B → Use Native W4A16 MTP (Depth 2–3):**
* Benchmarks show depth-2 MTP delivers **+42% decode speedup on prose and +63% on code**, and quantizing the built-in MTP experts to W4A16 shrinks it to ~0.8 GB with virtually identical acceptance (~60–63%). Because Qwen4-A3B's built-in MTP is already tiny, it nearly matches DFlash2 with lower memory/engineering complexity.
* *Critical Pitfall:* Never let MTP force VRAM eviction or uncaptured CPU syncs—otherwise MTP actively *reduces* tok/s even at high acceptance rates.


* **Qwen3.8-Flash-Next → Use DFlash2 (`--speculative-dflash-block-size 8`):**
* DFlash2 predicts an entire block of up to **8 draft tokens in parallel**. On Flash-Next, verifying 8 tokens in one pass amortizes cold-expert PCIe 5.0 transfers across 8× as many tokens, yielding a substantially larger net speedup than single-step MTP.


* **Zero-Recompute GDN State Checkpointing:**
* Unlike standard KV caches (where rejecting tokens just decrements a sequence length pointer), GDN mutates its `128×128` recurrent state $S_t$ in-place.
* Keep a **double-buffered state slot** (`S_committed` + `S_spec_ring[depth]`) per GDN layer in VRAM. For Qwen4-A3B at depth 3, storing intermediate states takes only `~30 MB × 3 = 90 MB` in FP16 (or `45 MB` in FP8). When verification accepts $a$ of $k$ tokens, a single pointer swap promotes `S_spec_ring[a]` to `S_committed`—zero rollback recomputation.



### 3.7 Runtime & Compilation Checklist for B60 (Xe2)

* **AOT Compilation:** Compile ESIMD `xmx::dpas` kernels in isolated translation units with `-fsycl-targets=spir64_gen -Xs "-device bmg -options -ze-opt-large-register-file"` so GDN `128×128` tiles and `W4` unpacked registers never spill.
* **Environment Flags:** Set `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` (low-latency dispatch) and `SYCL_CACHE_PERSISTENT=0` during kernel development to avoid stale Xe2 JIT binaries.
* **Recommended Inference Defaults:** Use Qwen's official sampling presets (`temp=1.0, top_p=0.95, top_k=20` for thinking mode; `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5` for non-thinking) and enable **YaRN** (`factor=4.0`, `partial_rotary_factor=0.25`) only when crossing 262,144 tokens.

---

## 4. Prioritized Implementation Order

1. **Build the Mixed-Precision Offline Repacker:** Convert Hugging Face / AutoRound checkpoints so MoE experts use VNNI-2 W4A16 (`g128`), GDN projections use W8A16, and the N-gram PLE table is exported as contiguous **FP8 E4M3FN** mmap shards.
2. **Implement the 3 Core Qwen4 ESIMD Kernels (Targeting Qwen4-35B-A3B first):**
* Fused `GR (4-branch FP8) + Zero-Centered RMSNorm`.
* Fused `GDN Decode` (SLM-resident `128×128` state) + `Chunked XMX Prefill`.
* Two-stage `QSA` (`Indexer + SLM Top-K` → `8:1 GQA DPAS Sparse FlashDecoding`).


3. **Capture the Full Decode Graph in Level Zero Mutable Command Lists** alongside the async PCIe 5.0 Engram prefetch stream to eliminate the +1,000 dispatch/token bottleneck.
4. **Add Native W4A16 MTP + GDN Ring-Buffer Rollback** for Qwen4-A3B (+42–63% decode boost).
5. **Layer on the Tiered Hot-Expert LRU Cache + DFlash2 (`block_size=8`)** to unlock high-throughput **Qwen3.8-Flash-Next** execution on the same 24 GB B60 engine.