# Carbide — Qwen Inference Engine for Intel Arc Pro B60 (Xe2 / BMG-G21)

Carbide is a native C++20 / SYCL / ESIMD / Level Zero LLM inference engine built from [qwen_inference_engine_blueprint_for_intel_arc_pro_b60.md](qwen_inference_engine_blueprint_for_intel_arc_pro_b60.md), specifically tuned for **GGUF `Q4_K_M` and `Q4_K_L`** quantizations across the Qwen model family (`Qwen2.5`, `Qwen3` Dense, `Qwen3-MoE`, and `Qwen4` Hybrid GDN+QSA).

## Why Carbide Is Tuned for `Q4_K_M` and `Q4_K_L`

Raw GGUF `Q4_K` superblocks (256 weights, 12-byte bit-packed 6-bit scales/mins) stall Xe2 XMX and vector ALUs due to bit-unpacking and non-VNNI layouts. Carbide eliminates this bottleneck **losslessly** (zero re-quantization error):

- **Lossless `Q4_K` → `W4_B60_VNNI2_G32`**: Unpacks the 8 sub-blocks of 32 weights per 256-superblock offline into zero-shuffle Xe2 VNNI-2 micro-tiles `[N/16, K/16, 8, 16]` (128B/tile) with Structure-of-Arrays (SoA) FP16 `scales` and pre-negated `szps` (`-dmin * m`). Runtime dequantization uses factored group accumulation with **zero** 6-bit bit-unpacking and **zero** lane shuffles.
- **Interleaved Gate+Up SwiGLU (`W4_B60_SWIGLU_VNNI2_G32`)**: Interleaves `ffn_gate` and `ffn_up` into 256B coalesced burst loads (`128B gate + 128B up`), reading activations once and fusing `SiLU(gate) * up` in FP32 registers.
- **Lossless `Q6_K` → `Q6_K_B60_VNNI2`** (`Q4_K_M` & `Q4_K_L` sensitive layers: `attn_v`, sensitive `ffn_down`, `Q4_K_M` `token_embd`/`lm_head`): Splits signed 6-bit weights into zero-shuffle 4-bit low (128B/tile) + 2-bit high (64B/tile) planes with `G=16` SoA FP16 scales.
- **Lossless `Q8_0` → `Q8_0_B60_VNNI2` / `VNNI4`** (`Q4_K_L` `token_embd` & `lm_head`, and Qwen4 GDN projections): Full 8-bit fidelity with native SIMD16 / INT8 DPAS alignment.
- **`W4A8` (`s8` DPAS) Prefill Path**: VNNI-4 packed weights for `M >= 32` targeting 197 INT8 TOPS.

## Architecture Overview

- `include/carbide/`: Core types (`half_t`, `fp8_e4m3fn_t`), `Q4_K_M`/`Q4_K_L` quantization profiles, unified `QwenModelConfig`, static 256B-aligned VRAM arena, Paged KV-Cache (`FP16`/`K8V8`/`K8V4`), GDN double-buffered speculative state pool, and Level Zero/SYCL decode graph capture.
- `src/gguf/`: Zero-copy `mmap` GGUF v2/v3 parser, profile detector (`Q4_K_M` vs `Q4_K_L`), and bit-exact `Q4_K`/`Q6_K`/`Q8_0` codecs.
- `src/quant/`: Lossless GGUF → B60 VNNI-2/VNNI-4 repacker and 4 KB page-aligned `.b60w4` container I/O.
- `src/kernels/esimd/`: Isolated Large-GRF ESIMD DPAS / Split-K TU (`qwen_esimd_b60.cpp`, mitigating `intel/llvm#21741`) and default-GRF fused ops TU (`qwen_fused_ops_b60.cpp`).
- `src/kernels/cpu/`: Portable exact-layout C++20 reference backend for macOS/Linux development and B60 startup numerical verification.
- `src/runtime/`: `QwenEngine` (chunked prefill, fused layer pipeline, Qwen sampling presets) and automated startup self-test (`cosine_sim >= 0.9995`).

## Building

### Portable CPU Reference / Verification Build (macOS & Linux)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Intel Arc Pro B60 (Linux + Intel oneAPI `icpx`)
```bash
source /opt/intel/oneapi/setvars.sh
./scripts/build_b60.sh
```

## CLI Usage
Full command, flag, and HTTP API reference: [COMMANDS.md](COMMANDS.md).

```bash
# Run startup numerical self-test (Q4_K, SwiGLU, Q6_K, Q8_0, W4A8)
./build/carbide --selftest

# Inspect a GGUF file (detects Q4_K_M vs Q4_K_L and prints tensor summary)
./build/carbide --inspect-gguf /path/to/Qwen3-14B-Q4_K_L.gguf

# Losslessly repack GGUF Q4_K_M / Q4_K_L into 4KB-aligned .b60w4
./build/carbide --repack /path/to/Qwen3-14B-Q4_K_L.gguf qwen3-14b-q4kl.b60w4

# Run synthetic end-to-end benchmark & roofline report
./build/carbide --benchmark --profile q4_k_l --arch qwen3
./build/carbide --benchmark --profile q4_k_m --arch qwen3moe
./build/carbide --benchmark --profile q4_k_l --arch qwen4
```
