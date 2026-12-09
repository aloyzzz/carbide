# Carbide Architecture

Carbide is a single-process C++20 Qwen inference engine tuned for GGUF `Q4_K_M` / `Q4_K_L` on Intel Arc Pro B60 (Xe2-HPG / BMG-G21), with a portable CPU backend that reimplements the identical packed layouts so every kernel can be verified on macOS/Linux without a GPU. One `QwenEngine` owns one model: packed weights, paged KV, GDN recurrent state, scratch arenas, and three captured command graphs. `src/main.cpp` and `src/server/http_server.cpp` are thin front ends over that object.

```mermaid
flowchart TB
    subgraph Frontends["Front ends"]
        CLI["main.cpp<br/>selftest · inspect · repack · benchmark<br/>sanity · divergence · diagnose · serve · run"]
        HTTP["http_server.cpp<br/>blocking HTTP/1.1 · JSON · SSE"]
    end

    subgraph Engine["QwenEngine (qwen_engine.cpp)"]
        LOAD["init_synthetic<br/>init_from_gguf<br/>init_from_b60w4"]
        LAYER["run_layer_weights<br/>one transformer block"]
        FWD["forward · forward_batch_logits<br/>forward_batch_sampled"]
        GEN["generate_with_stats<br/>prefill → decode / MTP"]
        GRAPH["decode_graph_<br/>verify_graph_<br/>mtp_draft_graph_"]
        DIAG["DiagnoseReport<br/>(profiler.hpp)"]
    end

    subgraph Storage["Owned memory"]
        WA["weight_arena<br/>+ host_embd_arena"]
        SA["scratch_arena_"]
        KV["PagedKVCache"]
        GDN["GDNStatePool<br/>ring + checkpoint"]
        SEEN["buf_seen_tokens_"]
        PLEC["ple_row_cache_<br/>host direct-mapped"]
    end

    subgraph Ingest["Weight ingestion"]
        GGUF["GGUFFile (mmap)<br/>gguf_loader.cpp"]
        REP["repack_* / .b60w4<br/>repacker.cpp"]
        SYN["deterministic<br/>synthetic weights"]
    end

    subgraph Kernels["kernels:: dispatch"]
        CPU["cpu_kernels.cpp<br/>portable reference"]
        PRE["qwen_esimd_b60.cpp<br/>256-GRF XMX DPAS"]
        DEC["qwen_decode_esimd_b60.cpp<br/>128-GRF Split-K GEMV"]
        FUS["qwen_fused_ops_b60.cpp<br/>fused ops · sampling · GDN"]
    end

    CLI --> Engine
    HTTP --> Engine
    GGUF --> REP --> WA
    SYN --> WA
    LOAD --> WA
    FWD --> LAYER --> Kernels
    LOAD --> SA
    SA --> KV
    SA --> GDN
    SA --> SEEN
    GEN --> FWD
    GEN --> GRAPH
```

## Repository map

| Path | Lines | Responsibility |
|---|---|---|
| `AGENTS.md` | 24 | Agent commit policy and doc-sync rule |
| `include/carbide/types.hpp` | 276 | `half_t`, `fp8_e4m3fn_t`, B60 constants, `QuantFormat`, `PackedWeightMatrix`, dispatch policy |
| `include/carbide/quant_profile.hpp` | 161 | `QuantProfile`, `TensorRole`, role→format mapping, bytes-per-weight table |
| `include/carbide/model_config.hpp` | 276 | `QwenModelConfig`, arch/layer/KV enums, sampling presets, model presets |
| `include/carbide/gguf.hpp` | 208 | GGUF block structs, `GGMLType`, codec declarations, `GGUFFile` |
| `include/carbide/repacker.hpp` | 148 | `RepackedTensorHost`, all repackers, `.b60w4` container API |
| `include/carbide/memory.hpp` | 203 | `StaticArena` (host or USM device bump allocator) |
| `include/carbide/kv_cache.hpp` | 333 | `PagedKVCache`, `GDNStatePool`, `GDNVerifySlots` |
| `include/carbide/l0_graph.hpp` | 155 | `MutableDecodeArgs`, `VerifyParams`, `DecodeGraphCapture` |
| `include/carbide/mtp.hpp` | 140 | `TransformerLayerWeights`, `GenerationStats`, `MTPHeadWeights` |
| `include/carbide/kernels.hpp` | 626 | Backend-neutral op API, `MoELayerDeviceTable`, ESIMD launcher declarations |
| `include/carbide/engine.hpp` | 279 | `QwenModelWeights`, `SelfTestReport`, `QwenEngine` + scratch and PLE-prefetch state |
| `include/carbide/tokenizer.hpp` | 80 | GPT-2 byte-level BPE, Qwen chat template, `<tool_call>` parser, `special_token_ids()` |
| `include/carbide/profiler.hpp` | 424 | `DiagnoseLevel`, `DiagPhase`, 21 `DiagOp` buckets, text/JSON report |
| `include/carbide/http_server.hpp` | 24 | `ServerConfig`, `run_http_server` |
| `src/gguf/gguf_loader.cpp` | 658 | mmap parser, config extraction, reference dequant/quant codecs |
| `src/quant/repacker.cpp` | 1130 | layout packing, fused SwiGLU/QKV, `.b60w4` v2 I/O, GGUF→container |
| `src/runtime/qwen_engine.cpp` | 3123 | loaders, scratch sizing, layer pipeline, graphs, MTP, FR-Spec draft head, PLE prefetch, prefix reuse |
| `src/runtime/tokenizer.cpp` | 361 | BPE merges, chat render, tool-call extraction |
| `src/runtime/selftest.cpp` | 410 | 10 numerical checks against dequantized fp32 |
| `src/kernels/cpu/cpu_kernels.cpp` | 1558 | portable exact-layout backend (compiled only without SYCL) |
| `src/kernels/esimd/qwen_esimd_b60.cpp` | 1646 | 256-GRF DPAS GEMMs, grouped batched MoE |
| `src/kernels/esimd/qwen_decode_esimd_b60.cpp` | 1559 | 128-GRF Split-K decode GEMVs, batched no-split kernels, grouped MoE decode |
| `src/kernels/esimd/qwen_fused_ops_b60.cpp` | 2316 | op dispatch, norm/RoPE/attention, MoE router, sampling, GDN, HC, PLE |
| `src/server/http_server.cpp` | 397 | blocking HTTP/1.1 with chunked SSE |
| `src/main.cpp` | 1327 | CLI, GGUF sanity and quantization-divergence checks, hardware benchmark |
| `tests/test_carbide.cpp` | 428 | 9-test CTest executable |
| `tools/repack_gguf_to_b60.py` | 126 | standalone NumPy repacker + self-check; not linked |
| `scripts/build_b60.sh` | 32 | icpx + oneAPI CMake wrapper and runtime env hints |

## Build topology

`CMakeLists.txt` has one option, `CARBIDE_ENABLE_SYCL_B60` (off by default, forced on for `IntelLLVM`).

- **CPU build**: `carbide_engine` = the six core sources + `cpu_kernels.cpp`, compiled `-O3 -Wall -Wextra`.
- **B60 build**: device code is split into two object libraries so the register file can differ per regime:

| Target | Sources | Register file | Why |
|---|---|---|---|
| `carbide_esimd_prefill_b60` | `qwen_esimd_b60.cpp` | 256 GRF (`-ze-opt-large-register-file`) | DPAS accumulators for a 16×32 tile + 8-row expert tiles |
| `carbide_esimd_decode_b60` | `qwen_decode_esimd_b60.cpp`, `qwen_fused_ops_b60.cpp` | default 128 GRF | bandwidth-bound GEMV wants twice the thread occupancy |

Both compile `-fsycl-targets=spir64_gen` AOT for `bmg` with `-ze-intel-greater-than-4GB-buffer-required`; the engine links `ze_loader` and splits device code `per_source`. Two kernels deviate and set `grf_size<>` explicitly inside the TU: the small-M DPAS path uses 128 GRF, the G=128 decode uses 256 GRF. `scripts/build_b60.sh` sets `-DCMAKE_CXX_COMPILER=icpx` and prints the recommended runtime environment (`UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`).

## Numeric types and packed layouts

`types.hpp` provides `half_t` (manual IEEE-754 binary16 convert with round-to-nearest-even, used everywhere via `to_float()`) and `fp8_e4m3fn_t`. Neither relies on compiler half support.

`PackedWeightMatrix` is the only weight descriptor. Its pointer fields are device-resident (or host-resident for `token_embd`):

```cpp
struct PackedWeightMatrix {
    QuantFormat format;
    int N, K;            // padded
    int orig_N, orig_K;  // logical
    int group_size;      // 32 Q4_K/Q8_0, 16 Q6_K, 128 W4 g128, 1 F16
    const uint8_t* data;     // nibbles (W4) / int8 (Q8_0) / Q6_K low plane
    const uint8_t* data_hi;  // Q6_K high 2-bit plane
    const half_t*  scales;   // SoA [N/16, K/G, 16]
    const half_t*  szps;     // SoA pre-negated (-zp*scale); null for symmetric
    const half_t*  bias;
    size_t data_bytes, data_hi_bytes, scales_bytes, szps_bytes;
};
```

Every packed matrix is stored as 16-column micro-tiles whose lane index is the *output* row modulo 16 (`n` is the byte lane), so no cross-lane shuffle is needed before VNNI.

| Format | Tile bytes | Layout | B/weight | Produced from |
|---|---|---|---|---|
| `W4_B60_VNNI2_G32` | 128 | `[N/16, K/16, 8(d), 16(n)]`; compact super-block FP16 `d`/`-dmin` + uint8 `[sc_q, m_q]` in `data_hi` | 0.578125 | GGUF Q4_K (lossless) |
| `W4_B60_SWIGLU_VNNI2_G32` | 256 | same tile, first 128 B gate, next 128 B up; interleaved compact super-block metadata in `data_hi` | 0.578125 | Q4_K gate+up pair |
| `W4_B60_VNNI2_G128` | 128 | same 16×16 tile, group 128 | 0.53125 | IQ4_XS, AutoRound/AWQ, MTP fallback |
| `W4A8_B60_VNNI4_G32/G128` | 256 | `[N/16, K/32, 8(d), 16(n), 2]`, signed nibbles | 0.5625 / 0.515625 | `repack_w4_to_b60_vnni4` only |
| `Q6_K_B60_VNNI2` | 128 + 64 | low plane `[8(d),16(n)]`, high plane `[4(q),16(n)]`; value `(lo \| hi<<4) - 32`, G=16 | 0.875 | GGUF Q6_K (lossless) |
| `Q8_0_B60_VNNI2` | 256 | `[16(k_in),16(n)]` bytes per 16×16 tile, G=32 | 1.0625 | GGUF Q8_0 (lossless) |
| `Q8_0_B60_VNNI4` | 512 | `[8(d),16(n),4]`, K_STEP=32 | 1.0625 | `repack_q8_0_to_b60_vnni4` only |
| `F16`, `F32`, `FP8_E4M3FN` | — | flat row-major `[N, K]` | 2 / 4 / 1 | norms, router, 1-D tensors |

`select_dispatch_regime(M, allow_w4a8)` maps batch size to `DECODE_SPLIT_K` (M≤1), `SMALL_BATCH_DPAS` (M<8), `PREFILL_W4A16_DPAS` (M<32 or W4A8 disabled), `PREFILL_W4A8_DPAS` (M≥32). This enum is descriptive; the actual per-op branching lives in `kernels::linear_forward`. `select_split_k(N, K, G)` derives a power-of-two split in `{2,4,8,16}` over `K/G` groups targeting ≥1024 threads across 160 XVEs, and shrinks when there are too few groups.

## Quantization profiles

`target_format_for_role(profile, role, layer_idx, num_layers)` is used by `init_synthetic` and by the roofline model. Real GGUF loads do **not** consult it — the repacker follows each tensor's actual `GGMLType`.

| Profile | embd / lm_head | attn_v | ffn_down | GDN proj | rest |
|---|---|---|---|---|---|
| `Q4_K_M` | Q6_K | Q6_K | Q6_K when `l < L/8`, `l ≥ 7L/8`, or `l % 3 == 0` | Q8_0 | W4 g32 |
| `Q4_K_L` | Q8_0 | Q6_K | Q6_K when ends or `l % 2 == 0` | Q8_0 | W4 g32 |
| `AUTOROUND_W4_G128` | F16 | W4 g128 | W4 g128 | Q8_0 | W4 g128 (shared expert F16) |

`effective_bytes_per_weight()` supplies the B/weight column above. `vram_and_roofline_report()` and `estimated_decode_roofline_tok_s()` divide `0.82 × 456 GB/s` by `active_weight_bytes_per_token` — the second is accumulated at load time from lm_head plus only routed/shared expert bytes, so MoE decode rooflines stay honest.

## GGUF ingestion

`GGUFFile::open()` mmaps read-only and walks the header with `Cursor`: metadata KVs land in `kv_strings`, `kv_ints`, `kv_floats`, `kv_string_arrays`, `kv_int_arrays`; unknown value types are skipped via the recursive `skip_value`. Two deliberate collectors exist:

- `tokenizer.ggml.tokens` and `tokenizer.ggml.merges` are always materialized as string arrays (the BPE loader needs them).
- Integer arrays are materialized only when `count ≤ 64`; larger ones are skipped. This exactly covers the PLE metadata (`ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets`) while avoiding multi-megabyte metadata blobs.

Tensors are hashed into `tensor_index`; `tensor_data(info)` is pointer arithmetic into the mapping, so loading never copies weight bytes.

`extract_model_config()` reads `<arch>.*` keys and does one structural fixup: if `blk.<last>.nextn.eh_proj.weight` or `enorm.weight` exists, `num_layers` is decremented — the trailing block is the embedded NextN/MTP head, not a trunk layer. `vocab_size` comes from `token_embd.weight` dims.

| Key suffix | Field |
|---|---|
| `embedding_length`, `feed_forward_length`, `block_count` | core dims |
| `attention.head_count`, `head_count_kv`, `key_length` | heads |
| `context_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base` | runtime |
| `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `expert_shared_feed_forward_length` | MoE |
| `ssm.group_count`, `ssm.time_step_rank`, `ssm.state_size`, `ssm.conv_kernel` | GDN |
| `hyper_connection.count`, `hyper_connection.low_rank` | HC |
| `ple.layers`, `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`, `embedding_length_per_layer_input`, `ple.eos_token_id`, `ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets` | PLE |
| `rope.dimension_count` | `partial_rotary_factor = rope_dim / head_dim` |

Architecture mapping: `qwen3moe` → MoE; `qwen3` → dense; `qwen4`/`qwen4exp`/`qwen35`/`qwen3next` → hybrid with `zero_centered_norm = false` (converters store `1 + w`) and shared expert enabled; anything else → Qwen2.5, probing `attn_q.bias` and `attn_q_norm.weight` for bias/QK-norm.

The same TU implements the reference codecs used by the repacker, selftest and `--sanity-gguf`: `dequantize_row_{q4_k, q5_k, q6_k, q8_0, iq4_nl, iq4_xs}` and `quantize_row_{q4_k, q6_k, q8_0}`.

## Repacking and the weight container

Each repacker returns a `RepackedTensorHost` (format, padded/original dims, owned planes); `upload_to_arena()` copies each non-empty plane into a `StaticArena` and returns a view.

| Function | Output |
|---|---|
| `repack_q4_k_to_b60_vnni2_g32` | W4 g32; folds each 256-superblock into 16 groups of 32, pre-computing `d*sc` and `-dmin*m` as SoA scales/szps |
| `repack_q4_k_swiglu_b60_vnni2_g32` | gate tile then up tile in one 256 B record; metadata interleaved 16+16 |
| `repack_q4_k_fused_qkv_b60_vnni2_g32` | concatenates Q/K/V rows then packs once |
| `repack_q6_k_to_b60_vnni2` | 4-bit low + 2-bit high planes, `(lo \| hi<<4) - 32`, G=16 |
| `repack_q8_0_to_b60_vnni2 / vnni4` | int8 tiles; VNNI-4 uses K_STEP=32 |
| `repack_w4_g128_to_b60_vnni2`, `repack_w4_g128_swiglu_b60_vnni2` | uniform g128 with `-zp*scale` |
| `repack_w4_to_b60_vnni4` | symmetric int4 → W4A8 |
| `repack_gguf_matrix_to_b60` | universal dispatcher over `GGMLType` |
| `repack_gguf_swiglu_to_b60` | universal gate+up pair (Q4_K fast path, IQ4_XS g128, otherwise dequant→Q4_K) |
| `repack_gguf_matrix_to_b60_w4_g128`, `..._swiglu_..._w4_g128` | compact AutoRound / MTP-expert path |
| `ggml_matrix_slice_bytes` | byte stride of one `[N,K]` slice inside a 3-D `[K,N,E]` tensor |

Conversion policy in the universal dispatcher:

- Q4_K, Q6_K, Q8_0 → their lossless layouts.
- **Q5_K and IQ4_NL → Q4_K** (dequantize to fp32, re-quantize). Lossy, chosen so 40-layer MoE models fit 24 GB.
- **IQ4_XS → W4 g128** (0.53125 B/w) rather than g32, to preserve the Stack-A budget.
- F16/BF16/F32 → dense F16.

`.b60w4` container (`B60W4_MAGIC 0x0000003457303642`, writer version 2): fixed `B60W4Header`, a `B60W4ExtV2` extension (GDN/HC/PLE dims, `kv_quant`, tokenizer offset/length), a tensor directory of `B60W4TensorEntry` + name, then 4 KiB-aligned blobs (data, data_hi, scales, szps). `save_b60w4_container()` writes the directory first, then backfills exact aligned offsets; `load_b60w4_container()` accepts v1 and v2 and optionally returns the tokenizer blob. `convert_gguf_to_b60w4()` fuses every `ffn_gate.weight`+`ffn_up.weight` pair into `blk.<l>.ffn_gate_up.b60`, expands 3-D expert tensors into per-expert `ffn_gate_up_exp.<e>.b60` / `ffn_down_exp.<e>.b60`, repacks every other 2-D quantized tensor, copies 1-D tensors raw, and serializes tokens/merges into the tokenizer blob.

## Memory and state

### StaticArena

256-byte-aligned bump allocator. `init_host()` uses `posix_memalign` and zeroes; `init_device(queue)` uses `sycl::aligned_alloc_device`. API: `alloc<T>(count, align)`, `copy_from_host(_async)`, `copy_to_host`, `copy_device_to_device_async`, `zero(_async)`, `reset()`, `used_bytes()`, `capacity_bytes()`. Weights and scratch are separate arenas that live for the process lifetime; the steady-state forward path performs no allocation.

### PagedKVCache

Slot address for a token position:

```cpp
slot = (kv_layer * max_pages + block_table[pos / page_size]) * page_size + (pos % page_size)
```

`block_table` is initialized as an identity map over `max_pages` — the cache is a single-sequence arena with paging semantics but no eviction. `init()` sizes from `required_bytes(cfg, max_seq_len, extra_kv_layers)`; layers = `cfg.num_kv_layers()` (Qwen4 counts only QSA layers) plus one extra when the MTP full block is active.

| Mode | Key | Value | `b_elem` (roofline) |
|---|---|---|---|
| `FP16` | `k_fp16` | `v_fp16` | 2.0 |
| `K8V8` | `k_i8` + per-head `half` scale | `v_i8` + scale | 1.0625 |
| `K8V4` (default) | `k_i8` + scale | `v_i4` two signed 4-bit nibbles + scale | 0.8125 |

`write_token()` (CPU) does per-head absmax quantization; on B60 the attention kernel `fused_qknorm_rope_kv_write` writes K/V directly. `read_head_k/v()` dequantize for the CPU backend. `truncate(n)` only rewinds `seq_len`.

### GDNStatePool

`ring_size = (spec_depth > 0) ? (2 + spec_depth) : 1` conv-history slots per GDN layer (`[conv_channels, conv_kernel-1]`). For real Qwen4 geometry (`head_dim == 128 && conv_kernel == 4 && spec_depth > 0`), SpecLA deferred factor commit is enabled (`use_specla = true`): only **1 durable state slot** (`state_ring_slots = 1`, `[num_v_heads, 128, 128]` floats) is allocated per layer alongside compact rank-1 factor buffers (`specla_k` ping-ponged across 2 banks, `specla_delta`, `specla_dec`), reclaiming `(ring_size - 1)` copies of `S` (~289 MiB on 30-layer Qwen4). Non-SpecLA geometries allocate `ring_size` state slots. One additional checkpoint slot per layer (separate arrays) is copied from the committed slot after prefill.

```cpp
spec_slot(step) = (committed_slot + 1 + step) % ring_size;
```

During MTP verify, `qwen4_gdn_step_full` holds all 4 rows of `S` (32 GRFs/thread) in registers across all `M` tokens: it applies `VerifyParams::gdn_commit_count` pending updates from the previous step's `read_bank`, writes committed `S` once, runs the `M` speculative tokens purely in registers, and stores only the compact `(k, delta, dec)` factors to `write_bank`. `QwenEngine::flush_pending_gdn_specla()` invokes `qwen4_gdn_specla_commit` before non-verify transitions (`M=1` decode, `forward()`, or `save_checkpoint()`). Layer geometry comes from the config (`gdn_num_k_heads`, `gdn_num_v_heads`, `gdn_head_dim`, `gdn_conv_kernel`).

## Kernel API

`kernels.hpp` declares one backend-neutral surface; `cpu_kernels.cpp` and the three ESIMD TUs implement all of it, so the engine never branches on backend — only on `QuantFormat`, `M`, and model shape.

| Op | Contract |
|---|---|
| `linear_forward(A, W, Residual, C, M)` | `C = A·Wᵀ (+bias) (+residual)`, format/batch dispatch |
| `fused_swiglu_forward(X, W_gu, Y, M)` | interleaved gate+up, `SiLU(g)·u` in registers |
| `fused_rmsnorm(X, W, Y, Y_i8, Y_scale, M, H, eps, zero_centered)` | optional int8 row + per-token scale for W4A8 |
| `fused_qknorm_rope_kv_write(QKV, Qn, Kn, kv, layer, pos, M, cfg, dev_pos)` | per-head RMSNorm, RoPE/YaRN, KV write in one pass |
| `gqa_attention_forward(..., q_row_stride, dev_pos)` | Split-KV flash attention for any M; strided Q read |
| `moe_router_topk` | softmax top-k (+ optional shared-expert sigmoid weight) |
| `moe_grouped_decode_forward` | M=1, two device launches |
| `moe_grouped_batched_forward` | M>1, bucket-sorted grouped GEMMs |
| `embedding_lookup`, `pack_qkv_rows` | table gather; Q/K/V row interleave |
| `qwen4_hc_pre_mix` | zero-copy M=2..8 HC pre-block: `[M, 4]` `rrms` scalars + fused RMSNorm Q8_0 `down` (`SK=32`, `RC=4/8`) + 1-wave XMX DPAS `silu_up_mix` (no `buf_hc_xn_`) |
| `argmax_f16`, `sample_token_f16`, `mark_seen_tokens` | device-side selection with presence penalty |
| `linear_argmax_forward` | fused LM-head GEMV + WG SLM stage-1/stage-2 argmax (+ optional `max_prob` online softmax) |
| `qwen4_gdn_specla_commit` | flush pending SpecLA rank-1 `(k, delta, dec)` updates into durable GDN state `S` |
| `qwen4_gdn_decode_step`, `qwen4_gdn_prefill_chunk`, `qwen4_gdn_step_full` | GDN variants |
| `qwen4_hc_*`, `qwen4_mtp_concat_eh` | hyper-connection read/write/mix, MTP EH concat |
| `qwen4_qsa_unpack_qkv`, `qwen4_qsa_apply_gate`, `qwen4_qsa_build_block_summaries`, `qwen4_qsa_indexer_topk` | QSA unpack/gate; sparse 4-token block indexer invoked when `seq_len > 2560` |
| `qwen4_shared_expert_gate_add`, `qwen4_ple_postops` | shared-expert scalar gate; PLE norm/conv/residual |
| `qwen4_fused_hyperconn_rmsnorm` | FP8-branch mix + zero-centered norm (unused by the engine) |

### ESIMD `linear_forward` dispatch

Exact conditions, in file order:

| Format | Condition | Kernel |
|---|---|---|
| `W4_B60_VNNI2_G32` | `M == 1 && N ≥ 8192` | `launch_qwen_w4a16_decode_nosplit_b60<32>` (double-buffered; `_argmax` when greedy & `N ≥ 16384`) |
| | `2 ≤ M ≤ 6 && N ≥ 16384` | `launch_qwen_w4a16_decode_nosplit_batch_b60<32>` (double-buffered; `_batch_argmax` when greedy) |
| | `M == 1`, `select_split_k` = 16/8/4/2/1 | `launch_qwen_w4a16_decode_splitk_b60<16\|8\|4\|2, 32>` (or `nosplit` for `sk == 1`) |
| | `M ≥ 32 && use_w4a8_prefill` | dynamic INT8 activation quant + `launch_qwen_w4a16_as_w4a8_prefill_b60` (`s8` DPAS, 197 INT8 TOPS, zero extra VRAM) |
| | else (`M > 1`) | `launch_qwen_w4a16_gemm_b60<32>` |
| `W4_B60_VNNI2_G128` | `M == 1 && N ≥ 16384` | `launch_qwen_w4a16_decode_nosplit_b60<128>` (`_argmax` when greedy) |
| | `2 ≤ M ≤ 6 && N ≥ 16384` | `launch_qwen_w4a16_decode_nosplit_batch_b60<128>` (`_batch_argmax` when greedy) |
| | `M == 1` | `launch_qwen_w4a16_decode_splitk_b60<8, 128>` |
| | `M > 1` | `launch_qwen_w4a16_gemm_b60<128>` |
| `W4A8_*` | any `M` | quantize activation row on device (16-wide `hmax(abs)`, clamp ±127), then `launch_qwen_w4a8_gemm_b60<G>` |
| `Q6_K_B60_VNNI2` | `M == 1 && N ≥ 16384` | `launch_qwen_q6k_decode_nosplit_b60` (double-buffered; `_batch_argmax` when greedy) |
| | `2 ≤ M ≤ 6 && N ≥ 16384` | `launch_qwen_q6k_decode_nosplit_batch_b60` (double-buffered; `_batch_argmax` when greedy) |
| | `M == 1 \|\| N < 32` | per-row `launch_qwen_q6k_decode_splitk_b60<8>` |
| | else | `launch_qwen_q6k_gemm_b60` |
| `Q8_0_B60_VNNI2` | `M == 1 && N ≥ 16384` | `launch_qwen_q8_0_decode_nosplit_b60` |
| | `2 ≤ M ≤ 4 && N ≥ 16384` | `launch_qwen_q8_0_decode_nosplit_batch_b60` |
| | `M == 1` | split-K, factor 32 when `N ≤ 256 && K ≥ 1024`, 16 when `N ≤ 1024 && K ≥ 2048`, else 8 |
| | `M > 1 && (N < 16 \|\| (M > 8 && N < 32))` | `launch_qwen_q8_0_narrow_batch_b60` (one launch for all rows) |
| | else | `launch_qwen_q8_0_gemm_b60` |
| `F16` | `M == 1` | `launch_qwen_f16_decode_splitk_b60<16\|8>` (SK=16 when `N ≤ 64 && K ≥ 1024`) |
| | `2 ≤ M ≤ 8 && K % 32 == 0` | `launch_qwen_f16_smallm_splitk_b60<16\|8>` (SK=16 when `N ≤ 64 && K ≥ 1024`) |
| | `M > 8 && K % 32 == 0` | 4-row × 32-wide register tile, one work item per (4-row block, N) |
| | else | 16-wide scalar-row kernel |

W4A8 activation scratch uses `ctx_.w4a8_a_i8/a_sc` when `M·K ≤ w4a8_cap_elems` and `M ≤ w4a8_cap_rows`; otherwise it allocates `malloc_device`, waits, and frees. `fused_swiglu_forward` always uses split-K 8 at `M == 1` and the 256-GRF DPAS GEMM otherwise.

The batched kernels serve MTP verification (`M = 2..6`): `_nosplit_batch` variants keep register accumulators, double-buffer streaming weight loads (`L1: streaming, L2: uncached`), and fuse stage-1 SLM argmax (`_batch_argmax`) for greedy decode/verify/draft to eliminate `[M, vocab]` FP16 logit round-trips. `_narrow_batch` handles `N < 16` projections (`hc_inject` N=4, `ssm_alpha/beta`). On GDN layers with Unsloth `attn_qkv_gate.weight`, the tensor stays fused in `lw.w_qkv` and `qwen4_gdn_step_full` reads `qkv` and `z` strided directly from `buf_qkv_`. In batched MoE (`moe_grouped_batched_forward`), the bundled shared expert stays overlapped with routed experts for `M ≤ 8` and splits out to 2D XMX DPAS GEMMs for `M > 8`; `launch_moe_reduce_pairs_b60` runs at `grf_size<128>` with 32-wide (64 B) loads/stores.

### Prefill GEMM (256-GRF)

`launch_qwen_w4a16_gemm_b60<G>`: grid `(N/32, ceil(M/16))`, one work item per tile, `grf_size<256>`, four `xmx::dpas<8,8,float>` accumulators covering a 16×32 output tile (`acc00/acc01` for rows 0–7 at N tiles 0/1, `acc10/acc11` for rows 8–15). Weights stream through L1 (`load_stream`, 64 B aligned, 128 B tiles), activations stay cached (`load_cached`), and the next group's weight tile is prefetched 1 step ahead (`prefetch_stream`, L1 streaming + L2 uncached). Bias and residual are added before the FP16 store.

When `M ≤ 8 && K/G ≥ 4`, `launch_qwen_w4a16_gemm_b60` and `launch_qwen_q8_0_gemm_b60` switch to 128-GRF split-K paths specialized for `RC = 4` (`M ≤ 4`) and `RC = 8` (`5 ≤ M ≤ 8`), with 256 B coalesced G=32 bursts, `SK = 32` for narrow Q8_0 (`N ≤ 512`), and explicit register double-buffering. Grouped MoE small-M kernels (`launch_moe_grouped_swiglu_b60`, `launch_moe_grouped_down_w4_b60`) likewise double-buffer streaming weight loads and coalesce G=32 down-projection loads into 256 B bursts.

### Decode Split-K (128-GRF)

`launch_qwen_w4a16_decode_splitk_b60<SPLIT_K, G>`: `nd_range(num_n_tiles * SPLIT_K, SPLIT_K)`; each thread owns `ceil((K/G)/SPLIT_K)` groups, accumulates `simd<float,16>` per output tile from 256 B weight bursts (two 128 B tiles per group for G=32, eight for G=128), and reduces through `slm_reduce_f32x16` (log² tree over `SPLIT_K` slots, 64 B each). `x_sum` is accumulated per group so the `szp` term is applied exactly once. G=128 sets `grf_size<256>` to avoid spills with 8 K-pairs in flight.

`launch_qwen_q6k_decode_nosplit_b60` uses `WG=16` threads per workgroup with one 16-column tile each, 2× K-unroll (256 B lo + 128 B hi + 64 B scales per iteration), and a 4-tile-ahead prefetch — co-scheduling 16 adjacent tiles so all 16 threads reuse the same activation row from L1. `launch_qwen_q8_0_decode_nosplit_b60` is the analogous 1-D version over `n_tiles` with 2× K-unroll.

### Fused RMSNorm

`nd_range(M*16, 16)`: 16 ESIMD threads per token, each striding `H/16` 16-wide chunks, accumulating `sum(x²)` into SLM, one barrier, then a block-load reduce. Weight is applied with `+1.0` when `zero_centered`. If `Y_i8_out` is non-null the kernel also emits a per-token absmax scale and int8 row (second barrier for the absmax reduce), so the W4A8 path needs no separate quantize pass.

### QK-norm + RoPE + KV write

The common shapes (`D ∈ {64,128,256}` and `rot_dim/2 % 16 == 0`) run a vectorized ESIMD kernel, one work item per `(token, head)` over `H_q + H_kv`:

1. Load the whole head into a `simd<float, D>` register.
2. Per-head RMSNorm (weight vector plus `+1.0` for zero-centered) entirely in registers.
3. RoPE in register lanes: `angle = pos' · exp(-2·(i+lane)·log θ / rot_dim)` for each 16-wide half-rotary chunk, with `pos' = pos / yarn_factor` past `yarn_orig_ctx`, then ESIMD `cos`/`sin` and the two-half rotation; partial rotary leaves the tail untouched.
4. Store rotated Q/K back into the QKV buffer.
5. KV-head threads additionally load V, compute a vectorized absmax for K and V, convert with `rnde` and write the cache in FP16, K8V8 or K8V4 — including the K8V4 nibble pack, done 16 lanes at a time with `(even & 0x0F) | (odd << 4)`; the scale is one `half` per head per position.

The scalar SYCL fallback (used for other `D` or unaligned `half_rot`) walks the same steps elementwise.

### GQA attention

Compile-time `D ∈ {64,128,256}` ESIMD path for **all** `M ≥ 1`: grid `(M, H_q × SPLIT_T)` with `SPLIT_T = 8` threads per query head scanning strided KV positions under online softmax (`m_stat`, `l_stat`, `o_acc` in registers), then an SLM merge (`max` across splits, rescale, sum, divide). K/V are loaded in 32- or 64-element blocks (four 16-wide dot products per block, 16 nibbles per K8V4 byte pair), which halves the load instruction count versus the 16-wide version. Q is loaded through an arbitrary `q_row_stride`, so a fused QKV buffer is read in place. Any other `D` falls back to a scalar online-softmax path supporting `D ≤ 256`.

### MoE

`MoELayerDeviceTable` is built once per layer at load: parallel arrays of expert pointers (`gu_*`, `dn_*` including `dn_hi` for Q6_K down) with an optional extra slot for a bundled shared expert. `shared_bundled` requires the shared expert's intermediate size and formats to match the routed experts; `shared_gated` additionally requires `ffn_gate_inp_shexp`.

- **M == 1**: `moe_grouped_decode_forward` → `launch_qwen_moe_swiglu_decode_b60<S,32|128>` over `top_k + shared` slots, then `launch_qwen_moe_down_reduce_{w4,q6k}_b60` which performs the weighted sum and residual add. Two launches, no host sync.
- **M > 1**: fall back to the per-token loop when `M ≤ 1`, `num_experts > 1024`, or scratch is missing. Otherwise `launch_moe_bucket_tokens_b60` builds an SLM histogram for up to 1024 experts, computes a 2-level exclusive prefix sum, compacts `active_experts`, and scatters pair indices into expert-contiguous buckets with SLM cursor atomics. Then `launch_moe_grouped_swiglu_b60` (RC=8 rows/expert, SK=4 when `M ≤ 8`) and `launch_moe_grouped_down_w4_b60` / `_q6k_` run, followed by `launch_moe_reduce_pairs_b60`.
- **Large prefill shared-expert split**: when `M > 8`, the shared expert is bundled, its pointers are available, and formats match, the shared expert is removed from the grouped kernels and run as two dense DPAS GEMMs straight into `inter_buf[total_pairs*N_ff]` / `pair_out[total_pairs*H]`. Otherwise its workgroup would see all `M` tokens while routed experts see ~8.

### Sampling and presence penalty

`argmax_f16` is a two-stage reduction: 256 threads scan 16-wide chunks into `partial_vals/idxs`, one task reduces 256 partials into `out_id[0]`.

`sample_token_f16` stage 1 does the same scan but subtracts `presence_penalty` for every position whose byte is set in the `[vocab]` seen mask, using either the host value or a device pointer. Stage 2 (single task) applies temperature/top-k/top-p with a 64-wide top-k ceiling and an xorshift64 draw, writing a single `int32_t`. All scalars can come from device memory (`dev_temperature`, `dev_top_k`, `dev_top_p`, `dev_rng_seed`, `dev_presence_penalty`), which makes it graph-capturable.

`mark_seen_tokens` sets mask bytes for a device array of ids. The engine keeps the mask current: `mark_seen_host_tokens()` stages prompt/committed ids through `buf_seen_tok_tmp_` in `chunked_prefill_size` slices; decode mode 3 marks the freshly sampled id on device, so no history is shipped per token. `reset_state()` zeroes the mask.

Host `QwenEngine::sample_token()` remains for the first prefill token and for fallbacks: presence penalty over an explicit history vector, full `top_k` (not capped), temperature softmax, top-p cutoff, xorshift64.

## Engine initialization

### `init_backend_queue` / `init_arena`

CPU: no-op. SYCL: creates an owned in-order `sycl::queue` from `gpu_selector_v`, installs it in `ctx_.queue`, and initializes the three `DecodeGraphCapture` objects. `init_arena()` chooses `init_device` vs `init_host`.

### `init_synthetic(cfg, seed)`

Reserves a fixed 64 MiB weight arena, then fills every slot the config implies with deterministic RNG values quantized through the reference codecs:

- token_embd/lm_head at the profile's format, ones/zeros norms, QKV and o_proj, optional Q/K norms.
- Dense FFN as interleaved SwiGLU + down; MoE as router + `num_experts` gate/up + down + optional shared expert, followed by `build_moe_device_table`.
- HC chains, GDN maps, PLE, and an FFN-only MTP head (`has_full_layer = false`), created unconditionally; `cfg.mtp_depth` alone decides whether generation uses it.
- `active_weight_bytes_per_token` accumulates lm_head + per-layer attention + routed experts + shared expert, never the full expert array.

Used by `--benchmark`, `--serve` without `--model`, `--diagnose` without `--model`, and every end-to-end test.

### `init_from_gguf(...)`

1. Open the main GGUF, optional `--mtp-model`, optional `--ple-gguf`. A PLE table is mmapped on the host and `madvise(MADV_RANDOM)` is applied to the table range (plus a detached `MADV_WILLNEED` walk on Linux unless `--strict-vram`), because random 128 KB readahead on a 70 GB table destroys decode.
2. `extract_model_config()`; `max_seq_len` = override or capped at 131072; apply `mtp_depth_override`; store `strict_vram`.
3. `tokenizer_.load_from_gguf()` — real BPE, else 256-token byte fallback.
4. Weight arena is sized from the *sum of raw GGUF tensor bytes*: exclude MTP tensors when `mtp_depth == 0`, add standalone MTP tensor bytes (minus duplicate `output.weight` / `token_embd.weight`), subtract `token_embd` when it will live on the host, add `32768 · H` bytes when a draft head is expected, multiply by 1.10, add 64 MiB, and clamp to 22300 MiB.
5. **token_embd**: when `output.weight` exists (untied), the repacked embedding goes into `host_embd_arena` and `token_embd_on_host = true`; otherwise it is uploaded to device. lm_head is `output.weight`, or the tied embedding matrix.
6. Per layer, in order: norms (falling back from `attn_norm`/`ffn_norm` to `hc_*_norm`), HC weights, PLE weights, attention/GDN projections, QK norms, FFN/MoE, then `build_moe_device_table`.
7. Optional MTP head and FR-Spec draft head, then `init_scratch_and_kv()`, then the 22.5 GiB VRAM guard (warn, or fail when `strict_vram`).

Notable tensor-shape handling in this loader:

- **Fused QKV**: `attn_qkv.weight` is used as-is; `attn_qkv_gate.weight` (Unsloth layout) is split at `qkv_n = 2·h_k·D + h_v·D`, with the tail becoming `attn_gate`.
- **GDN gates**: `ssm_beta_alpha` is kept fused as a single `[2·N_v, H]` FP16 matrix (`lw.w_ssm_beta_alpha`); separate narrow `ssm_alpha`/`ssm_beta` (`N < 64`) are concatenated into `[beta; alpha]` at load time so `run_layer_weights` executes 1 launch/layer with `ab_stride = 2·N_v`.
- **HC projections**: either separate `hc_*_down.weight` + `hc_*_inject.weight`, or a fused `hc_*_down_inject.weight` of shape `[hc·H, hc_lr + hc]` split by `ggml_matrix_slice_bytes`.
- **Shared expert down**: when routed experts are W4 g32 and the shared down is Q8_0 with `K % 256 == 0`, it is dequantized and re-quantized to Q4_K so all experts (including shared) fit one grouped kernel.
- Narrow F32 hyperparameters (`ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, `ssm_norm`, PLE norms/conv) upload through `upload_vec_fp32`.

### MTP head loading

Source is the main GGUF or `--mtp-model`; names are probed as `mtp.*`, `blk.<L>.*`, `blk.<L>.nextn.*`.

- `enorm`, `hnorm` (length `hc·H` when the tensor is that wide), `eh_proj`, `output_norm` (falls back to `final_norm`).
- **Full block**: the whole block becomes a `TransformerLayerWeights`, forced to `QWEN_SPARSE_ATTN`/`STANDARD_GQA` (never GDN), with dense FFN or expert arrays + shared expert; `build_moe_device_table` runs for it, and `mtp_kv_layer_idx_ = cfg.num_kv_layers()` appends one KV layer after the main model.
- **Qwen4 HC**: `nextn.hc_head_norm/down/up` load when present; HC trunk weights use the same down/inject fusion logic.
- MTP routed experts are kept in W4 g32; a Q8_0 down expert is re-quantized to Q4_K.
- Incomplete tensors disable the head with a warning.

### FR-Spec draft head

When a full MTP head is loaded, `vocab_size > 32768`, and `H % 256 == 0`, the engine also builds a reduced draft head (`mtp.draft_lm_head`) of exactly 32768 rows:

1. `tokenizer_.special_token_ids()` (EOS, BOS, `<|im_end|>`, `<|im_start|>`, `<|endoftext|>`, `<think>`/`</think>`, `<tool_call>` tags) are pinned first, guaranteeing every chat/stop token stays reachable.
2. Remaining slots are filled with the lowest BPE ids — Qwen BPE assigns the highest-frequency merges the lowest ranks.
3. Each selected row of the main GGUF's `output.weight` (or `token_embd.weight` when tied) is dequantized (Q6_K/Q8_0/Q4_K, else generic) and re-quantized to W4 g32 into `draft_lm_head`; `draft_to_full[32768]` maps draft indices back to full-vocabulary ids.

Drafting then runs `argmax_f16` over 32768 columns instead of the full vocabulary (~10× less weight traffic per draft step) while verification still scores the full head, so acceptance is unaffected by the pruning. The arena estimate reserves `32768 · H` bytes for it (1 B/weight, deliberately above the 0.625 B/w actual).

### `init_from_b60w4(path)`

Loads the container, sizes the arena from payload sizes, uploads every payload, and binds only `token_embd.weight`, `output.weight` (or tied), and per layer `attn_q/k/v/output`, `ffn_gate_up.b60`, `ffn_down`. No norms, MoE experts, Qwen4 extras, or BPE tokenizer: `tokenizer_.init_byte_fallback()` is used and the container's tokenizer blob is ignored. This path is a weight-transport/dense-inspection path, not a full model loader.

## Scratch and KV sizing

`init_scratch_and_kv()` derives `chunk = min(chunked_prefill_size, max_seq_len)`, widens `qkv_d`/`q_d` to the largest fused or gate-expanded projection present in the trunk *and* the MTP layer, and sizes one arena for `kv + gdn + activations`. It then resets all three graphs, the prefix cache, the PLE row cache (re-allocated at 32768 entries when a PLE table exists with `head_dim == 128`), and `ple_prefetch_count_`.

| Buffer group | Contents |
|---|---|
| hidden | `buf_token_ids_`, `buf_x_`, `buf_x_norm_` `[chunk, H]` |
| attention | `buf_qkv_` `[chunk, qkv_d]`, `buf_q_tmp_/k_tmp_/v_tmp_`, `buf_attn_out_` `[chunk, H_q·D]` |
| FFN | `buf_mlp_mid_` `max(chunk·mid_d, (top_k+1)·moe_N_ff)` |
| logits | `buf_logits_` `[vocab]`, `buf_batch_logits_` `[16, vocab]` |
| MoE | `buf_moe_r_` `[chunk, E]`, `buf_moe_tmp_`, `buf_topk_id_` (+16 pad for 16-wide block loads), `buf_topk_w_` `[chunk, top_k+1]`, plus `MoEBatchedScratch` (`e_pad = max(256, E+16)` counts/offsets/active arrays, `sorted_pair_idx`, `inter_buf`, `pair_out`) |
| HC | `buf_hc_R_`, `buf_hc_xn_`, `buf_hc_lo_`, `buf_hc_gate_`, `buf_hc_inj_`, `buf_shexp_out_` |
| GDN | `buf_gdn_alpha_/beta_` (host-initialized 0.95 / 0.10), `buf_gdn_z_`, `buf_gdn_al_h_`, `buf_gdn_be_h_`, `buf_gdn_conv_` |
| PLE | `buf_ple_emb_`, `buf_ple_key_`, `buf_ple_val_`, `buf_ple_hist_`, `buf_ple_hist_ckpt_`, `buf_ple_tmp_`; host `ple_row_cache_` (32768 × 128 `half_t` direct-mapped, ≈8.6 MiB) and `ple_prefetch_futs_/toks_/count_` |
| MTP | `buf_mtp_h_` (`H` or `hc·H`), `buf_mtp_h_ckpt_`, `buf_mtp_eh_` (`64·hc·2H`), `buf_mtp_tmp_` |
| selection | `buf_argmax_val_/idx_` `[256]`, `buf_argmax_out_` `[1]`, `buf_verify_tokens_` `[16]`, `dev_verify_params_` |
| presence | `buf_seen_tokens_`, `buf_seen_tokens_ckpt_`, `buf_seen_tok_tmp_` |
| W4A8 | `ctx_.w4a8_a_i8` / `a_sc` sized `chunk × max_k` where `max_k = max(H, q_d, mid_d, hc_dim or H, 2H)` |

Host vectors `host_embd_buf_`, `host_ple_emb_`, `host_ple_row_` are pre-sized so steady-state generation does no heap allocation.

## Forward path

```mermaid
flowchart TD
    A["lookup_embeddings_to_device<br/>+ prepare_ple_embeddings"] --> B{"has_hc?"}
    B -- yes --> C["qwen4_hc_broadcast → buf_hc_R_"]
    B -- no --> D["buf_x_ ready"]
    C --> E
    D --> E["for l in layers: run_layer(l, kv_idx, pos, M)"]
    E --> F["run_layer_weights(lw, gdn_idx, kv_idx, ...)"]
    F --> F0{"lw.has_ple && lw.has_hc?"}
    F0 -- yes --> F1["ple_key/ple_value linear → qwen4_ple_postops"]
    F0 -- no --> F2
    F1 --> F2{"lw.has_hc?"}
    F2 -- yes --> F3["hc_stream_rmsnorm → hc_down → hc_silu_up_mix → hc_inject"]
    F2 -- no --> F4["fused_rmsnorm"]
    F3 --> F5["QKV: fused / QSA-gated / split"]
    F4 --> F5
    F5 --> F6{"lw.type"}
    F6 -- GATED_DELTANET --> F7["gdn_step_full<br/>or decode/prefill helper"]
    F6 -- GQA / QSA --> F8["qknorm+rope+kv_write → gqa_attention → qsa gate"]
    F7 --> F9["o_proj (+residual, or hc_write)"]
    F8 --> F9
    F9 --> F10["post-attn norm / HC read"]
    F10 --> F11{"num_experts > 0"}
    F11 -- yes --> F12["router_topk → grouped MoE → shared expert"]
    F11 -- no --> F13["fused_swiglu → down"]
    F12 --> F14["residual / hc_write"]
    F13 --> F14
    E --> G["output HC collapse OR final_rmsnorm → lm_head"]
```

`run_layer(l, kv_idx, ...)` passes `gdn_idx = l - kv_idx`, i.e. the layer's rank among non-KV layers, so the GDN pool is indexed densely even though only 30 of 40 layers are GDN. `kv_layer_idx` increments only for non-GDN layers.

`forward()` splits on `M`:

- `M == 1`: embedding lookup, optional PLE, then the captured decode body in mode 1 (logits), 2 (greedy argmax) or 3 (device sampling), setting `kv_cache_.seq_len = start_pos + 1`.
- `M > 1`: chunked prefill in `chunked_prefill_size` slices. Per chunk: embeddings, PLE, optional HC broadcast, all layers, `kv_cache_.seq_len = start_pos + offset + M`. On the final chunk it also runs the output head and copies the last hidden state (or last HC branch row) into `buf_mtp_h_`, and, when the MTP head has a full block, prefills the MTP layer's KV for positions `offset+1 .. offset+M-1` (EH projection batched 64 rows at a time; HC path copies `buf_hc_R_` through `buf_hc_gate_` first). Then one host readback of `buf_logits_` and FP16→FP32 conversion.

`forward_batch_logits(tokens, start_pos, use_spec_slots)` runs all tokens through `run_verify_body` when `M ≤ 16`, then copies `buf_batch_logits_` back and converts. It is the fallback path; the MTP hot path uses `forward_batch_sampled()`.

`forward_batch_sampled(tokens, start_pos, sampling, rng_state, use_spec_slots)` is the primary verify entry point:

1. Fill `host_verify_params_` (`pos_base`, `committed_slot`, and per-token `src_slots`/`dst_slots`). With `chain_gdn` (spec slots enabled, Qwen4, `ring_size > 1`) token 0 reads the committed slot and each later token reads the previous token's speculative slot, writing its own slot. Without it, every token reads and writes the committed slot.
2. Replay/capture `verify_graphs_[M]` (independent per-`M` cache for `M = 1..8`) keyed by `greedy_no_penalty`.
3. If greedy without penalty, fused `linear_argmax_forward` already ran inside the graph; otherwise `sample_token_f16` per row runs afterwards with a freshly advanced seed.
4. Read back only `M × 4` bytes from `buf_verify_tokens_`.

## Graph capture

`DecodeGraphCapture` wraps `sycl::ext::oneapi::experimental::command_graph` (modifiable → finalize → executable). `capture(body)` catches any exception and reports a fallback instead of crashing; `replay_async()` submits; `reset()` drops the executable. One-time graph capture latency is tracked separately (`mtp_draft_capture_ms` / `mtp_verify_capture_ms`) so `exec=` reflects pure replay cost.

- `MutableDecodeArgs {token_id, seq_pos, kv_block_offset, spec_state_slot, rng_seed, temperature, top_p, top_k, presence_penalty}` lives in device USM. `update_args()` memcpys it, `device_args_ptr()` / `device_seq_pos_ptr()` hand device pointers to the recorded kernels so only scalars change per token.
- `VerifyParams {pos_base, committed_slot, src_slots[16], dst_slots[16], rng_seed, gdn_commit_count, gdn_specla_bank}` is a mirror in device memory; `MAX_VERIFY_SPEC = 16` (MTP B=2..6, DFlash2 B≤8, so verify M≤8 and the fused verify argmax covers M≤8).

| Graph | Key | Body |
|---|---|---|
| `decode_graph_` | `decode_graph_mode_` ∈ {1 logits, 2 greedy argmax, 3 device sample} | one M=1 token through all layers + head |
| `verify_graphs_[1..8]` | per-`M` slot + `verify_graph_argmax_[M]` | M tokens through all layers + batched head (fused argmax when greedy) |
| `mtp_draft_graph_` | single, only when drafting from `buf_mtp_h_` | one MTP draft step (+ fused argmax & `max_prob` confidence) |
| `dflash2_draft_graph_` | single | full DFlash2 block draft: init block, 5 layers, top-16, selector |

Graphs are invalidated by `init_scratch_and_kv()`. `DiagnoseLevel::OPS` bypasses all graphs (`run_decode_m1_body` / `run_verify_body` called directly) so per-op GPU timing is real.

## Speculative decoding (MTP)

```mermaid
sequenceDiagram
    participant G as generate_with_stats
    participant D as mtp_draft_next
    participant V as forward_batch_sampled
    G->>D: draft k tokens from buf_mtp_h_
    G->>G: async PLE prefetch for cur + drafts
    D-->>G: ids from device argmax over draft lm_head
    G->>V: verify [cur, d1..dk] at pos
    V-->>G: k+1 target ids (M*4 bytes)
    G->>G: accept matching prefix, emit bonus/corrected token
    G->>G: promote hidden state, committed_slot = spec_slot(accepted)
```

- Eligibility: `eff_mtp > 0`, `mtp_head.enabled`, `max_new_tokens > 1`. `eff_mtp` is the per-request override or `cfg.mtp_depth`.
- `mtp_draft_next(token, mtp_pos, h_state_inout)` has three bodies: Qwen4 4-stream HC (`enorm`+`stream_rmsnorm(h)` → per-branch `eh_proj` at `M = hc` → full HC attention+MoE block → `hc_head_*` or the output-HC collapse), a plain full transformer block, and the FFN-only fallback. It finishes with `argmax_f16` over the draft head (32768 columns when FR-Spec is active) and maps through `draft_to_full`.
- Drafts run the graph only when `h_state_inout == buf_mtp_h_`; other callers (prefix prefill) execute eagerly.
- **PLE overlap**: before drafting, `generate_with_stats` enqueues `start_ple_prefetch_slot(0, cur, …)` and one slot per drafted token onto a persistent `ple_worker_` thread (backed by the 1M-slot direct-mapped `ple_row_cache_`, zero `std::async` spawn overhead) writing into `host_ple_emb_[slot]`. `prepare_ple_embeddings` drains the worker when verified token ids match (`ple_prefetch_count_ == M`, ids equal), otherwise it drains and recomputes synchronously.
- **Single-graph `k`-step MTP drafting**: when GPU-resident FR-Spec `draft_token_embd` (or GPU `token_embd`) is available and confidence early-exit is off, `mtp_draft_k` captures all `k` draft steps in `mtp_draft_k_graphs_[k]` with zero host-device syncs between draft steps, reading back only `k * 4` bytes once before verification.
- Verification uses `forward_batch_sampled(..., use_spec_slots=true)` with `M = k_draft + 1`; the batched Q6_K/Q8_0 no-split kernels make that one verification pass read each lm_head tile once for all 2–4 rows.
- Acceptance compares target `d` against draft `d+1`; the first mismatch becomes the corrected token, and a full match emits the bonus token at index `k`.
- Commit: copy the accepted hidden state (HC-aware: `buf_hc_R_[accepted]`, or `buf_x_norm_`/`buf_x_[accepted]`), advance `pos` by `accepted+1`, set `kv_cache_.seq_len` and `mtp_kv_seq_len_`, and set `committed_slot = spec_slot(accepted)` — O(1) rollback of the GDN ring.
- Committed ids are fed to `mark_seen_host_tokens` when `presence_penalty > 0`.
- The first three rounds print `draft=` / `verify=` milliseconds; `set_force_mtp_mismatch(true)` perturbs every draft to prove rollback exactness in tests.

## Speculative decoding (DFlash2)

`--dflash-model PATH` loads a DFlash2 parallel block-diffusion draft GGUF (`dflash.*` keys, `include/carbide/dflash2.hpp`) instead of an MTP head; combining it with `--mtp-model` is an init error. It implies `mtp_depth = block_size − 1` unless `--mtp-depth` is given, and the GDN ring is widened to match.

- **Context taps**: the pre-layer input (mean of the 4 HC streams of `R`) of target layers `dflash.target_layers = [20,24,28,32,36]` is written to `buf_df_taps_[m][slot][H]`. When layer `L−1` ends in the batched-MoE HC reduce (M>1), the tap is emitted by that epilogue (`moe_grouped_batched_forward(..., tap_out, tap_row_stride)` → `launch_moe_reduce_pairs_b60`), bit-identical to the standalone `dflash2_tap_hc_hidden` launch used otherwise (M=1, non-HC, split verify bodies). `dflash2_append_context` projects taps with `fc` + `hidden_norm` and appends per-layer K/V into an FP16 ring (`DFlash2SlidingKVCache`, sliding window 2048) holding only committed target context.
- **Draft block** (`dflash2_draft_block`): rows `[anchor, mask×(B−1)]` in an FP32 residual (`buf_df_x_`); 5 dense layers, each attention and MLP sublayer wrapped by a 2-tap grouped dynamic causal conv; causal SWA GQA attention over ring + block; output norm on rows 1..B−1.
- **Unary head**: target `output.weight` with fused Q6_K top-16 (`launch_qwen_q6k_decode_nosplit_batch_topk16_b60`, M≤8). `--dflash-vocab N` restricts it to ids `[0, N)` via a zero-copy prefix view (`df_lm_head_view_`; packed tiles are n-tile-major). Default 0 = full vocabulary.
- **Selector**: rank-256 `selector_hidden` + Q8_0 predecessor/successor codebooks walk the top-16 candidates sequentially from the anchor, producing ids and confidences.
- `--dflash-block N` truncates the block to `clamp(N, 2, GGUF block_size)`. This is exact for a causal draft. Verification, SpecLA GDN commit, EVICT trimming (`--mtp-evict-alpha`), PLE prefetch and prefix checkpoints of the draft KV reuse the MTP paths.
- Diagnostics: `DiagOp` buckets `dflash_ctx_proj`, `dflash_backbone`, `dflash_lm_head`, `dflash_selector`. `--sanity-gguf --dflash-model ... --prompt TEXT` prints a one-shot `[dflash2-probe]` of the first block (top-16, pick, conf) and `tok/step`.

Measured on the B60 (Qwen4-35B-A3B UD-Q4_K_S + Q8_0 draft, 256 greedy tokens): fixed B=8 averages 2.27 tok/step on code and 1.78 on prose. EVICT averages 2.44 and 1.88 tok/step at 99.5 and 82.4 tok/s, against 70.6 tok/s for M=1 and 136.7 tok/s for MTP depth 4. Draft cost per step: lm_head 3.24 ms, backbone 2.21 ms, ctx_proj 0.37 ms, selector 0.09 ms.

## Prefix reuse

`generate_with_stats()` keeps one prompt checkpoint:

| Piece | Storage |
|---|---|
| Prompt ids and end-of-prompt logits | `cached_prompt_tokens_`, `cached_prompt_logits_` |
| GDN state + conv | `gdn_pool_.checkpoint_state/conv` |
| PLE rolling tokens and conv history | `cached_ple_prev_`, `buf_ple_hist_ckpt_` |
| MTP hidden state | `buf_mtp_h_ckpt_` |
| Presence mask | `buf_seen_tokens_ckpt_` |

A hit needs `has_prefix_checkpoint_`, a non-empty cache, a prompt at least as long, and `std::equal` over the cached prefix. On a hit the engine truncates the KV cache, restores the GDN checkpoint (which resets the ring to slot 0), restores all device-side checkpoints, and either returns the cached logits outright for an identical prompt or prefills only the suffix and marks it seen. `clear_prefix_cache()` invalidates; `prefix_cache_hits()` reports the count.

## Generation loop

`generate()` forwards to `generate_with_stats(prompt, max_new, sampling, stats, mtp_depth_override = 0)`.

Signature: `generate_with_stats(..., int mtp_depth_override = -1, std::function<void(int32_t)> on_token = nullptr)`.

- Prefill first (prefix hit or `reset_state()` + full `forward()`), then unconditionally save the prompt checkpoint.
- **MTP off**: the first token comes from host `sample_token()` on the prefill logits. Each subsequent step uses `forward_decode_greedy` (graph mode 2) when `temperature ≈ 0`/`top_k == 1` **and** `presence_penalty == 0`, else `forward_decode_sampled` (graph mode 3, which applies presence penalty on device). EOS stops generation when the BPE tokenizer is loaded.
- **MTP on**: draft → verify → accept as above, with `on_token` fired for every accepted, corrected, or bonus token.
- `on_token` is what the HTTP SSE path consumes; it always matches the appended output.
- `DiagnoseLevel::SUMMARY` keeps graphs enabled and measures phase timings; `OPS` bypasses them and times 21 op categories across `PREFILL`, `DECODE`, `MTP_DRAFT`.

## Diagnostics (`profiler.hpp`)

Three levels: `OFF`, `SUMMARY` (graph-preserving), `OPS` (per-op, graphs bypassed). `DiagnoseReport` holds:

- Graph/prefix telemetry (`decode_graph_ok`, `verify_graph_ok`, `mtp_draft_graph_ok`, `graphs_bypassed`, `prefix_cache_hit`, `prefill_chunks`).
- Prefill phase split: `embd`, `ple` (host lookup + H2D), `trunk`, `output_head`, `mtp_kv`, `logits_d2h`, `checkpoint`.
- M=1 decode split: `embd`, `ple`, `exec`, `d2h` and step count.
- MTP split: draft `embd/exec/d2h`, verify `embd/ple/exec/sample/d2h`, `state_promote`, acceptance histogram, per-step traces.
- Level 2: `ops[phase][DiagOp]` buckets (`EMBD_LOOKUP`, `PLE_HOST_LOOKUP`, `PLE_POSTOPS`, `HC_BROADCAST`, `HC_PRE_ATTN`, `QKV_PROJ`, `GDN_PROJ`, `GDN_RECURRENCE`, `QSA_ATTN`, `O_PROJ_HC_WRITE`, `HC_PRE_FFN`, `MOE_ROUTER`, `MOE_EXPERTS`, `MOE_SHARED_EXTRA`, `DENSE_FFN`, `HC_POST_FFN_WRITE`, `OUTPUT_HC`, `LM_HEAD`, `ARGMAX_SAMPLE`, `MTP_EH_PROJ`, `MTP_KV_PREFILL`).

Instrumentation is a `ScopedDiagOp` RAII timer around each engine call; it is constructed with `active=false` at `OFF`/`SUMMARY` for ops, so the cost is a branch. `format_text()` prints sorted per-phase tables plus rule-based bottleneck hints (MTP KV prefill share, host PLE share, draft share, graph fallback, top op per phase). `to_json()` emits the same numbers for the HTTP response.

## HTTP server

`run_http_server(engine, cfg)` ignores `SIGPIPE`, binds `cfg.host:cfg.port` (default `127.0.0.1:8091`), listens with backlog 16, then loops synchronously: accept one client, read until `\r\n\r\n` plus `Content-Length`, dispatch, respond, close. Single-threaded, one connection at a time.

| Route | Behaviour |
|---|---|
| `GET /health` | arch, quant profile, `mtp_depth`, `max_context`, weight/scratch/total MiB |
| `GET /v1/models` | one model descriptor with context length and MTP depth |
| `POST /v1/chat/completions` | optional chat render → generate → JSON or SSE |

Request parsing is substring-based (`extract_json_number`, `extract_json_bool`, `extract_last_message_content`, `extract_first_tool_name`), not a JSON parser. Recognized fields: `max_tokens` (clamped 1..2048), `temperature`, `top_p`, `top_k`, `presence_penalty`, `mtp_depth` (clamped 0..8), `stream`, plus `diagnose` (bool → level 1), `diagnose_ops` (bool → level 2) and `diagnose_level` (0..2). The per-request diagnose level is restored after the request.

Non-streaming returns a `chat.completion` with either `<tool_call>`-derived `tool_calls` (`finish_reason: "tool_calls"`), a synthesized tool call when the tokenizer is the byte fallback and the request supplies a tool, or plain `content`. Both shapes carry `usage` and `timings` (prefill/decode ms and tok/s, MTP counters, acceptance rate) and, when diagnostics are on, a `diagnosis` object.

Streaming returns `text/event-stream` with `Transfer-Encoding: chunked`: `send_sse_headers()`, one `chat.completion.chunk` per token from the `on_token` callback (role on the first chunk), a final chunk with `finish_reason: "stop"` plus usage/timings/diagnosis, `data: [DONE]`, then the terminating `0\r\n\r\n`. EOS tokens are swallowed; streaming never emits `tool_calls`.

## CLI

| Command | Flags | Behaviour |
|---|---|---|
| `--selftest` | | `run_startup_selftest`, non-zero exit on failure |
| `--inspect-gguf <f>` | | `summary()` |
| `--repack <in.gguf> <out.b60w4>` | | `convert_gguf_to_b60w4`, prints elapsed ms |
| `--sanity-gguf <f>` | `--mtp-depth`, `--mtp-model`, `--dflash-model`, `--dflash-block`, `--dflash-vocab`, `--prompt`, `--max-tokens`, `--max-context`, `--strict-vram` | real-tensor kernel check, then optional full GGUF+MTP/DFlash2 generation |
| `--divergence-gguf <f> [shards...]` | | sampled packed-vs-dequantized output error by tensor role |
| `--benchmark` | `--profile q4_k_m\|q4_k_l\|g128`, `--arch qwen2.5\|qwen3\|qwen3moe\|qwen4`, `--mtp-depth`, `--diagnose` | self-test, synthetic prefill/decode + MTP stats |
| `--bench-qwen4-b60 [gguf]` | | SYCL-only: cold-L2 decode bandwidth, grouped/batched MoE, GDN, prefill DPAS, MTP projections |
| `--serve` | `--host`, `--port`, `--model`, `--arch`, `--profile`, `--mtp-depth`, `--mtp-conf`, `--mtp-model`, `--dflash-model`, `--dflash-block`, `--dflash-vocab`, `--ple-gguf`, `--max-context`, `--strict-vram`, `--diagnose`, `--diagnose-ops`, `--diagnose-level` | self-test, load, print roofline, serve |
| `--diagnose` | `--model`, `--ple-gguf`, `--mtp-model`, `--dflash-model`, `--dflash-block`, `--dflash-vocab`, `--mtp-depth`, `--mtp-conf`, `--max-context`, `--max-tokens`, `--prompt-tokens`, `--profile`, `--arch`, `--strict-vram` | warmup, then two passes: SUMMARY (graphs on) and OPS (graphs bypassed, capped at 16 tokens) |
| `--run <b60w4>` | `--max-tokens` | load container and greedy-generate from `{1,2,3,4}` |

`--serve` and `--benchmark` abort when the startup self-test fails; `--sanity-gguf` runs the real-tensor check first and only continues to generation when `--mtp-depth > 0`. `--serve` loads `.gguf` by extension, otherwise `.b60w4`, otherwise a synthetic preset.
`--divergence-gguf` uses deterministic Gaussian FP16 activations, at most 64 rows, and experts 0/middle/last for 3-D MoE tensors. It measures packed-kernel output error against GGUF dequantization, not end-to-end logits or KL divergence.

## Self-test and tests

`run_startup_selftest()` builds reference weights, dequantizes with the llama.cpp-exact codecs, runs the real kernels and compares FP32 reference vs FP16 output with `cosine_sim ≥ 0.9995` (0.9999 for Q6_K/Q8_0, 0.9990 for W4A8):

| # | Check |
|---|---|
| 1 | Q4_K → W4 g32, M=1 |
| 2 | Q4_K → W4 g32, M=16 |
| 3 | Q4_K fused gate+up SwiGLU, M=1 |
| 4 | Q6_K → Q6_K VNNI-2 |
| 5 | Q8_0 → Q8_0 VNNI-2 |
| 6 | W4A8 VNNI-4 s8 DPAS, M=16 |
| 7–10 | Batched MoE parity at M = 1, 3, 8, 64 (`cosine ≥ 0.9998` and `max_abs_err < 1e-2`) |
| — | The M=64 case also exercises the bundled shared expert (slot `e = num_experts`) |

The selftest allocates its own 48 MiB arena and stashes/restores the caller's W4A8 scratch pointers.

`carbide_tests`:

| Test | Claim |
|---|---|
| `test_fp16_and_fp8_roundtrip` | `half_t` / `fp8_e4m3fn_t` conversions |
| `test_lossless_q4k_q6k_q8_repack_exactness` | the startup selftest passes |
| `test_b60w4_container_roundtrip` | v2 container preserves all planes, config extension and tokenizer blob |
| `test_q4_k_m_and_q4_k_l_end_to_end_models` | deterministic generation across 5 arch/profile pairs; MoE active-bytes < total; MTP-2 vs no-MTP parity (exact on CPU, token-exact on dense for SYCL) |
| `test_qwen4_gdn_and_qsa_indexer` | GDN sequential vs chunked equivalence (outputs < 1e-3, state < 1e-5); indexer top-k block order |
| `test_qwen4_gdn_speculative_rollback_exactness` | forced-mismatch MTP-3 produces identical tokens and logits (exact on CPU, < 1e-2 on SYCL) |
| `test_qwen4_prefix_reuse_exactness` | extended prompt with a cache hit matches fresh prefill; `clear_prefix_cache()` forces a full pass |
| `test_gpu_sampled_decode_determinism` | fixed-seed sampling reproducible; presence penalty; streamed tokens equal output on both M=1 and MTP-2 paths |
| `test_diagnose_mode` | SUMMARY preserves tokens with graphs on; OPS preserves tokens with graphs bypassed and records all three phases |

Real-model coverage comes from `--sanity-gguf`, which pulls actual Q4_K/Q6_K/Q8_0 tensors, compares M=1 and M=16 kernels against the FP32 dequantized reference, then optionally runs a real MTP generation.

## Kernel implementation notes

### CPU backend

`cpu_kernels.cpp` is compiled only when `CARBIDE_USE_SYCL` is undefined. It reads the *same* packed layouts, so it is both the portable runtime and the on-GPU oracle. `w4_vnni2_linear_cpu` reproduces the ESIMD factored dequant exactly: per group it accumulates `acc_q[lane] += x·q`, then `acc_total += acc_q·sc + x_sum·szp`. Q6_K applies `(acc_q - 32·x_sum)·sc`. Q8_0 multiplies tile accumulators by the per-group scale. W4A8 re-quantizes the activation row to int8 with per-row absmax and accumulates `int32` dot products before scaling. `moe_grouped_batched_forward` mirrors the GPU pipeline in scalar code (histogram, prefix sum, compaction, per-expert gather, reduce). `sample_token_f16` caps top-k at 64 like the GPU path; `sample_token()` (engine) does not.

`linear_forward` on CPU handles `W4_B60_VNNI2_G32/G128`, `Q6_K_B60_VNNI2`, `Q8_0_B60_VNNI2`, the two `W4A8_*` formats and `F16`; anything else (including `Q8_0_B60_VNNI4`) falls through and writes nothing.

### Qwen4 extras as implemented

- **Hyper-connections**: `qwen4_hc_broadcast` replicates the embedding into `hc` branches. `qwen4_hc_stream_rmsnorm` normalizes each branch with its own `[hc·H]` weight slice. `qwen4_hc_silu_up_mix` normally runs `silu(lo/hc) → up → sigmoid(gate)·xn → Σ/hc` in one launch (Q8 fast path for `M ≤ 4, hc == 4`), else falls back to `hc_silu_div → linear → hc_mix`. `qwen4_hc_write` adds `block_out · (2·sigmoid(inject/hc))` per branch. The separate `qwen4_fused_hyperconn_rmsnorm` (FP8 branches) is implemented but unused.
- **GDN full step**: `qwen4_gdn_step_full` is the real path whenever the SSM tensors exist. Stage 1 fuses conv1d(4)+SiLU+per-head L2 norm in one ESIMD kernel with conv state laid out as `[3, C]` for coalesced 64 B traffic; stage 2 is a single-pass delta rule over `S` (`S ← dec·S`, `δ = (v − Sᵀk)·β`, `S += δkᵀ`, `o = Sᵀq`) followed by `RMSNorm(o)·ssm_norm·sigmoid(z)`, 32 threads per head. `dec = exp(softplus(alpha + dt_bias)·ssm_a)`. All variants accept `src_slots`/`dst_slots` plus slot strides for ring addressing; without them they operate on the base pointer. The `D == 128 && d_conv == 4` case is specialized; a generic path covers other shapes.
- **QSA**: `qwen4_qsa_unpack_qkv` splits interleaved `[q(D), gate(D)]` rows and appends K/V; `qwen4_qsa_apply_gate` multiplies attention output by `sigmoid(gate)`. Past `seq_len > 2560` (`M == 1`), `qwen4_qsa_build_block_summaries` + `qwen4_qsa_indexer_topk` select top-512 4-token blocks passed into `gqa_attention_forward`; on B60 when `gqa_ratio == 8`, all 8 Q heads per KV head share a single collaborative K/V load in SLM.
- **PLE**: `prepare_ple_embeddings` consumes prefetched rows or calls `compute_ple_row_into` per token; both maintain the 2-token rolling history, cut on `ple_eos_token_id`, and for each `(n = 2..ngram_size, head)` compute `mixed = ⊕_{k<n} ctx[k]·multiplier[k]`, map it into `ple_head_vocab_sizes[h]` + `ple_head_offsets[h]`, and dequantize that table row (IQ4_NL or F16/BF16, host-side). `qwen4_ple_postops` then runs three launches: per-branch key/query RMSNorm + signed-sqrt dot → sigmoid gate + gated value RMSNorm with `norm_conv` (128 threads per branch); a **fully parallel** 16-wide dilated FIR — each `(token, 16-lane chunk)` reads its taps from `normed_buf` or, for negative token indices, from the tail of `hist_state`; and a history advance by `M` tokens. No sequential token loop remains.

## Known gaps and quirks

- `Q8_0_B60_VNNI4` has a repacker but no dispatcher case in either backend: on CPU it silently writes nothing, on GPU it is reinterpreted as F16. `repack_q8_0_to_b60_vnni4` is never called.
- `repack_q8_0_to_b60_vnni4` and `repack_w4_to_b60_vnni4` are only reachable from tests or external callers; `W4_B60_VNNI2_G32` prefill (`M ≥ 32`) instead unpacks nibbles on the fly into `s8` DPAS (`launch_qwen_w4a16_as_w4a8_prefill_b60`) when `ctx.use_w4a8_prefill` is enabled. `ExecContext::default_split_k` is unused.
- The FR-Spec draft head is built only from the **main** GGUF's `output.weight`/`token_embd.weight`, requires `vocab_size > 65536` and `H % 256 == 0`, slices `Q4_K` rows losslessly (re-quantizes Q6_K/Q8_0), and also builds a GPU-resident `draft_token_embd` when VRAM headroom allows.
- PLE table rows assume 2 bytes per element unless the table is IQ4_NL (`row_bytes = h_dim·2`), so an F32 table would be mis-strided; `load_gguf_vec_as_fp16` also returns an empty vector for FP8.
- `.b60w4` loading binds only embeddings, attention projections and FFN. MoE experts written by `convert_gguf_to_b60w4` (`ffn_gate_up_exp.<e>.b60`, `ffn_down_exp.<e>.b60`), norms, GDN/HC/PLE tensors and the container's tokenizer blob are all ignored.
- GGUF integer metadata arrays larger than 64 entries are skipped, so any future metadata with a large int array would be invisible.
- GDN kernels derive `C = 2·h_k·D + h_v·D` internally and take no QKV stride, so they assume the shared `buf_qkv_` row stride equals `C`; a config whose widest projection exceeds that would misread.
- Prefix reuse is single-user and exact-match: no radix/tree, and a non-extending prompt forces a full re-prefill.
- Batched MoE falls back to the per-token loop above 1024 experts or when scratch pointers are absent.
- `forward_batch_logits` without spec slots (`ring_size == 1`) makes every token in a batch read/write the same GDN slot, so it is not a correct multi-token GDN path; only the MTP verify path (`chain_gdn`) chains slots.
- The server handles one connection at a time; streaming adds no concurrency and never carries `tool_calls`. The tool-render path passes the entire request body as the `<tools>` block rather than the extracted `tools` array.
- `llm-agent.md` describes deployment surface (`tools/deploy/...`) that does not exist in this tree.
