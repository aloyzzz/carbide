# Carbide command reference

## Build and test

### `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`
Configures the portable C++20 CPU reference build in `build/`.

Example:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

### `cmake --build build -j`
Builds the `carbide` executable and `carbide_tests` target.

Example:

```sh
cmake --build build -j
```

### `ctest --test-dir build --output-on-failure`
Runs the registered `carbide_tests` test executable and prints failing test output.

Example:

```sh
ctest --test-dir build --output-on-failure
```

### `source /opt/intel/oneapi/setvars.sh`
Loads the Intel oneAPI environment required by the B60 build script.

Example:

```sh
source /opt/intel/oneapi/setvars.sh
```

### `./scripts/build_b60.sh [build-dir]`
Configures and builds the SYCL B60 backend with `CARBIDE_ENABLE_SYCL_B60=ON` using `icpx`.

| Argument | Default | Meaning |
|---|---|---|
| `build-dir` | `build-b60` | CMake build directory. |

The script exits 1 if `icpx` is unavailable and returns a failing CMake/build status otherwise; it prints these recommended runtime environment variables on success:

```sh
export UR_L0_USE_IMMEDIATE_COMMANDLISTS=1
export SYCL_CACHE_PERSISTENT=0
export ONEAPI_DEVICE_SELECTOR="level_zero:0"
```

Example:

```sh
./scripts/build_b60.sh
```

### `python3 tools/repack_gguf_to_b60.py`
Runs a NumPy self-check of the B60 VNNI-2 G=32 repacker on seeded random 32×256 data and does not convert files.

It takes no arguments, prints `[PASS] Python B60 VNNI-2 G=32 repacker verified` on success, and exits nonzero if NumPy is unavailable or an assertion fails.

Example:

```sh
python3 tools/repack_gguf_to_b60.py
```

## `carbide` CLI

Run `./build/carbide` with no arguments to print usage and exit 0; an unknown command or missing positional argument prints usage and exits 1. Unrecognized flags are silently ignored, while invalid numeric values passed to `std::stoi` or `std::stof` abort the process.

### `carbide --selftest`
Runs the startup numerical self-test and prints its 10 PASS/FAIL checks.

Exit: 0 if all checks pass, otherwise 1.

Example:

```sh
./build/carbide --selftest
```

### `carbide --inspect-gguf <model.gguf>`
Prints the GGUF summary, including tensor types, detected quantization profile, and VRAM fit information.

Exit: 1 if the GGUF file cannot be opened; otherwise 0.

Example:

```sh
./build/carbide --inspect-gguf /models/model.gguf
```

### `carbide --repack <in.gguf> <out.b60w4>`
Converts a GGUF file to the B60 `.b60w4` container and prints elapsed time.

Exit: 1 on conversion error; otherwise 0.

Example:

```sh
./build/carbide --repack /models/model.gguf /models/model.b60w4
```

### `carbide --sanity-gguf <model.gguf> [flags]`
Compares available real Q4_K, Q6_K, and Q8_0 tensors against FP32 dequantized references at M=1 and M=16, then loads the full model and greedily generates from `{1,42,17,99}` (or `--prompt`) only when `--mtp-depth` is positive or `--dflash-model` is given.

| Flag | Default | Meaning |
|---|---:|---|
| `--mtp-depth N` | `0` | Enables the full-model generation check when positive. |
| `--mtp-model PATH` | empty | Optional MTP model path. |
| `--dflash-model PATH` | empty | DFlash2 draft GGUF; implies `--mtp-depth <block-1>` unless `--mtp-depth` is given; mutually exclusive with `--mtp-model`. Prints a one-shot `[dflash2-probe]` of the first draft block. |
| `--dflash-block N` | GGUF | Draft block size, clamped to `[2, GGUF block_size]`. |
| `--dflash-vocab N` | `0` | Draft top-16 over the first N token ids; 0 = full vocabulary. |
| `--prompt TEXT` | none | Chat-formatted text prompt (BPE tokenizer); prints the decoded completion. |
| `--max-tokens N` | `16` | Maximum generated tokens in the MTP check. |
| `--max-context N` | `512` | Context length for loading the GGUF model. |
| `--strict-vram` | off | Enables strict VRAM loading checks. |

Exit: 1 if the GGUF cannot be opened, a performed comparison fails, or the optional full-model load fails; otherwise 0. Missing matching tensor types are skipped.

Example:

```sh
./build/carbide --sanity-gguf /models/model.gguf --mtp-depth 3 --max-tokens 16
```

### `carbide --divergence-gguf <model.gguf> [more shards...]`
Prints a per-role error table comparing packed-kernel output with GGUF-dequantized output and accepts multiple GGUF shards.

Exit: 1 on an open failure, when no tensors can be measured, when a LOSSLESS bucket's maximum relative error exceeds `5e-3`, or when any result contains NaN/Inf; otherwise 0.

Example:

```sh
./build/carbide --divergence-gguf Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf
```

### `carbide --benchmark [flags]`
Runs the startup self-test, builds a synthetic tiny model, generates up to 32 greedy tokens from an 8-token prompt, and prints roofline plus prefill/decode throughput.

| Flag | Default | Meaning |
|---|---|---|
| `--profile PROFILE` | `q4_k_l` | Quantization profile: `q4_k_m`, `q4_k_l`, or `g128`. |
| `--arch ARCH` | `qwen3` | Architecture: `qwen2.5`, `qwen3`, `qwen3moe`, or `qwen4`. |
| `--mtp-depth N` | `0` | MTP depth for the synthetic model. |
| `--diagnose` | off | Enables per-operation timing. |

Exit: 1 if the startup self-test fails; otherwise 0.

Example:

```sh
./build/carbide --benchmark --profile q4_k_l --arch qwen3
```

### `carbide --bench-qwen4-b60 [trunk40.gguf]`
Runs B60 kernel microbenchmarks for decode bandwidth, grouped MoE, GDN, prefill DPAS, MTP projections, and projected token throughput; the optional GGUF is used only to count real tensor types.

Exit: 1 on CPU builds; on a SYCL B60 build, the benchmark returns 0 after running.

Example:

```sh
./build-b60/carbide --bench-qwen4-b60 /models/trunk40.gguf
```

### `carbide --diagnose [flags]`
Loads `--model` as GGUF when its extension is `.gguf` and otherwise as `.b60w4`, or uses a synthetic tiny preset when omitted; it warms up with eight tokens, runs a graph-enabled summary pass, then a graph-bypassed per-op pass capped at 16 tokens.

| Flag | Default | Meaning |
|---|---|---|
| `--model PATH` | none | GGUF or `.b60w4` model path. |
| `--ple-gguf PATH` | none | Optional PLE GGUF path. |
| `--mtp-model PATH` | none | Optional MTP model path. |
| `--dflash-model PATH` | none | DFlash2 draft GGUF; implies `--mtp-depth <block-1>` unless `--mtp-depth` is given; mutually exclusive with `--mtp-model`. |
| `--dflash-block N` | GGUF | Draft block size, clamped to `[2, GGUF block_size]`. |
| `--dflash-vocab N` | `0` | Draft top-16 over the first N token ids; 0 = full vocabulary. |
| `--mtp-depth N` | `3` | MTP depth. |
| `--mtp-conf FLOAT` | `0` | MTP confidence threshold; zero leaves the engine default. |
| `--max-context N` | `2048` | Context length. |
| `--max-tokens N` | `32` | Maximum tokens in each diagnostic generation pass. |
| `--prompt-tokens N` | `64` | Number of synthetic prompt token IDs. |
| `--strict-vram` | off | Enables strict VRAM loading checks. |
| `--profile PROFILE` | `q4_k_l` | Synthetic profile: `q4_k_m` or `q4_k_l`; `g128` is ignored. |
| `--arch ARCH` | `qwen4` | Synthetic architecture: `qwen2.5`, `qwen3`, `qwen3moe`, or `qwen4`. |

Split GGUF shards cannot be loaded by this command. Exit: 1 if the requested model cannot be loaded; otherwise 0.

Example:

```sh
./build/carbide --diagnose --model /models/model.gguf --mtp-depth 3 --max-tokens 32
```

### `carbide --serve [flags]`
Runs the startup self-test, loads a `.gguf` or `.b60w4` model (or a synthetic tiny preset when `--model` is omitted), prints the roofline report, and serves the HTTP API.

| Flag | Default | Meaning |
|---|---|---|
| `--host HOST` | `127.0.0.1` | HTTP bind address. |
| `--port PORT` | `8091` | HTTP port. |
| `--model PATH` | none | GGUF or `.b60w4` model path. |
| `--arch ARCH` | `qwen4` | Synthetic architecture: `qwen2.5`, `qwen3`, `qwen3moe`, or `qwen4`. |
| `--profile PROFILE` | `q4_k_l` | Synthetic profile: `q4_k_m` or `q4_k_l`. |
| `--mtp-depth N` | `3` | MTP depth. |
| `--mtp-conf FLOAT` | `0` | MTP confidence threshold; zero leaves the engine default. |
| `--mtp-model PATH` | none | Optional MTP model path. |
| `--dflash-model PATH` | none | DFlash2 draft GGUF; implies `--mtp-depth <block-1>` unless `--mtp-depth` is given; mutually exclusive with `--mtp-model`. |
| `--dflash-block N` | GGUF | Draft block size, clamped to `[2, GGUF block_size]`. |
| `--dflash-vocab N` | `0` | Draft top-16 over the first N token ids; 0 = full vocabulary. |
| `--ple-gguf PATH` | none | Optional PLE GGUF path. |
| `--max-context N` | `512` | GGUF context length or synthetic model sequence length. |
| `--strict-vram` | off | Enables strict VRAM loading checks. |
| `--diagnose` | off | Enables level-1 summary diagnostics. |
| `--diagnose-ops` | off | Enables level-2 per-operation diagnostics. |
| `--diagnose-level N` | `0` | Sets diagnostics to off for 0, summary for 1, and per-operation for 2 or greater. |

The last diagnostic flag encountered determines the server's diagnostic level. Exit: 1 if the startup self-test or model load fails; otherwise the command runs until the server stops.

Example:

```sh
./build/carbide --serve --model /models/model.gguf --host 127.0.0.1 --port 8091
```

### `carbide --run <model.b60w4> [--max-tokens 16]`
Loads a `.b60w4` container, greedily generates from `{1,2,3,4}` with `SamplingConfig::qwen_non_thinking()`, and prints the output token IDs.

| Flag | Default | Meaning |
|---|---:|---|
| `--max-tokens N` | `16` | Maximum generated tokens. |

Exit: 1 if the model cannot be loaded; otherwise 0.

Example:

```sh
./build/carbide --run /models/model.b60w4 --max-tokens 16
```

## HTTP API (`--serve`)

### `GET /health`
Returns JSON fields `status`, `service`, `model`, `arch`, `quant_profile`, `mtp_depth`, `max_context`, `vram_weights_mib`, `vram_kv_and_scratch_mib`, `vram_total_mib`, and `loaded`.

### `GET /v1/models`
Returns an OpenAI-style model list containing the loaded model's `id`, `context_length`, and `mtp_depth`.

### `POST /v1/chat/completions`
Uses the content of the last message as the prompt and returns an OpenAI-style completion, usage totals, and generation timings.

| Request field | Default | Meaning |
|---|---:|---|
| `messages` | none | The last message's `content` is used; absent content falls back to `Hello`. |
| `max_tokens` | `64` | Maximum completion tokens, clamped to 1–2048. |
| `temperature` | `0` | Sampling temperature. |
| `top_p` | `0.95` | Nucleus sampling parameter. |
| `top_k` | `20` | Top-k sampling parameter. |
| `presence_penalty` | `0` | Presence penalty. |
| `mtp_depth` | server default (`3`) | Requested MTP depth, clamped to 0–8. |
| `stream` | `false` | When true, streams server-sent events. |
| `diagnose` | `false` | Boolean that requests level-1 diagnostics when true. |
| `diagnose_ops` | `false` | Boolean that requests level-2 diagnostics when true. |
| `diagnose_level` | server default (`0`) | Explicit diagnostic level, clamped to 0–2, overriding the boolean settings when supplied. |

The response includes `usage` and `timings` fields (`prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, `mtp_depth`, `mtp_steps`, `mtp_drafted`, `mtp_accepted`, `mtp_acceptance_rate`), plus `diagnosis` when diagnostics are enabled; streaming sends SSE chunks followed by `data: [DONE]`.

Example:

```sh
curl http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a Rust function that reverses a UTF-8 string safely."}],"max_tokens":512,"temperature":0,"mtp_depth":4,"diagnose_level":2}'
```
