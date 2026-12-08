# Agent guide: LLM server

Use the HTTP API for inference. Do not manage or reconfigure the host as part of a normal inference request.

## Endpoint

- API root: `http://100.66.216.56:8090/v1`
- Health: `http://100.66.216.56:8090/health`
- Current model: `qwen4-35b-a3b-custom-ud-q4-k-s`
- Context limit: 131,072 tokens, including prompt and completion.
- Qwen4 is tailnet-only, HTTP-only, and currently has no API authentication. Do not expose this port publicly or send credentials/secrets in prompts. No `Authorization` header is needed.
- This service runs as a persistent systemd unit (`strata-qwen4-q4ks.service`, auto-restarts on failure and reboot). Check health before use; if it is unavailable or `loaded` is false, report that instead of starting/restarting it.
- Port 8080 is a separate Strata API with a different model and an API key. Use port 8090 for this Qwen4 model; never print or copy the 8080 key.

## Check and call

Check the live model ID instead of assuming it has not changed:

```sh
curl -fsS http://100.66.216.56:8090/health
curl -fsS http://100.66.216.56:8090/v1/models
```

Send a chat completion using the exact ID returned by `/v1/models`:

```sh
curl -fsS http://100.66.216.56:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{
    "model": "qwen4-35b-a3b-custom-ud-q4-k-s",
    "messages": [{"role": "user", "content": "Reply with only: 42"}],
    "max_tokens": 16,
    "temperature": 0,
    "reasoning_effort": "off"
  }'
```

The default reasoning effort is high. Set `reasoning_effort` to `off` for short, latency-sensitive requests; use `high` when the task benefits from deeper reasoning. Keep prompt plus completion within the context limit.

## Tools, structured output, and streaming

The API supports OpenAI-style tool calls and streaming. A tool call is a proposal: execute it only if the agent is authorized, then send the result back as a `tool` message with the matching `tool_call_id`. Do not assume the server executes tools itself.

Structured outputs (`json_object`, `json_schema`) are served via `prompt_and_validate` with `constrained_decoding: false` and `stream_buffered: true`. Do not assume grammar-level constrained decoding; validate critical schemas client-side.

## Live profile and caching behavior

Measured on the live host (Intel Arc Pro B60 24 GB VRAM, 62.6 GiB RAM, Strata `0.1.75.2` SYCL, Unsloth GGUF `qwen4-35b-a3b-custom-ud-q4-k-s`, `concurrency: 1`, `temperature: 0`):

- **Decode:** **~114.6 tok/s** with MTP enabled (`qwen4_mtp_spec: 3`, 83/88 drafts accepted on the 128-token probe; previously ~59 tok/s with MTP off).
- **Prefill:** ~1,300–1,520 tok/s on 1.6K–3.4K token cold prompts; short prompts (15–38 tokens) have a ~113–297 ms floor.
- **Prefix caching:** Multi-turn continuations hit the slot cache (measured 1,655 / 1,670 cached tokens, cutting latency from 1.44 s to 0.26 s). Independent single-turn requests that only share a system prompt currently re-prefill from scratch (`cached_tokens: 0`) because Qwen4's 30 GDN recurrent layers checkpoint at turn boundaries. Prefer multi-turn threads when reusing large system prompts.
- **Concurrency & queue:** Single serving slot (`slots_effective: 1`) with `max_queue: 16` and `queue_timeout_s: 300`. Avoid firing large parallel bursts against port 8090; long `high`-effort requests will queue behind the active slot.

## Model ID and MTP

`terminal/serve/qwen4_kind.py` (commit `37d90f6f9`) now dispatches MTP directly for custom GGUF model IDs, so MTP runs live under `qwen4-35b-a3b-custom-ud-q4-k-s` without needing the old `qwen4-35b-a3b-ud-q4_k_xl` alias workaround. Always use `/v1/models` as the source of truth.

Host deployment templates (B60 `systemd` unit and Unsloth GGUF config with `effort: "high"`): [`tools/deploy/strata-qwen4-b60.service`](tools/deploy/strata-qwen4-b60.service) and [`tools/deploy/strata-qwen4-b60.example.json`](tools/deploy/strata-qwen4-b60.example.json).

Server details and operational history: [`llm.md`](llm.md). Last endpoint check: 2026-12-06.
