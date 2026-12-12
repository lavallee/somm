# Python API Guide

Detailed reference for `somm.llm()`, structured outputs, typed errors, streaming, embeddings, async calls, provider capabilities, and extension hooks.

## Structured JSON (`generate_structured`)

There is one call for JSON outputs:

```python
value, result = llm.generate_structured(
    "Extract the wine and vintage from: ...",
    schema=WineNote,          # Pydantic model, JSON Schema dict, or callable;
    workload="wine_extract",  # omit schema to use the workload's output_schema
    timeout=60,
)
value.vintage                                   # validated object
result.parsed                                   # the JSON as a dict/list
result.provider, result.model, result.call_id, result.cost_usd   # who served it
```

It puts the schema in the prompt and, where the adapter has a native structured-output mode (see the capability matrix below), in `response_format` too. Every answer goes through the `extract_json` repair ladder (code fences, prose around the JSON, quote and newline quirks). An answer that still fails to parse or validate is marked `bad_json` on the ledger and retried with the error fed back. With no schema at all it accepts any JSON object or array.

After the last retry it raises `somm.SommStructuredError`, which carries `provider`, `model`, `call_id`, `last_raw` and `delivery_failure` (`True` when the model never answered, so back off rather than loosen the schema). `extract_structured()` still works and still returns its `{"_somm_parse_err": True}` sentinel; new code should use `generate_structured`.

## Typed Failures & Provider Error Details

Pass `raise_on_failure=True` to `generate()` / `agenerate()` (recommended). A failed call is still recorded, then raised as a typed error carrying `provider`, `model`, and `call_id`:

| Catch | When |
|---|---|
| `somm.SommProviderNotConfigured` | a pinned provider has no key or binary here (also a `ValueError`) |
| `somm.SommTimeout` | the provider did not answer within the timeout |
| `somm.SommRateLimited` | throttled; `retry_after_s` says how long |
| `somm.SommProvidersExhausted` | every route in the chain is cooled or failed |
| `somm.SommAuthError`, `somm.SommModelNotFound` | a bad key; a model the provider does not serve |
| `somm.SommEmptyResponse` | blank answer (not raised with `allow_empty=True`) |
| `somm.SommRefused` | the model or a content filter declined (`stop_reason`) |
| `somm.SommPrivacyViolation` | no route lies within the workload's data boundary |
| `somm.SommStructuredError` | `generate_structured` got no valid JSON |
| `somm.SommError` | base of all of them |

The default stays `raise_on_failure=False`, so existing callers see no change. A failed result sets `result.ok = False` and `result.error` gives the reason. `somm.describe_error(e)` returns a versioned, JSON-safe dict with canonical `SOMM_*` codes and a `retryable` flag.

**Provider HTTP error fields.** An error from a provider's HTTP answer also carries `e.status_code`, `e.retry_after_s`, `e.provider_code`, `e.provider_type`, `e.provider_param`, and `e.provider_request_id` (each `None` when not supplied). The provider's error message is never copied into these fields, since it can echo your prompt. Exhausted credit (`SommInsufficientCredit`, including any 402) still lets the router fall through to another provider, but `describe_error` marks it not retryable. See [`docs/errors/SOMM_ERROR.md`](./errors/SOMM_ERROR.md).

## Timeouts, Retries, Fallback & Health

- **Timeouts:** `timeout=` (seconds) on `generate`, `stream`, `generate_structured`, `extract_structured`, and their async forms bounds that single call at every provider adapter, overriding `SOMM_HTTP_TIMEOUT`. Connecting gets at most 10 s; reading gets the full timeout.
- **Retries and fallback:** Belong to the workload, not to an inline loop around each call:
  ```python
  llm.set_workload_policy(
      "brief",
      {
          "retry": {"max": 3, "backoff_s": 2, "deadline_s": 60},
          "fallback": [{"provider": "minimax"}, {"provider": "openrouter"}],
          "timeout_s": 120,
      },
  )
  ```
- **Pins:** Naming `provider=` and/or `model=` pins the call — it serves from that route or fails. Pass `allow_fallback=True` (or set `SOMM_PINNED_FALLBACK=1`) to opt into rescue by the router chain.
- **Health:** `llm.health()` returns per-provider configuration status, cooldown expiry, and last delivery failure with zero network calls.
- **Error callback:** Pass `on_error=lambda evt: ...` to `somm.llm(...)` to forward non-OK outcomes to logging/alerts, or `on_error=lambda _: None` to silence stderr warnings in CI/tests.

### Leaving Your Wrapper Behind

Hand-rolled JSON parsing and re-asking:

```python
# Before
r = llm.generate(prompt, workload="triage")
text = re.sub(r"^```(json)?|```$", "", r.text.strip())
data = json.loads(text[text.index("{"): text.rindex("}") + 1])

# After
data, r = llm.generate_structured(prompt, schema=Triage, workload="triage")
```

Inspecting failed pinned calls by string matching:

```python
try:
    r = llm.generate(prompt, provider="minimax", workload="brief", raise_on_failure=True)
except somm.SommRateLimited as e:
    retry_later(e.retry_after_s)
except somm.SommError as e:
    log.warning("llm failed: %s (call %s)", e, e.call_id)
```

Timeout overrides and retry loops:

```python
llm.set_workload_policy("brief", {"retry": {"max": 3, "backoff_s": 5}})   # once
r = llm.generate(prompt, workload="brief", timeout=600, raise_on_failure=True)
```

## Provider Capability Matrix

| Provider | Tools | Multi-turn `messages` | Native streaming | Embeddings | Structured output | Reasoning dial | Reports cost |
|---|---|---|---|---|---|---|---|
| `ollama` | yes | yes | yes | yes | `format` (schema or JSON) | `think` flag | n/a (local) |
| `openrouter` | yes | yes | SSE | — | `response_format` | `reasoning_effort` | yes (`usage.cost`) |
| `deepseek` | yes | yes | SSE | — | JSON mode (schema in prompt) | `reasoning_effort` | — |
| `minimax` | yes | yes | SSE | — | `response_format` | `reasoning_effort` | — |
| `openai` and gateways | yes | yes | SSE | — | `response_format` | `reasoning_effort` | — |
| `gemini` (OpenAI-compat) | yes | yes | SSE | — | `response_format` | `reasoning_effort` | — |
| `anthropic` | yes | yes | SSE | — | `output_config.format` | `output_config.effort` | — |
| `perplexity` | yes | yes | SSE | — | — | — | — |
| `claude-cli` seat | — | — | one chunk | — | — | — | yes |
| `codex-cli` seat | — | — | one chunk | — | — | — | — |

A provider that cannot take a request shape raises `SommBadRequest` and the router moves on; an OpenAI-compatible endpoint that rejects a structured `response_format` steps down to JSON mode and remembers.

## Streaming & Embeddings

```python
for chunk in llm.stream("Tell me a story", workload="narrate"):
    print(chunk, end="", flush=True)     # <think> blocks stripped

vec = llm.embed("the quick brown fox", workload="search_index", timeout=20.0)
print(vec.dim, vec.cost_usd)             # telemetry row lands like any call
```

`events=True` yields typed stream events (`StreamStart`, `TextDelta`, `ToolCallDelta`, `ReasoningDelta`, `StreamDone`):

```python
from somm.events import StreamDone, TextDelta

for ev in llm.stream("", messages=history, tools=tools, workload="agent", events=True):
    if isinstance(ev, TextDelta):
        print(ev.text, end="")
    elif isinstance(ev, StreamDone):
        print(ev.result.tokens_out, ev.usage)   # usage: "provider" or "estimate"
```

A stream obeys the same routing, pins, data boundary, budget gate, and cooldowns as `generate`. A failure before the first chunk falls through to the next candidate; a failure after text has been yielded is recorded and raised. A stream cut off before the provider's completion marker is recorded as a failure.

Embedding timeouts apply to provider HTTP I/O in both `embed` and `aembed`. An Ollama context-length failure records `result.error_kind == "SommInputTooLong"`.

## Async Callers

`agenerate`, `agenerate_structured`, `aextract_structured`, `astream`, and `aembed` are native async versions with the same router, fallback, plan governor, hooks, budgets, and ledger — do not wrap sync calls in `asyncio.to_thread`. `aembed()` uses the Ollama embedding path; if the first configured provider is not Ollama it raises rather than silently substituting.

## Extension Hooks & Correlation IDs

External tools can register a **correlation-id provider** or **call observers** explicitly via `somm.hooks` or through the `somm.hooks` entry-point group (see [`docs/plugins.md`](./plugins.md)). Hook failures never break the call path.

You can also stamp one call inline without process-global setup:

```python
result = llm.generate(
    prompt=task_prompt,
    workload="delegated_task",
    correlation_id=task_id,
)
```
