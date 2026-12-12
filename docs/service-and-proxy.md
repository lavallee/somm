# Reading the Ledger, HTTP Service & Proxy

How to read telemetry from Python (`somm_core.read`), run the local dashboard/API (`somm serve`), proxy HTTP calls from programs you cannot edit, and bridge OpenTelemetry traces.

## Reading from Python (`somm_core.read`)

Read through `somm_core.read` instead of writing SQL against the ledger: `search_calls`, `get_calls`, `rollup`, `provider_health`, `spend_today`, `fleet_summary`, `north_star`, `schema_status`, `across_ledgers`, and decision reads. Result fields are additive-only; reading an older ledger returns `None` for newer columns.

`somm_core.vocabulary.vocabulary()` returns the versioned outcome, tier, route-source, cost-source, and meter-unit sets. See [`docs/read-api.md`](./read-api.md) for the full SQL-to-read-API mapping.

## HTTP Read API & Dashboard (`somm serve`)

Install `somm-service` and run `somm serve --project my_app` (binds `127.0.0.1:7878` by default). JSON read endpoints require `Authorization: Bearer <token>` (`SOMM_SERVICE_TOKEN`, else `.somm/service_token`, created on first start). The bundled dashboard may use a same-origin header from loopback; set `SOMM_SERVICE_PUBLIC_READ=1` only for deliberate read-only deployments.

```text
GET /api/status
GET /api/stats?window=7
GET /api/calls?window=7&q=gemma&limit=100
GET /api/sessions?window=7
GET /api/version
GET /api/recommendations
GET /api/spend/today
```

`/api/stats`, `somm status --json`, and MCP `somm_stats` include serving rollups by workload/provider/model: latency and TTFT p50/p95/p99, TPOT, request/token throughput, prompt-cache read/write tokens, cache-read ratio, and SLO goodput (`max_p95_latency_ms`, `max_p95_ttft_ms`, `max_tpot_ms`).

With `somm-service` installed, one-shot admin commands are also available:

```bash
somm-serve admin refresh-intel [--hf]   # refresh model pricing + context windows
somm-serve admin list-intel             # inspect the cache
somm-serve admin run-agent              # one-shot analysis pass
somm-serve admin run-shadow             # one-shot online-eval grading pass
```

## Provider-Compatible HTTP Proxy

For clients that need an HTTP base URL, `somm serve` exposes authenticated provider-compatible proxy routes:

```text
POST /v1/messages            # Anthropic Messages, stream:true supported
POST /v1/chat/completions    # OpenAI Chat Completions, stream:true supported
POST /v1/responses           # OpenAI Responses, common subset
```

Each route translates the request into one `SommLLM.generate(messages=...)` call and translates the answer back, so proxied calls share routing, pins, cooldowns, data boundaries, budgets, pricing, and ledger recording:

- `somm/auto` uses the workload's adaptive policy.
- `provider/model` pins a somm provider (e.g. `openrouter/openai/gpt-4o-mini`).
- A bare model pins the route's default provider (`anthropic` for `/v1/messages`, `openai` for OpenAI routes).
- `X-Somm-Workload` binds calls to a pre-registered workload; `X-Somm-Project` selects a project other than the service default.

Streams forward native wire events (text, tool calls, usage, signed thinking on `/v1/messages`). Routine fields not yet applied (`stop`/`stop_sequences`, `top_p`, `top_k`, `parallel_tool_calls`, `truncation`, non-adaptive `thinking`) are accepted and listed in `x-somm-ignored`. Fields that change response semantics (`n > 1`, logprobs, server tools, `previous_response_id`, reasoning input items) return HTTP 400 naming the field.

## OpenTelemetry (Export & Ingest)

- **Export:** Install `somm[otel]` and set `SOMM_OTEL_ENDPOINT` to export a GenAI-convention span per call and an `invoke_agent` span per recorded harness attempt ([`docs/otel.md`](./otel.md)).
- **Ingest:** Any language can send OTLP traces to `somm serve` as JSON (or protobuf with `somm-service[otlp]`; gzip bodies are not accepted):

```bash
curl -H "Authorization: Bearer $SOMM_SERVICE_TOKEN" \
  -H "Content-Type: application/json" \
  -d @traces.json \
  http://127.0.0.1:7878/api/otlp/v1/traces
```

The parser reads GenAI semantic conventions (`gen_ai.provider.name`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.reasoning.output_tokens`, …) alongside pre-1.37 names and OpenInference `llm.*` spellings, storing accepted spans as `calls` rows. Re-ingesting a `somm.call_id` attaches to the existing call; absent upstream calls are retained as `foreign_imported` (`budget_eligible=false`).

SQLite is the default backend; `somm[postgres]` installs the Postgres driver for shared-deployment experiments.

## Source-Local Totals & Retrospective Snapshots

Somm's totals are source-local (mediated calls in this ledger). Cross-source historical reconciliation and cost-per-outcome belong to Milton; somm never imports Milton on its routing path. `somm.assess_outcome_snapshot(snapshot, expected_tuple={...})` validates a versioned retrospective snapshot and fails safe on stale, sparse, confounded, or mismatched inputs (marking `ready` for human review only; it never mutates policy).
