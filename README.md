# somm

**The meter and the memory for your model calls.**

[![CI](https://github.com/lavallee/somm/actions/workflows/ci.yml/badge.svg)](https://github.com/lavallee/somm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

somm is a Python library that records every call your projects make to a
language model in a SQLite file on your own machine, and remembers which
model you chose for which job, so the next project starts from what the
last one learned.

- **The meter:** every call, failures included, writes one row to a
  per-project ledger: workload, provider, model, tokens, latency, cost and
  its basis, outcome, and how far the data travelled.
- **The memory:** a sample of real calls is graded against a stronger
  model, rules turn the grades into recommendations you apply or dismiss,
  and every model decision you record is kept machine-wide, where any
  project and your coding agent can find it. Pick once, remember
  everywhere.

Built for **one developer with a dozen projects and no ops budget**.
Self-hosted, no account, nothing sent to the somm project. The site
explains [the components](https://lavallee.github.io/somm/components.html),
[the terms](https://lavallee.github.io/somm/glossary.html), and
[why build this instead of adopting a gateway and a tracing product](https://lavallee.github.io/somm/why.html),
including what is not yet proven.

- **Works offline** with just `ollama` running locally — no phone-home, no cloud account, no hosted service.
- **One-line drop-in** for existing LLM wrappers (`somm.compat`) and an HTTP proxy (`somm serve`) for programs you cannot edit.
- **Eleven built-in providers** — eight APIs (`ollama`, OpenRouter, DeepSeek, Minimax, Anthropic, Gemini, OpenAI, Perplexity) and three subscription seats (`claude-cli`, `codex-cli`, `chatgpt`), plus any OpenAI-compatible endpoint.
- **Full call surface** — neutral tool calling, typed streaming, embeddings, multimodal capability routing, structured JSON (`generate_structured`), typed errors, and `decide()` for classification-shaped questions.
- **Coding-agent harnesses & MCP** — normalized one-attempt runner for Claude Code, Codex, OpenCode, and Pi, plus 14 stdio MCP tools (`somm-mcp`) and a coding-agent skill (`somm-skill`).

![somm demo](docs/demo.gif)

## Install

Requires Python 3.12+. The core library (`somm` + `somm-core`) depends only on `httpx`.

```bash
# Add to a Python project
uv add somm
# or: pip install somm

# + local web dashboard, HTTP proxy, and MCP server
uv add somm somm-service somm-mcp

# Standalone CLI or zero-install offline demo
uv tool install somm
uvx somm demo

# Optional shared-deployment Postgres driver / OpenTelemetry export
pip install "somm[postgres]" "somm[otel]"
```

Working from source ([uv](https://docs.astral.sh/uv/) workspace):

```bash
git clone https://github.com/lavallee/somm && cd somm
uv sync --all-packages
```

## 60-second quickstart

Verify the full ledger, routing, and fallback pipeline with **zero API keys and no Ollama**:

```bash
uvx somm demo              # 3 offline calls across 2 workloads (1 simulated 429 fallback)
uvx somm demo --keep-db    # keep the SQLite ledger and print an inspect query
uvx somm demo --json       # machine-readable rollup
```

Then wire it into Python:

```python
import somm

llm = somm.llm(project="my_app")
result = llm.generate(
    prompt="Reply with exactly: pong",
    workload="ping",
    raise_on_failure=True,
)
print(result.text, result.provider, result.call_id)
```

That call lands a row in `./.somm/calls.sqlite`. Inspect from the CLI:

```bash
somm status --project my_app --since 1 --json
somm generate "Reply with exactly: pong" --project my_app --workload ping --json
somm serve --project my_app   # → dashboard at http://localhost:7878
```

Or run the checked-in Python smoke script (`uv run python examples/offline_smoke.py`).

## Quickstart ladder

- **L0 — one call:** `somm.llm(project="my_app").generate(..., workload="ping")` creates `./.somm/calls.sqlite` and unlocks `somm status --json`.
- **L1 — named workloads:** register stable workload names (`somm workload add claim_extract`) — the unit for spend, failures, policies, and recommendations.
- **L2 — policies, boundaries & budgets:** set per-workload data boundaries (`somm boundary set`), retries/fallbacks (`set_workload_policy`), and `~/.somm/plans.toml` for PAYG budgets or metered coding-plan quotas.
- **L3 — online evaluation:** enable shadow eval on non-private workloads, run `somm loop run` (or `somm loop install` for a systemd user timer), and inspect `somm frontier` / `somm inbox`.
- **L4 — agent loop:** install `somm-mcp` and `somm-skill`, run `somm mcp install` and `somm skill install`, and use `somm_advise` / `somm_record_decision` / `somm_search_decisions` for cross-project model memory.

## Why somm

LLM-using Python projects accumulate multiple providers, inline retry/backoff loops, swallowed `UPSTREAM_ERROR` rows, unknown spend, and coding agents pitching models from training data rather than your real ledger. `somm` replaces all of those with one local substrate.

### How somm compares

| Tool | Sweet spot | Local ledger & ops footprint | Choose it instead when… |
| --- | --- | --- | --- |
| **somm** | Python apps across multiple projects needing telemetry, routing, boundaries, and online evals | Per-project SQLite + machine-wide decisions; core depends only on `httpx` | You want an embedded, self-hosted substrate with no gateway server or vendor account |
| **LiteLLM** | Multi-team LLM gateway with 100+ providers, virtual keys, and RBAC | Central proxy (typically Postgres/Redis for full features) | You need a shared multi-tenant HTTP proxy, org-level access control, or 100+ provider adapters |
| **`simonw/llm`** | Interactive CLI prompting, shell pipelines, and a broad plugin ecosystem | Local `logs.db` for CLI runs; not an app-level router/eval loop | You primarily prompt from the terminal, want its plugin ecosystem, or script quick shell pipes |
| **Raw Provider SDKs** | Direct access to one vendor's newest APIs with zero abstraction | None — bring your own logging, retries, and cost tracking | You use a single provider, need day-zero beta features, and don't need cross-provider telemetry |

### What's NOT here

somm is structured so the data and the code stay yours:

- **No `ee/` directory.** Every feature in this repo is MIT, forever.
- **No license keys, no vendor accounts, no beacon telemetry.** The somm project receives nothing about you.
- **No commercial dependency on the hot path.** The library's only third-party dependency is `httpx`; the service adds only `starlette` and `uvicorn`. Pricing intel comes from free, keyless sources (`models.dev` + OpenRouter + a bundled LiteLLM price snapshot).
- **No server between you and your data.** Everything lives in SQLite files (`chmod 0600`) you own.

## Core Capabilities

- **Drop-in grafting:** swap one import (`from somm.compat import GenericLLMCompat as FooLLM` or `openai_chat_completions`) to record existing call sites without rewriting them. See [`examples/`](./examples/).
- **Privacy & data boundaries:** prompt bodies are not stored unless opted in; every route has a tier (`local < zdr < subscribed < unvetted`) enforced before any request leaves the process; `privacy_class=PRIVATE` workloads stay local and are excluded from shadow eval. See [`docs/data-boundary.md`](./docs/data-boundary.md).
- **Loud on failure & strict pins:** every non-OK outcome records `calls.error_detail` and fires `on_error`. Naming `provider=` or `model=` pins the call — it never silently substitutes another model unless `allow_fallback=True` (or `SOMM_PINNED_FALLBACK=1`).
- **Structured JSON, typed errors, streaming, embeddings & async:** `generate_structured(schema=...)`, `SommError` hierarchy, `stream(..., events=True)`, `embed()`, native async (`agenerate`, `astream`, `aembed`), and the full provider capability matrix live in [`docs/api-guide.md`](./docs/api-guide.md).
- **Tool calling, multimodal & decisions:** neutral tool schemas ([`docs/tool-calling.md`](./docs/tool-calling.md)), capability-filtered image prompts ([`docs/multimodal.md`](./docs/multimodal.md)), and probabilistic `decide()` / `decide_many()` ([`docs/decisions.md`](./docs/decisions.md)).
- **Online evaluation & intelligence loop:** budget-capped shadow grading, CI eval gates (`somm eval run`), prompt optimization (`somm optimize`), and experiment campaigns (`somm campaign run`). See [`docs/intelligence-loop.md`](./docs/intelligence-loop.md).
- **Coding-agent harnesses & LangChain:** normalized one-attempt runner for Claude Code, Codex, OpenCode, and Pi ([`docs/agent-harnesses.md`](./docs/agent-harnesses.md)), plus `SommChatModel` in [`packages/somm-langchain`](./packages/somm-langchain).
- **Service, HTTP proxy, OTLP & plans:** `somm_core.read` API, `somm serve` dashboard and Anthropic/OpenAI-compatible proxy (`/v1/messages`, `/v1/chat/completions`, `/v1/responses`), OpenTelemetry export/ingest ([`docs/service-and-proxy.md`](./docs/service-and-proxy.md)), and PAYG vs metered plan pacing ([`docs/configuration.md`](./docs/configuration.md)).

## MCP & Coding Agents

`somm-mcp` exposes **14 stdio tools** (`somm_stats`, `somm_search_calls`, `somm_recommend`, `somm_inbox`, `somm_apply_recommendation`, `somm_dismiss_recommendation`, `somm_register_workload`, `somm_register_prompt`, `somm_compare`, `somm_replay`, `somm_eval_promote_call`, `somm_advise`, `somm_record_decision`, `somm_search_decisions`).

```bash
somm mcp install      # register the MCP server (Claude Code, Codex)
somm skill install    # link the somm skill so agents write somm-aware code
somm mcp status       # and `somm skill status`; `somm doctor` shows both
```

For Cursor, Windsurf, or manual MCP clients:

```json
{
  "command": "somm-mcp",
  "env": { "SOMM_PROJECT": "my_app" }
}
```

## CLI

```bash
somm demo [--keep-db] [--db-path P] [--json]       # zero-key offline replay into SQLite
somm status [--since N] [--global] [--json]        # rollup (per-project / cross-project)
somm generate <prompt> [--workload W] [--json]     # one call through somm; exit 1 on failure
somm compare <prompt> --models p/m,p/m [--json]    # side-by-side N-model comparison
somm frontier --workload NAME [--json]             # graded models for one workload
somm doctor [--global]                             # health: config, ledger, intel, loop, cooldowns, fleet
somm loop run|install|status|uninstall             # intelligence loop, one pass or systemd timer
somm inbox list|show|apply|dismiss                 # recommendations and their evidence
somm workload | prompt | eval | optimize | campaign
somm boundary routes|audit|set                     # data tiers per route; boundary per workload
somm plans [--catalog] [--learn]                   # metered-plan quota usage + pacing
somm ledgers | fleet status | mirror sync          # machine-wide ledgers and global mirror
somm mcp|skill install|uninstall|status            # connect coding agents
somm serve [--host H] [--port N]                   # web admin + read API + proxy + scheduler
```

`--project` goes before or after any subcommand (default `$SOMM_PROJECT`, then current directory). Exit codes: `0` success, `1` runtime failure or missing prerequisite, `2` bad usage or missing object; with `--json`, errors emit `{"ok": false, "error": {...}}` on stderr. See [`docs/cli.md`](./docs/cli.md).

## Architecture

```text
   library (sensor) ──► local store ◄── workers (brain): model-intel, shadow-eval, agent
       ▲                    ▲                  run by `somm loop run` / a timer / `somm serve`
       │                    │
       │                    └── service: web admin + read API + proxy + OTLP ingest
       │
       └── skill (onboarding) ─── MCP (interface for coding agents)
```

Six workspace packages: **`somm-core`** (schema, migrations, repository, read API), **`somm`** (`SommLLM`, providers, routing, harnesses, workers, CLI), **`somm-service`** (web admin, read API, proxy, OTLP ingest), **`somm-mcp`** (14 stdio MCP tools), **`somm-langchain`** (`SommChatModel`), and **`somm-skill`** (agent onboarding templates).

## Docs

- **Agent entry point:** [`llms.txt`](./llms.txt) · **Examples:** [`examples/`](./examples/) · **Sommelier skill:** [`SOMMELIER.md`](./packages/somm-skill/src/somm_skill/SOMMELIER.md)
- **Project:** [VISION.md](./VISION.md) · [ROADMAP.md](./ROADMAP.md) · [CHANGELOG.md](./CHANGELOG.md) · [RELEASING.md](./RELEASING.md)
- **Guides & Reference (`docs/`):**
  - [api-guide.md](./docs/api-guide.md): `generate_structured`, typed `SommError`s, timeouts/retries, capability matrix, streaming, async, hooks
  - [configuration.md](./docs/configuration.md): environment variables, PAYG vs metered `plans.toml`, key profiles, CLI seats, quota receipts
  - [service-and-proxy.md](./docs/service-and-proxy.md): `somm serve` HTTP read API, Anthropic/OpenAI proxy routes, OTLP ingest/export
  - [cli.md](./docs/cli.md): `--project`, `--json`, and the exit-code contract
  - [data-boundary.md](./docs/data-boundary.md): route tiers, per-workload boundaries, `boundary.toml`, and audit
  - [adaptive-routing.md](./docs/adaptive-routing.md): `somm/auto` and conserving a ChatGPT subscription
  - [tool-calling.md](./docs/tool-calling.md): neutral tool schema and per-provider adapters
  - [multimodal.md](./docs/multimodal.md): image prompts and capability-aware routing
  - [decisions.md](./docs/decisions.md): `decide`, `decide_many`, calibration, and economics
  - [agent-harnesses.md](./docs/agent-harnesses.md): one Claude Code, Codex, OpenCode, or Pi attempt, recorded
  - [intelligence-loop.md](./docs/intelligence-loop.md): workers, timers, and north-star metrics
  - [read-api.md](./docs/read-api.md): `somm_core.read`, `vocabulary()`, and column-stability contract
  - [ledgers.md](./docs/ledgers.md): `somm ledgers`, `somm fleet status`, `somm mirror sync`, retention
  - [spend-reservations.md](./docs/spend-reservations.md): concurrent spend reservation protocol
  - [workload-handlers.md](./docs/workload-handlers.md) & [the-climb.md](./docs/the-climb.md): non-LLM handlers and `somm climb`
  - [rented-gpus.md](./docs/rented-gpus.md): `somm gpu spend` and calling a model on a rented box
  - [otel.md](./docs/otel.md): OpenTelemetry export and ingest
  - [plugins.md](./docs/plugins.md): hook phases, reference plugins, and provider entry points
  - [BLUEPRINT.md](./docs/BLUEPRINT.md), [threat-model.md](./docs/threat-model.md), [intel-sources.md](./docs/intel-sources.md), [errors/](./docs/errors/), and [incidents/](./docs/incidents/)

## Contributing

```bash
uv sync --all-packages --all-extras --group dev
uv run pytest -q
```

Live-provider tests (Ollama) auto-skip when unavailable or contended. `tests/test_blocklist.py` guards against leaking internal names or personal paths.

## Credits

The bundled price list is generated from the [model price file](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json)
that BerriAI and the LiteLLM contributors keep up to date (MIT). It is data somm redistributes, not only an idea; see
[NOTICE.md](./NOTICE.md).

The leak guard in `tests/test_blocklist.py`, which builds its banned words at run time so the guard does not leak them, follows
[orchestra](https://github.com/Platform-Studio/orchestra) by Platform Studio (Apache-2.0).

## License & Status

[MIT](./LICENSE) · © 2026 Marc Lavallee and contributors.

**Pre-1.0 beta** (see [CHANGELOG.md](./CHANGELOG.md) for current releases and [ROADMAP.md](./ROADMAP.md) for open graduation tests). Published for real-world dogfooding; public API, MCP tools, service contracts, and migration semantics are not yet frozen.
