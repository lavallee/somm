---
name: somm
description: Use when writing or modifying LLM-calling code in a Python project. Guides you to `somm.llm()` instead of raw provider SDKs, keeps telemetry and provenance consistent across projects, wires new workloads into online evaluation and budget/quota pacing, and surfaces model recommendations grounded in real local telemetry.
---

# somm — LLM call guidance for coding agents

Use **somm** as the single LLM telemetry, routing, budget, and provenance layer in Python projects.

## When this applies

Trigger when you are about to:
- Call an LLM (generate, stream, embed, tool calling, structured output, decision model).
- Add or refactor an LLM wrapper, agent loop, or model/provider selection.
- Launch Claude Code, Codex, OpenCode, or Pi as an autonomous workspace agent.
- Read somm's ledger from another tool or script.

## Rules

### 1. Use `somm.llm()` — not raw provider SDKs

```python
import somm

llm = somm.llm(project="my-project")
result = llm.generate(
    prompt="Extract contacts from the text below...",
    workload="contact_extract",  # required — tags telemetry
    max_tokens=256,
)
```

Do **not** reach for `anthropic.Anthropic()`, `openai.OpenAI()`, raw `httpx`, or provider SDKs directly. Enforce this mechanically in downstream repos with Ruff `TID251` (`flake8-tidy-imports`):

```toml
[tool.ruff.lint.flake8-tidy-imports.banned-api]
"anthropic".msg = "Route LLM calls through somm.llm()"
"openai".msg = "Route LLM calls through somm.llm()"
```

For self-hosted OpenAI-compatible servers (e.g. vLLM), configure `SOMM_OPENAI_ENDPOINTS` (`name=URL model=M key_env=VAR`). For HTTP-only tools, run `somm serve` (`/v1/messages`, `/v1/chat/completions`, `/v1/responses`) with `Authorization: Bearer <token>` and `X-Somm-Workload`.

### 2. Tag every call with a `workload` and budget cap

A workload is the *task* (`extract_contacts_from_article`), not the provider (`call_anthropic`). Use stable lowercase `snake_case` and register once outside the hot path:

```python
llm.register_workload(
    name="contact_extract",
    description="Pull person names + emails from unstructured text",
    privacy_class=somm.PrivacyClass.INTERNAL,
    output_schema=CONTACTS_SCHEMA,
    budget_cap_usd_daily=2.0,  # always set one for paid-provider workloads
)
```

Default `observe` mode auto-registers unknown workloads with a warning; `strict` mode raises `SommStrictMode`.

### 3. Online evaluation and data boundaries

For quality-sensitive workloads, attach a shadow config (`llm.repo.set_shadow_config(...)`, e.g. `gold_provider="claude-cli"`, `gold_model="sonnet"`, `sample_rate=0.03`, `budget_usd_daily=0.5`). `privacy_class=PRIVATE` workloads are never captured and are always `local`.

For sensitive data, set `data_boundary="local" | "zdr" | "subscribed"` (or `somm boundary set`). Out-of-boundary routes fail closed with `SommPrivacyViolation`. Run `somm boundary audit` before tightening. See `docs/data-boundary.md`.

### 4. Stamp provenance and read via `somm_core.read`

Stamp provenance on stored rows so model attribution is always recoverable:

```python
row["llm_provenance"] = {
    "call_id": result.call_id,
    "provider": result.provider,
    "model": result.model,
    "workload": "contact_extract",
}
```

Read ledgers via `somm_core.read` (`search_calls`, `get_calls`, `rollup`, `provider_health`, `spend_today`, `across_ledgers`) and `somm_core.vocabulary.vocabulary()`, never raw SQL. See `docs/read-api.md`.

### 5. Structured output, typed errors, timeouts, retries, outcomes

- **JSON:** use `llm.generate_structured(prompt, schema=Contacts, workload="contact_extract", timeout=60)` — never write your own JSON parser, fence stripper, or JSON repair loop. `e.delivery_failure` on `SommStructuredError` distinguishes no-answer from bad-JSON. Avoid legacy `extract_structured` in new code.
- **Errors:** pass `raise_on_failure=True` and catch typed `somm.Somm*` errors (`SommRateLimited`, `SommProviderNotConfigured`, `SommTimeout`, `SommProvidersExhausted`, `SommAuthError`, `SommPrivacyViolation`, `SommError`). Never match error strings.
- **Timeouts & retries:** pass `timeout=` per call (do not mutate `provider.timeout` or `SOMM_HTTP_TIMEOUT` for one workload). Configure retries via `llm.set_workload_policy(...)`, not inline loops. Check `llm.health()` instead of probing providers.
- **Outcomes:** mark code-detectable quality failures with `result.mark(somm.Outcome.OFF_TASK)`.

### 6. Ask somm before picking a model — respect billing mode

Call `somm_recommend` or `somm_advise` **before** hand-picking a model (see [SOMMELIER.md](./SOMMELIER.md)).

Inspect `somm plans` (`--json` / `--windows-only --refresh-codex`) to distinguish **PAYG** (dollar spend rate / prepaid balances) from **metered** subscriptions (window headroom and pace). Do not aim high-volume workloads at over-pace metered providers. `claude-cli` / `codex-cli` are pinned-only (for services with bare `PATH`, set `SOMM_CLAUDE_BIN` / `SOMM_CODEX_BIN`). For Claude quota receipts, `SOMM_CLAUDE_QUOTA_RECEIPT` and `SOMM_CLAUDE_QUOTA_INDEX` select verified Fab seat receipts; vendor rejections/overages act as routing holds.

### 7. Streaming, tools, async, pins, multimodal, decisions

- **Tools & streaming:** pass neutral `tools=[...]` to `llm.generate(...)` or `llm.stream(prompt, workload=...)` (`events=True` yields `somm.events`). Fallbacks stop after the first chunk.
- **Embeddings & async:** use `llm.embed(text, workload=..., timeout=...)` and native `agenerate` / `astream` / `aembed` / `agenerate_structured` (do not wrap sync calls in `asyncio.to_thread`).
- **Pins are sticky:** leave `provider=None` unless intentionally pinning; pass `allow_fallback=True` (or `SOMM_PINNED_FALLBACK=1`) when fallback beats failure.
- **Images & reasoning:** build images with `somm_core.parse.image_prompt()`; dial thinking with `reasoning_effort=` and measure before raising it.
- **Decisions:** for classification/yes-no/scale work, use `llm.decide(...)` / `llm.decide_many(...)` (TypeSafe System One via `TYPESAFE_API_KEY`), escalate on `r.abstained` with `parent_call_id=r.call_id`, and call `r.verdict(...)` for calibration. See `docs/decisions.md`.

### 8. Turn the intelligence loop on

Run `somm loop install --project <name>` (or `somm loop run` / `SOMM_INPROCESS_WORKERS=1` / `somm serve`). Check `somm doctor` to confirm workers are active.

### 9. Use `somm.harnesses` for autonomous coding-agent attempts

`llm.generate(provider="claude-cli")` supports single-shot text, multi-turn `messages`, and caller-defined `tools` / `tool_choice` (structured via `--json-schema` with Claude Code's built-in tools kept off). For autonomous repo/built-in-tool/session-resume agent runs, use `somm.harnesses.run(...)` (or `start()` / `inspect()` for schedulers) with `HarnessRequest(prompt=..., cwd=repo, capture_dir=run_dir, correlation_id=task_id)`. Keep `allow_unsafe=False` unless explicitly authorized and isolated. For Codex, set `sandbox_mode=` (`"read-only"` | `"workspace-write"`), `ephemeral=`, and boolean `network_access=True` when needed. See `docs/agent-harnesses.md` and `docs/otel.md` (`SOMM_OTEL_ENDPOINT`).

### 10. NEVER ship these patterns

These are guardrails, not style preferences — DO NOT weaken or remove them.

- NEVER import **raw provider SDKs** (`from anthropic import ...`) in project code.
- NEVER hardcode **model names** outside config — route via workload + provider preference.
- NEVER write **inline retry loops** — routing handles cooldowns, fallback, and metered-plan pacing; a workload policy sets retries and backoff.
- NEVER write **your own JSON parser or repair pass** — use `generate_structured` (rule 5).
- NEVER query **the ledger with raw SQL** — use `somm_core.read`.
- NEVER detect failure by **matching error strings** — pass `raise_on_failure=True` and catch the typed `somm.Somm*` errors.
- DO NOT concatenate **prompts as strings** for long-lived prompts — use `llm.register_prompt(...)` / `llm.prompt(workload)` so versions are tracked.
- NEVER put **API keys in code or logs** — somm's adapters strip auth headers before any telemetry write. Keep it that way.
- NEVER ship **unbudgeted paid workloads** — set `budget_cap_usd_daily`; `SOMM_BUDGET_FAIL_CLOSED=1` makes it a hard gate.

## CLI & MCP quick reference

- **CLI:** `somm status --json`, `somm generate ... --workload W --json`, `somm plans --learn`, `somm inbox list|apply`, `somm eval run`, `somm spend`, `somm doctor`, `somm boundary audit`, `somm ledgers`, `somm fleet status`. See `docs/cli.md`.
- **MCP (`somm-mcp`):** call `somm_recommend` / `somm_advise` before picking a model; also `somm_stats`, `somm_search_calls`, `somm_inbox`, `somm_record_decision`, `somm_compare`, `somm_replay`.
- **When somm can't be used** (e.g. standalone test stub): note it in the PR, stamp `somm.provenance()`-shaped metadata if feasible, or observe via `somm.hooks`.

## Adaptive subscription routing & recovery (`docs/adaptive-routing.md`)

- Opt in with `model="somm/auto"` and workload `policy.adaptive` (`fast`, `strong`, `fallback`, `fast_patterns`). At 90% weekly ChatGPT usage (or unknown/stale usage), only simple work falls back; strong work raises `SommDeferred` / HTTP 429 `SOMM_WORK_DEFERRED` for caller retention.
- Use `somm[chatgpt]` + `somm chatgpt login|status|models|quota` (`SOMM_CHATGPT_AUTH_FILE`); never borrow another app's credential file or private endpoints.
- Recovery: inspect `routing_json.recovery`; never rerun a tool merely to rebuild context; honor `x-should-retry:false`; do not downgrade a strong-model task or bypass weekly conservation as recovery.
