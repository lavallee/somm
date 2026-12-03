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

- 🟢 **Works offline** with just `ollama` running locally
- 🟢 **No phone-home**, no cloud account, no hosted service
- 🟢 **One-line drop-in** for codebases with an existing LLM wrapper, and
  an HTTP proxy for programs you cannot edit
- 🟢 **Eleven built-in providers** — eight APIs (ollama, OpenRouter,
  DeepSeek, Minimax, Anthropic, Gemini, OpenAI, Perplexity) and three
  subscription seats (`claude-cli`, `codex-cli`, `chatgpt`), plus any
  OpenAI-compatible server (`SOMM_OPENAI_BASE_URL`, or several by name in
  `SOMM_OPENAI_ENDPOINTS`); see the capability matrix below for what each
  one honors
- 🟢 **Tool calling** on every API provider — neutral schema in, native
  format out, `ToolCall`s back
- 🟢 **Streaming, embeddings, multimodal, decisions** — typed stream
  events, image prompts routed only to capable models, and `decide()` for
  classification-shaped questions
- 🟢 **Coding-agent harnesses** — one normalized attempt for Claude Code,
  Codex, OpenCode, and Pi, recorded in the same ledger as every API call
- 🟢 **Sommelier** — cross-project model memory: pick once, remember
  everywhere
- 🟢 **An intelligence loop you can actually run** — `somm loop run`, or
  `somm loop install` for a timer; no service required
- 🟢 **Loud on failure** — `calls.error_detail` + inline `on_error`
  callback so crashes don't hide
- 🟢 **MCP** (14 tools) for Claude Code / Cursor / Windsurf to query
  your real telemetry

## Install

```bash
# library only:
pip install somm

# + web admin + scheduled workers + MCP server:
pip install somm somm-service somm-mcp

# optional shared-deployment driver dependency:
pip install "somm[postgres]"
```

Requires Python 3.12+. The library (`somm` + `somm-core`) is all you
need to start; `somm-service` adds the web admin + background workers,
`somm-mcp` the MCP server, `somm-langchain` the LangChain adapter.

Working from source ([uv](https://docs.astral.sh/uv/) workspace):

```bash
git clone https://github.com/lavallee/somm && cd somm
uv sync --all-packages
```

## Two-minute hello world

```python
import somm

llm = somm.llm(project="my_app")
result = llm.generate(
    prompt="Reply with exactly: pong",
    workload="ping",
)
print(result.text)             # → "pong"
print(result.provider)         # → "ollama"
print(f"${result.cost_usd}")   # → compatibility number; inspect row provenance for meaning
```

That call just landed a row in `./.somm/calls.sqlite`. Inspect:

```bash
somm status --project my_app --since 1
somm status --project my_app --since 1 --json
somm generate "Reply with exactly: pong" --project my_app --workload ping --json
somm serve --project my_app   # → dashboard at localhost:7878
```

## Quickstart ladder

**L0 — one call.** `import somm`, create `somm.llm(project="my_app")`,
and call `.generate(..., workload="ping")`. This creates
`./.somm/calls.sqlite` and gives you `somm status --json` immediately.

**L1 — named workloads.** Register stable workload names with
`somm workload add claim_extract` or pass `workload="claim_extract"` from
code. Workload names are the unit for spend, failures, policies, and
recommendations.

**L2 — policies and budgets.** Add per-workload constraints with the
workload CLI and configure `~/.somm/plans.toml` for PAYG budgets or
metered coding-plan quotas. The router uses those limits before calling a
provider.

**L3 — online evaluation.** Enable sample capture and shadow eval on
non-private workloads, then run `somm loop run` (or `somm loop install` for a
timer). Graded
samples feed `somm frontier`, recommendations, and eval datasets. Each actual
gold and judge provider request is a first-class `calls` row linked by
`source_call_id` and `eval_result_id`; shadow budgets sum those rows directly.

**L4 — agent loop.** Install `somm-mcp` and `somm-skill`, run `somm mcp
install` and `somm skill install`, and use `somm_advise` / `somm_record_decision` / `somm_inbox` so model
choices and recommendations become cross-project memory.

## Why somm

LLM-using Python projects all grow along the same axes. You end up with:

- Multiple call sites across multiple providers
- Retries + fallbacks + backoff sprinkled inline
- Ad-hoc prompt management and silent drift when you edit a string
- Swallowed errors — "UPSTREAM_ERROR" rows with no body to triage from
- No idea what you spent, which model answered, or if quality regressed
- The frontier agent pitching you models from its training data, not
  your real workload

`somm` is the shared substrate that replaces every one of those.

### What's NOT here

The field moves quickly: in 2026 several LLM tools were acquired or archived
([why build this](https://lavallee.github.io/somm/why.html) has the dated
sources). somm is structured so the data and the code stay yours:

- **No `ee/` directory.** Every feature in this repo is MIT, forever.
- **No license keys, no feature flags tied to a vendor account.**
- **No beacon telemetry.** The somm project receives nothing about you.
- **No commercial dependency on the hot path.** The library's only
  third-party dependency is `httpx`. Model pricing intel comes from free,
  keyless, redistributable sources; anything gated lives behind an opt-in
  feature flag. The service adds only `starlette` and `uvicorn`; its proxy
  routes call somm's own client. The bundled price snapshot is derived from
  LiteLLM's public price file, fetched as data by a release script, not
  imported.
- **No server between you and your data.** Everything is SQLite files
  you own, queryable with plain SQL.

### Grafts into an existing project — change one import

```python
# Before:
from myproject.llm import FooLLM
# After:
from somm.compat import GenericLLMCompat as FooLLM
```

Existing call sites don't change. Telemetry, provider fallback, and cost
tracking land on every call. If your project uses the raw OpenAI SDK,
there's an [`openai_chat_completions`](./examples/openai_swap_in.py)
shim that mirrors `openai.OpenAI().chat.completions.create()`.

### Privacy-first by default

- Prompt bodies are **not** stored unless you opt in per workload.
- Every route has a data tier (`local` < `zdr` < `subscribed` < `unvetted`)
  and a workload can declare a **data boundary**: routes outside it are
  refused before any request leaves the process, on every path (router,
  pins, streams, proxy, MCP compare, shadow eval, harnesses).
  `somm boundary routes` lists every route's tier and why, `somm boundary
  audit` the loosest tier that served each workload, and `somm boundary set
  <workload> <tier>` sets one. See [`docs/data-boundary.md`](./docs/data-boundary.md).
- `privacy_class=PRIVATE` workloads are bounded to `local` routes, are never
  sample-captured, and are excluded from online eval by the worker and a SQL
  view (defense in depth).
- With no boundary set, every route stays admissible (the `unvetted` fleet
  default), so upgrading changes nothing until you set one.
- SQLite files are `chmod 0600`; parent dir `0700`. `somm doctor` warns
  on drift.
- Web admin binds `localhost` only by default.

### Loud on failure

Every non-OK outcome lands in `calls.error_detail` — a bounded (512
char) operator-friendly string: `{ExceptionClass}: msg | http_status=X | body=…`
parsed from `httpx.HTTPStatusError.response`. No more opaque
`UPSTREAM_ERROR` rows with nothing to triage from.

```python
# Default: one-line stderr warning on every non-OK outcome.
llm = somm.llm(project="my_app")

# Forward to logging / Slack / PagerDuty:
llm = somm.llm(
    project="my_app",
    on_error=lambda evt: logger.warning("llm fail: %s", evt["error_detail"]),
)

# Or silence entirely (noisy in CI/tests):
llm = somm.llm(project="my_app", on_error=lambda _: None)
```

### A pin is a pin

Name a `provider` and/or a `model` and somm serves the call with that, or
fails. It never quietly answers from something else — an answer attributed
to a model you did not choose is worse than no answer, and it silently
invalidates every evaluation, benchmark, comparison, and replay you run.

```python
r = llm.generate("summarize", workload="brief", model="qwen3:14b", provider="ollama")
# ollama down → r.outcome == UPSTREAM_ERROR, r.model == "qwen3:14b"
# the failure is recorded against the model you asked for, not a stand-in
```

Callers who would rather have an answer from *some* model than none — batch
workers that must not lose a whole run when one provider drops — opt in:

```python
r = llm.generate(..., allow_fallback=True)   # per call
```

or `SOMM_PINNED_FALLBACK=1` to make that the default process-wide. When no
provider is pinned, routing works as it always has, and an explicit `model=`
rides unchanged across every provider the chain tries. An unpinned call also
routes past a provider whose key is rejected: that provider is cooled and
reported through `on_fallback` (see
[`SOMM_PROVIDER_AUTH`](./docs/errors/SOMM_PROVIDER_AUTH.md)).

### JSON, failures and timeouts: the calls to use

**JSON.** There is one call for it:

```python
value, result = llm.generate_structured(
    "Extract the wine and vintage from: ...",
    schema=WineNote,        # Pydantic model, JSON Schema dict, or callable;
    workload="wine_extract",  # omit schema to use the workload's output_schema
    timeout=60,
)
value.vintage                                   # validated object
result.parsed                                   # the JSON as a dict/list
result.provider, result.model, result.call_id, result.cost_usd   # who served it
```

It puts the schema in the prompt and, where the adapter has a native
structured-output mode (the table below), in `response_format` too. Every
answer goes through the `extract_json` repair ladder (code fences, prose
around the JSON, quote and newline quirks). An answer that still fails to
parse or validate is marked `bad_json` on the ledger and retried with the
error fed back. With no schema at all it accepts any JSON object or array.
After the last retry it raises `somm.SommStructuredError`, which carries
`provider`, `model`, `call_id`, `last_raw` and `delivery_failure` (True
when the model never answered, so back off rather than loosen the schema).
`extract_structured()` still works and still returns its
`{"_somm_parse_err": True}` sentinel; new code should use
`generate_structured`.

**Failures.** Pass `raise_on_failure=True` to `generate()`/`agenerate()`
(recommended). A failed call is still recorded, then raised as a typed error
that carries `provider`, `model` and `call_id`:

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
| `somm.SommError` | the base of all of them |

The default stays `raise_on_failure=False`, so existing callers see no
change. A failed result says so plainly: `result.ok` is False and
`result.error` gives the reason. `somm.describe_error(e)` returns a JSON-safe
description with a `retryable` flag.

**What the provider said.** An error from a provider's HTTP answer also
carries the provider's own detail, the same way for every HTTP adapter, each
`None` when the provider did not say: `e.status_code` is the exact upstream
status (a 403 stays 403), `e.retry_after_s` the wait it asked for
(`Retry-After`, or its rate-limit reset headers on a 429),
`e.provider_code`, `e.provider_type` and `e.provider_param` the `code`,
`type` and `param` of its error object, and `e.provider_request_id` the id
its support will ask for. The provider's error message is never copied into
these fields, since it can echo your prompt. Exhausted credit
(`SommInsufficientCredit`, including any 402) still lets the router fall
through to another provider, but `describe_error` marks it not retryable:
retrying the same provider fails until it is topped up. See
[docs/errors/SOMM_ERROR.md](docs/errors/SOMM_ERROR.md).

**Timeouts.** `timeout=` (seconds) on `generate`, `stream`,
`generate_structured`, `extract_structured` and their async forms bounds that
one call at every provider adapter. It overrides `SOMM_HTTP_TIMEOUT`, which is
the default for every HTTP provider. Connecting gets at most 10 s of it;
reading the answer gets all of it. Each HTTP provider keeps its connections
open between calls; `provider.close()` releases them.

**Retries and fallback** belong to the workload, not to a loop around each
call. `llm.set_workload_policy("brief", {"retry": {"max": 3, "backoff_s": 2,
"deadline_s": 60}, "fallback": [{"provider": "minimax"}, {"provider":
"openrouter"}], "timeout_s": 120})` applies to every unpinned call on that
workload.

**Health.** `llm.health()` returns, per provider, whether it is configured,
whether it is cooled and until when, and its last delivery failure. It reads
state somm already keeps and makes no network call.

#### Leaving your wrapper behind

Hand-rolled JSON parsing and re-asking:

```python
# Before
r = llm.generate(prompt, workload="triage")
text = re.sub(r"^```(json)?|```$", "", r.text.strip())
try:
    data = json.loads(text[text.index("{"): text.rindex("}") + 1])
except ValueError:
    r = llm.generate(prompt + "\nReturn ONLY valid JSON.", workload="triage")
    data = json.loads(r.text)
# After
data, r = llm.generate_structured(prompt, schema=Triage, workload="triage")
```

Detecting a failed pinned call by inspecting the result or matching strings:

```python
# Before
r = llm.generate(prompt, provider="minimax", workload="brief")
if r.outcome != somm.Outcome.OK or not r.text:
    if "not configured" in (r.error_detail or "") or "429" in (r.error_detail or ""):
        ...
# After
try:
    r = llm.generate(prompt, provider="minimax", workload="brief", raise_on_failure=True)
except somm.SommRateLimited as e:
    retry_later(e.retry_after_s)
except somm.SommError as e:
    log.warning("llm failed: %s (call %s)", e, e.call_id)
```

Timeout overrides and retry loops:

```python
# Before: SOMM_HTTP_TIMEOUT=600 in a unit file, or provider.timeout = 600, plus
for delay in (2, 5, 15):
    r = llm.generate(prompt, workload="brief")
    if r.outcome == somm.Outcome.OK:
        break
    time.sleep(delay)
# After
llm.set_workload_policy("brief", {"retry": {"max": 3, "backoff_s": 5}})   # once
r = llm.generate(prompt, workload="brief", timeout=600, raise_on_failure=True)
```

### Tool calling — one neutral shape, every provider

```python
result = llm.generate(
    messages=[{"role": "user", "content": "What's the weather in Oslo?"}],
    tools=[{
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }],
    workload="agent_loop",
)
for call in result.tool_calls:
    print(call.name, call.arguments)   # → get_weather {'city': 'Oslo'}
print(result.stop_reason)              # → "tool_use"
```

Declare tools once in somm's neutral schema (`parameters` = JSON
Schema); per-provider adapters translate to and from native formats
(Anthropic `input_schema`, OpenAI `function`, Ollama `/api/chat`). Providers that can't honor a request
raise loudly instead of silently dropping it, and the router falls
through. Full design: [`docs/tool-calling.md`](./docs/tool-calling.md).

What each provider honors today — an honest matrix beats a slogan:

| Provider | Tools | Multi-turn `messages` | Native streaming | Embeddings | Structured output | Reasoning dial | Reports cost |
|---|---|---|---|---|---|---|---|
| `ollama` | yes | yes | yes | yes | `format` (schema or JSON) | `think` flag | n/a (local) |
| `openrouter` | yes | yes | SSE | — | `response_format` | `reasoning_effort` | yes (`usage.cost`) |
| `deepseek` | yes | yes | SSE | — | JSON mode (schema rides in the prompt) | `reasoning_effort` | — |
| `minimax` | yes | yes | SSE | — | `response_format` | `reasoning_effort` | — |
| `openai` and gateways | yes | yes | SSE | — | `response_format` | `reasoning_effort` | — |
| `gemini` (OpenAI-compat) | yes | yes | SSE | — | `response_format` | `reasoning_effort` | — |
| `anthropic` | yes | yes | SSE | — | `output_config.format` | `output_config.effort` | — |
| `perplexity` | yes | yes | SSE | — | — | — | — |
| `claude-cli` seat | — | — | one chunk | — | — | — | yes |
| `codex-cli` seat | — | — | one chunk | — | — | — | — |

A provider that cannot take a request shape raises `SommBadRequest` and the
router moves on; an OpenAI-compatible endpoint that rejects a structured
`response_format` steps down to JSON mode and remembers.

### Streaming and embeddings

```python
for chunk in llm.stream("Tell me a story", workload="narrate"):
    print(chunk, end="", flush=True)     # <think> blocks stripped

vec = llm.embed("the quick brown fox", workload="search_index", timeout=20.0)
print(vec.dim, vec.cost_usd)             # telemetry row lands like any call
```

Embedding timeout applies to provider HTTP I/O in both `embed` and `aembed`.
An Ollama context-length failure is recorded as
`result.error_kind == "SommInputTooLong"`. Callers can shorten or split input
under their own retrieval policy and record the resulting call separately.

A stream is the same call as `generate`: workload policy, pins, `somm/auto`,
capability and boundary admission, the budget gate, cooldowns and the route
record all apply, and it takes the same arguments (`messages=`, `tools=`,
`tool_choice=`, `response_format=`, `reasoning_effort=`, `timeout=`, …). An
attempt that fails before anything reached the caller falls through to the
next candidate exactly as `generate` does; text already yielded can't be taken
back, so a failure after the first chunk is recorded and raised. A pinned
stream is sticky. A stream cut off before the provider's completion marker is
a failure, not an `ok` row.

`events=True` yields typed events instead of strings: `StreamStart` (call id,
provider, model), then `TextDelta`, `ToolCallDelta` (index, id, name, argument
fragment) and `ReasoningDelta` as they arrive, and a final `StreamDone` whose
`result` is the recorded `SommResult`:

```python
from somm.events import StreamDone, TextDelta, ToolCallDelta

for ev in llm.stream("", messages=history, tools=tools, workload="agent", events=True):
    if isinstance(ev, TextDelta):
        print(ev.text, end="")
    elif isinstance(ev, StreamDone):
        print(ev.result.tokens_out, ev.usage)   # usage: "provider" or "estimate"
```

Token counts come from the provider's final usage report (OpenAI-compatible
endpoints are asked for one with `stream_options.include_usage`); when a
provider sends none they are estimated from the text, and the row's
`routing_json.stream.usage` says which.

### Async callers

`agenerate`, `agenerate_structured`, `aextract_structured`, `astream` and
`aembed` are native async versions with the same router, fallback, plan
governor, hooks, budgets and ledger; do not wrap the sync calls in
`asyncio.to_thread`. `aembed()` shares the embedding path, which supports
Ollama only, so a chain whose first configured provider is not Ollama raises
rather than being silently replaced.

### Multimodal prompts, capability-aware routing

```python
import somm
from somm_core.parse import image_prompt

llm = somm.llm(project="my_app")
blocks = image_prompt(
    text="What's in this photo?",
    image_bytes=open("shot.png", "rb").read(),
)
result = llm.generate(
    prompt=blocks,
    workload="photo_describe",
    # capabilities auto-inferred → router skips text-only models
)
```

Router filters `model_intel.capabilities_json` before any network call.
Unknown models fall through as capable. `SommNoCapableProvider`
surfaces upfront if no provider in the chain can serve the request —
with the list of (provider, model, reason) triples it skipped. More:
[`docs/multimodal.md`](./docs/multimodal.md).

### Decisions — a label and a probability, not text

When the answer is yes/no, one of a fixed set of labels, or a level on a
scale, ask a decision model instead of prompting an LLM and parsing its text:

```python
r = llm.decide(ticket, ask="Which team owns this?", labels=["billing", "auth", "other"],
               workload="ticket_route", min_p=0.8)
r.label, r.p, r.abstained          # abstained: no label reached min_p; escalate yourself
r.verdict("auth")                  # the right answer, once known; feeds calibration

out = llm.decide_many(ticket, questions={      # several questions, one request, one row
    "billing": {"ask": "Is this about billing?"},
    "urgency": {"ask": "How urgent?", "scale": ["Can wait", "This week", "Today"]},
}, workload="ticket_triage")
```

Each request is one ledger row (`kind = 'decide'`) that passes the data
boundary and budget gates and is priced like any call.
`somm_core.read.decision_calibration` reports how well the probabilities
match your verdicts, `somm.decide.grade_decisions` has an LLM answer the same
questions for comparison, and `somm_core.read.decision_economics` puts the two
side by side in cost per 1,000 inputs. The one provider is TypeSafe System One
(`TYPESAFE_API_KEY`); the adapter is built from its documentation and has not
been verified against the live API. See [`docs/decisions.md`](./docs/decisions.md).

### Sommelier — cross-project model memory

Ask the sommelier in your MCP-capable agent: _"Best free vision models
on openrouter right now?"_ Get a ranked list from `model_intel` with
capability + price reasoning. Pick one. Next week in a different
project, ask the same thing — somm remembers what you picked and why,
across every project on your machine. Decisions are the one signal
that always crosses project boundaries.

Three MCP tools (`somm_advise`, `somm_record_decision`,
`somm_search_decisions`) wrap the recall → advise → record loop. When a
choice follows a prior decision, the agent passes that decision's id as
`recalled_from`; that is the recall `somm doctor` counts toward the
north-star number. See
[`SOMMELIER.md`](./packages/somm-skill/src/somm_skill/SOMMELIER.md).

### Online evaluation — builds its own eval dataset

Opt a workload in and a background worker samples N% of production
calls, re-runs them through a gold-standard model of your choice, and
grades both with structural + text-similarity scorers — the pattern
hosted platforms call "online evaluation," running locally at zero
platform cost. Without a declared output schema the score measures
similarity to the gold answer, not correctness. The resulting data feeds
the agent worker, which emits recommendations with their evidence. An
illustration of the shape (the numbers are invented, not from a ledger):

> **`switch_model`** — claim_extract currently on minimax/MiniMax-M3
> (score 0.4, 500ms). Shadow evals show ollama/gemma3:27b scoring 0.85
> at 100ms — +45% quality, -80% latency, same cost. Try it?

Budget-capped per workload. Skipped entirely on private workloads. A
`switch_model` needs 20 grades per model within 30 days and a 95% interval
that excludes zero, and an open recommendation expires after 30 days. The
workers run with `somm loop run` (one pass) or `somm loop install` (a
systemd user timer); see [`docs/intelligence-loop.md`](./docs/intelligence-loop.md).

Production samples can also become durable CI fixtures. Promote a captured
call or import reviewed JSONL prompt/reference pairs into a dataset, run it
synchronously as a gate, ask somm to propose a new prompt from failing graded
calls, then run an experiment campaign that logs keep/revert decisions without
mutating production:

```bash
somm eval promote-call <call_id> --dataset golden
somm eval import --workload claim_extract --dataset golden --file reviewed.jsonl
somm eval run --workload claim_extract --dataset golden --threshold 0.85
somm optimize --workload claim_extract --from production --label proposed
somm campaign run --workload claim_extract --dataset golden --max-rounds 5 \
  --token-budget 50000 --plateau-window 2 --log campaign.jsonl
```

Each imported JSONL row contains `prompt_body`, `expected_response_body`, and
optional `metadata`. Add `--judge-config rubric.json` to `somm eval run` for a
binary-rubric model panel. The config declares `criteria`, an explicit
`panel` of `{provider, model, max_tokens}` objects, and `min_judges`. Candidate
and judge providers are pinned with no fallback; judge calls become first-class
linked call rows and the aggregate rubric result is stored in the eval receipt.
Pass `--implementation "$(git rev-parse HEAD)"` when a downstream evidence
system needs to bind the run to the exact code under evaluation.

### LangChain / agent frameworks

`somm-langchain` ships `SommChatModel(BaseChatModel)` so LangChain,
LangGraph, and `deepagents` apps get telemetry, routing, and model
memory without changing agent-framework call sites — including
`bind_tools()`. See [`packages/somm-langchain`](./packages/somm-langchain).

### Autonomous coding-agent harnesses

Somm also provides a neutral one-attempt execution API for Claude Code,
Codex, OpenCode, and Pi. It normalizes invocation, streamed native events,
session/resume IDs, final text, usage, and termination reasons without taking
over a task runner's queue or retry policy:

```python
from somm import harnesses
from somm.harnesses import HarnessRequest

result = harnesses.run("codex", HarnessRequest(
    prompt="Fix the failing tests",
    cwd="~/src/my-project",
    capture_dir="./runs/task-42",
    correlation_id="task-42",
), timeout=1800)
print(result.outcome, result.final_text)
```

Use `harnesses.start()` plus `harnesses.inspect()` when a scheduler needs to
own watchdogs and cancellation. The result carries the served model, the
harness version, the cost the CLI reported, duration, turns, and a
`retry_after_s` when a seat limit said when it lifts; `record=True` (or
`harnesses.record_attempt()`) writes the attempt into the ledger as a
`calls` row beside every API call. Permission bypass is explicit and off by
default. See [`docs/agent-harnesses.md`](./docs/agent-harnesses.md).

### Extension hooks

External tools can observe somm without somm knowing about them:
register a **correlation-id provider** (stamps your request/trace/job id
on every `calls` row) and/or **call observers** (an event dict after
every call) — explicitly via `somm.hooks`, or automatically through the
`somm.hooks` entry-point group. Hook failures never break the call path.

Task and project runners can stamp one call without process-global setup:

```python
result = llm.generate(
    prompt=task_prompt,
    workload="delegated_task",
    correlation_id=task_id,
)
```

When a runner crosses a process or service boundary, catch `SommError` and
serialize `somm.describe_error(error)`. The returned, versioned dictionary uses
canonical `SOMM_*` codes plus retry metadata, so callers never need to parse
tracebacks or provider-specific messages.

### MCP — talk to your telemetry from the agent's side

`somm-mcp` ships **14 stdio tools** any MCP-capable agent can call:

| tool | what it does |
|---|---|
| `somm_stats` | rollup by workload × provider × model |
| `somm_search_calls` | filter calls by workload / provider / model / outcome |
| `somm_recommend` | open recs + shadow-ranked models per workload |
| `somm_inbox` | list open/applied/dismissed recommendations |
| `somm_apply_recommendation` | apply a recommendation and record a decision |
| `somm_dismiss_recommendation` | dismiss a recommendation |
| `somm_register_workload` | commit a workload with privacy class, data boundary + required capabilities |
| `somm_register_prompt` | commit prompt versions (minor/major/explicit) |
| `somm_compare` | run a prompt through N models side-by-side |
| `somm_replay` | replay a stored call against a different model |
| `somm_eval_promote_call` | copy a sampled call into a durable eval dataset |
| `somm_advise` | rank candidates from `model_intel` against free-form constraints |
| `somm_record_decision` | persist the outcome of a sommelier conversation (cross-project) |
| `somm_search_decisions` | recall prior decisions — globally by default |

#### Connect your coding agent

```bash
somm mcp install      # register the MCP server (Claude Code, Codex)
somm skill install    # link the somm skill so agents write somm-aware code
somm mcp status       # and `somm skill status`; `somm doctor` shows both too
```

Each takes `--harness claude|codex` (default: every one found on PATH),
`--print` to show what would run without changing anything, and
`uninstall` reverses it. `mcp install` hands off to `claude mcp add` /
`codex mcp add` (`--scope project` for Claude's `.mcp.json`), using the
absolute path of the current Python so the harness can launch it; if the
harness CLI is missing it prints the snippet to paste. `skill install`
symlinks the installed `somm-skill` package into `~/.claude/skills/somm` and
`~/.agents/skills/somm` (Codex), so upgrading the package updates the skill;
`status` reports a link that has gone stale. Needs `somm-mcp` / `somm-skill`
installed in the same environment. For Cursor, Windsurf and others, paste:

```json
{
  "command": "somm-mcp",
  "env": { "SOMM_PROJECT": "my_app" }
}
```

## CLI

```bash
somm status [--since N] [--global] [--json]        # rollup (per-project / cross-project)
somm generate <prompt> [--workload W] [--image P] [--json]   # one call through somm; exit 1 on failure
somm compare <prompt> --models p/m,p/m [--json]    # side-by-side N-model comparison
somm frontier --workload NAME [--json]             # graded models for one workload
somm tail | spend | cache-advice | bench           # live calls, today's spend vs caps, cache reuse, probes
somm doctor [--global] [--max-exhausted-rate F]    # health: config, ledger, intel, loop, cooldowns, fleet
somm loop run|install|status|uninstall             # the intelligence loop, one pass or a timer
somm inbox list|show|apply|dismiss                 # recommendations and their evidence
somm workload add|list|show|set-constraints        # register and inspect workloads
somm prompt list|show|register|fork|diff|label|…   # immutable prompt versions + mutable labels
somm eval promote-call|import|run; somm optimize; somm campaign run   # datasets, gates, experiments
somm boundary routes|audit|set                     # data tiers per route; boundary per workload
somm plans [--catalog] [--learn]                   # metered-plan quota usage + pacing (fleet-wide)
somm ledgers [--scan DIR] [forget|adopt]           # every ledger on this machine and the mirror gap
somm fleet status                                  # one line per registered project, problems first
somm mirror sync [--project X] [--dry-run]         # copy call rows the mirror lacks
somm climb [--workload W]                          # what a workload answers before any model (receipts)
somm gpu spend [--since N]                         # rented-GPU spend from gipper receipts (read-only)
somm mcp|skill install|uninstall|status            # connect coding agents
somm alias | backfill-costs | drain-spool | prune  # model identities, cost backfill, spool replay, retention
somm serve [--host H] [--port N]                   # web admin + read API + proxy + scheduler
```

`--project` goes before or after any subcommand (default `$SOMM_PROJECT`, then
this directory's project). Exit codes: `0` success, `1` the command ran and
failed (or a prerequisite is missing), `2` bad usage or a named thing that does
not exist; with `--json`, failures print `{"ok": false, "error": {...}}` on
stderr. [`docs/cli.md`](./docs/cli.md) has the full contract and which
commands take `--json`; [`docs/ledgers.md`](./docs/ledgers.md) covers
`ledgers`, `fleet` and `mirror`.

## Reading the ledger and the service

**From Python**, read through `somm_core.read` instead of writing SQL against
the ledger: `search_calls`, `get_calls`, `rollup`, `provider_health`,
`spend_today`, `fleet_summary`, `north_star`, `schema_status`,
`across_ledgers` (any read over every registered ledger) and the decision
reads. Result fields are only ever added, and a read on an older ledger returns
`None` for a column it predates. `somm_core.vocabulary.vocabulary()` returns
the outcome, tier, route-source, cost-source and meter-unit sets with a version
stamp, so a downstream mapping can be checked at start-up. See
[`docs/read-api.md`](./docs/read-api.md), which has a "replace this SQL with
that call" table.

**Over HTTP**, `somm serve` (from `somm-service`) exposes JSON read
endpoints. They require `Authorization: Bearer <token>` (`SOMM_SERVICE_TOKEN`,
else `.somm/service_token`, created on first start); the bundled dashboard may instead use
a same-origin header from a loopback connection, never through a forwarding
proxy. Set `SOMM_SERVICE_PUBLIC_READ=1` only for deployments that deliberately
expose read-only telemetry.

```text
GET /api/status
GET /api/stats?window=7
GET /api/calls?window=7&q=gemma&limit=100
GET /api/sessions?window=7
GET /api/version
GET /api/recommendations
GET /api/spend/today
```

`/api/stats`, `somm status --json`, and MCP `somm_stats` include serving
rollups by workload/provider/model: latency and TTFT p50/p95/p99, TPOT,
observed request throughput, input/output/total token throughput,
prompt-cache read/write tokens, cache-read ratio, and goodput against
`max_p95_latency_ms`, `max_p95_ttft_ms`, and `max_tpot_ms` when workload SLOs
are set.

`somm cache-advice` turns cache-read ratios into a small worklist for repeated
prefix workloads. `somm bench latency` and `somm bench throughput` run normal
instrumented calls and summarize latency, TTFT, TPOT, and token throughput.

The service also exposes authenticated provider-compatible proxy routes for
clients that need an HTTP base URL:

```text
POST /v1/messages            # Anthropic Messages, stream:true supported
POST /v1/chat/completions    # OpenAI Chat Completions, stream:true supported
POST /v1/responses           # OpenAI Responses, common subset
```

Each route translates the request into one `SommLLM.generate(messages=...)`
call and translates the answer back, so a proxied call is routed, pinned,
cooled, boundary-checked, budget-gated, priced and recorded exactly like a
library call. The model string picks the route: `somm/auto` uses the
workload's adaptive policy, `provider/model` pins a somm provider
(`openrouter/openai/gpt-4o-mini`), and a bare model pins the route's default
provider (`anthropic` for `/v1/messages`, `openai` for the OpenAI routes). Only
providers somm has configured are reachable.

Use `X-Somm-Workload` to bind calls to a pre-registered workload and
`X-Somm-Project` when a service instance needs to write under a project other
than its default. Streams are forwarded as they arrive, in the wire's own
event format (text, tool calls, usage at the end; signed thinking on
`/v1/messages`). A failure before the first answer event is a normal error
response; one after it is the wire's in-stream error event. Input tokens are
known when the stream ends, so `/v1/messages` reports them on `message_delta`. Routine fields the client cannot apply yet (`stop`/`stop_sequences`,
`top_p`, `top_k`, `parallel_tool_calls`, `truncation`, non-adaptive `thinking`)
are accepted, not applied, and listed in an `x-somm-ignored` response header. A
field that would change what comes back in kind (`n` > 1, logprobs, server tools,
`previous_response_id`, reasoning input items) is refused with a 400 naming it.

**OpenTelemetry, both ways.** With `somm[otel]` installed and
`SOMM_OTEL_ENDPOINT` set, somm exports a GenAI-convention span per call and an
`invoke_agent` span per recorded harness attempt
([`docs/otel.md`](./docs/otel.md)). In the other direction, apps in any
language can send OTLP traces to the service, as JSON, or as protobuf once the
`somm-service[otlp]` extra is installed (gzip-encoded bodies are not accepted):

```bash
curl -H "Authorization: Bearer $SOMM_SERVICE_TOKEN" \
  -H "Content-Type: application/json" \
  -d @traces.json \
  http://127.0.0.1:7878/api/otlp/v1/traces
```

The OTLP parser reads the current GenAI semantic conventions
(`gen_ai.provider.name`, `gen_ai.usage.cache_read.input_tokens`,
`gen_ai.usage.reasoning.output_tokens`, …) beside the pre-1.37 names and
OpenInference's `llm.*` spellings, and stores accepted spans as ordinary
`calls` rows. Ingest rejects oversized
JSON bodies and over-cap span batches before writing rows. SQLite remains
the default backend; the `somm[postgres]` extra installs the Postgres
driver dependency for shared-deployment experiments.

Somm-native spans carry `somm.call_id`. Re-ingesting one into the same ledger
attaches to the existing call instead of creating another cost observation.
An absent upstream call is retained under that id as `foreign_imported` and
`budget_eligible=false`, so it remains visible evidence without entering
native budgets, plan pacing, frontiers, or recommendations.

Somm's totals are deliberately source-local: they describe mediated calls in
this ledger, not every agent or provider account on the machine. Cross-source
historical reconciliation and cost-per-outcome belong to Milton. Somm remains
independently usable and never imports Milton on its routing path.

`somm.assess_outcome_snapshot(snapshot, expected_tuple={...})` validates a
versioned Milton `(implementation, profile, served model, harness)` snapshot
as retrospective evidence. It fails safe on unavailable, stale, sparse,
confounded, invalid or mismatched input, and even a `ready` result only marks
it eligible for review: it never changes policy.

With `somm-service` installed:

```bash
somm-serve admin refresh-intel [--hf]   # refresh model pricing + context windows
somm-serve admin list-intel             # inspect the cache
somm-serve admin run-agent              # one-shot analysis pass
somm-serve admin run-shadow             # one-shot online-eval grading pass
```

### PAYG vs metered plans — cost is not always dollars

Not every provider bills the same way. API keys are usually **PAYG**:
`cost_usd` is normally Somm's token-times-price estimate of marginal spend,
not a provider invoice. Coding plans and CLI seats are **metered**: marginal
dollars are ~0 inside a recurring quota, `cost_usd` is notional list-price,
and the scarce resource is **window headroom**. Calls also record
`cost_basis`, `cost_kind`, `cost_accuracy`, `cost_source`, and
`pricing_version`, so downstream accounting can keep reported, computed,
marginal, and notional values distinct.

Local Ollama calls are `included` and `local-included-unpriced`. Their numeric
`cost_usd == 0` compatibility value means “no metered provider charge,” not
zero electricity, hardware, or opportunity cost; downstream economic
accounting should treat the dollar amount as unavailable until a local rate
model is supplied.

When somm has no price for the (provider, model), as with a self-hosted
endpoint, an unlisted model, or a seat with no reported cost, the call records
`cost_usd = 0.0` with `cost_basis="unknown"` and
`cost_source="unknown:no-price"`. That source is the only way to tell an
unknown price from a free one (`somm_core.cost.cost_is_known`); somm's own
averages and comparisons leave those calls out rather than count them as free.
Daily budget caps sum known costs only, so calls with an unknown price do not
count toward a cap; `somm doctor` reports how many there were in the last 30
days, by provider. Once a price exists,
`somm backfill-costs` fills them in. Prompt-cache reads and writes are priced
at the model's cache rates where the bundled snapshot or models.dev publishes
them, and at the full input rate where it does not.

Declare plan shape machine-wide — a plan's quota is shared by every project on
the same account — in `~/.somm/plans.toml`:

```toml
[minimax]
mode = "metered"
plan = "coding-pro"
soft_target_pct = 80    # deprioritize beyond this pace
enforce = false         # true: hard-skip the provider when a limit is exhausted

[[minimax.limits]]
window = "month"        # calendar month (anchor_day = billing reset day)…
anchor_day = 12
quota = 40.0
unit = "usd_equiv"      # requests | tokens_in | tokens_out | tokens_total | usd_equiv

[[minimax.limits]]
window = "5h"           # …and/or rolling windows
quota = 500
unit = "requests"

[gemini]
mode = "payg"
```

PAYG providers can carry limits too — there they're **self-imposed
budgets** (a max spend over a window, LiteLLM-style), paced with the
same math but in real dollars.

`somm plans` then shows every limit's usage in its current window across all
your projects, with pace and a projection to the reset, PAYG burn rates, a value
multiple for metered plans, and a warning when your own telemetry contradicts a
declared limit. The router tries a provider that is ahead of pace only after
the others, and skips an exhausted limit when `enforce = true`; `somm_advise`
notes plan headroom when it ranks a metered model.

You don't have to transcribe vendor limits by hand: somm ships a
curated **plan catalog** (`somm plans --catalog` lists it, with source
URLs and last-verified dates). Reference an entry and inherit its
limits — your own `[[limits]]` always win:

```toml
[minimax]
mode = "metered"
catalog = "coding-pro"   # limits inherited from the bundled catalog
```

Plan limits are marketing copy, not an API, so every catalog entry is
dated; `somm plans` warns when one you rely on hasn't been re-verified
in 90 days. And because vendors increasingly publish *no* numbers at
all, `somm plans` also reports **observed ceilings**: at each quota-429
in your own telemetry, the trailing-window usage ≈ the real limit —
your fleet measures what the vendor won't say.

Providers you don't declare default sensibly: ollama → free,
`claude-cli`/`codex-cli` → metered, API providers → PAYG.

## Configuration

Everything works offline with just ollama running. Every commercial
provider is opt-in via its own env var.

<details>
<summary>Env var reference</summary>

| Variable | Default | Meaning |
|---|---|---|
| `SOMM_PROJECT` | `default` | project name tagged on every call |
| `SOMM_MODE` | `observe` | `observe` (auto-registers workloads) or `strict` |
| `SOMM_PROVIDER_ORDER` | minimax, openrouter, deepseek, anthropic, gemini, openai, perplexity, ollama (those with keys) | comma-sep chain override (e.g. `openrouter,minimax,ollama`); exclusive when set |
| `SOMM_PINNED_FALLBACK` | `0` | `1` lets a failed `provider=`/`model=` pin be rescued by the router chain |
| `SOMM_OLLAMA_URL` | `http://localhost:11434` | local ollama endpoint |
| `SOMM_OLLAMA_MODEL` | `qwen3:8b` | explicit/local-fallback ollama model |
| `SOMM_OLLAMA_THINK` | `0` | `1` sets `"think": true` on ollama requests (reasoning models) |
| `SOMM_OLLAMA_KEEP_ALIVE` | `30m` | pinned residency window; `0` opts out |
| `OPENROUTER_API_KEY` | — | enables OpenRouter |
| `SOMM_OPENROUTER_ROSTER` | built-in free roster | comma-sep model ids |
| `DEEPSEEK_API_KEY` | — | enables DeepSeek |
| `SOMM_DEEPSEEK_MODEL` | `deepseek-flash` | |
| `MINIMAX_API_KEY` | — | enables Minimax |
| `SOMM_MINIMAX_MODEL` | `MiniMax-M3` | first configured default route |
| `ANTHROPIC_API_KEY` | — | enables Anthropic |
| `SOMM_ANTHROPIC_MODEL` | `claude-haiku-5-5` | |
| `SOMM_ANTHROPIC_AUTO_CACHE` | `1` | top-level `cache_control` on every Anthropic request (automatic prompt caching); `0` to opt out |
| `GEMINI_API_KEY` | — | enables Gemini (via OpenAI-compat endpoint) |
| `SOMM_GEMINI_MODEL` | `gemini-3.8-flash` | |
| `OPENAI_API_KEY` | — | enables OpenAI |
| `SOMM_OPENAI_MODEL` | `gpt-6-luna` | |
| `SOMM_OPENAI_BASE_URL` | `https://api.openai.com/v1` | for OpenAI-compatible gateways |
| `SOMM_OPENAI_ENDPOINTS` | — | extra named OpenAI-compatible endpoints, comma-separated: `name=URL [model=M] [key_env=VAR]`; reachable by pin, in the chain only via `SOMM_PROVIDER_ORDER` ([rented GPUs](docs/rented-gpus.md#calling-a-model-served-on-a-rented-box)) |
| `PERPLEXITY_API_KEY` | — | enables Perplexity (meant to be pinned for grounded answers; with a key set it also joins the default chain, after OpenAI) |
| `SOMM_PERPLEXITY_MODEL` | `sonar` | |
| `SOMM_HTTP_TIMEOUT` | `180` | seconds, every HTTP provider; `timeout=` overrides it per call |
| `SOMM_BUDGET_FAIL_CLOSED` | `0` | `1` blocks calls once a workload's daily cap is reached |
| `SOMM_BUDGET_DEFAULT_CAP_USD_DAILY` | — | daily cap for workloads without an explicit one (fail-closed mode) |
| `SOMM_INPROCESS_WORKERS` | `0` | `1` runs the intelligence-loop scheduler inside a long-lived process; short-lived ones use `somm loop install` |
| `SOMM_WAIT_ON_EXHAUSTED` | — | default seconds to wait when every routed provider is cooling, instead of failing fast |
| `SOMM_CLAUDE_CLI_MODEL` / `SOMM_CLAUDE_CLI_ARGS` | `claude-haiku-5-5` / — | seat model and extra flags (shell-split) for the `claude-cli` provider |
| `SOMM_CLAUDE_BIN` / `SOMM_CODEX_BIN` | — | explicit path to the `claude` / `codex` binary; otherwise PATH, then `~/.local/bin`, `~/.npm-global/bin`, `~/.volta/bin`, `/usr/local/bin`, `/opt/homebrew/bin` |
| `TYPESAFE_API_KEY` | — | enables `decide()` / `decide_many()` |
| `SOMM_DATA_BOUNDARY` | — | the project's default data boundary (`local`, `zdr`, `subscribed`, `unvetted`) |
| `SOMM_BOUNDARY_PATH` | `~/.somm/boundary.toml` | your route-tier overrides and boundaries |
| `SOMM_PLANS_PATH` | `~/.somm/plans.toml` | billing-plan declarations |
| `SOMM_REGISTRY_PATH` | `~/.somm/registry.json` | fleet registry of project ledgers (`SOMM_REGISTRY_ALLOW_TMP=1` lets tests register under a temp dir) |
| `SOMM_DB_DIR` | `./.somm` | where this project's ledger lives |
| `SOMM_SERVICE_TOKEN` | `.somm/service_token` | bearer token for the service; set it to inject a secret |
| `SOMM_SERVICE_PUBLIC_READ` | `0` | `1` exposes the read API without a token (deliberate deployments only) |
| `SOMM_SERVICE_PROXY_MAX_BODY_BYTES` | `1048576` | proxy request body cap |
| `SOMM_SERVICE_OTLP_MAX_BODY_BYTES` / `_MAX_SPANS` / `_MAX_ATTR_CHARS` | `1048576` / `1000` / `2048` | OTLP ingest caps |
| `SOMM_MCP_COMPARE_MAX_MODELS` / `_MAX_TOKENS` | `5` / `1024` | `somm_compare` ceilings (`_ALLOW_EXPENSIVE_*` variants: `10` / `4096` when the caller opts in) |
| `SOMM_CROSS_PROJECT` | `1` | mirrors calls and workloads to `~/.somm/global.sqlite` (local only); `0` turns it off. Decisions are always mirrored |
| `SOMM_GLOBAL_PATH` | `~/.somm/global.sqlite` | mirror file location |
| `SOMM_KEY_PROFILE` | — | named key profile; see below |
| `SOMM_ENABLE_HF_INTEL` | `0` | `1` enables the opt-in HuggingFace intel worker |
| `SOMM_OTEL_ENDPOINT` | — | OTLP HTTP traces endpoint; turns on span export (needs `somm[otel]`) |
| `SOMM_CLIMB_RECEIPTS` / `SOMM_GIPPER_RECEIPTS` | — / `~/.local/share/gipper/receipts` | receipts for `somm climb` / `somm gpu spend` |
| `SOMM_CHATGPT_AUTH_FILE` | `~/.config/somm/chatgpt.json` | somm's own ChatGPT OAuth file ([adaptive routing](docs/adaptive-routing.md)) |

**Ollama residency and timings.** Set exact model IDs in
`[tool.somm.ollama_keep_alive_by_model]` when chat and embedding workloads
need different residency windows. Models absent from the table use
`SOMM_OLLAMA_KEEP_ALIVE`. An empty window delegates to the server and
`"0"` requests unload after the call. Residency belongs to the shared
Ollama runner, so a later request from another client can update its expiry.
Ollama's returned phase timings, when available, appear in each ledger row
under `routing_json.ollama_timing_ns` with the native nanosecond values.

**Claude account scope.** For an explicit `SOMM_CLAUDE_QUOTA_RECEIPT`, a
Fab launch receipt can prove that its quota observation belongs to the
current login. Set `SOMM_CLAUDE_ACCOUNT_SCOPE_KEY` in the trusted launcher
and quota reader with the same secret of at least 32 bytes. The receipt
stores a keyed coordinate only. The proof uses read-only auth status and
applies to first-party Claude subscriptions without credential overrides.
An unbound or mismatched receipt remains diagnostic.
Set `SOMM_CLAUDE_QUOTA_INDEX` to the same private SQLite path for Fab and
Somm to select receipts automatically. Fab records immutable receipt
pointers after completion and Somm rechecks the active account before
selecting a window. When attempt intervals overlap, it uses the stricter
reading because the native event order is uncertain. An explicit receipt
path takes precedence for a diagnostic replay.

**Named key profiles.** Set `key_profile = "research"` in a repo's
`[tool.somm]` (or `SOMM_KEY_PROFILE=research`) and every provider key
resolves from `<NAME>_API_KEY_RESEARCH` before falling back to plain
`<NAME>_API_KEY` — AWS_PROFILE-style. One environment can hold several
provisioned keys per provider (per product, team, or deploy stage), so
your provider dashboards attribute spend to the profile that incurred
it while the code keeps reading one config attribute. No profile set →
exactly the single-key behavior above.

The `claude` / `codex` CLI executors are auto-detected when the binary
is on PATH, but never join the default routing order — reach them via
`SOMM_PROVIDER_ORDER` or `generate(provider="claude-cli")`. Pinning one
works even when it is not in your chain, which is the point: you pin a
seat precisely to move a workload off the metered path.

The seat runs `claude-haiku-5-5` unless you pin another model, and calls are
lean by default (no tools, MCP servers, settings sources or saved session).
Pin the seat's model and flags per project (extra args replace the lean flags):

```toml
[tool.somm]
claude_cli_model = "claude-opus-4-7"
claude_cli_extra_args = ["--tools", "", "--no-session-persistence"]
```

or `SOMM_CLAUDE_CLI_MODEL` / `SOMM_CLAUDE_CLI_ARGS` (shell-split, so
`--tools ''` survives as an empty argument). somm looks for the binary on
PATH and then in the usual per-user bin dirs, so a systemd or launchd unit
with a bare PATH still finds `~/.local/bin/claude`; `claude_cli_bin` /
`codex_cli_bin` (or `SOMM_CLAUDE_BIN` / `SOMM_CODEX_BIN`) pin it outright.
When a pin fails with `not configured`, the message lists what was
searched. A seat call records the cost
the CLI reported rather than a computed estimate, and counts the whole
prompt it was billed for — cache reads and cache writes included, which
Anthropic reports separately from `input_tokens`.

</details>

## Architecture

```
   library (sensor) ──► local store ◄── workers (brain): model-intel, shadow-eval, agent
       ▲                    ▲                  run by `somm loop run` / a timer / `somm serve`
       │                    │
       │                    └── service: web admin + read API + proxy + OTLP ingest
       │
       └── skill (onboarding) ─── MCP (interface for coding agents)
```

Six packages:

- **`somm-core`** — schema, migrations, repository, config, parse
  helpers (incl. multimodal content-block + capability helpers)
- **`somm`** — `SommLLM`, providers, routing, streaming, embeddings,
  tool calling, decision calls, one-attempt coding-agent harnesses, the three
  loop workers and `somm loop`, sommelier, compat shims, hooks, CLI
- **`somm-service`** — starlette web admin + HTTP read API + provider proxy +
  OTLP ingest; hosts the scheduler beside the dashboard
- **`somm-mcp`** — stdio MCP server with 14 tools
- **`somm-langchain`** — `SommChatModel` adapter for LangChain/LangGraph/deepagents
- **`somm-skill`** — onboarding markdown templates for coding agents

`somm-core` ships a bundled pricing snapshot (~300 models, derived from
[LiteLLM's price file](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json))
that syncs into every project database on init — cost tracking works
offline, out of the box, for every provider somm routes to. The
model-intel worker then refreshes live from [models.dev](https://models.dev)
(MIT) and OpenRouter's catalog.

## Docs

The project:
[VISION.md](./VISION.md) (what somm is for and how it is measured),
[ROADMAP.md](./ROADMAP.md) (what shipped in each phase and what remains),
[CHANGELOG.md](./CHANGELOG.md) (release log),
[RELEASING.md](./RELEASING.md) (release checklist).
The site explains [the components](https://lavallee.github.io/somm/components.html)
and [the terms](https://lavallee.github.io/somm/glossary.html).

Every page in `docs/`, one line each:

- [BLUEPRINT.md](./docs/BLUEPRINT.md): the design document, its forces and data model, for anyone rebuilding somm
- [threat-model.md](./docs/threat-model.md): assets, trust boundaries, mitigations and accepted risks
- [cli.md](./docs/cli.md): `--project`, `--json` and the exit-code contract
- [data-boundary.md](./docs/data-boundary.md): route tiers, per-workload boundaries, `boundary.toml`, the audit
- [adaptive-routing.md](./docs/adaptive-routing.md): `somm/auto` and conserving a ChatGPT subscription
- [tool-calling.md](./docs/tool-calling.md): the neutral tool schema and per-provider adapters
- [multimodal.md](./docs/multimodal.md): image prompts and capability-aware routing
- [decisions.md](./docs/decisions.md): `decide`, `decide_many`, calibration, grading against an LLM
- [agent-harnesses.md](./docs/agent-harnesses.md): one Claude Code, Codex, OpenCode or Pi attempt, recorded
- [workload-handlers.md](./docs/workload-handlers.md): serving a workload with a rule or other component
- [the-climb.md](./docs/the-climb.md): `somm climb`, what a workload answers before any model
- [rented-gpus.md](./docs/rented-gpus.md): `somm gpu spend` and calling a model on a rented box
- [intelligence-loop.md](./docs/intelligence-loop.md): the workers, how to run them, the north-star numbers
- [read-api.md](./docs/read-api.md): `somm_core.read`, `vocabulary()`, and the column-stability contract
- [ledgers.md](./docs/ledgers.md): `somm ledgers`, `somm fleet status`, `somm mirror sync`, retention
- [otel.md](./docs/otel.md): OpenTelemetry export and ingest
- [plugins.md](./docs/plugins.md): hook phases, reference plugins, provider entry points
- [intel-sources.md](./docs/intel-sources.md): candidate model-intel sources (a scratchpad, not a plan)
- [errors/](./docs/errors/): one page per canonical `SOMM_*` error code
- [incidents/](./docs/incidents/): written-up incidents

Also: the [sommelier skill](./packages/somm-skill/src/somm_skill/SOMMELIER.md)
and [examples](./examples/) (drop-in wrapper, OpenAI swap-in, private workload).

## Contributing

```bash
uv sync --all-packages
uv run pytest packages/ tests/
```

Live-provider tests (ollama) auto-skip when unavailable or contended.
VCR-style fixtures cover provider-specific parsing quirks. The
top-level `tests/test_blocklist.py` guard fails builds that leak
internal names or personal paths.

## License

[MIT](./LICENSE) · © 2026 Marc Lavallee and contributors.

## Status

**v0.26.2 beta / pre-1.0.** somm is published for real-world dogfooding, but
the public API, MCP tools, service contracts, and migration semantics are not
yet declared stable. Most of what shipped since 0.20 has not yet been
verified in sustained use; [ROADMAP.md](./ROADMAP.md) says what shipped in
each phase, what remains and which graduation tests are open, and
[CHANGELOG](./CHANGELOG.md) is the release log.

For account-scoped Codex quota collection, supply the private
`SOMM_CODEX_ACCOUNT_SCOPE_KEY` (at least 32 bytes) to
`somm plans --windows-only --refresh-codex`. The same key lets trusted
collectors recognize the same personal seat across hosts. Somm brackets
the quota read with native account reads on one app-server connection.
Only stable personal ChatGPT Plus or Pro identities qualify. Workspace
accounts, API-key launches and legacy replies without a native user ID
do not attest a seat. Somm emits an opaque HMAC and the observation
interval. It excludes the scope key from the Codex process environment.
Ordinary passive plan reads continue to show the original session evidence.
