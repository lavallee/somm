# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`somm` uses a single unified version across all workspace packages
(`somm`, `somm-core`, `somm-service`, `somm-mcp`, `somm-langchain`,
`somm-skill`).

## [Unreleased]

## [0.35.1] — 2026-12-24

### Changed
- Refreshed the bundled price list from LiteLLM.

### Documentation
- README has a Credits section, and LiteLLM's MIT license now ships beside the price data derived from it
  (`NOTICE.md`, and `LICENSE-litellm.txt` in the `somm-core` wheel).

### Fixed
- Quota learning (`somm_core/plans.py`) now counts ChatGPT's `subscription_sharing_usage_limit_exceeded` as a quota event. The classifier matched only "usage limit" with a space, so the 2026-12-17 weekly-limit refusal was invisible to `observed_ceilings`.

## [0.35.0] — 2026-12-17

### Added
- Multi-turn `messages` and external tool calling (`tools`, `tool_choice`) on the `claude-cli` provider (`packages/somm/src/somm/providers/claude_cli.py`). Declares caller-owned tools in the system prompt and enforces structured tool-call replies via `claude -p --json-schema` while keeping Claude Code's built-in tools disabled (`--tools ""`). Also spills system prompts over 64 KiB to `--system-prompt-file`, normalizes `stop_reason` on text-only replies, and emits `ToolCallDelta` fragments in `stream()`.
- Interactive routing, fallback, and budget simulator on the brochure site, `vs-litellm.html` comparison page, terminal demo GIF in `README.md`, and Official MCP Registry PyPI verification marker in `somm-mcp`.

## [0.34.2] — 2026-12-12

### Added
- Zero-key offline `somm demo` CLI subcommand (`packages/somm/src/somm/cli/demo.py`) demonstrating multi-provider routing, fallback, and local SQLite telemetry without API keys, with unit tests (`tests/test_cli_demo.py`).
- Comparison matrix in `README.md` and updated `llms.txt` covering `somm demo` and positioning vs. LiteLLM, OpenRouter, and LangChain.

## [0.34.1] — 2026-12-12

### Added
- `llms.txt` at the repository root and modular documentation guides under `docs/` covering quickstart, routing, telemetry, budget/quota governance, and evaluation.
- Runnable example scripts with automated smoke tests (`tests/test_examples.py`).

### Changed
- Distilled `README.md` into a concise entry point with a 60-second quickstart and links to modular docs.

## [0.34.0] — 2026-12-10

### Added
- `somm calls-export` and `somm_core.read.export_calls` print one JSON object
  per call, oldest first, for joining a ledger to an external scorer.
  `--correlation-id` matches the id and its `:`-namespaced descendants. Each row
  adds `requested` (the route's first choice), `served`, and
  `canonical_model_id`, `canonical_source` and `requested_canonical_model_id`,
  resolved through `model_aliases` at read time so a later alias row covers
  older calls.
- `generate_structured` and `agenerate_structured` accept `correlation_id`,
  which stamps every attempt, retries included.
- `somm.spend_reservation.SpendReservations`: an opt-in, operator-provisioned
  ledger that reserves a bounded USD charge atomically before dispatch, with
  expiry, counterparty and per-action ceilings, and replay by request ID. See
  `docs/spend-reservations.md`.

### Fixed
- OpenCode harness: a structured `provider.quota` / plan-limit `error` event (e.g. MiniMax "Token Plan usage limit reached (2056)", OpenCode "Free usage limit reached") is now `budget_exhausted` when no reset is stated and `rate_limit` (with `retry_after_s`) when one is, mirroring claude-cli seat limits. Previously it scanned as a bare `rate_limit` with no delay, or `failed` when it arrived after a `tool-calls` step, so runners retried a dead plan in seconds.

## [0.33.0] — 2026-12-10

### Added
- Ledger schema 32: a covering partial index for the credit-refusal rollup. It
  matches the `0032_credit_refusal_index.sql` already applied by development
  builds, so ledgers migrated there stay compatible.
- MiniMax quota windows keep the provider's reset times; an inactive weekly
  window reports no reset rather than a stale one.
- Cost rollups expose the recorded cost kind and basis, and accept exact call
  exclusions that filter only the rollup read.
- `somm-service admin refresh-intel --ollama-only` records installed Ollama
  models with their native capabilities, and free-model advice reports them;
  agents can cap observed Ollama model weights.
- The call ledger records managed embedding placement and the requested Ollama
  chat keep-alive.
- Proxy calls carry caller-owned work identifiers (`X-Somm-Correlation-ID`) on
  every wire; malformed identifiers are rejected before dispatch.
- Service routing previews check adaptive route admission (privacy, budget,
  provider configuration) before any dispatch.
- Structured TypeSafe questions are metered without rewriting them, and typed
  decisions correlate with their caller receipts.
- Codex attempts are attributed to the matching native turn; OpenCode 2 launches
  keep prompt bytes intact and record the served model, while explicit argv
  launches stay compatible.

### Changed
- Quota snapshots open each ledger once, and quota advisories reuse the route
  pacing reads. Fallback quotas are read only when the route reaches them.
- PAYG burn windows (1, 7 and 30 days) share one read per provider and ledger,
  and the plan scanner caches unchanged credit-refusal observations.
- Rolling limits are described as local ledger usage estimates, not provider
  counters. Quota enforcement no longer depends on advisory output.
- Cache statistics distinguish missing cache usage from recorded misses.
- Native Ollama smoke tests are opt-in (`--live-ollama-url`,
  `--live-ollama-model`), and doctor tests stub the shared Ollama health check.
  Tests no longer read the machine's ChatGPT credential.

### Security
- The dependency audit ignores PYSEC-2026-4403 through 4406 in `orjson`, which
  reaches somm only through the optional `somm-langchain` extra. No fixed release
  exists yet (3.13.0 is affected); the ignores go when one ships.

## [0.32.0] — 2026-12-08

### Added
- Meta Muse Code CLI harness (`muse-cli`, wrapping `muse exec --json`) with headless caching/privacy defaults (`--no-foreign-personal-context`, `--contributor-mode off`, `--disable-request-user-input`, `--disable-reminders`, `--context-compaction-strategy prefix-extension-summary/v1`), `--session-id` resume support, and `5h`/`7d` vendor window parsing (#118).
- `MuseCLIProvider` (`muse-cli`) for `somm.llm()` and `somm serve` using `--preset empty`, `--output-schema`, and shared JSONL telemetry (`tokens_in`, `tokens_out`, `cached_tokens`, `reasoning_tokens`) (#118).
- Prompt caching improvements across OpenAI, OpenRouter, Claude CLI, and Codex CLI (#117).

## [0.31.1] — 2026-12-06

### Changed
- Pruned `packages/somm-skill/src/somm_skill/SKILL.md` by 59% (23,305 B to 9,505 B)
  while preserving all §10 guardrails and behavioral contracts, added a Ruff `TID251`
  banned-api snippet for downstream CI enforcement, and removed the stale
  `skillopt/somm.candidate.md` snapshot (#115).

### Fixed
- Upgraded `filelock` to `4.3.3` in `uv.lock` to clear `pip-audit` CVEs (#115).

## [0.31.0] — 2026-12-05

### Added
- `somm plans --refresh-codex` can read the active Codex login's current quota
  before a new model turn, using retained session evidence if the read fails.
- Claude Code inspection retains reported subscription windows from its
  matching native session, separately from billing and usage. The opt-in
  `SOMM_CLAUDE_QUOTA_RECEIPT` plan source reads a verified account's Fab attempt
  and conservatively timestamps the observation at attempt start.
- `SOMM_CLAUDE_ACCOUNT_SCOPE_KEY` binds a Fab Claude receipt to the active
  first-party subscription with a keyed coordinate, and `SOMM_CLAUDE_QUOTA_INDEX`
  selects recent receipts for that seat from a private SQLite index. Unbound or
  mismatched receipts remain diagnostic.
- `SOMM_CODEX_ACCOUNT_SCOPE_KEY` attests a live Codex quota read to a stable
  personal Plus or Pro seat with an opaque HMAC and the observation interval.
- `[tool.somm.ollama_keep_alive_by_model]` sets Ollama residency per model.
  Ollama's native phase timings are kept in `routing_json.ollama_timing_ns`.
- `somm_core.config.load(..., allow_unbound_registry=False)` lets external workspace
  writers use only an existing workspace binding instead of the registry
  fallback.

### Changed
- OpenRouter receives reasoning settings in its native `reasoning` object
  (`{"effort": ...}`, or `{"enabled": false}` for `none`), and the provider
  reports native reasoning support.

### Fixed
- Codex attempt inspection identifies the model from a unique matching native
  turn when the session, final response, and token totals agree.
- Ollama embedding calls accept a per-request HTTP timeout and record context
  length rejections as `SommInputTooLong`, including legacy HTTP 500 responses.

## [0.30.1] — 2026-12-03

### Fixed
- Codex rejects malformed network permissions before launching a sandbox. Callers must supply a boolean or omit the option.

## [0.30.0] — 2026-11-25

### Added
- A lightweight plan-window projection for routing and shared recovery of typed
  provider request and billing IDs.

### Fixed
- Ollama can now continue a conversation after a tool call using the standard
  Somm message format. Parallel results retain their originating function names.
- Harness accounting preserves whole-prompt totals and quota reset calculations
  use elapsed time across daylight-saving changes.
- Evaluation runs retain complete evidence and protect completed work from late
  shadow workers. Asynchronous judges finish before dataset grades are saved.
- Streaming input estimates now include offered tool schemas when the provider
  omits token usage. Previously, adding tools could leave the recorded estimate
  unchanged even for a large catalog.

## [0.29.0] — 2026-11-17

### Added
- **Vast.ai balance** in `somm plans` balances, from `GET /api/v0/users/current`
  with `VAST_API_KEY`. Only the balance is kept; the response's email and SSH
  key are dropped.
- **TypeSafe (Jev) and SubQ access checks.** Neither vendor publishes a balance
  API. With `TYPESAFE_API_KEY` or `SUBQ_API_KEY` set, `balances` reports whether
  the key works (a free `GET /v1/models`) with `balance: null`.
- **`credit_refusals` in `somm plans --json`**: calls refused for lack of credit
  (`SommInsufficientCredit`: HTTP 402 or a "credit balance too low" body) per
  provider over 30 days, with the latest time. For a vendor without a balance
  API this is the only sign that credit ran out. On release day it showed 18
  Perplexity refusals whose somm budget read $0 spent.

## [0.28.0] — 2026-11-15

### Added
- **Prepaid balances in `somm plans`.** `--json` gains `balances`: what each
  pay-as-you-go account has left, read-only, with that account's own key from the
  environment. A missing key reads as nothing; a failed read is reported with its
  error rather than hidden.
  - **deepseek**: `GET /user/balance` (total, granted and topped-up, per currency).
  - **openrouter**: `GET /api/v1/credits` (purchased minus used).
  - **runpod**: GraphQL `myself { clientBalance currentSpendPerHr spendLimit }`.
  A metered budget only sees somm's own spend; the balance is what actually
  stops calls. On release day DeepSeek and OpenRouter were both below zero.

### Fixed
- **`somm plans --json` printed setup prose on a host with no plans declared.**
  It now prints JSON with empty `limits` and the vendor readings and balances,
  which need no declared plan.

## [0.27.0] — 2026-11-15

### Added
- **Vendor-reported plan usage in `somm plans --json`.** A new `vendor` list
  carries each window the vendor itself reports, as `{provider, plan, window,
  used_pct, resets_at, observed_at, source}`. Metered rows only count calls made
  through somm, so a plan shared with interactive use can be much fuller than they
  show; on the day this shipped, MiniMax reported 90% of the week used against 46%
  metered. Readers never spend quota and never touch credentials beyond an API
  key already in the environment:
  - **minimax**: the existing `token_plan/remains` reader, now in JSON too.
  - **codex-cli**: the newest `rate_limits` event in Codex's own session logs
    (`$CODEX_HOME/sessions`), with plan type, window, reset time and credit
    balance. It is as fresh as the last Codex turn on the host; `observed_at`
    says when.
- `somm plans` prints every vendor reading, not only MiniMax's.

### Security
- Lock `opentelemetry-api` 1.45.2 (CVE-2026-126360 in 1.45.1).

## [0.26.2] — 2026-11-10

### Added
- **`SommRequest.exact_max_tokens`.** The Ollama and MiniMax adapters raise the
  outbound token cap to leave room for thinking tokens. A caller that has turned
  thinking off, or must hold a hard cap, sets this and the cap is sent as given.

### Fixed
- **Wrapping the Ollama provider's client stopped working in 0.25.0.** Connection
  reuse removed `OllamaProvider._client()`, which callers wrap to fake HTTP in tests
  or to adjust a request on its way out. It is back as the one method every request
  goes through, returning the provider's reusable client.
- **The default free OpenRouter roster named a model that no longer exists.**
  `nvidia/nemotron-3-super-120b-a12b:free` left OpenRouter's catalog and had been
  answering 404 for every project that sets no roster of its own.
- **`somm doctor` called an installed skill stale when run from another
  environment.** A skill linked from the `somm` tool is current wherever doctor
  runs; only a broken link is stale.

## [0.26.1] — 2026-11-10

### Fixed
- **A fresh install of `somm-mcp` could not start.** Its dependency was `mcp>=1.30.0`
  with no upper bound, so a new environment resolved the 2.x SDK, where `FastMCP`
  was renamed, and importing the server failed. The dependency is now
  `mcp>=1.30.0,<2`. Moving the server to the 2.x SDK stays on the roadmap.

## [0.26.0] — 2026-11-10

### Added
- **Several questions in one decision request.** `llm.decide_many(text,
  questions={name: {...}})` asks every question about one input in a single request
  and returns `{name: DecisionResult}`; one `calls` row holds every answer in
  `result_json["questions"]`. `timeout=` and `long_context=` are on `decide_many`.
  Verdicts name their question (`verdict:<question>`), and
  `decision_calibration(question=)` reads them. Built from the vendor's
  documentation; not yet verified against the live API.
- **Grading decisions against an LLM.** `somm.decide.grade_decisions(llm, workload)`
  asks an LLM the same questions about sampled inputs (opt in with `enable_shadow`),
  records its answers as verdicts and its call id as `verdict_by`, never grades a row
  twice, and stops at the shadow budget.
- **`somm_core.read.decision_economics`**: agreement, abstain share, and cost per
  1,000 inputs with and without the decision model in front.
- **Extra OpenAI-compatible endpoints need no plugin.** `SOMM_OPENAI_ENDPOINTS`
  declares named endpoints (name, base URL, model, key env var) that are reachable by
  pin, join the chain only when ordered, and are classified by the usual
  data-boundary rules. See `docs/rented-gpus.md`.
- **somm's own OpenTelemetry exporter can post to somm's own service.** The OTLP
  trace ingest accepted JSON only, so the protobuf the exporter sends got a 400. It
  now also accepts `application/x-protobuf` when the optional `somm-service[otlp]`
  extra is installed, answers with a protobuf `ExportTraceServiceResponse`, and
  returns 415 naming the extra when it is not.

### Changed
- **The shadow replay asks the gold model the same request.** Samples record the
  system prompt, tools, tool choice, response format, reasoning effort, temperature
  and max tokens in `samples.request_json` (schema 31), and the worker replays them.
  Older samples replay as before.
- **`/v1/responses` returns refusals as refusals**: a `refusal` content part,
  streamed with the `response.refusal.*` events.
- **The data-boundary code got smaller.** A handler may declare only `local`; one
  helper writes every refusal row; the audit moved to `somm_core.boundary_audit`
  (still importable from `somm_core.boundary`); streams are promoted by evidence
  like `generate`.
- **MCP `somm_compare` runs through `somm.compare`**, the same code as the CLI. A
  boundary refusal reads `REFUSED (SOMM_PRIVACY_VIOLATION): …` in both.
- **The shadow-eval worker no longer considers decide rows or grading calls.**

### Fixed
- **Harness `invoke_agent` spans were ingested under a workload literally named
  `invoke_agent`**, and `gen_ai.conversation.id` was ignored on ingest, losing
  harness session ids.

### Documentation
- The roadmap states, per phase, what shipped and what remains; the vision records
  what two days of work did and did not change; the README, site, docs pages and
  skill were corrected against the code.

## [0.25.0] — 2026-11-10

### Added
- **Decisions are first-class calls.** `llm.decide(text, ask=..., labels=... |
  scale=...)` asks TypeSafe System One one typed question and returns a label, its
  probability, every label's probability and an `abstained` flag below `min_p`. Each
  call writes a `calls` row with `kind = 'decide'`, `label`, `p_top`, `abstained` and
  `result_json` (schema 30), passes the data boundary and budget gates, and is priced
  from the bundled table. Verdicts recorded with `result.verdict()` feed
  `somm_core.read.decision_calibration`, which reports the Brier score and expected
  calibration error per workload. Built from the vendor's documentation and tested
  against fakes; not yet verified against the live API. See `docs/decisions.md`.
- **`somm climb`**, a read-only report over chipsocket receipts: decisions by rung,
  the model rung joined to the ledger (by call id, else exact workload name), the
  share answered without a model, and cost per 1,000 decisions. See
  `docs/the-climb.md`.
- **Stream events.** `stream(events=True)` yields `somm.events` (`StreamStart`,
  `TextDelta`, `ToolCallDelta`, `ReasoningDelta`, `StreamDone`), with real usage
  where the provider reports it.
- **`somm generate --image`** (repeatable); `--json` on `compare`, `frontier`,
  `workload list` and `prompt list`; `somm.compare` as one shared compare
  implementation.

### Changed
- **Streams are generate's call path.** `stream()`/`astream()` go through the same
  admission, routing, fallback and recording as `generate()`: workload policy, pins
  and `somm/auto`, capability and boundary checks, the budget gate, cooldowns and
  the route record. They accept `messages=`, `tools=`, `tool_choice=`,
  `response_format=`, `reasoning_effort=` and the other routing arguments. A stream
  falls back only until its first chunk reaches the caller. Anthropic streams
  natively, OpenRouter's unpinned stream works, and Ollama streams send `messages`.
  A chain where every provider fails raises `SommProvidersExhausted`, as `generate`
  does.
- **The proxy's streaming routes forward events as they arrive** instead of
  replaying a finished answer.
- **Every provider error says what the provider said.** `SommError` declares
  `status_code`, `provider_code`, `provider_type`, `provider_param`,
  `provider_request_id` and `retry_after_s` (None when unknown), filled the same way
  by every HTTP adapter; `describe_error` includes them. The upstream status passes
  through the proxy, so a 403 stays 403. `Retry-After: 0` means 0, and a 429 without
  it reads Anthropic's and OpenAI's reset headers. OpenAI billing codes and Anthropic
  spend limits are `SommInsufficientCredit`, which `describe_error` marks not
  retryable (the router still falls through). 408 is `SommTimeout`.
- **A refusal through the proxy is an answer**: 200 with `stop_reason: refusal` or
  `finish_reason: content_filter`, not a 400. `SommRefused` carries `text`,
  `tokens_in` and `tokens_out`.
- **Connections are reused.** Each HTTP provider keeps one client (fork-safe,
  `close()` to release, closed by `SommLLM.close()`); timeouts are per request, with
  connect capped at 10 s.
- **`somm/cli.py` is a `somm.cli` package**, one module per command group; `somm`
  and `python -m somm.cli` work as before. `--project` is accepted before or after
  any subcommand and `SOMM_PROJECT` works everywhere. `bench`, `compare` and
  `alias seed|set` exit 1 on failure. The exit-code contract is in `somm --help` and
  `docs/cli.md`.

### Fixed
- **A stream cut off before the provider's end marker was recorded as ok.** It is
  recorded as `upstream_error` and raises.

## [0.24.1] — 2026-11-10

### Fixed
- **A runner that launches Claude itself got an empty prompt.** Since 0.20.2 the
  `claude-cli` harness adapter always left the prompt out of argv and returned it
  from `stdin_data()`, whatever the request said. A runner that calls `build_argv`
  and writes stdin only when `request.prompt_via_stdin` is set therefore ran
  `claude -p` with nothing on stdin. The adapter follows the request again, like the
  other adapters: the prompt is `-p`'s argument unless `prompt_via_stdin` is set. A
  prompt that starts with `-` gets a leading space in argv so it cannot be read as an
  option, and somm's own launch moves such a prompt, or one too long for a single
  argument, to stdin.

## [0.24.0] — 2026-11-10

### Added
- **Getting JSON or a failure out of somm needs no wrapper.** `generate_structured`
  became the one documented JSON call: its schema is optional (falling back to the
  workload's `output_schema`, then any JSON), `result.parsed` carries the JSON, and
  `SommStructuredError` names the provider, model and call id. `extract_structured`
  runs the same loop and keeps its sentinel. `generate(raise_on_failure=True)` raises
  a recorded failure as a typed, exported error carrying `provider`, `model` and
  `call_id`; the new types are `SommProviderNotConfigured`, which is still a
  `ValueError`, and `SommRefused`. `SommResult` gained `ok` and `error`. A per-call
  `timeout=` reaches every adapter, and `client.health()` reports each provider's
  configuration, cooldown and last failure without a network call.
- **A supported read API for the ledger.** `somm_core.read` gains `schema_status`,
  `provider_health` (ok rate, p50/p95 latency, last ok and last error per provider
  and model), `rollup` (per-day/project/workload/provider/model/outcome totals;
  unknown-cost calls are counted, never summed as free), `get_calls`, `table_rows`
  and `across_ledgers` (any read over every registered ledger, with missing ledgers
  reported). `search_calls` rows add `error_detail`, `cost_known`, `route_source`
  and `route`. Reads on an older ledger return `None` for a column it predates
  instead of failing. `somm_core.vocabulary.vocabulary()` returns the outcome, tier,
  route-source, cost-source and meter-unit sets with a version stamp, so a mapping
  can be checked at start-up. `docs/read-api.md` has a "replace this SQL with that
  call" table.
- **`somm ledgers` shows every ledger on the machine.** Names, size, schema, rows,
  oldest and last call, recent client versions, and how far the mirror has each
  project, flagged missing, shared, temp, or behind the mirror. `--scan DIR` lists
  unregistered ledgers. `somm ledgers forget` and `adopt` edit the registry only,
  with `--dry-run`; the registry now keeps every path a project writes to.
- **`somm fleet status`**, also printed by `somm doctor --global`: one line per
  project, problems first.
- **`somm mirror sync [--project X] [--dry-run]`** copies call rows the mirror
  lacks, in batches, safe to rerun.
- **`somm gpu spend`** reads gipper's receipt files (read-only, no gipper
  dependency) and reports rented-GPU spend by day and workload, with failed and
  capped jobs and what they cost, and pairs a workload with the ledger's spend when
  the names match exactly. `somm doctor` prints a one-line total when a receipts
  directory exists. New page: `docs/rented-gpus.md`.
- **Proxy streaming and `/v1/responses`.** `/v1/chat/completions` streams
  (tool-call deltas, `include_usage`, `[DONE]`); `/v1/messages` streams carry tool
  use; `POST /v1/responses` covers the common subset. Streams replay the finished
  answer.
- **Harness attempts export an `invoke_agent` span.** See `docs/otel.md`.

### Changed
- **The proxy runs on somm's own client.** `/v1/messages` and
  `/v1/chat/completions` translate each request into one
  `SommLLM.generate(messages=…, raise_on_failure=True)` call, so proxied calls are
  routed, pinned, cooled, boundary-checked, budget-gated, priced and recorded like
  library calls. The LiteLLM and direct ChatGPT paths are gone; only providers somm
  has configured are reachable. Typed failures keep their status, `retryable`,
  `Retry-After` and safe provider fields. Routine fields the client cannot apply yet
  (`stop`, `top_p`, `top_k`, `parallel_tool_calls`, `truncation`, non-adaptive
  `thinking`) are accepted and named in `x-somm-ignored`; `n` > 1, logprobs, server
  tools and `previous_response_id` return 400.
- **The intelligence loop's output can be acted on.** `switch_model` needs 20 grades
  in each arm within 30 days against one gold model, and a 95% interval on the
  difference that excludes zero; its evidence records n per arm, the interval, the
  window and the cost per passing answer. `new_model_landed` says it is a catalog
  fact, not a quality finding. Recommendations expire after 30 days and are closed
  as expired, not applied. The shadow replay sends captured messages as messages
  with the production temperature and `max_tokens`.
- **OpenTelemetry export follows the GenAI semantic conventions** (commit-pinned;
  the conventions are still marked Development). Spans are named `chat {model}` and
  nest under the caller's span with real start and end times. They carry
  `gen_ai.provider.name`, response id, conversation id and `error.type`; the
  deprecated `gen_ai.system` is gone.
- **Anthropic, Gemini, OpenRouter and Ollama honour `SOMM_HTTP_TIMEOUT`**, so their
  default rose to 180 s from 60 s (120 s for Ollama).

### Fixed
- **Global views credit calls to the project that made them.** Two projects
  declaring the same workload shared one mirror row, so `doctor --global` credited
  one project's calls to the other.
- **The mirror write retries a busy mirror** and reports a batch it cannot write
  instead of dropping it silently.
- **Two workers could both claim a grading sample** and both pay for its gold call;
  claiming is now one atomic statement.
- **A judge reply that could not be parsed scored 0.0.** It now has no score, is
  counted, and the loop warns when most judge replies for a workload were unusable.
- **A gold route that was not configured, was outside the data boundary or kept
  failing used up samples.** The samples stay eligible, and after three failures in
  a row the loop reports the workload's shadow config as broken and retries a day
  later.

### Removed
- **`litellm`** from `somm-service` and the `somm[litellm]` extra. Importing the
  service drops from about 2 s to about 0.1 s. The bundled price snapshot is still
  generated from LiteLLM's published price file, as data.

## [0.23.0] — 2026-11-10

### Added
- **`somm mcp install` and `somm skill install` connect your coding agents.**
  `somm mcp install` registers the MCP server through `claude mcp add` /
  `codex mcp add` using an absolute interpreter path, and prints a paste-ready
  snippet when the harness CLI is missing. `somm skill install` links the packaged
  skill into `~/.claude/skills` and `~/.agents/skills`, so upgrades update it. Both
  have `uninstall`, `status` and `--print`, and `somm doctor` shows MCP and skill
  state per harness.
- **Somm measures its three north-star numbers.** `somm doctor` and
  `somm doctor --global` print decisions recalled, evidence-routed share and
  recommendations applied, each with its denominator or the reason it is not
  measurable yet; `somm_core.read.north_star()` returns them.
  `somm_record_decision` takes `recalled_from`, kept only when the cited decision
  chose the same provider and model (schema 28). Decisions bound to a workload with
  no calls are counted apart as test residue.

### Changed
- **Every call row records its route.** `routing_json` always carries
  `route_source` (`policy`, `learned_override`, `pin` or `default`) and a `route`
  object: first choice, served route, fallback depth, skipped candidates with
  reasons, and the `max_tokens` sent. Exhausted and refusal rows name each candidate
  they tried.
- **Recorded cost is honest.** The bundled pricing snapshot became the only price
  table: the hand-written seed and static tables, which disagreed with it (one model
  at three times its price), were removed. Prompt-cache reads and writes are priced
  at each model's cache rates instead of the full input rate (schema 29 adds the
  rates to `model_intel`). A call with no known price keeps `cost_usd = 0.0` but is
  marked `cost_source = "unknown:no-price"`, so the frontier, recommendations and
  displays no longer treat it as free. Budget caps sum known costs only. Streamed
  rows name the model that served them, and `somm doctor` reports unknown-cost calls
  by provider.
- **`claude-cli` calls are lean and leave nothing behind.** They pass
  `--no-session-persistence`, so they no longer litter Claude Code transcripts, and
  run with no tools, MCP servers or settings sources by default (about 3.6k input
  tokens instead of about 34k for a one-word prompt). With no model given the seat
  runs `claude-haiku-5-5` instead of the CLI's own default, and says so once on
  stderr (closes #79). Configured `claude_cli_extra_args` replace the lean flag set.

### Fixed
- **Outcome marks reach the ledger.** `SommResult.mark()` updated only the
  in-memory result; it now also updates the stored row and appends to
  `call_updates`, so structured-output failures are recorded as `bad_json`. Pinned
  and streamed timeouts and rate limits were recorded as `upstream_error` and now
  record `timeout` and `rate_limit`.
- **Empty replies say when reasoning used the budget.** When reasoning tokens made
  up nearly all of the output, `error_detail` adds `reasoning_exhausted` with the
  counts and advice to raise `max_tokens`, and `raise_on_empty` says the same.
- **Abandoned streams are no longer recorded as ok.** A stream the caller stops
  reading is recorded as `unknown` with error kind `StreamAbandoned`.

### Documentation
- The site leads with the meter and the memory: a rewritten landing page with the
  loop diagram and an honest status, new components, glossary and "why build this"
  pages, the stale explainer copies removed, and README claims corrected against the
  code.

## [0.22.0] — 2026-11-09

### Added
- **OpenRouter tiers from evidence.** Under a data boundary of `zdr` or
  `subscribed`, an OpenRouter model is admitted as `zdr` when OpenRouter's public
  ZDR endpoint list names upstreams for that exact model id that keep no data
  (`safety_retention` false) and are headquartered in an allowed country (`US` by
  default; `[defaults] zdr_headquarters` in `boundary.toml`). The request is pinned
  to exactly those endpoints (`provider.only`, fallbacks off), the call records
  `data_tier = 'zdr'`, and `routing_json.upstream` keeps the pin and, when the
  response names it, the upstream that served. A model with no qualifying upstream
  (both default-roster `:free` models on 2026-11-09) is refused as before, and a
  roster walk moves on. The lists are fetched only under such a boundary, at most daily, and kept as
  `openrouter-evidence.json` beside `boundary.toml`; a failed fetch keeps the last
  good copy, and no copy promotes nothing. Under the default boundary OpenRouter
  requests are unchanged and nothing is fetched. Streams and the proxy are not
  promoted.
- `somm boundary routes openrouter/<model-id>` lists each upstream endpoint with its
  headquarters, ZDR-list membership, safety retention, and whether it qualifies.

### Removed
- **The `X-Somm-Data-Boundary` proxy header**, added in 0.21.0. Nothing set it; a
  workload's boundary covers the case. Also removed three helpers with no callers
  (`DataTier.admits`, `stricter`, `parse_optional_tier`).

### Changed
- **An unreadable `boundary.toml` now says so on stderr** when it is loaded, not
  only in `somm doctor`. Until it parses, its promotions are ignored and the default
  boundary is `local`.

## [0.21.0] — 2026-11-09

### Security
- **Three request headers opened every service route.** `X-Somm-Local: 1` with a
  loopback `Host` and `Sec-Fetch-Site: same-origin` was accepted in place of the
  service token, on every protected route. All three are chosen by the client, so a
  caller reaching a service bound beyond loopback could forge them, including on the
  proxy routes that spend money. The header path now also requires the connection's
  peer address to be loopback, is refused when a forwarding header is present
  (a reverse proxy or tunnel makes every request arrive from loopback), and covers
  only dashboard reads and the recommendation actions. `/v1/messages`,
  `/v1/chat/completions`, `/api/routing/decide` and OTLP ingest always need
  `Authorization: Bearer <token>`.

### Added
- **Data boundary.** A sliding scale of where a workload's data may go:
  `local` < `zdr` < `subscribed` < `unvetted` (`somm_core.boundary.DataTier`).
  Every route (provider, model, endpoint) is classified; a workload may declare
  `data_boundary`, and routes outside it are refused before any request leaves
  the process. See `docs/data-boundary.md`.
  - Classifier: loopback and private-address endpoints are `local`, except
    Ollama `:cloud` / `-cloud` models, which run on Ollama's servers;
    anything unclassifiable is `unvetted`. Shipped defaults
    (`somm_core/data/boundary_defaults.toml`) carry a basis and, for vendor
    facts, `source`, `quote`, `last_verified` and `confidence`; nothing ships
    as `zdr`. Seats (`claude-cli`, `codex-cli`, `chatgpt`) ship `subscribed`
    but are reported as *assumed*, since their training setting is invisible
    to somm.
  - Owner overrides in `~/.somm/boundary.toml` (`SOMM_BOUNDARY_PATH`):
    provider and provider/model-glob rules, endpoint host rules, a note per
    entry, `[defaults]` and `[projects.<name>]` boundaries. `SOMM_DATA_BOUNDARY`
    sets the project default.
  - `data_boundary=` on `generate`, `agenerate`, `stream`, `astream` and the
    structured wrappers (tighten only); `SommLLM.set_data_boundary()`;
    `register_workload(data_boundary=...)`; `X-Somm-Data-Boundary` proxy header
    (tighten only); `data_tier` on workload handlers.
  - CLI: `somm boundary routes`, `somm boundary audit [--project] [--since]
    [--json]` (classifies pre-0.21 rows at read time; exit 1 on a violation),
    `somm boundary set <workload> <tier>`, `somm workload add|create
    --data-boundary`, and a boundary section in `somm doctor`.
  - MCP: `data_boundary` on `somm_register_workload`; workload read-outs carry
    `data_boundary`, `effective_data_boundary`, `data_boundary_source`.
  - Ledger: migration 0027 adds `workloads.data_boundary` and `calls.data_tier`
    (schema 27). Served calls record their route's tier; refusals are recorded
    as call rows with `outcome='unknown'`, `error_kind='SommPrivacyViolation'`.

### Changed
- **`privacy_class=private` now means `local`.** A private workload can only use
  local routes, on every path. Projects whose private workloads were being
  served by cloud providers will see `SommPrivacyViolation` instead. Workloads
  that are not private, with no boundary and no project default, behave exactly
  as before (the `unvetted` fleet default admits every route).
- `SommPrivacyViolation` carries `workload`, `data_boundary`, `boundary_source`
  and `refused`; `describe_error()` includes them. The proxy maps it to 403.
- `harnesses.run()` takes `workload=None` (still recorded as
  `harness_attempt`) and `data_boundary=`; `harnesses.start()` takes
  `workload`, `project` and `data_boundary`. With any of them, or
  `record=True`, the harness's tier is checked before launch.
- `somm_core.read.search_calls` rows include `data_tier`.

### Fixed
- **Private workloads reached cloud providers** (audit SC1). `generate()`,
  pinned calls, streams, the `/v1/messages` and `/v1/chat/completions` proxy
  and MCP `somm_compare` had no privacy check, although the docs said the
  router enforced one.
- The shadow-eval worker's documented Python privacy guard did not exist
  (audit I7); it now skips private workloads and counts them in
  `private_skipped`.
- Spool replay dropped `routing_json`.

## [0.20.2] — 2026-11-09

### Fixed
- **One bad telemetry row killed the writer thread.** A row SQLite could not bind or
  accept (`ProgrammingError`, `IntegrityError`, …) escaped `WriterQueue._drain`, the
  daemon thread died, and the rest of its batch and every later call stayed in memory
  and vanished at exit. A failed batch is now retried one row at a time; a row that
  still fails is written with its error to `spool/quarantine/` (outside the replayed
  spool) and counted in `WriterQueue.quarantined`. Unexpected loop errors are logged
  once and the loop continues; a dead writer thread is restarted on the next submit,
  and rows submitted after `stop()` are spilled instead of dropped.
- **A failed health write discarded a paid answer.** `mark_ok()` ran inside the try
  that decides whether a provider failed, so a `database is locked` there cooled the
  healthy provider, called the next one and paid again. Health writes after a call are
  now best-effort (logged, never raised) in the router, the stream path and the
  OpenRouter roster walk; failure-path cooldown writes no longer stop the chain either.
- **A retry policy with only `backoff_s` never stopped.** With no `max` and no
  `deadline_s` the router retried forever. Such a policy, or one with an invalid `max`,
  now stops after `DEFAULT_POLICY_RETRY_MAX` (3) retry rounds.
- **Concurrent processes crashed while upgrading an existing ledger.** Several
  processes opening an older ledger at once re-ran each other's migration (7 of 8
  failed with `duplicate column name: routing_json`). The runner takes the write lock
  with `BEGIN IMMEDIATE`, re-reads the version under it, and retries the journal-mode
  pragma; a regression test now opens a schema N-1 ledger from 8 processes.
- **Several processes opening a fresh ledger at once crashed.** The losers raised
  `UNIQUE constraint failed: schema_version.version` or `database is locked` (two
  consumers hit it building clients in parallel). The same lock-and-recheck covers
  first open, and `Repository` now sets `busy_timeout` before switching journal mode.
- **The test suite wrote into the developer's real global ledger.** A `Config()` built
  by hand ignored `SOMM_GLOBAL_PATH`, so an MCP test mirrored a fixture decision into
  `~/.somm/global.sqlite` on every run (121 rows). `Config.global_db_path` now honours
  the variable whether or not the config came from `load()`.
- **`somm inbox --project X` failed with "invalid choice".** Bare `somm inbox` now
  lists, and `--project`, `--workload`, `--all` and `--json` are accepted before or
  after the subcommand.
- **Harness prompts starting with `-` were parsed as flags.** `claude -p "<prompt>"`
  and `opencode run … <prompt>` read such a prompt as options. The `claude-cli` harness
  now writes the prompt to `claude -p` on stdin (claude rejects a bare `--`; this also
  lifts the argv size limit) and declares `prompt_via_stdin`; OpenCode puts the prompt
  after `--`.
- **A withdrawn or misnamed model was retried forever and aborted the chain.** A 404
  (or a 400 saying the model is unknown) was a fatal `SommBadRequest` that never cooled
  anything; one ledger held 458 `nemotron:free` 404s over 18 days. It is now
  `SommModelNotFound`, still a `SommBadRequest` for pinned callers, and the router and
  OpenRouter roster cool that (provider, model) slot on the escalating ladder from one
  hour and try the next candidate. The router also skips a cooled slot, so a policy
  fallback can move to another model of the same provider after a 404. When nothing
  else answers, the not-found error is still raised.

## [0.20.1] — 2026-11-09

### Fixed
- Recover normalized tool batches on the same ChatGPT model: when a harness expands
  one raw call into child calls, rebuild the request from the visible transcript and
  existing completed results. Stale opaque reasoning is omitted; tools are never
  re-executed and unresolved/missing results fail explicitly.
- Preserve Responses error types even when `code` is null. Invalid requests and
  authorization failures no longer masquerade as retryable upstream outages.
- Preserve proxy status, retryability, retry timing and safe upstream machine fields.
  Budget/deferral responses explicitly disable SDK retries. Failed calls include
  provenance; repaired calls record prompt-free recovery metadata.

## [0.20.0] — 2026-11-09

### Added
- Opt-in adaptive workload routing through `somm/auto` for library and Chat Completions
  callers, with conservative simple/strong tiers, continuation/tool-result handling,
  fresh weekly subscription metadata, and explicit strong-work deferral at 90%.
- Somm-owned Sign in with ChatGPT connection, public Responses tool/reasoning replay,
  private rotating refresh, and `somm chatgpt login|status|models|quota` commands.
- Routing decision telemetry beside the actual served model (schema 26). Included
  ChatGPT calls bypass API dollar caps; API fallbacks retain their budget gate.

### Fixed
- Preserve encrypted reasoning replay when translating neutral assistant tool turns.
- Release checklist and CI now install all optional test dependencies and identify the
  four live Ollama checks accurately. Pricing bundle refreshed; stale historical plan
  estimates remain explicitly unverified after checking current vendor sources.

### Upgrade notes
- Adaptive routing is opt-in; existing explicit model/provider pins are unchanged.
- Install `somm[chatgpt]` and authorize Somm separately from the Codex account session
  used for weekly quota metadata. Never copy another application's credentials.
- `SOMM_WORK_DEFERRED` means no inference ran. Applications must retain/resume the
  request and tell the person; Somm does not provide a durable task queue.
- See [adaptive routing](docs/adaptive-routing.md) for policy, scope, and limitations.

## [Unreleased]

### Fixed
- Chat Completions forwards explicit `reasoning_effort` and `thinking` controls to
  the provider instead of silently selecting its default reasoning mode.

- The Chat Completions proxy preserves provider reasoning context alongside tool calls,
  so an agent can replay the next tool turn without losing required continuation fields.

## [0.19.4] — 2026-11-08

### Fixed

- **`provider 'claude-cli' not configured` with the CLI installed and signed
  in.** The seat executors were configured iff `shutil.which` found the
  binary on the process PATH, and a systemd user unit's PATH has no
  `~/.local/bin` (Frampton on Chiba, somm 0.19.3). `claude-cli` and
  `codex-cli` now resolve their binary in order: `SOMM_CLAUDE_BIN` /
  `SOMM_CODEX_BIN` (or `claude_cli_bin` / `codex_cli_bin` under
  `[tool.somm]`), PATH, then `~/.local/bin`, `~/.npm-global/bin`,
  `~/.volta/bin`, `/usr/local/bin`, `/opt/homebrew/bin`. A miss says so in
  the pin error and in `health()`: `claude CLI not found: not on PATH, not
  in ~/.local/bin, …; set SOMM_CLAUDE_BIN=/path/to/claude`. Both stay
  pinned-only and never join the routing chain.
- **A used-up MiniMax Token Plan read as a rate limit.** MiniMax answers
  plan exhaustion with HTTP 429 `rate_limit_error` and `"Token Plan usage
  limit reached: Upgrade your Token Plan or purchase Credits for more
  usage. (2056)"`. somm raised `SommRateLimited` with a two-minute cooldown,
  so callers treated it as a burst and retried into the wall. A body with
  code `2056`, or with usage-limit / purchase-credits wording, is now
  `SommInsufficientCredit` under any status, with the hour-long cooldown
  from #76 and MiniMax's own message. Genuine 429s stay `SommRateLimited`.
- **`somm generate --json` failures named the error kind but not the
  reason.** The `ok: false` envelope now carries `error_message` (the
  readable reason, at most 400 characters) beside `error_kind`,
  `error_detail`, `provider` and `model`, so a caller no longer has to query
  the calls table. The stderr `{"ok": false, "error": {...}}` object for
  usage errors is unchanged. `somm bench` no longer suggests a missing env
  key when the spec names a pinned-only seat.
- **`somm doctor` nagged about aliases it could never seed.** A route that
  is already canonical by rule (`minimax/MiniMax-M3`, `minimax/MiniMax-M2`)
  has no alias row and `somm alias seed` writes none, so a fresh install
  warned "2 route(s) with no canonical id" forever. The doctor now lists
  only routes a rule can resolve or moving nicknames. There is no MiniMax id
  list to extend: aliases are derived by rule, not seeded from data. Note
  that MiniMax reports `MiniMax-M2` as "no longer available (2069)" as of
  2026-11-08; `MiniMax-M3` is the default.

## [0.19.3] — 2026-10-29

### Fixed

- **Streams had no fallback.** `stream()` and `astream()` used the first
  non-cooled provider and failed with it. An unpinned stream now falls back
  along the chain until its first visible text: a provider that fails
  transiently, rejects its key, or streams nothing is cooled, and the next is
  tried. A failure after text has been yielded still raises, because yielded
  text can't be taken back. Pinned streams stay sticky. A key skip fires
  `on_fallback` with `routed_past`, as in `generate()`. When every provider
  is cooling, the stream raises `SommProvidersExhausted` and records an
  `exhausted` row, instead of calling a cooled provider anyway.

## [0.19.2] — 2026-10-29

### Fixed

- **Image prompts failed on every OpenAI-compatible provider (#70).**
  `image_prompt()` builds Anthropic's `{"type": "image", "source": ...}`
  block, and `OpenAICompatProvider` sent it unchanged, so Gemini returned
  `400 Invalid content part type: image` and OpenAI, OpenRouter, DeepSeek,
  MiniMax and Perplexity got a shape they don't document. These providers now
  send `{"type": "image_url", "image_url": {"url": ...}}`: a `data:` URL for
  inline bytes, or the URL itself. This covers single-turn prompts and
  multi-turn `messages`. Ollama now sends text in `content` and base64 images
  in `images`. A URL image is a bad request on Ollama, because it can't fetch
  one. The Anthropic provider keeps its native shape and also accepts OpenAI
  `image_url` blocks, so the downstream workaround of hand-building those
  blocks no longer breaks there. `image_url` blocks also count as `vision`
  for routing and token estimates.
- **One bad key at the head of the chain failed every unpinned call (#71).**
  The router treated `SommAuthError` as fatal for the whole call, so it never
  tried the healthy provider behind the bad one. For an unpinned call the
  router now cools that provider for 5 minutes (escalating if the key stays
  bad), logs a warning, and routes on. If the chain recovers, `on_fallback`
  fires with `pinned_provider=None` and a new `routed_past` list, so the bad
  key is still reported. If nothing answers, the call fails with
  `SommAuthError`, not `SommProvidersExhausted`. Pinned calls stay sticky.
- `generate_structured` stops after an auth failure instead of spending its
  retries on the same rejected key.
- The "pinned call: no fallback" detail now names the pin, for example
  `provider='minimax' passed by the caller`. A wrapper that forwards its own
  default `provider=` is pinning without knowing it, and the old message
  didn't say which pin it meant.
- The test suite clears inherited `SOMM_*` environment variables. A shell
  that exported `SOMM_BUDGET_DEFAULT_CAP_USD_DAILY` failed the "no cap" spend
  tests.

### Changed

- `RouterResult` has a `skipped` field: the `(provider, error)` pairs the
  router routed past on this call.
- Docs: `SOMM_PROVIDER_AUTH`, the README pin section, `docs/multimodal.md`
  (it wrongly said OpenAI accepts the Anthropic block) and the agent skill
  ("only pin on purpose"; use `image_prompt`).
- Refreshed the bundled pricing snapshot.

### Security

- Lockfile upgrades for advisories published since 0.19.1: aiohttp 3.14.5,
  certifi 2026.10.23, filelock 4.2.4 and the OpenTelemetry 1.45.1 stack.
  litellm 1.106 caps `filelock<4`, so the lock holds litellm at 1.103.10
  until a later litellm lifts the cap. These pins affect somm's CI and dev
  environment only. Published package constraints are unchanged.

## [0.19.1] — 2026-10-18

### Fixed

- **Short Claude CLI replies could be attributed to an auxiliary Haiku pass.**
  Confirm the requested or default model against `modelUsage` keys and
  `canonicalModel` before using prompt volume (uncached input plus cache reads
  and writes) to identify the main model. Output tokens remain the fallback
  only when all prompt volumes are zero. Reported total cost, token counts,
  and raw payloads are unchanged.
- Reviewed all other providers for the same mixed-model selection bug;
  no matching implementation found. Codex CLI remains unchanged.

### Changed

- Refreshed the bundled pricing snapshot and reviewed stale plan sources.
  Claude limits were reverified; legacy MiniMax and Codex quota estimates
  retain stale verification dates and now carry explicit review warnings.
- Updated agent skill guidance on Claude CLI attribution and removed private
  tooling names from public release/scorer documentation.

## [0.19.0] — 2026-10-16

Codex agents that need the network no longer need a permission bypass. They
can open the network inside the sandbox and keep every other limit.

### Added

- **`HarnessRequest.network_access`.** `True` allows network access inside
  Codex's `workspace-write` sandbox; writes stay confined to `cwd`. `None`
  (the default) keeps the network off. In `workspace-write`, Codex always
  receives an explicit `sandbox_workspace_write.network_access`, so a system
  or managed config cannot open the network for a request that did not ask.
  `network_access=True` with `read-only` raises. Verified end to end against
  codex-cli 0.162.1: off by default fails DNS; `True` reaches PyPI.
- Capability profile fields `sandbox_modes`, `ephemeral` and
  `network_sandbox`.

### Fixed

- **Scope fields were silently ignored by adapters that cannot enforce
  them.** In 0.18, `sandbox_mode="read-only"` or `ephemeral=True` sent to
  `claude-cli` or `opencode` ran anyway, with full write access.
  `validate_request` now rejects `sandbox_mode`, `ephemeral` and
  `network_access` on adapters that do not declare them.

## [0.18.0] — 2026-10-16

The Codex harness now fails closed. Its scope comes only from typed request
fields, and a missing workspace is an error rather than a silent widening to
the home directory. This is the patch Fab carried privately in CI since
2026-10-15; publishing it lets downstream runners use stock Somm again.

### Breaking

- **The Codex adapter rejects `allow_unsafe=True` and every `extra=`
  argument** with `HarnessCapabilityError`. Callers that passed
  `--sandbox …`, `--ephemeral` or `--ignore-user-config` through `extra=`
  should use the new typed fields. `--ignore-user-config` is now always
  passed. `--ignore-rules` has no typed equivalent and is no longer sent.
- **A missing or non-directory `cwd` raises** (`FileNotFoundError` or
  `NotADirectoryError`) instead of running in the home directory.

### Added

- `HarnessRequest.sandbox_mode`: `"read-only"` or `"workspace-write"`. Codex
  defaults to `workspace-write`.
- `HarnessRequest.ephemeral`: Codex adds `--ephemeral`. Ephemeral requests
  cannot resume a session.

### Fixed

- **Option-looking prompts and session ids could be read as Codex CLI
  flags.** Positional data now follows a `--` separator.
- **The Codex CLI and its subprocess could disagree about the working
  directory** when `cwd` was a symlink. Both now use one canonical path, passed
  as `--cd`.

### Changed

- Pricing bundle refreshed from LiteLLM (new models only).

### Security

- `somm-mcp` requires `mcp>=1.30.0` (CVE-2026-59951 in earlier versions).

## [0.17.2] — 2026-10-12

Triaging the 49 recommendations the census had left open showed that 40 of
them were one rule misreading one column, and that the instrument used to read
them pointed at the wrong ledger. This release fixes what the triage found.

### Fixed

- **`--project X` from outside X's checkout read the wrong ledger.** Every
  `somm` subcommand resolved the ledger from the current directory, so
  `somm inbox list --project research-app` run from another repo printed "no
  recommendations" and `somm loop status --project research-app` showed
  "never" for a loop that had run an hour earlier. The CLI now uses the ledger
  registered for that project in `~/.somm/registry.json` unless `SOMM_DB_DIR`
  or `[tool.somm].db_dir` pins one. Library callers are unchanged.
- **`new_model_landed` proposed models older than the one in production.**
  It read `model_intel.last_seen`, which every intel pass refreshes, as
  "appeared recently", so every cheaper sibling in the catalog qualified —
  including earlier generations whose stale seed price was `$0`. A new
  `first_seen` column (migration 0025, backfilled from `last_seen` so nothing
  already known counts as new) is set once per model; the rule requires it to
  be inside the window and later than the current model's. A candidate that
  was proposed for a workload and dismissed is not proposed again.
- **`chronic_cooldown` indicted workloads a provider was serving fine.** It
  read `provider_health.consecutive_failures`, so one roster model dead since
  April flagged every workload that had ever touched the provider, and the
  flags never cleared. The rule now reads the calls: a provider is chronic for
  a workload when at least 10% of that workload's production calls to it in
  the window failed to deliver (`chronic_failure_rate`). Evidence carries the
  counts and the entries currently cooling.
- **A withdrawn roster model was retried every two minutes for six months.**
  Cooldowns were fixed-length, so `openrouter/elephant-alpha` accumulated
  68,166 consecutive failures in one ledger. `ProviderHealthTracker` now
  doubles the cooldown every ten consecutive failures, to a day at most; one
  success resets it. `somm doctor` lists "dead entries" (100+ failures, no
  success in a week). The default OpenRouter roster drops the three models
  that had been dead since spring.
- **The project running the loop was missing from the fleet registry.** Only
  a client registered a ledger, so a project graded by `somm loop run` but
  whose clients predate the registry did not appear in `somm doctor --global`.
  `somm loop run` and `somm loop install` register the ledger they run against.

### Added

- `somm inbox show <id>` prints one recommendation with its evidence;
  `somm inbox dismiss` takes several ids; `somm inbox list` shows the date each
  recommendation was created, so a stale one is visible as stale.

## [0.17.1] — 2026-10-12

### Fixed

- `somm loop status --project X` and `somm alias seed --project X` were
  rejected: `--project` (and `alias`'s `--global`) were declared only on the
  parent command, so they had to precede the subcommand. Both placements work
  now, and a flag given before the subcommand is no longer clobbered.
- `somm loop install` resolved `somm` from `PATH`, so a timer installed from a
  project's own venv could point at a different checkout. It now prefers the
  `somm` beside the interpreter running the install.

## [0.17.0] — 2026-10-12

A census of this machine's fleet in October 2026 set the agenda. The shared
ledger held 1.7 million calls since June and showed zero recommendations, zero
evaluations, zero samples — and could not have shown otherwise, because the
mirror never carries those tables. One project's own ledger told the rest: its
loop had run inside its web process, graded 7,281 samples, emitted 21
recommendations that nobody actioned, and stopped on 2026-09-19 when that
process did. 99.9% of the week's rows were written by clients two minor
versions behind; seven sibling tools queried `calls.sqlite` with their own SQL;
coding-agent attempts — the most expensive calls a project makes — were never
in the ledger. The sensor worked. The brain ran where a process happened to
host it, and the fleet view could not tell. This release is about making what
exists dependable and visible, and giving the fleet the surfaces it kept
rebuilding.

### Changed — BREAKING

- **Default models move off retired or stale ids.** `claude-haiku-5-5` (was
  `claude-haiku-4-5-20251001`), `gpt-6-luna` (was `gpt-4o-mini`),
  `deepseek-flash` (was `deepseek-chat`, retired July 2026), `gemini-3.8-flash`
  (was `gemini-2.5-pro`, now gated to prior accounts). Pin the old id in
  `[tool.somm]` or the `SOMM_*_MODEL` variable if you depend on it.
- **Anthropic requests omit `temperature` on Claude 4.7 and later**, which
  reject sampling parameters, and send `cache_control` (automatic prompt
  caching) on every request. `SOMM_ANTHROPIC_AUTO_CACHE=0` opts out.
- **The intelligence-loop workers moved** from `somm_service.workers` to
  `somm.workers`; `somm_service.workers` and `somm_service.inprocess` remain as
  shims that resolve to the same modules.
- **Harness result envelope is version 2.** Additive fields only; see below.
  `validate_request` now fails closed on request fields a harness cannot honor
  (`max_turns` on Codex, `agent` on Claude Code, `session_id` without resume,
  `prompt_via_stdin` without stdin support), where it used to drop them.
- **OpenRouter exhaustion no longer writes sentinel model names**
  (`*all_cooled`, `*roster_exhausted`) into the ledger; those rows carry an
  empty model and the reason in `error_kind`/`error_detail`. Older rows are
  reported by `somm doctor` and excluded from per-model rollups.
- **Removed knobs** that were parsed and never read: `busy_timeout_ms`,
  `min_days_between_regrades`. `SOMM_SCHEMA_STALE` is gone — it was never
  raised; older clients writing into a newer ledger is how the fleet works.

### Added — the loop as a command

- `somm loop run [--force] [--only W] [--all-projects] [--json]`: one pass of
  the workers that are due (intel daily, grading always, recommendations
  weekly), heartbeats recorded, no service required.
- `somm loop install [--every 15min]` writes the shared `somm-loop@` service
  and timer templates plus a per-project drop-in naming the ledger
  (`SOMM_DB_DIR`), and enables the timer; `somm loop status|uninstall`.
- `somm doctor` prints the loop's state for its ledger and for every
  registered project ledger (`DORMANT`, `idle`, or evals / recommendations /
  last worker success); on the mirror it says so instead of calling an absent
  table dormant. The startup warning for an opted-in-but-ungraded workload
  points at `somm loop`.
- The proposal units under `deploy/systemd/` for shadow-eval and agent are
  removed in favor of the command; the exhaustion alarm stays.

### Added — harness envelope 2 and the attempt in the ledger

- `HarnessResult.model` (served model from Claude's `modelUsage`, OpenCode's
  `metadata.model`, Pi's message), `harness_version`, `duration_ms`, `turns`,
  `retry_after_s`, `envelope_version`, `as_dict()`.
- Outcomes `input_error`, `agent_blocked` (the agent's `<stuck>` escape
  hatch), `interrupted` (no terminal event, unclean exit). Claude seat limits
  with a stated reset are `rate_limit` with `retry_after_s`; without one,
  `budget_exhausted`; `--max-budget-usd` and `terminal_reason` are read.
- `harnesses.record_attempt()` and `run(..., record=True)` /
  `inspect(..., record=True)` write one `calls` row per attempt
  (`origin="harness"`, provider = harness name, reported cost when the CLI
  states one, session and correlation ids).
- `BaseHarness` template; adapters shrink to their native parsers. `start()`
  scrubs the seat's API key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`), layers
  `HarnessRequest.env`, honors `start_new_session`; handles carry
  `started_at`. `capability_profile(name)` returns the versioned record.
- Usage aliases: Codex `cached_input_tokens`/`reasoning_output_tokens` and
  Claude's three-way prompt split appear under portable names.

### Added — read API, fleet doctor, retention, aliases

- `somm_core.read.search_calls` (one query behind `somm tail`, MCP
  `somm_search_calls`, `/api/calls`), `spend_today`, `fleet_summary`, with a
  published additive key set. `docs/read-api.md`.
- `somm doctor --global` reads the shared ledger; both scopes print the fleet
  section: rows per (project, client_version), loop state, sentinel rows,
  provider spelling drift, unaliased routes.
- `somm prune --older-than DAYS [--dry-run] [--vacuum]`: calls and their
  samples, updates, and eval results past a retention window. Memory tables
  are never touched.
- `somm alias list|seed|set` and `somm_core.aliases`: rule-derived canonical
  ids (`[1m]` suffixes, OpenRouter tiers, `claude-cli`/`claude_cli` onto
  `anthropic/`), models.dev canonical ids, manual overrides; seeded on every
  intel refresh; the sommelier stops ranking spellings as separate models.

### Added — providers and intel

- OpenRouter is `OpenAICompatProvider` plus roster cycling: `messages`,
  `tools`, `tool_choice`, `response_format`, and `reasoning_effort` reach it
  (they were silently dropped), and `usage.cost` is recorded as a reported cost.
- One HTTP error ladder (`errors.classify_http_status`, `classify_body_error`,
  `retry_after_seconds`) for every provider; Ollama's daemon-down and
  model-not-pulled errors join the taxonomy; a 429 mid-stream keeps its
  `Retry-After`.
- `reasoning_tokens` on `SommResponse`, `SommResult`, and the ledger (schema
  24), from OpenAI-compatible `completion_tokens_details` and Anthropic's
  `output_tokens_details.thinking_tokens`; DeepSeek cache hits count as cache
  reads. `calls.client_version` records which somm wrote each row.
- Anthropic: `reasoning_effort` → `output_config.effort`; a `json_schema`
  response format → `output_config.format` (structured outputs).
- Structured output: DeepSeek declares JSON mode; every OpenAI-compatible
  provider steps down the `response_format` ladder when an endpoint rejects it
  and keeps the lesson (#36). `generate_structured` distinguishes a delivery
  failure (empty, errored, exhausted) from a schema failure (#37);
  `SommStructuredError` carries `last_raw`, `last_error`, `last_outcome`,
  `delivery_failure`. `extract_structured(with_result=True)` returns the
  `SommResult` so callers stop re-reading the ledger to learn who served it.
- `generate()`, `agenerate()`, and the structured wrappers take
  `observation_role` and `source_call_id`, so a caller's own shadow or judge
  call is recorded as one — kept out of rollups, budgets, and
  recommendations like the worker's — and linked to the call it grades.
- models.dev (MIT) joins the model-intel sources for first-party providers,
  with cache/reasoning prices, modalities, reasoning dials, structured-output
  and tool flags, release dates. The static floor and the bundled LiteLLM
  snapshot are refreshed to the October 2026 lineup.
- OTel: ingest reads current GenAI semconv names (`gen_ai.provider.name`,
  `gen_ai.usage.cache_read/cache_write.input_tokens`,
  `gen_ai.usage.reasoning.output_tokens`, `gen_ai.response.time_to_first_chunk`)
  beside legacy and OpenInference spellings; the exporter emits both.

### Fixed

- The request rebuilt after a `pre_call` hook dropped `reasoning_effort`.
- `stream()` fired no `on_error` and recorded no `error_detail`; `embed()`
  skipped the fail-closed budget gate and named the wrong provider in alerts.
  All three paths now share one unpacker and one recorder.
- Gemini overwrote the first-class `reasoning_effort` with its default.
- The dashboard and `/api/recommendations` listed every project's inbox from
  a shared ledger.
- A v9 database whose `commission_id` was already dropped by the pre-atomic
  migration runner wedged on 0010 forever (#44).
- Cost provenance re-read `plans.toml` and ran a `model_intel` query on every
  computed call; both are cached (`somm_core.cost`).
- Two tests depended on the environment (a `TMPDIR` inside a git checkout; a
  fixed calendar date that aged out of a 90-day window).
- Doc drift: 14 MCP tools (roster and package said 10); the referenced-but-
  missing `SOMM_STRUCTURED_OUTPUT_FAILED` page; eleven undocumented env knobs;
  `somm_service` importing `spend_today` from the CLI.


### Added — carried from the unreleased 0.16.x line: pinned-only CLI executors, and honest seat telemetry

Pinning a CLI seat now reaches it. `claude-cli` and `codex-cli` are built as
*pinned-only* providers: still absent from the default routing order — a seat
is pinned precisely to leave the metered chain — but constructed and reachable
by name, so `generate(provider="claude-cli")` no longer raises "not
configured" for a caller whose chain does not list it. A provider already in
the chain always wins over a pinned-only copy, so one name is one instance.
`SommLLM.all_providers()` reports both sets.

Three things a seat call now records honestly:

- **Reported cost beats computed cost.** `SommResponse.cost_usd` carries what
  a provider says it charged; the claude CLI reports `total_cost_usd` per run.
  Recording a token-derived estimate next to a real invoice figure was a
  downgrade. Such calls store `cost_basis = "reported"` and
  `cost_source = "provider:<name>"`. Absent, the client computes as before —
  never $0.
- **The whole prompt is counted.** Anthropic splits the prompt across
  `input_tokens` (uncached only), `cache_read_input_tokens`, and
  `cache_creation_input_tokens`. Reading the first alone reported 3 prompt
  tokens for a call billed 6,429, which made seat telemetry useless for any
  comparison against a metered provider. `somm_core.parse.anthropic_prompt_tokens`
  sums all three; malformed usage contributes zero rather than raising.
- **`generate()` records its call site.** The embed and stream paths already
  did; the busiest path — and the one a cost question actually lands on — did
  not.

### Added — seat model and flags are configuration

`claude_cli_model` and `claude_cli_extra_args` in `[tool.somm]`, or
`SOMM_CLAUDE_CLI_MODEL` / `SOMM_CLAUDE_CLI_ARGS`. Env args are shell-split so
`--tools ''` survives as a flag with an empty value; a plain split would drop
it and silently restore the ~28k-token per-process preamble those flags exist
to remove.

### Added — call-site capture (schema 23)

A workload name says what kind of work a call is; it never said which code
asked for it. Without that, telemetry and static analysis describe the same
fleet in two vocabularies that cannot be joined — an audit has the file and
line, somm has the workload and the outcome, and nothing links them.

`calls.call_site` now records the innermost stack frame outside somm as
`path:line`, repo-relative and repo-qualified (`acme-service/ingest/tools.py:88`)
so it joins to a static scan. The default provider walks out by module name
rather than a fixed depth; `somm.hooks.set_call_site_provider()` replaces it,
mirroring `set_correlation_provider` — a dispatcher or job runner that invokes
somm on behalf of code elsewhere knows the real site better than the stack
does. A provider returning `None` disables capture.

Measured at 0.62 µs per call. The column is nullable with no default: rows
written before capture existed are honestly unknown, and an empty string would
read as an answer.

One limit worth knowing: the default records the innermost *caller*, which for
code reaching somm through an adapter is the adapter, not the logic that chose
the workload. That is still a repo and a module — enough to join — but callers
wanting the true site should install their own provider.

### Added — two `somm doctor` checks

- `call_site coverage` over the trailing 24h, so it is visible whether capture
  is actually working.
- Workloads with at least 100 calls and no declared `output_schema_json`.
  Not a health failure — a workload runs fine without one. It is an evaluation
  gap: with no declared output contract, nothing downstream can decide whether
  a fixture could falsify the workload's result, so held-out grading stays a
  guess. On the author's own fleet this check flags 35 workloads, including
  every one of the ten busiest.

## [0.16.0] — 2026-08-19

### Changed — BREAKING: a pinned `provider`/`model` no longer falls back silently

Naming a `provider` and/or `model` on a call now means **serve it with that or
fail**. Previously a pin was "try this first": when the pinned target errored,
somm rescued the call through the router chain, dropped the pinned model name,
and answered from whatever provider was healthy. The result carried the
substitute's attribution, so a caller who chose a model could get — and be
billed for, and record telemetry against — a different one, with nothing in the
return value saying the choice had been overridden.

That default was the wrong trade. Silent substitution is unexplainable in
production ("why does this workload sometimes cost 40× more?"), and it quietly
invalidates every measurement somm exists to produce: `somm bench`, `somm eval`,
the `somm_compare` and `somm_replay` MCP tools, and any panel judge grading on
named models. Pins are now sticky everywhere by default.

On a failed pin, the call returns `outcome=UPSTREAM_ERROR` with the **pinned**
`(provider, model)` preserved on both the `SommResult` and the telemetry row,
and `error_detail` names the escape hatch.

Opting back in, for callers who would rather have an answer from *some* model
than none (batch workers that must not lose a run when one provider drops):

- `generate(..., allow_fallback=True)` — also on `agenerate`,
  `generate_structured`, `agenerate_structured`, `extract_structured`,
  `aextract_structured`, and as `somm bench --allow-fallback`.
- `SOMM_PINNED_FALLBACK=1` / `Config.pinned_fallback` — process-wide, restoring
  the pre-0.16 default without touching call sites.
- `SommChatModel(somm_allow_fallback=True)` for the LangChain adapter.

Unaffected: calls with no `provider` pin route exactly as before, and an
explicit `model=` without a provider still rides unchanged across every
provider the chain tries — the chain has never substituted the model there.
Workload policy `fallback` chains are explicit configuration and keep working.

`no_fallback=True` is now the default and is kept as a deprecated alias. It can
only ever *force* stickiness: `no_fallback=False` does not re-enable rescue,
because the `no_fallback=bool(args.provider)` idiom in existing call sites meant
"don't rescue", never "please substitute". Use `allow_fallback=` for that.

## [0.15.0] — 2026-08-18

### Added

- **`reasoning_effort` on every generate path** — DeepSeek v4 accepts
  `none|minimal|low|medium|high|xhigh|max` on flash as well as pro and spends
  reasoning tokens accordingly, which somm could not express and whose
  capability map said the opposite of what the API does, classifying anything
  matching `-flash` as non-thinking by name. The budget now travels on
  `SommRequest` and reaches the OpenAI-compatible payload only when set, so
  providers that do not know the field never see it. Families whose reasoning is
  a request dial rather than a property of the name are listed separately and
  are never filtered out of a thinking workload: what decides is the effort on
  the request, not the suffix on the model. `SommLLM.generate`, `agenerate`,
  `generate_structured`, `agenerate_structured`, `extract_structured` and
  `aextract_structured` all take it, and `somm eval run --reasoning-effort`
  exposes it, which is the point — a model cannot be compared against itself at
  different budgets if the runner has no way to say which budget it wants.
- **`somm eval` (`promote-call`, `import`, `run`)** — a durable eval dataset
  built from what already happened rather than from fixtures. `promote-call`
  copies a sampled production call into a dataset, `import` takes reviewed
  JSONL prompt/expected-response pairs, and `run` replays a workload against
  the dataset and records the result as an eval run.

- **Public `call_updates` recording API (`somm_core.Repository`)** — the
  `call_updates` table (late-arriving metadata about immutable `calls` rows)
  gains its first general write surface: `record_call_update(call_id, field=,
  value=)` appends one typed update row, and
  `record_call_updates_for_correlation(correlation_id, field=, value=,
  include_children=True)` stamps an update onto every call attributed to an
  external unit of work via `correlation_id` (hierarchical
  `<id>:...`-namespaced descendants included by default, e.g. fab's
  `<job_id>:attempt:<idx>`), returning the linked call ids. The existing
  `record_outcome_update` now delegates to `record_call_update`. This is how
  downstream systems (fab's bridge, for one) link a job's terminal semantic
  outcome back to the calls that served it.
- **`somm doctor --max-exhausted-rate FRACTION`** — trailing-24h
  `SommProvidersExhausted` rate check, suitable for a cron/timer. `somm
  doctor` always prints the rate; the flag makes doctor exit nonzero above
  the threshold. Added after finding a month-long exhaustion storm (July
  2026, one adopter project: 90%+ call failure for a week) had no automated alert — see
  `docs/incidents/2026-07-provider-exhaustion.md`. A proposed (not
  installed) systemd timer for it lives in `deploy/systemd/`.

- **Workload handlers (`somm.workloads`)** — a workload is a unit of work, not
  necessarily an LLM call. Every workload now has a **kind**; the default is
  `llm` (the provider chain, unchanged), and a project may register other kinds
  and bind workloads to them:

  ```python
  from somm import workloads
  workloads.register(MyHandler())
  workloads.bind("triage", "my-kind", some="config")
  ```

  A handler implements `kind` and `serve(WorkloadRequest) -> WorkloadResult |
  None`. Returning `None` declines and the provider chain answers exactly as
  before; a handler that raises is treated as one that declined, so binding a
  handler to a live workload cannot make things worse than they already were.

  Handlers may be published from other packages through the new
  `somm.workload_handlers` entry-point group, loaded on demand. **somm depends
  on no particular kind** — the first non-LLM kind, `chip`, is published by fab.

  A handler-served call records the kind as its `provider` and source, so it sits
  in the same `calls` table as model-served calls for the same workload id and
  the two are separable by a `GROUP BY`. That is the point: "should this workload
  still be an LLM call?" becomes a query rather than an argument, and a workload
  can climb from a plain LLM call toward deterministic behavior on evidence.
  See `docs/workload-handlers.md`.

  Dispatch runs at `pre_call` priority 50 — after redaction, which must see the
  outbound text first, and after the response cache, since a cached answer is
  cheaper than any handler. That wiring is somm's own; a handler author never
  touches hooks.
- **Async embeddings**: `SommLLM.aembed()` makes the existing instrumented
  embedding path awaitable without caller-side thread wrappers, preserving
  sync telemetry and explicit model pins. Non-Ollama-first provider
  configuration now fails loudly on the async path instead of being silently
  overridden by the currently Ollama-only implementation.
- **Native async client API**: `SommLLM.agenerate()`, `astream()`,
  `agenerate_structured()`, and `aextract_structured()` let async applications
  use Somm without caller-side thread wrappers while preserving the existing
  synchronous routing, fallback, plan-governor, hooks, and telemetry path.
- **Honest local-cost provenance**: native Ollama calls now record
  `unknown/included/unknown` with source `local-included-unpriced` rather than
  presenting the backward-compatible numeric `$0` sentinel as computed
  marginal economic cost. Token telemetry remains intact for a future local
  resource-rate calculation.
- **Procedure outcome custody**: `record_procedure_outcome` writes a replay-safe
  Somm eval receipt carrying exact Milton/Chip/Spindle origin, explicit
  baseline and promoted implementation/profile/model/harness tuples, the Fab
  execution receipt, and the baseline plus post-promotion call/score. Both
  arms retain native Somm call IDs; Somm records the measurement while the
  external calibration consumer owns interpretation.
- **Endpoint-driven OTLP HTTP export**: installing `somm[otel]` and setting
  `SOMM_OTEL_ENDPOINT` to a full traces endpoint now activates the existing
  GenAI `post_process` span hook through Somm's plugin entry point. An unset
  endpoint remains a dependency- and thread-free no-op, while plugin-owned
  providers are flushed and shut down without taking ownership of manually
  supplied tracer providers.

### Changed

- **MiniMax M3 is the default hosted model and the first provider tried.**
  `gemma4:e4b` is no longer the default Ollama model in the client signature
  and MiniMax moves from priority 40 to 10, so a configuration that named no
  provider now reaches a hosted model first rather than a local one. The
  MiniMax default model moves M2.7 → M3. Projects relying on the previous
  order should set `provider_order` explicitly.

### Fixed

- Classify Codex's exact cybersecurity-filter termination as a refused harness
  attempt so supervisors can escalate it once instead of retrying an unchanged
  prompt as a generic failure.
- Reject known cross-provider model and harness combinations before launching
  a coding-agent process, while leaving unknown future model names compatible.
- Load the new outcome-custody exports lazily so importing `somm` remains
  within its startup budget, and require MCP 1.28.1 or newer to exclude known
  vulnerabilities in older releases.

## [0.14.0] — 2026-07-14

### Release status

- `0.14.0` remains beta/pre-1.0. The new harness API is public but may still
  evolve as additional task runners adopt it.

### Added

- **Reusable coding-agent harness API**: `somm.harnesses` executes one Claude
  Code, Codex, or OpenCode workspace attempt through a provider-neutral
  request, handle, capability, result, and outcome contract. It supports
  asynchronous outer supervision, synchronous one-shot execution, native
  session resume, safe-by-default permissions, JSON event normalization,
  final-text extraction, usage capture, and correlation IDs.
- **Explicit runner boundary**: harness execution remains independent of job
  queues, retries, watchdog policy, worktrees, verification, releases, and
  escalation, allowing Fab and other project runners to depend on Somm without
  introducing a reverse dependency.

- **Named key profiles** (`somm-core`): set `key_profile` in `[tool.somm]`
  (or `SOMM_KEY_PROFILE`) and provider keys resolve from
  `<NAME>_API_KEY_<PROFILE>` before falling back to `<NAME>_API_KEY`,
  AWS_PROFILE-style. Lets one environment hold several provisioned keys
  per provider (per product, team, or deploy stage) so provider
  dashboards attribute spend per profile. No profile set → behavior
  unchanged.

## [0.13.0] — 2026-07-11

### Release status

- `0.13.0` remains beta/pre-1.0. The release expands the service/proxy
  surface and serving telemetry, but does not declare stable public API, MCP
  contracts, service contracts, or migration semantics.

### Added

- **Serving performance rollups**: workload/provider/model stats now include
  p50/p95/p99 latency, p50/p95/p99 TTFT, TPOT, input/output/total token
  throughput, request throughput, prompt-cache read/write tokens,
  cache-read ratio, and goodput against workload SLOs for `max_p95_latency_ms`,
  `max_p95_ttft_ms`, and `max_tpot_ms`.
- **Benchmark CLI**: `somm bench latency` and `somm bench throughput` run
  normal instrumented calls and summarize latency, TTFT, TPOT, request
  throughput, and token throughput.
- **Prefix-cache advice**: `somm cache-advice` flags high-input-token
  workload/provider/model rows with low cache-read ratios.
- **Native structured-output hints**: `generate_structured()` now passes
  JSON Schema hints through provider requests for adapters that support
  native guided JSON generation while retaining validation and retry checks.
- **Service load metrics**: `/api/status` now includes one-minute call,
  token, failure, and active workload/provider/model counters.
- **Service proxy compatibility**: `/v1/messages` now supports Anthropic
  `stream: true` SSE responses, and `/v1/chat/completions` adds an
  OpenAI-compatible non-streaming chat gateway. Both paths use the same
  workload budget gate, timeout, body limit, auth, and `calls.sqlite`
  telemetry ledger.
- **Spend read API**: `/api/spend/today` returns current UTC-day spend by
  workload for the service project, including effective daily budget caps.

### Changed

- CI now exposes the release-version gate as a standalone `release-gate` check
  so branch rulesets can require the 0.x/1.0 guardrail directly.

## [0.12.0] — 2026-07-10

### Release status

- `0.12.0` replaces the mistakenly published `1.0.0` release. somm remains
  beta/pre-1.0: the system is usable and published, but its public API, MCP
  tools, service contracts, and migration semantics are not yet being declared
  stable.
- Added a CI and PyPI-publish release gate that blocks future `1.x` versions
  unless the repo contains an explicit `docs/release/ONE_DOT_ZERO_GO_DECISION.md`
  readiness decision.

### Added — the brain and beta launch surface

- **Recommendation inbox apply loop**: CLI, MCP, and web actions can list,
  apply, and dismiss routing recommendations. Applying a recommendation now
  writes a workload policy revision, records the decision, marks the
  recommendation applied, and mirrors the decision to the global store when
  configured.
- **Plan/quota learning**: `somm plans --learn` derives observed ceilings from
  quota errors, records learned limit metadata in `plans.toml`, and lets the
  plan governor block providers whose learned limits are exhausted.
- **Model aliasing and canonical ranking** (schema v19): `model_aliases`
  canonicalizes equivalent model IDs across providers, dedupes sommelier
  candidates, carries score breakdowns, and applies prior decisions against
  the canonical model rather than one spelling.
- **Cross-project sommelier recall**: MCP-recorded decisions from one project
  can be cited by `somm_advise` in another project through the shared decision
  store.
- **Service read API and trace ingest**: the service exposes supported JSON
  status, calls, and sessions endpoints plus authenticated OTLP trace ingest
  for `gen_ai` spans. The dashboard also gained no-JS filters, session/trace
  depth, and recent-call listings.
- **Adoption CLI**: `somm status --json` emits a stable machine-readable
  status envelope, and `somm generate` provides a one-shot generation command
  with JSON success and error envelopes.
- **Postgres packaging extra**: `somm[postgres]` installs the Postgres driver
  dependency for shared deployments.
- **Security and performance gates**: CI now runs `pip-audit`, `zizmor`, and a
  performance budget script covering sub-30ms top-level import and sub-1ms
  warmed hot-path p50. CLI executors use a private per-call temp cwd, and
  parse/spool fuzz coverage exercises malformed input paths.
- **Service guardrails**: dashboard/read APIs require bearer auth or the
  same-origin loopback dashboard path by default; `/health` no longer exposes
  local paths; proxy and OTLP ingress enforce body/span caps; proxy dispatch
  runs off the event loop with service-controlled timeouts; MCP compare has
  fanout/token caps; adaptive parameter bumps require explicit auto-heal opt-in.

### Added — evals and the closed loop (Phase 3)

- **Shared grader module**: structural JSON overlap, text-similarity, and
  judge helpers now live in `somm_core.graders`, reused by the shadow worker
  and synchronous eval paths.
- **Durable eval datasets** (schema v16): `datasets`/`dataset_items`
  promote sampled production calls into explicit golden fixtures. CLI:
  `somm eval promote-call <call_id> --dataset NAME`; MCP:
  `somm_eval_promote_call`.
- **`somm eval run`**: runs a workload against a durable dataset, records
  `eval_results` + receipts, reports pass/fail, and exits nonzero below the
  threshold so it can serve as a CI gate.
- **Binary-rubric judge tier**: opt-in `ShadowConfig.judge` supports
  per-criterion binary judging and cheap multi-judge panels before frontier
  judges; judge cost is included in budget accounting.
- **Eval receipts and pairwise grading** (schema v17): structured
  `eval_receipts` rows back dataset runs, shadow judge receipts, and
  pairwise A/B grading without overloading `judge_reason`.
- **Eval→selection wiring**: sommelier candidate ranking now learns from
  judge/dataset eval scores using the same precedence as prompt promotion.
- **`somm optimize`**: propose-only prompt optimizer that reads failing
  graded calls, asks an LLM for a complete replacement prompt, forks a new
  immutable version, and labels it `proposed` without moving production.
- **Campaign harness** (schema v18): `somm campaign run` repeats durable
  dataset evals under a metric contract, records append-only keep/revert
  JSONL-shaped events, and stops on max rounds, token budget, or plateau.

### Added — the workload as an atomic unit (Phase 2)

- **Prompt label layer + forking** (schema v11): mutable named pointers
  (`production`/`staging`/`latest`) over the immutable content-addressed
  versions. `set_label`/`get_label`/`get_prompt(label=...)`; rollback is a
  pointer move recorded in append-only `prompt_label_history`; `fork_prompt`
  records lineage via `prompts.parent_prompt_id`.
- **Weighted-label A/B** (schema v14): a label can point to a weighted
  distribution; `SommLLM.prompt(label=, bucket_key=)` buckets
  deterministically (defaulting the key to the ambient correlation id, so a
  session sees a stable variant) while traffic splits by weight. `prompt_id`
  binding records which variant served each call.
- **`somm prompt` CLI**: `list/show/register/fork/diff/label/promote/score`.
  `promote` gates a label move on N graded calls above a mean score;
  `score` reports per-version eval rollups — closing the eval→promotion loop.
- **`generate_structured(prompt, schema=...)`**: returns
  `(validated_object, SommResult)` with corrective retry. Accepts a Pydantic
  v2 model, a JSON Schema dict, or a callable validator (`somm[pydantic]` /
  `somm[jsonschema]` extras). Raises `SommStructuredError` on exhaustion
  rather than a sentinel dict. Absorbs four fleet reimplementations.
- **New telemetry columns** (schema v12): `ttft_ms` (streaming
  time-to-first-token), `session_id`/`parent_call_id` (trace hierarchy),
  `cache_tokens_in`/`cache_tokens_out` (Anthropic/OpenAI prompt-cache usage),
  and `citations_json` (grounded-search citations). Best-effort capture that
  never affects routing.
- **Workload config revisions** (schema v13): constraint/shadow/policy
  changes append a snapshot to `workload_revisions` (the live row stays the
  router's fast-read path); `workload_revision_diff` and forward-only
  `rollback_workload`.
- **Per-workload routing policy** (schema v15): a workload carries its own
  declarative fallback chain, retry/backoff/deadline, and request timeout
  (`policy_json`), consumed by `generate()` when the caller doesn't override.
  The no-policy path is byte-identical. Absorbs the fleet's hand-rolled
  `generate_resilient`/pin-registry/custom-timeout wrappers.

### Added — the plugin loop (Phase 1)

- **Named-phase hook bus**: `somm.hooks` grows three lifecycle phases —
  `pre_call` (synchronous; may rewrite the request or return a
  `ShortCircuit` to serve the call without a provider — cache / guardrail
  territory), `post_call` (observe-only, inline), and `post_process`
  (observe-only, dispatched to a background worker so graders/exporters
  add no caller latency). `register_hook(phase, fn, priority)` with
  WordPress-style integer priority; sync + async hooks; every hook is
  exception-isolated and gets its own copy of the event; events carry
  `schema_version=1`. `add_call_observer`/`notify_call_observers` keep
  working. `somm.hooks` and `somm.plugins` entry-point groups load once
  per process.
- **Hooks fire on the call path**: `generate`/`stream`/`embed` fire all
  three phases. The no-hooks path is byte-identical and allocates nothing
  extra (guarded by an O(1) `has_hooks` check). A short-circuit records a
  normal telemetry row and, because it spends nothing, is allowed even for
  a workload at its daily budget cap.
- **Provider entry-point registry**: the long-advertised `somm.providers`
  entry-point group is now real — built-ins are `ProviderSpec`s and third
  parties register a spec (skipped-with-warning on import failure,
  built-ins winning name collisions). The default chain, `SOMM_PROVIDER_ORDER`,
  and `full=True` behavior are unchanged.
- **Four reference plugins** (`somm.plugins`, opt-in via `register()`):
  a response cache (`pre_call` short-circuit + `wrap(llm)` to populate),
  outbound PII/secret redaction (`pre_call`), a Slack/webhook notifier
  (`post_process`), and an OpenTelemetry span exporter (`post_process`,
  behind the new `somm[otel]` extra).
- **`somm plugin list` / `somm plugin info`** show reference plugins,
  active hooks, and the provider picture. `docs/plugins.md` is the
  plugin-author guide (phases, priorities, event schema, registration,
  worked examples, custom providers).

### Fixed — the scheduler's clock

- **Scheduler timestamp bug**: `due_at`/`locked_until` were written in
  SQLite's space-separated format but compared against Python
  `isoformat()` strings — lexicographically, `' ' < 'T'`, so any
  same-day future job read as due *now*. Same-day jobs re-fired every
  poll tick, leases never excluded concurrent runners within a day,
  and comparisons flipped at UTC day rollover. All comparisons now run
  in SQL with `datetime()` normalization (legacy-format rows still
  parse).
- **`worker_heartbeat` is real**: the table was never written, so the
  dormant-loop warning fired even while workers ran. Every scheduler
  tick, job execution, and manual `somm-serve admin` run now beats;
  the warning adds a staleness variant; `somm doctor` shows the table.

### Security

- **Web service auth**: `POST /v1/messages` (which spends real provider
  money) and recommendation dismiss/apply now require a bearer token
  (generated `0600` at `.somm/service_token`; `SOMM_SERVICE_TOKEN`
  overrides) or same-origin + `X-Somm-Local: 1` custom-header evidence.
  Previously any web page could `fetch()` these routes cross-origin —
  localhost binding does not stop CSRF-class requests. HTML responses
  gain a Content-Security-Policy; all responses gain nosniff/referrer
  headers.
- **MCP trust boundary**: recorded prompt/response bodies returned by
  `somm_replay`/`somm_compare` are wrapped in explicit
  untrusted-content envelopes (capped, truncation-marked) so a
  poisoned recorded response can't steer the calling agent unlabeled.
- **Secret scrubbing**: `calls.error_detail` redacts common credential
  shapes (OpenAI/Anthropic `sk-*`, AWS, GitHub, Slack, Google, generic
  api-key/bearer assignments) before persisting upstream error bodies.

### Added

- **Prompt→call binding**: `generate()`/`stream()`/`extract_structured()`
  accept `Prompt` objects, and plain-string prompts hash-match against
  the workload's registered versions (prompt ids are content-addressed),
  stamping `calls.prompt_id`. Grades and costs can finally attribute to
  prompt versions.
- **Wait-with-deadline on exhaustion**: `generate(..., wait=<seconds>)`
  (or `SOMM_WAIT_ON_EXHAUSTED`) sleeps with jitter until the routed
  chain's earliest cooldown expiry instead of instantly raising
  `SommProvidersExhausted` — cooldown storms stop producing failure
  storms. Default stays fail-fast, and the router's old implicit
  sleep-up-to-300s-without-opt-in is gone.
- **`somm workload add/list/show`**: workload registration from the
  shell, with `--from-example` templates — the command strict-mode
  error hints always promised. Every CLI hint now references a command
  that exists (regression-tested against the real parsers).

### Changed

- **Cross-project mirror on by default**: the local-only replication of
  calls/workloads into `~/.somm/global.sqlite` was opt-in and
  effectively dead (and auto-registered workloads were never mirrored
  at all — fixed). Env-resolved configs now default it on;
  `SOMM_CROSS_PROJECT=0` disables. Nothing leaves the machine.
- **Telemetry integrity**: spool files auto-drain at writer startup and
  every 10 minutes (rename-claimed, safe under concurrent drainers);
  the fleet registry self-prunes dead entries and refuses pytest tmp
  paths; projects run from a fresh cwd resolve their registered DB
  instead of fragmenting telemetry into a new `.somm`.

### Performance

- **Hot path**: `Repository` reuses one SQLite connection per thread
  (PRAGMAs once, fork-safe) instead of opening ~5 fresh connections per
  call; model prices are cached in-process for 10 minutes; registry
  writes throttle to once per process. Full-suite wall time dropped
  ~40% from connection reuse alone. somm-core gains its first dedicated
  test suite, including a zero-new-connections-per-call regression test.

## [0.7.1] — 2026-07-03

### Fixed — in-process workers no longer require the web stack

`start_inprocess_scheduler` moved to `somm_service.inprocess`
(workers-only import weight); importing it via `somm_service.app`
dragged in starlette, which broke SOMM_INPROCESS_WORKERS=1 in
environments that have the workers' deps but not the web server's.
Old import path re-exported for compatibility.

## [0.7.0] — 2026-07-03

### Added — online-eval sample capture (the missing half of the loop)

Shadow grading needs prompt/response bodies, but nothing ever captured
them — candidates piled up ungradeable. The library now captures
bodies at call time for workloads that opted into shadow eval (the
documented consent for body storage): deterministic per-call sampling
at the workload's `sample_rate` (applied once, at capture — the worker
no longer re-samples), never for `privacy_class=private`, oversized
bodies (inline images) skipped rather than truncated, and capture can
never break the call path. The shadow worker now considers only
captured candidates, so historical body-less calls age out instead of
churning into "samples not captured" results.

## [0.6.1] — 2026-07-03

### Changed — first PyPI release

Published to PyPI: `pip install somm` (+ `somm-service`, `somm-mcp`,
`somm-langchain`, `somm-core`, `somm-skill`). Packaging fixes for the
occasion: exact lockstep pins on inter-package dependencies
(`somm-core==X`), absolute links in package READMEs (relative links
404 on PyPI), and per-package trusted-publishing environments
(`pypi-<package>`) in the publish workflow — PyPI requires pending
publishers to be unique per (repo, workflow, environment). README
install instructions now lead with pip.

## [0.6.0] — 2026-07-03

### Added — payg budgets, burn rates, plan value, quota drift

- **PAYG budgets**: payg plans may now declare limits — self-imposed
  spend ceilings over calendar or rolling windows (LiteLLM-style
  budget + duration), denominated in real dollars. Same pacing math,
  same governor semantics: over-pace deprioritizes the provider,
  `enforce = true` hard-stops spending at the ceiling.
- **Burn rates**: `somm plans` reports per-provider real-dollar
  velocity (1d/7d/30d, smoothed $/day, projected month-end) — for
  PAYG there is no vendor window, so rate is the number that matters.
- **Plan value**: metered plans with `price = N` show the value
  multiple — notional list-price consumed this month vs what the
  subscription costs.
- **Quota drift detection**: declared quotas are guesses/marketing
  copy and vendors reset them without notice. `somm plans` warns when
  (a) usage exceeds a declared quota while calls keep succeeding (real
  limit is higher), or (b) recent 429-derived observed ceilings
  diverge >25% from the declared quota (limit moved).
- `LimitStatus.mode`, `BurnRate`, `payg_burn_rates`,
  `recent_ok_calls`, `Plan.price_usd_month` exported from somm-core.

## [0.5.0] — 2026-07-03

### Added — plan catalog + observed ceilings (keeping quota data honest)

Research finding that shaped this: as of mid-2026 **no major vendor
publishes a complete numeric limits table** for subscription plans
(MiniMax describes quotas as "agent counts", Anthropic as multipliers,
OpenAI hides its weekly cap), and limits change roughly monthly. somm
now handles that with three layers:

- **Bundled plan catalog** (`somm_core/data/plan_catalog.toml`, browse
  with `somm plans --catalog`): curated entries for known plans
  (MiniMax Token Plan tiers, Claude Pro/Max, ChatGPT Plus/Pro Codex)
  with per-entry `source` URL, `last_verified` date, and provenance
  notes that say plainly when a number is an estimate. plans.toml can
  reference an entry (`catalog = "token-plan-max"`) and inherit its
  limits; explicit `[[limits]]` always win; unknown references fail
  loudly.
- **Staleness warnings**: `somm plans` flags referenced catalog
  entries not re-verified in 90 days; RELEASING.md now requires
  re-verifying aged entries (and regenerating the pricing bundle)
  before each release.
- **Observed ceilings**: `somm plans` infers quotas empirically from
  your own telemetry — at each quota-429, trailing-window usage across
  the fleet approximates the binding limit; the median over
  burst-collapsed events is reported per window/unit. Ground truth
  that self-updates when vendors move the goalposts.

Historical provider-name spellings (`claude_cli`) are matched when
aggregating usage.

## [0.4.0] — 2026-07-03

### Added — billing plans: PAYG vs metered, with quota pacing

Providers bill in two fundamentally different shapes, and somm now
models both. **PAYG** (API keys): `cost_usd` is real marginal dollars.
**Metered** (coding plans, CLI seats): marginal dollars are ~0 inside a
recurring quota, `cost_usd` is notional list-price, and the scarce
resource is window headroom.

- `~/.somm/plans.toml` declares each provider's mode and, for metered
  plans, limits: calendar windows (`month` + `anchor_day`) or rolling
  (`5h`/`7d`/`1w`), quotas in `requests` / `tokens_*` / `usd_equiv`,
  a `soft_target_pct`, and optional `enforce`. Undeclared providers
  default: ollama → free, `claude-cli`/`codex-cli` → metered, API
  providers → PAYG. Malformed config fails loudly (pacing disabled
  with a warning) rather than silently ignoring a declared quota.
- **Fleet-wide accounting** (`somm_core.registry`): every
  `somm.llm()` init registers its DB in `~/.somm/registry.json`, so
  quota usage aggregates across all projects sharing an account —
  pacing computed against one project alone would understate burn.
- **`somm plans`** — per-limit usage in the current window with pace
  ratio (burn vs window elapsed) and straight-line projection;
  `--json`, `--project-only`.
- **Pace-aware routing** — the router consults a TTL-cached plan
  governor: over-pace providers are deprioritized (tried only after
  in-pace providers fail); an exhausted limit with `enforce = true` is
  skipped outright, and if every provider is blocked the call raises
  loudly with remediation hints. Pacing failures never take the call
  path down.
- **Plan-aware sommelier** — `somm_advise` candidates on metered
  plans carry a reason like "metered plan 62% used, pace 1.3x", so
  workload-model fit accounts for quota scarcity, not just price.
- One-line stderr warning (once per provider per process) when a
  metered plan is exhausted or past its soft target and over pace.

## [0.3.1] — 2026-07-03

### Changed — migration 0010 drops `calls.commission_id` (schema v10)

Completes the 0009 expand-contract. The dead column (all NULL, never
read) existed only so telemetry writers running pre-0.3 code survived
a migrated database; with long-running daemons restarted onto 0.3+,
the contract phase lands. Any straggler pre-0.3 writer fails its
INSERT and spills to the JSONL spool — recover with `somm drain-spool`
after restarting it.

## [0.3.0] — 2026-07-03

### Added — bundled pricing snapshot; cost tracking now works for every provider

`somm-core` ships `data/pricing_bundle.json` (~350 models, derived from
LiteLLM's community price file by `scripts/update_pricing_bundle.py`)
and a new `sync_bundled_pricing(repo)` that upserts it into
`model_intel` on library init. Existing databases get it too: rows
sourced from the old seed or a previous bundle are refreshed; manually
set or live-refreshed rows are never touched. A crc32 fingerprint in
`PRAGMA user_version` makes repeat syncs a no-op. Previously only a
handful of hand-seeded anthropic/openai models ever cost-tracked;
gemini, deepseek, minimax, perplexity, and openrouter paid models all
logged $0 forever. `_PAID_PROVIDERS` now covers all six paid providers
so missing pricing warns loudly.

### Added — `somm backfill-costs`

Recomputes `cost_usd` for historical calls logged at $0 whose
(provider, model) now has pricing intel, from the recorded token
counts. `--dry-run` reports without writing; `--since N` limits the
window. On a real production database this recovered ~$290 of
previously invisible spend in one command.

### Added — intelligence loop without a dedicated service

- `SOMM_INPROCESS_WORKERS=1` runs the somm-service scheduler (model
  intel refresh, online-eval grading, agent recommendations) inside
  the library process — no `somm serve` needed. Singleton per DB per
  process; requires somm-service installed.
- When online eval is configured but no worker has ever run, the
  library now prints a one-line stderr warning (once per DB per
  process) instead of letting sampled calls pile up ungraded silently.

### Added — `somm.hooks` extension surface

Neutral integration point replacing the previous hard-wired
soft-integration: `set_correlation_provider()` stamps an external id
(request/trace/job id) on every `calls` row, and `add_call_observer()`
receives an event dict after every generate/stream/embed call.
Integrations can also attach via the `somm.hooks` entry-point group.
Hook failures never break the call path. Schema migration 0009 adds
`calls.correlation_id`; the old `commission_id` column stays in place
(dead, all NULL) so telemetry writers still running pre-0.3 code keep
inserting against a migrated database — a future migration drops it
once no pre-0.3 writers remain.

### Fixed

- The MCP server and the shadow-eval worker now build the exact
  provider chain `SommLLM` builds (via the new
  `somm.client.build_default_providers`) — previously both wired only
  5 of 10 providers, so `somm_compare`/`somm_replay`/shadow grading
  could never reach gemini, deepseek, perplexity, or the CLI
  executors.
- `SommPrivacyViolation` (and the other user-facing error classes) are
  now exported from `somm` — `examples/private_workload.py` previously
  crashed with `AttributeError` at its own `except` clause.
- `SommStrictMode.code` is now `SOMM_WORKLOAD_UNREGISTERED`, matching
  the operator-facing message and docs page (was `SOMM_STRICT_MODE`,
  which matched neither).
- Local ollama 503 "server busy" (queue full) now cools for 5s instead
  of 30s — a momentary queue spike no longer instantly exhausts
  single-provider projects.
- Live-ollama tests skip embedding-only models and skip (instead of
  fail) when the server is contended.
- `somm-serve admin list-intel` empty-state hint printed a command
  that doesn't exist.

### Changed — docs & packaging

README rewritten around the full current surface (10 providers, 6
packages, tool calling / streaming / embeddings, full env-var table);
PLAN.md archived out of the repo with `docs/BLUEPRINT.md` as the
canonical design doc; TODOS.md folded into ROADMAP.md; 9 missing
`SOMM_*` error pages added; CONTRIBUTING/SECURITY/CODE_OF_CONDUCT,
issue/PR templates, ruff + Python-matrix CI, PyPI trusted-publishing
workflow, `py.typed` markers, and per-package READMEs added; all
package versions unified at 0.3.0 (PyPI publication deferred).

### Added — `somm-langchain` adapter package

New workspace package: `SommChatModel(BaseChatModel)` for LangChain /
LangGraph / `deepagents` apps to treat somm as their LLM substrate.

Thin adapter: extracts `SystemMessage`(s) into somm's `system` field,
translates the rest into somm-neutral messages (Anthropic-shaped),
unwraps OpenAI-form tool schemas to somm-neutral, calls
`SommLLM.generate()`, and returns a `ChatGeneration` whose `AIMessage`
carries `tool_calls`, somm provenance in `response_metadata`
(provider, model, latency, cost, stop_reason, call_id), and standard
LangChain `usage_metadata`.

`bind_tools()` supports the LangChain convention (tool_choice =
"auto" | "any" | "none" | "required" | "<tool_name>" | dict).
Failures surface as `RuntimeError` by default (so retry / circuit-
breaker middleware engages) or as an error-flagged `AIMessage` when
`raise_on_failure=False` for callers that prefer in-band error handling.

Driven by agent orchestrators running on deepagents. This is the
unlock that lets agent substrates go through somm.

13 new tests cover message translation in both directions, tool
binding, tool_choice variants, provenance metadata, and the error
modes.

### Added — Tool-calling (Anthropic + OpenAI-compat; agent substrate)

`SommRequest` gains `tools`, `messages`, `tool_choice`; `SommResponse`
and `SommResult` gain `tool_calls` and `stop_reason`. A new `ToolCall`
dataclass (`id`, `name`, `arguments`, `arguments_raw`) lives on
`somm_core` and is exported from the package init. All additions
default-safe — existing callers are byte-identical.

`AnthropicProvider` translates somm-neutral tool schemas to Anthropic's
`input_schema`, emits native `tool_choice`, and parses `tool_use`
content blocks back into `ToolCall` entries with `stop_reason` surfaced
for agent loops.

`OpenAICompatProvider` (covers `openai`, `minimax`, `openrouter`,
`deepseek`) wraps tools as `{type:function, function:{...}}`,
translates Anthropic-shaped multi-turn `messages` into OpenAI's
`tool_calls` + `role:tool` messages, and parses tool_calls back —
malformed JSON arguments surface as `arguments={}` with
`arguments_raw` populated rather than crashing the agent loop.
`finish_reason` normalizes to somm's neutral `stop_reason` vocabulary
(`stop→end_turn`, `tool_calls→tool_use`, `length→max_tokens`,
`content_filter→content_filter`; unknown values pass through).

`SommLLM.generate(tools=..., messages=..., tool_choice=...)` threads
the new fields end-to-end and surfaces `tool_calls`/`stop_reason` on
the returned `SommResult`. The router's empty-response gate now
treats a tool-use turn (empty `text` + non-empty `tool_calls`) as
valid — it would previously have been recycled as "transient empty"
and exhausted the chain.

Driven by agent orchestrators on `deepagents`, which mandate
tool-calling. Without this somm couldn't be the substrate for any
agent project. Full spec lives in
[docs/tool-calling.md](./docs/tool-calling.md).

### Added — Tool-calling rollout: Gemini, Ollama, capability seeding

Completes the provider sweep started above.

`OllamaProvider` gains tool support on `/api/chat` (Ollama 0.4+; the
box runs 0.20.x). Tools are sent in the OpenAI-shaped `tools` field and
multi-turn `messages` translate through the shared OpenAI translator
(Ollama mirrors that message shape). Response `tool_calls` parse back —
Ollama returns `function.arguments` already as a dict, so there's no
`json.loads` and no `arguments_raw` repair path. `done_reason` maps to
somm's neutral `stop_reason` (`tool_use` when tool_calls are present,
since Ollama reports `done_reason="stop"` even on tool turns). Ollama
has no `tool_choice` knob, so passing one raises `SommBadRequest` rather
than silently dropping it — the router then falls through to a provider
that can honor it.

`GeminiProvider` inherits tool support unchanged from
`OpenAICompatProvider`: Google's OAI-compat endpoint accepts standard
OpenAI `tools`/`tool_choice` and returns `tool_calls` in OpenAI shape,
so no native `functionDeclarations` adapter is needed. The stale "use
the native endpoint for function calling" note in `gemini.py` is
corrected.

Capability seeding for the `tools` capability: `model_has_capability`
gains a name-hint `tools` branch (Claude 3+, GPT-4+/5+, Gemini 1.5+,
Llama 3.1+, Qwen 2.5+, DeepSeek-Chat, Mistral/Mixtral, o1/o3/o4) and
the seeded `model_intel` frontier rows now declare `{"tools": true}`.
Unknown models still fall through as capable (None = allow); there is
no negative case — a provider that genuinely can't serve tools raises
at call time. This makes `capabilities_required=["tools"]` workloads
(deepagents orchestrators) route positively to tool-capable models.

`SommLLM.generate()` now hashes `messages` for `prompt_hash` when a
multi-turn call is made, instead of the ignored `prompt` placeholder —
so replay/cache/dedup keys off the real conversation.

With Gemini and Ollama landed, every shipping provider supports tools;
no adapter silently drops a `tools=` request — unsupported features
raise loudly. Dedicated tool-call telemetry columns and streaming tool
calls remain deferred by design (see ROADMAP.md).

### Fixed — WriterQueue drains pending calls on normal process exit

`WriterQueue`'s background thread is daemon, so Python's interpreter
shutdown killed it without giving it a chance to finish its current
batch — calls submitted in the last ~100ms of a script's lifetime
vanished entirely, not even spilled to the JSONL fallback (spill only
fires on a *drain failure*, not on writer-thread death).

`start()` now registers an `atexit` hook that flushes + stops the
writer on normal shutdown. atexit runs while the daemon thread is
still alive, so the flush completes cleanly. Idempotent against
explicit `close()` calls; tolerates partial-teardown errors silently
so it never blocks process exit.

This was caught in a sibling project's evaluation runs where
short-lived comparison scripts were losing telemetry rows.

### Added — `no_fallback` for pinned-or-bust evaluation runs

`SommLLM.generate(..., no_fallback=True)` suppresses the normal pinned-call
rescue path. When a `provider` is pinned and the upstream fails, instead of
silently routing to the next provider in the chain, the call returns with
`outcome=UPSTREAM_ERROR` and the *pinned* (provider, model) preserved on
the `SommResult` and `calls` row.

Driven by the same sibling-project finding that exposed the
adequacy-frontier gap: when running an A/B comparison between two models on
the same workload, the rescue path makes failures invisible — you see a
result tagged with the pinned model that was actually produced by the
fallback. This invalidates the experiment.

Default behavior is unchanged: production workloads still fall through to
the chain when the preferred provider transiently fails.

### Added — adequacy frontier per workload (schema v6)

Driven by sibling-project demand (a parsing workload where
some models we have at our immediate disposal struggle and the question
"is this model performing adequately, or should we go shopping?" was
hard to answer from telemetry alone).

- **`FailureClass` classification on `Outcome`.** Splits the existing
  outcome enum into capability signals (model unfit: `bad_json`,
  `off_task`, `empty`) vs. detractors (provider/network flaky:
  `timeout`, `rate_limit`, `upstream_error`). Available as
  `Outcome.failure_class`, `.is_capability_signal`, `.is_detractor`,
  and via the SQL view `v_calls_classified` for direct queries.
- **Three new workload constraint columns** (nullable; null = no opinion):
  `max_p95_latency_ms` (timeliness ceiling), `max_capability_failure_rate`
  (model-traceable failure ceiling, 0–1), `max_cost_per_call_usd`
  (cost ceiling). Set via `register_workload(...)` or
  `Repository.set_workload_constraints(...)`.
- **`Repository.workload_frontier(workload_id)`** — per-(provider, model)
  rollup with capability vs detractor counts kept separate, p50/p95
  latency over ok calls only, mean cost per ok call, and fitness flags
  per constraint. Sorted fittest-first (capability_failure_rate asc,
  then mean cost). Cleanly distinguishes "the model can't do this work"
  from "the free tier was rate-limiting today."
- **`somm frontier --workload NAME`** CLI — read-only adequacy view that
  surfaces `UNFIT(cap)` / `UNFIT(slow)` / `UNFIT($)` flags only when
  the workload has the matching constraint set. Default 30-day window.

What this doesn't do: subjective quality scoring is intentionally out
of scope (lives in `eval_results`, populated by shadow-eval). The
frontier answers timeliness + error consistency + payload-validity,
which is enough to make "let's go shopping for a better model" a
visible state in the data.

Migration 0006 is additive (new columns nullable, new view replaces no
existing object). Pricing seed, sommelier ranking math, and existing
queries are unchanged.

### Added — empty-outcome diagnostics
- **`error_detail` + `error_kind="EmptyResponse"` on the EMPTY outcome.**
  Previously every `outcome='empty'` row in `calls` had both fields
  blank; cross-project audits had to inspect prompt/response bodies to
  distinguish the two empirical empty modes — openrouter
  `{"content": null}` (model never ran, sub-500ms, `tokens_out=0`) vs
  minimax-style all-`<think>` output (full latency, `tokens_out>0`,
  stripped to ""). Each EMPTY row now carries a hint
  (`no_content` when `tokens_out=0`, `stripped_empty` otherwise) plus
  `out_tokens`, `latency_ms`, `provider`, `model`. SQL triage works
  without joining samples:
  `SELECT error_detail FROM calls WHERE outcome='empty'`. Same payload
  flows through the `on_error` alerter event — previously
  `kind`/`detail` were both `None` for empties.

### Fixed
- Streaming path (`SommLLM.stream`) was constructing `Call(...)`
  without `error_detail`, silently dropping the field for all stream
  outcomes. Now declared and threaded through.

## [0.2.2] — 2026-04-20

### Added — sommelier quality

Driven by findings from a sibling project's captioner-selection
report.

- **Output-modality filter** — `AdviseConstraints.required_output_modalities`
  drops candidates whose output modality isn't a superset of the request.
  Excludes audio-gen models with image inputs (Lyria et al) from a
  captioning (`output=["text"]`) query. Reads from OpenRouter's
  `architecture.output_modalities`, the scalar `modality` field
  (`"text+image->text"`), or the new HF enrichment — whichever is
  populated first.
- **Meta-router exclusion** — `openrouter/auto`, `openrouter/free`, and
  `openrouter/auto-*` variants are filtered by default. These models
  pick a backend at inference time, so they're non-deterministic and
  inherit capability claims from whatever they route to. Opt in via
  `include_meta_routers=True`.
- **Inline blocklist** — `AdviseConstraints.exclude_models` accepts
  fnmatch-style patterns against `"<provider>/<model>"`, so callers
  can drop a bad candidate without waiting for a release.
- **Unknown-capability penalty** — models with unknown (not
  known-lacking) capabilities score by `×0.9` per unknown capability,
  so confirmed `vision✓` outranks unconfirmed `vision?`. Tunable via
  `AdviseConstraints.unknown_capability_penalty`; `1.0` restores pre-0.2.2
  behavior.
- **Prior-decision weighting** — candidates whose `(provider, model)`
  matches a prior decision are annotated (`prior(<project> <date>):
  chose — ×1.10`) *and* score-nudged. Positive nudge for clean priors,
  negative for priors whose `outcome_note`/rationale contains
  unreliability keywords (`unreliable`, `failed`, `struggled`, …).
  Both factors decay with age via exponential half-life (~90 days).
- **Deterministic tiebreaker** — candidates tying on score now sort
  predictably by `(shadow_score desc, last_seen desc, model asc)` so
  two adviser runs agree.
- **Smarter empty-result note** — when the candidate list is empty the
  `note` surfaces which filter ate them (e.g. *"Filtered out: 3 wrong
  output modality, 2 meta-router"*), not just a generic "loosen
  constraints" hint.

### Added — intel sources

- **HuggingFace `pipeline_tag` worker** (`HuggingFaceIntelWorker`).
  Opt-in via `somm-serve admin refresh-intel --hf` or
  `SOMM_ENABLE_HF_INTEL=1`. Fetches `pipeline_tag` + `tags` from the
  HF Hub, maps tags (`image-text-to-text`, `text-to-speech`, …) to
  input/output modalities, and merges under `capabilities_json.hf`.
  Supplements OpenRouter rows where `architecture.output_modalities`
  coverage is spotty. Non-fatal on 404s and rate limits.
- **`merge_intel_capabilities(repo, provider, model, delta)`** —
  shared helper for layering supplementary signals onto
  `capabilities_json` without clobbering the primary-source fields.
  Primary workers (OpenRouter, Ollama) keep using `write_intel`;
  enrichment workers (HF, future LMArena/LiveBench) use the merge path.

### Added — library

- **`sommelier.consult()`** — returns `ConsultResult`
  (`candidates`, `prior_decisions`, `note`) so Python callers get
  parity with the MCP `somm_advise` tool without going through MCP.
  The MCP wrapper routes through `consult()` for a single code path.
- **Keyword-fallback prior-decision recall** — `consult()` retries
  `search_decisions` per content word when the exact-substring query
  misses, so slightly-reworded questions still recall priors.

### Changed

- **`somm_advise` MCP tool** — extended with `required_output_modalities`,
  `exclude_models`, `include_meta_routers`, and
  `unknown_capability_penalty`. Default behavior changes: meta-routers
  are now excluded (opt in for the old default) and unknown-capability
  rows score lower than known-yes.
- **`capabilities.model_output_modalities(repo, provider, model)`** —
  new helper returning the modality set a model can produce, or `None`
  when we have no signal. Used by the output-modality filter.

## [0.2.1] — 2026-04-20

### Added — providers
- **Gemini provider** via the OpenAI-compatible endpoint (`GeminiProvider`).
  Activates when `GEMINI_API_KEY` is set; default model
  `gemini-2.5-pro`. Joins the default provider chain and the
  capability-aware router like any other adapter.
- **`SOMM_PROVIDER_ORDER`** env var — comma-separated override for the
  default provider chain (e.g. `"openrouter,minimax,ollama"`).
- **Ollama ergonomics** — `enable_think` (sets `"think": true` on
  reasoning-capable models) and `keep_alive` (default `30m`, pinned
  residency window to stop mid-chain cold-start outliers). Configurable
  via `SOMM_OLLAMA_THINK` + `SOMM_OLLAMA_KEEP_ALIVE`. Ollama + minimax
  both bump `num_predict` / `max_tokens` 3x (with a 1024 floor) so
  thinking-token budget doesn't eat the visible reply.

### Added — error visibility
- **Schema v5** — `calls.error_detail` column: bounded (512-char)
  operator-friendly description of non-OK outcomes
  (`{ErrorClass}: msg | http_status=X | body=…`). Written on every
  failed call; surfaced in doctor / stats / MCP `somm_search_calls`.
- **`SommLLM(on_error=callable)`** — fires inline on every non-OK
  outcome with a context dict
  (`workload / provider / model / outcome / error_kind / error_detail`).
  Default handler writes a one-line warning to stderr so failures are
  visible without log plumbing. Pass `on_error=lambda _: None` to
  suppress, or wire to logging / Slack / PagerDuty.
- **`_format_error_detail`** walks `httpx.HTTPStatusError.response` to
  capture the server's error body alongside the exception — no more
  opaque `UPSTREAM_ERROR` rows.

### Added — out-of-the-box cost tracking
- `seed_known_pricing(repo)` fires on `SommLLM` init, so non-zero
  `cost_usd` lands on the first call without a manual
  `somm-serve admin refresh-intel`. Ships with current Anthropic
  4.5–4.7 family IDs (`claude-haiku-4-5-20251001`,
  `claude-sonnet-4-6`, `claude-opus-4-7`) alongside prior snapshots.

### Fixed
- **OpenRouter pricing sentinel** — treat the `"-1"` / `-1` value
  OpenRouter uses for dynamic-priced models as unknown pricing
  (`None`) rather than ingesting it as "negative one dollar."
  model_intel + `somm_advise` now filter those entries correctly.
- **Parse resilience** — four new fallback parsers in
  `extract_json()` handle LLM output with literal C0 control bytes
  mid-string (`_strip_control_chars` + `_flatten_whitespace`).
  `extract_balanced` retries against the stripped text before giving
  up.

### Added — docs
- **`docs/intel-sources.md`** — prospective model-intel sources for
  the sommelier ranker (LMArena Elo, Artificial Analysis,
  canirun.ai, LiveBench, Open LLM Leaderboard) with stability +
  refresh notes.

## [0.2.0] — 2026-04-19

### Added — sommelier: model advisor + cross-project decision memory
- **`somm.sommelier`** — new module that ranks (provider, model)
  candidates from `model_intel` against free-form constraints:
  capability tokens (hard filter), price ceilings, provider
  whitelist, `min_context_window`, `free_only` shortcut, and optional
  `workload` hook that boosts candidates with shadow-eval evidence.
- **Schema v4** — `decisions` table + `Decision` dataclass. A
  decision captures a question, candidates considered, chosen
  (provider, model), rationale, and caller agent. `question_hash` is
  stable across whitespace + case so near-identical questions dedup.
- **Cross-project decision memory** — decisions are *always* mirrored
  to `~/.somm/global.sqlite` (not gated by `SOMM_CROSS_PROJECT`).
  Calls stay per-project for privacy; decisions cross over because
  advisory memory is useless without portability.
- **Three new MCP tools** on `somm-mcp` (now 10 tools total):
  - `somm_advise` — ranked candidates with per-factor reasoning.
  - `somm_record_decision` — persist the outcome of a sommelier
    conversation, auto-mirrored globally.
  - `somm_search_decisions` — recall by question / workload /
    provider, default scope is `global`.
- **`somm_recommend` cold-start branch** — when a workload has no
  shadow data, the tool now returns sommelier candidates + any
  prior decisions for that workload instead of an empty list.
- **`SOMMELIER.md` skill** in `somm-skill` — documents the
  recall → advise → record loop for coding agents, with guidance on
  when not to use it (hard user intent, hot loops, private
  workloads).

### Added — documentation
- **`RELEASING.md`** — canonical release checklist including the
  `docs/index.html` update step (previously a forgotten manual
  task).
- **`docs/BLUEPRINT.md`** — design blueprint for anyone building
  their own take: the six forces, the ten tables, non-obvious
  decisions, and an explicit "what to keep minimal if you're
  reimplementing" path. Intended for porters writing in other
  languages or with narrower scope.

## [0.1.1] — 2026-04-19

### Added — multimodal + capability-aware routing
- `SommRequest.prompt` accepts `str | list[dict]` — pass content blocks
  (text + image) following the Anthropic/OpenAI convention. All existing
  `prompt=str` callers keep working.
- Helpers in `somm_core.parse`:
  - `text_prompt(text)` — build a single-text-block list.
  - `image_prompt(text, image_bytes | url, media_type)` — build text +
    image content.
  - `infer_capabilities(prompt)` — scan for `"vision"` and future
    modality capabilities.
  - `prompt_preview(prompt)` — compact stringification that elides
    base64 image payloads for logs/samples.
  - `estimate_prompt_tokens(prompt, image_token_cost)` — per-image
    token addend shared across providers.
- `SommRequest.capabilities_required: list[str]` and `Workload.capabilities_required`:
  workload-level defaults + per-request overrides. The client merges
  these with auto-inferred capabilities before dispatch.
- Router filters the provider chain against
  `model_intel.capabilities_json` before any network call. Unknown
  models fall through as capable (no regression for untracked models).
- `SommNoCapableProvider` (`SOMM_NO_CAPABLE_PROVIDER`): raised when no
  provider in the chain can serve the required capabilities, carrying
  `(provider, model, reason)` skip triples for operator visibility.
- Schema v3 — `workloads.capabilities_required_json`. Additive
  migration; existing rows unaffected.

### Fixed
- Stale minimax tests aligned with live wire format: default model is
  `MiniMax-M2.7` and domain is `api.minimax.io` (prior commit had
  updated the adapter but left the assertions behind).

## [0.1.0] — 2026-04-19

Initial public release. Milestones D1–D7 as described below; see the
commit log for ordering. Not yet published to PyPI.

### Added — D1 — skeleton end-to-end
- uv workspace with 5 packages.
- Schema v1: workloads, prompts, calls, call_updates, samples, model_intel,
  eval_results, recommendations, provider_health, jobs, worker_heartbeat.
- `somm-core`: schema runner, typed models, SQLite repository, parse helpers
  (markdown fences, brace extraction, qwen2.5 double-quote, `<think>`-block
  stripping, content-addressed hashing).
- `somm`: `SommLLM.generate(prompt, workload, …)`, ollama provider, per-process
  writer queue with JSONL spool fallback on SQLITE_BUSY/disk-full.
- `somm-service`: starlette web admin on `localhost:7878` + `/health` +
  `/api/stats` + `/api/version`. XSS-safe rendering.
- `somm-mcp`: stdio MCP server with `somm_stats` tool.
- `somm-skill`: canonical SKILL.md for coding agents.

### Added — D2 — library breadth
- **Routing**: `ProviderHealthTracker` (SQLite-backed cooldowns, per-
  `(provider, model)` entries), `Router` (preference order + circuit
  breaker + bounded exhausted-sleep).
- **Provider adapters**: ollama, openrouter (free roster + cooldowns),
  minimax, anthropic (Messages API), openai (+ OpenAI-compat base for
  any Groq/Together/Fireworks/vLLM/LM Studio/custom gateway).
- **Streaming**: `SommLLM.stream()` with `<think>`-block buffered strip
  across arbitrary chunk boundaries. Native ollama streaming + SSE for
  OpenAI-compatible providers.
- **Prompt versioning**: content-addressed `register_prompt` with
  minor/major/explicit bump; `get_prompt(workload, version="latest")`.
- **`extract_structured`**: returns `dict | list` or
  `{"raw": text, "_somm_parse_err": True}`.
- **`provenance(result)`**: stable schema-versioned dict for stamping on
  output data rows.
- **`parallel_slots(n)`**: striped worker assignment across providers
  (renamed from `probe_providers` per DX review).
- **Error taxonomy**: `SommTransientError`, `SommRateLimited`,
  `SommAuthError`, `SommProvidersExhausted`, `SommStrictMode`,
  `SommPrivacyViolation`.

### Added — D3 — workers + web + CLI
- **Schema v2**: `shadow_config_json` column on workloads +
  `shadow_candidates` view (filters out private + already-graded).
- **ModelIntelWorker**: scrapes OpenRouter `/v1/models`, probes ollama
  `/api/tags`, seeds static pricing for anthropic/openai/minimax.
  Cost calculation from `model_intel` lands on every `.generate()` call.
- **ShadowEvalWorker**: opt-in per workload. Structural (JSON overlap) +
  text-similarity (bigram Jaccard) graders. Budget-capped per-workload.
  Privacy-gated at the view AND in Python.
- **AgentWorker**: emits `switch_model`, `new_model_landed`,
  `chronic_cooldown` recommendations with evidence; deduplicates against
  open recs.
- **Scheduler**: polls `jobs` table; atomic lease via `UPDATE…WHERE`;
  crash-safe; default jobs (model_intel 24h, shadow_eval 15min, agent
  7d). Daemon thread started by `somm serve`.
- **Web admin**: recommendations above charts. `GET/POST
  /api/recommendations`, dismiss/apply endpoints. Full XSS escaping.
- **CLI**: `somm tail --workload …`, `somm compare <prompt> --models
  p/m,p/m`, `somm doctor` (intel freshness + worker heartbeats +
  cooldowns). `somm-serve admin refresh-intel / list-intel / run-agent
  / run-shadow`.

### Added — D4 — MCP breadth
- MCP expanded from 1 tool to 7: `somm_stats`, `somm_search_calls`,
  `somm_recommend`, `somm_register_workload`, `somm_register_prompt`,
  `somm_compare`, `somm_replay`.
- `somm-mcp` CLI now builds the full provider chain from config.
- `somm_replay` enforces `SOMM_PRIVACY_VIOLATION` for
  privacy_class=private + errors clearly on missing-sample.

### Added — D5 — compat shims + examples
- `somm.compat.GenericLLMCompat`: drop-in for codebases with a
  `.generate(prompt, system, max_tokens, provider) -> LLMResult` shape.
- `somm.compat.openai_chat_completions`: OpenAI-SDK-compatible
  function. `provider/model` prefix picks a provider.
- `examples/`: `drop_in_wrapper.py`, `openai_swap_in.py`,
  `private_workload.py`, + README.

### Added — D6 — cross-project mirror
- Opt-in via `SOMM_CROSS_PROJECT=1` or
  `Config.cross_project_enabled=True`.
- WriterQueue post-batch mirrors calls to `~/.somm/global.sqlite`
  (configurable). Workload registrations also replicate.
- Mirror failures are isolated — primary writes never blocked.
- `somm status --global` reads the mirror with per-project stacked
  rollups.

### Added — D7 — OSS prep
- README.md, CHANGELOG.md (this file).
- `docs/errors/`: canonical pages for `SOMM_WORKLOAD_UNREGISTERED`,
  `SOMM_PORT_BUSY`, `SOMM_PROVIDERS_EXHAUSTED`, `SOMM_SCHEMA_STALE`,
  `SOMM_PRIVACY_VIOLATION`.
- `tests/test_blocklist.py` — CI guard against accidental internal-
  name leaks.

### Notes

- Privacy posture is PLAN-defined and test-enforced. No beacon
  telemetry; no prompt/response capture by default; file perms 0600/0700.
- Everything works offline with just ollama. Commercial providers are
  all opt-in.
- Not yet published to PyPI. License: TBD.
