# Configuration & Billing Plans

Everything works offline with just Ollama running. Commercial providers are opt-in via environment variables.

## Environment Variables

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
| `SOMM_ANTHROPIC_AUTO_CACHE` | `1` | top-level `cache_control` on every Anthropic request; `0` to opt out |
| `GEMINI_API_KEY` | — | enables Gemini (via OpenAI-compat endpoint) |
| `SOMM_GEMINI_MODEL` | `gemini-3.8-flash` | |
| `OPENAI_API_KEY` | — | enables OpenAI |
| `SOMM_OPENAI_MODEL` | `gpt-6-luna` | |
| `SOMM_OPENAI_BASE_URL` | `https://api.openai.com/v1` | for OpenAI-compatible gateways |
| `SOMM_OPENAI_ENDPOINTS` | — | extra named OpenAI-compatible endpoints, comma-separated: `name=URL [model=M] [key_env=VAR]` ([rented GPUs](./rented-gpus.md#calling-a-model-served-on-a-rented-box)) |
| `PERPLEXITY_API_KEY` | — | enables Perplexity (joins default chain after OpenAI when set) |
| `SOMM_PERPLEXITY_MODEL` | `sonar` | |
| `SOMM_HTTP_TIMEOUT` | `180` | seconds, every HTTP provider; `timeout=` overrides per call |
| `SOMM_BUDGET_FAIL_CLOSED` | `0` | `1` blocks calls once a workload's daily cap is reached |
| `SOMM_BUDGET_DEFAULT_CAP_USD_DAILY` | — | daily cap for workloads without an explicit one (fail-closed mode) |
| `SOMM_INPROCESS_WORKERS` | `0` | `1` runs the intelligence-loop scheduler inside a long-lived process |
| `SOMM_WAIT_ON_EXHAUSTED` | — | default seconds to wait when every routed provider is cooling |
| `SOMM_CLAUDE_CLI_MODEL` / `SOMM_CLAUDE_CLI_ARGS` | `claude-haiku-5-5` / — | seat model and extra flags (shell-split) for `claude-cli` |
| `SOMM_CLAUDE_BIN` / `SOMM_CODEX_BIN` | — | explicit path to `claude` / `codex` binary |
| `TYPESAFE_API_KEY` | — | enables `decide()` / `decide_many()` |
| `SOMM_DATA_BOUNDARY` | — | project's default data boundary (`local`, `zdr`, `subscribed`, `unvetted`) |
| `SOMM_BOUNDARY_PATH` | `~/.somm/boundary.toml` | route-tier overrides and boundaries |
| `SOMM_PLANS_PATH` | `~/.somm/plans.toml` | billing-plan declarations |
| `SOMM_REGISTRY_PATH` | `~/.somm/registry.json` | fleet registry of project ledgers (`SOMM_REGISTRY_ALLOW_TMP=1` for temp dirs in tests) |
| `SOMM_DB_DIR` | `./.somm` | project ledger directory |
| `SOMM_SERVICE_TOKEN` | `.somm/service_token` | bearer token for `somm serve` |
| `SOMM_SERVICE_PUBLIC_READ` | `0` | `1` exposes read API without a token |
| `SOMM_SERVICE_PROXY_MAX_BODY_BYTES` | `1048576` | proxy request body cap |
| `SOMM_SERVICE_OTLP_MAX_BODY_BYTES` / `_MAX_SPANS` / `_MAX_ATTR_CHARS` | `1048576` / `1000` / `2048` | OTLP ingest caps |
| `SOMM_MCP_COMPARE_MAX_MODELS` / `_MAX_TOKENS` | `5` / `1024` | `somm_compare` ceilings (`_ALLOW_EXPENSIVE_*`: `10` / `4096`) |
| `SOMM_CROSS_PROJECT` | `1` | mirrors calls and workloads to `~/.somm/global.sqlite`; `0` turns it off (decisions always mirror) |
| `SOMM_GLOBAL_PATH` | `~/.somm/global.sqlite` | global mirror file location |
| `SOMM_KEY_PROFILE` | — | named key profile (see below) |
| `SOMM_ENABLE_HF_INTEL` | `0` | `1` enables opt-in HuggingFace intel worker |
| `SOMM_OTEL_ENDPOINT` | — | OTLP HTTP traces endpoint (needs `somm[otel]`) |
| `SOMM_CLIMB_RECEIPTS` / `SOMM_GIPPER_RECEIPTS` | — / `~/.local/share/gipper/receipts` | receipts for `somm climb` / `somm gpu spend` |
| `SOMM_CHATGPT_AUTH_FILE` | `~/.config/somm/chatgpt.json` | ChatGPT OAuth file ([adaptive routing](./adaptive-routing.md)) |

## PAYG vs Metered Plans (`~/.somm/plans.toml`)

Not every provider bills per token. API keys are usually **PAYG** (`cost_usd` is an estimate of marginal spend, not a vendor invoice). Coding plans and CLI seats are **metered**: marginal dollars are ~0 inside a recurring quota, `cost_usd` is notional list-price, and the scarce resource is **window headroom**. Calls record `cost_basis`, `cost_kind`, `cost_accuracy`, `cost_source`, and `pricing_version`.

- **Local Ollama** calls record `cost_basis="included"` and `cost_source="local-included-unpriced"` (`cost_usd == 0` means no metered provider charge, not zero hardware/electricity cost).
- **Unknown prices** record `cost_usd = 0.0` with `cost_basis="unknown"` and `cost_source="unknown:no-price"`. Check `somm_core.cost.cost_is_known` rather than testing `cost_usd == 0`; run `somm backfill-costs` once pricing exists.

Declare plan shape machine-wide in `~/.somm/plans.toml`:

```toml
[minimax]
mode = "metered"
plan = "coding-pro"
soft_target_pct = 80    # deprioritize beyond this pace
enforce = false         # true: hard-skip the provider when a limit is exhausted

[[minimax.limits]]
window = "month"        # calendar month (anchor_day = billing reset day)
anchor_day = 12
quota = 40.0
unit = "usd_equiv"      # requests | tokens_in | tokens_out | tokens_total | usd_equiv

[[minimax.limits]]
window = "5h"           # rolling window
quota = 500
unit = "requests"

[gemini]
mode = "payg"
```

Or inherit from the bundled plan catalog (`somm plans --catalog`):

```toml
[minimax]
mode = "metered"
catalog = "coding-pro"   # limits inherited from bundled catalog; explicit [[limits]] win
```

`somm plans` reports current-window usage, pace projections, PAYG burn rates, metered value multiples, stale catalog entries (>90 days), and **observed ceilings** inferred from quota-429 telemetry. Providers not declared default to: `ollama` -> free, `claude-cli`/`codex-cli` -> metered, API providers -> PAYG.

## Ollama Residency & Timings

Set exact model IDs in `[tool.somm.ollama_keep_alive_by_model]` when chat and embedding workloads need different residency windows. Models absent from the table use `SOMM_OLLAMA_KEEP_ALIVE` (`""` delegates to the server; `"0"` unloads after the call). Ollama's native nanosecond phase timings appear under `routing_json.ollama_timing_ns`.

## Named Key Profiles

Set `key_profile = "research"` in `[tool.somm]` (or `SOMM_KEY_PROFILE=research`) so every provider key resolves from `<NAME>_API_KEY_RESEARCH` before falling back to `<NAME>_API_KEY`.

## CLI Seats (`claude-cli` & `codex-cli`)

`claude` / `codex` CLI executors are auto-detected when on PATH (plus `~/.local/bin`, `~/.npm-global/bin`, `~/.volta/bin`, `/usr/local/bin`, `/opt/homebrew/bin`), but never join the default routing order — invoke via `SOMM_PROVIDER_ORDER` or `generate(provider="claude-cli")`.

Pin model and flags per project:

```toml
[tool.somm]
claude_cli_model = "claude-opus-4-7"
claude_cli_extra_args = ["--tools", "", "--no-session-persistence"]
```

## Account-Scoped Quota Receipts (Claude & Codex)

- **Claude account scope:** For an explicit `SOMM_CLAUDE_QUOTA_RECEIPT`, a Fab launch receipt can attest that its quota observation belongs to the current login. Set `SOMM_CLAUDE_ACCOUNT_SCOPE_KEY` (>=32 bytes) in both launcher and reader, and optionally `SOMM_CLAUDE_QUOTA_INDEX` for automatic receipt selection.
- **Codex account scope:** Supply `SOMM_CODEX_ACCOUNT_SCOPE_KEY` (>=32 bytes) to `somm plans --windows-only --refresh-codex` so trusted collectors recognize the same personal ChatGPT Plus/Pro seat across hosts via an opaque HMAC. The scope key is excluded from the Codex process environment.
