# somm examples

Runnable examples showing common patterns for grafting somm into an existing
Python project. All examples use synthetic workload names (`ping`,
`contact_extract`, `qa`, `medical_extract`) — swap in your own.

## Setup

```bash
# Add from PyPI:
uv add somm
# or: pip install somm
```

### Zero-provider quick check (no API keys, no Ollama)

```bash
uv run python examples/offline_smoke.py
```

For the live-provider examples below, point somm at a local Ollama or enable
any commercial provider via env vars:

```bash
export SOMM_OLLAMA_URL=http://localhost:11434
export SOMM_OLLAMA_MODEL=qwen3:8b
# Optional commercial providers (all opt-in):
export OPENROUTER_API_KEY=...
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
```

## Examples

### `offline_smoke.py` — zero-provider end-to-end verification

Runs a deterministic stub provider through `SommLLM`, writes a real row to a
temporary SQLite ledger, and reads it back via `somm_core.read.rollup`.
Exercised in CI by `tests/test_examples.py`.

### `drop_in_wrapper.py` — replace a project's existing LLM class

Change **one import** to get telemetry + routing + cost tracking under your
existing call sites:

```python
# before:
from myproject.llm import FooLLM
# after:
from somm.compat import GenericLLMCompat as FooLLM
```

Shown: `.generate(prompt, system, max_tokens, provider)` drop-in,
`.probe_providers(n)` for parallel work striping, cost inspection.

### `openai_swap_in.py` — replace raw OpenAI SDK calls

Change one import + one function, keep the OpenAI-SDK response shape:

```python
# before:
from openai import OpenAI
resp = OpenAI().chat.completions.create(model="gpt-4o-mini", messages=[...])
# after:
from somm.compat import openai_chat_completions as create
resp = create(model="openai/gpt-4o-mini", messages=[...], project="my_project")
```

Shown: provider pinning via `provider/model` prefix, routed fallback,
somm-native cost + latency on the response object.

### `private_workload.py` — `privacy_class=PRIVATE` for sensitive data

Use for any workload you don't want egressing to upstream providers
(PII, PHI, private comms). The router enforces the gate; shadow-eval
skips private workloads; `enable_shadow()` raises `SommPrivacyViolation`.

## After grafting

Verify telemetry is landing:

```bash
somm status --project my_project --since 1
somm tail --project my_project
```

Stand up the dashboard:

```bash
somm serve --project my_project
# open http://localhost:7878
```
