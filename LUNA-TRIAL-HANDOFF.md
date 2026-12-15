# Somm Pages trial handoff

**Candidate:** branch `experiment/luna-project-pages`, based on `04f63eace1b2a4e24108ccde5f8d5a426683b785`.

## Reader path

Baseline: from the home hero, “See the components” opened the component map. To answer “where can I see what my first call recorded?”, the visitor had to find the ledger entry in a long contents list and read the reference. The checked baseline path was `/` → `components.html` → `#ledger`.

Candidate: the home hero’s “Inspect a local call” opens `#first-call`. The new section shows a real local Ollama `generate` result, the matching `somm status` roll-up excerpt, and an expandable Python/SQLite query for one underlying call. It explains that `status` aggregates calls and that `$0.00` for local Ollama does not measure hardware cost. The component ledger section links back to the example.

Changed routes/files: `docs/index.html` (home and new fragment), `docs/components.html#ledger` (cross-link), and `docs/style.css` (shared first-run layout and disclosure). No existing route or anchor was removed. Source edits are confined to the static Pages files; the handoff is at this repository root and is not part of `docs/`.

## Evidence and checks

- The specimen was generated with pinned local `ollama` / `qwen2.5:7b`, prompt `Reply with exactly: pong`; it returned `pong`. A fresh isolated `somm status --project docs-demo --since 1 --json` showed one successful `ping` group. A read-only SQLite join returned the matching call fields (`ollama`, `qwen2.5:7b`, 34 input tokens, 2 output tokens, outcome `ok`).
- Previewed under the GitHub Pages prefix `/somm/` at 390×844 and 1440×1000. The primary CTA reached `#first-call`; the ledger cross-link and return link worked. At 390px the document width stayed 390px; code blocks scroll internally where lines are long. The native `<details>` disclosure was opened by click.
- The Pages source is authored static HTML/CSS. The checkout has no site build or site-specific test command; the PyPI workflow is unrelated, so no project test suite was run for this content-only change. No public push or deployment occurred.

## Known first-run effects and limits

One early probe ran before HOME isolation. Somm read the normal-home plan configuration and printed a plan-quota warning; the probe’s pinned local prompt wrote only to `/tmp/somm-luna-first-call`, with cross-project mirroring disabled. I discarded that output and did not copy or repeat the warning contents. No settings were changed. All later Somm generation, status, and SQLite work used `/tmp/somm-luna-trial-home` as HOME and an isolated ledger, with mirroring disabled.

`uv run --offline` created the ignored repository `.venv/` from the locked workspace dependencies. A separate attempt to launch `somm serve` reported that optional `somm-service` is not installed; the Pages preview itself is static and worked. The example assumes the visitor has Ollama and the named model installed. The status JSON is explicitly an excerpt, and its latency/token values are specimen values that will vary. This remains a private, unreviewed candidate; no release safety or publication is claimed.
