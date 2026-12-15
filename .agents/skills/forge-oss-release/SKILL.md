---
name: forge-oss-release
version: 0.1.0
description: |
  The consistent open-source packaging + release standard for Lyra Forge OSS
  projects (vizier, somm, and future siblings). One repeatable path so every
  public package releases the same way and reads as one family: light-core +
  optional-extras dependency shape, pluggable proprietary bits, semantic
  versioning, CHANGELOG, minimal CI, a GitHub Pages site under docs/, and a
  tagged/released PyPI publish.

  Use when asked to "cut a release", "release this", "publish to PyPI", "set up
  CI", "make this repo public", "review release-readiness", or when creating a
  new Lyra Forge OSS repo. `vizier` and `somm` are the reference
  implementations — copy their shape, don't reinvent it.
allowed-tools:
  - Read
  - Write
  - Edit
  - Glob
  - Grep
  - Bash
---

# forge-oss-release — the Lyra Forge OSS release standard

A single, repeatable standard so every public Lyra Forge package releases the
same way and reads as one family. `vizier` and `somm` are the reference
implementations. Two modes:

- **New repo / going public** — scaffold the shape (§1–§4), then run the
  scrub gate before anything is pushed.
- **Cut a release** — run the checklist (§5).
- **Release-readiness review** — check §1–§5; the gaps are the work.

> **Public-repo hygiene (ALWAYS — the gate).** By default, NEVER name
> internal-only tooling in a public repo or its git history: the private
> fetcher (`downunder`), paper-retrieval (`paperboy`), `frank`, the `ivy` skill
> system, the `Lyra Forge` umbrella, or any private origin repo. Depend on
> *plug points* (an env var / a `FETCHER`-style callable), never on the private
> package by name — the OSS path always has a working default. `somm` and
> `weaver` are public and OK to reference. Before publishing, this must return
> nothing:
> `git grep -iE "downunder|paperboy|\bfrank\b|\bivy\b|lyra.?forge"`.
> **NEVER** blindly rename a substring — protect embedded matches (e.g.
> "Malofiej" contains "malo"; use a `malo(?!fiej)` lookahead).

### Optional non-public adapter exception

A public project may name and ship a reader or adapter for an optional system
that is not yet public only when all of these conditions hold:

- The public project's core install and default operation neither import nor
  require the optional system.
- The public project owns and fully documents a self-contained interchange
  contract; consumers do not need private source code to understand or test it.
- The adapter contains no copied private implementation, credentials, private
  URLs, or internal-only operational detail.
- Absence of the optional producer is represented as an explicit coverage gap
  or no-op, never as an installation or default-runtime failure.
- Public documentation accurately labels the producer's availability without
  linking to, fetching from, or disclosing a private origin.

This is a narrow interoperability exception, not a general disclosure
exception. Dependency direction remains one-way: an optional producer may
adopt the public contract, while the public package must stay independently
installable, testable, and useful.

## 1. Repository shape

- `LICENSE` (MIT) at root; `authors = [{ name = "Marc Lavallee" }]` in
  `pyproject.toml`.
- `README.md` that **leads with the product story**, not the API: install →
  quickstart → capabilities → status.
- `CONTRIBUTING.md`, `CHANGELOG.md`, `RELEASING.md` at root.
- `docs/` holds developer docs **and** the GitHub Pages site
  (`docs/index.html`, `docs/.nojekyll`, shared design system) served from
  `main`/`docs`.
- `.github/workflows/ci.yml` at minimum.

## 2. Dependency pattern — light core, optional extras

The template `vizier` sets:

- **Core** install has no proprietary and no heavyweight dependencies; the
  turn-key surface works from `pip install <pkg>` alone.
- **Extras** (`[search]`, `[critique]`, `[ingest]`, …) gate anything heavy or
  network-bound. Heavy imports (onnx/fastembed) are **lazy** so the core stays
  turn-key.
- **Proprietary bits are pluggable** via env var / callable, never a named hard
  dependency.
- **Optional producer adapters are dependency-free.** A named adapter allowed
  by the exception above reads a public interchange contract; it does not
  import, fetch, or install its producer.
- **Watch the Python floor.** An extra that pulls a sibling (e.g. `somm`,
  which is `>=3.12`) forces the whole project's `requires-python` up — a
  universal `uv` resolve will fail otherwise. Align the floor with the
  strictest reachable dependency.

## 3. Versioning

Semantic versioning. Keep the version in as few places as possible and bump in
lockstep (single package: `pyproject.toml` + `__init__.__version__`; workspace:
every package `pyproject.toml` + a `version.py`, plus inter-package `==X` pins).

- **Patch** — fixes, docs, data refreshes; no surface change.
- **Minor** — new backward-compatible surface (CLI/MCP/library/extra).
- **Major** — breaking CLI flags, tool signatures, schema, or semantics.

Call out any change to load-bearing numeric thresholds as **breaking**.

## 4. CI — minimal, green from day one

`ci.yml`: on `pull_request` and push to `main`, matrix over the supported
Python range, `astral-sh/setup-uv`, then:

```
uv sync
uv run ruff check <src> <tests> --output-format=github
# build any gitignored index the tests need (e.g. `vizier db build`) first
uv run pytest -q
```

Ship it **green**: fix or justifiably `ignore` lint before adding the workflow
(a red-on-arrival CI is worse than none). For src-layout repos add
`[tool.pytest.ini_options] pythonpath = ["src"]`. If tests query a gitignored
build artifact (a SQLite index, an exported snapshot), rebuild it in CI before
pytest — this is the failure that only shows up on a fresh checkout.

## 5. Release checklist (put a repo-specific copy in `RELEASING.md`)

1. `pytest` + `ruff` pass locally.
2. Bump the version everywhere, in lockstep.
3. Refresh any bundled/generated snapshots (e.g. exported data the site ships).
4. Update `CHANGELOG.md` (Keep a Changelog: dated heading; Added/Changed/Fixed).
5. Update the landing page version badge + status, and any new capability.
6. Commit a clean `chore(release): X.Y.Z`.
7. `git tag -a vX.Y.Z` → push `main` and the tag.
8. `gh release create vX.Y.Z` with focused notes + a compare link.
9. Publish to PyPI: `uv build && uv publish`, or a `publish.yml` trusted-publish
   workflow triggered by the release (somm's is the reference).
10. For a project in the [public release log](https://lavallee.github.io/), follow its
    [release-day routine](https://github.com/lavallee/lavallee.github.io#release-day-routine) after
    GitHub publishes the release. Add the entry in the log's source, publish via Artoo, and verify
    the live entry as part of the release handoff.

## 6. Applying to a repo

- **New repo:** copy the shape from `vizier`; write `RELEASING.md`,
  `CHANGELOG.md`, `ci.yml`; confirm the scrub grep is clean; enable Pages on
  `main`/`docs`.
- **Existing repo (release-readiness review):** check each of §1–§5; the gaps
  are the work. `vizier` and `somm` should both satisfy every item.
