"""Zero-credential offline demo replay (`somm demo`).

Runs three deterministic sample calls across two workloads (``triage`` and
``summarize``), including one simulated transient rate-limit and automatic
fallback, writes them into a real SQLite ledger, and prints the ledger path
plus a concise rollup summary. No API keys, no Ollama server, no network.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from somm_core import read
from somm_core.config import Config

from somm.cli import _common
from somm.errors import SommRateLimited
from somm.providers.base import ProviderHealth, SommModel, SommRequest, SommResponse


class _DemoConfig(Config):
    """Config that honors an arbitrary SQLite filename for ``--db-path``."""

    def __init__(self, db_path: Path, spool_dir: Path, project: str) -> None:
        super().__init__()
        self._explicit_db_path = db_path
        self.project = project
        self.mode = "observe"
        self.db_dir = db_path.parent
        self.spool_dir = spool_dir
        self.cross_project_enabled = False

    @property
    def db_path(self) -> Path:
        return self._explicit_db_path


@dataclass(frozen=True)
class _SampleCall:
    workload: str
    prompt: str
    response_text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    cost_usd: float
    simulate_rate_limit: bool = False


_DEMO_SCENARIO: tuple[_SampleCall, ...] = (
    _SampleCall(
        workload="triage",
        prompt="Classify support ticket: invoice #4821 charged twice",
        response_text='{"team": "billing", "priority": "high"}',
        tokens_in=42,
        tokens_out=14,
        latency_ms=18,
        cost_usd=0.0001,
    ),
    _SampleCall(
        workload="triage",
        prompt="Classify support ticket: SSO login loop on Safari 18",
        response_text='{"team": "auth", "priority": "medium"}',
        tokens_in=38,
        tokens_out=13,
        latency_ms=16,
        cost_usd=0.0001,
    ),
    _SampleCall(
        workload="summarize",
        prompt="Summarize release notes: added offline demo command and fallback ledger audit.",
        response_text="Added `somm demo` for zero-key offline replay and fallback ledger inspection.",
        tokens_in=96,
        tokens_out=28,
        latency_ms=44,
        cost_usd=0.0004,
        simulate_rate_limit=True,
    ),
)


class _DemoPrimaryProvider:
    """Fast primary stub that simulates a 429 on the ``summarize`` workload."""

    name = "demo-fast"

    def __init__(self, scenario: dict[str, _SampleCall]) -> None:
        self._scenario = scenario

    def generate(self, request: SommRequest) -> SommResponse:
        prompt = request.prompt if isinstance(request.prompt, str) else str(request.prompt)
        sample = self._scenario[prompt]
        if sample.simulate_rate_limit:
            raise SommRateLimited(
                "simulated 429 rate limit on demo-fast (routing to demo-fallback)",
                retry_after_s=30.0,
                model="demo-fast-1",
            )
        return SommResponse(
            text=sample.response_text,
            model=request.model or "demo-fast-1",
            tokens_in=sample.tokens_in,
            tokens_out=sample.tokens_out,
            latency_ms=sample.latency_ms,
            cost_usd=sample.cost_usd,
            raw={"demo": True, "provider": self.name},
        )

    def stream(self, request: SommRequest):  # pragma: no cover
        yield self.generate(request).text

    def health(self) -> ProviderHealth:
        return ProviderHealth(available=True, detail="offline demo primary")

    def models(self) -> list[SommModel]:
        return [SommModel(name="demo-fast-1", context_window=32768)]

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        return max(1, len(str(text)) // 4)


class _DemoFallbackProvider:
    """Reliable fallback stub used when ``demo-fast`` hits a simulated 429."""

    name = "demo-fallback"

    def __init__(self, scenario: dict[str, _SampleCall]) -> None:
        self._scenario = scenario

    def generate(self, request: SommRequest) -> SommResponse:
        prompt = request.prompt if isinstance(request.prompt, str) else str(request.prompt)
        sample = self._scenario[prompt]
        return SommResponse(
            text=sample.response_text,
            model=request.model or "demo-reliable-1",
            tokens_in=sample.tokens_in,
            tokens_out=sample.tokens_out,
            latency_ms=sample.latency_ms,
            cost_usd=sample.cost_usd,
            raw={"demo": True, "provider": self.name, "fallback": True},
        )

    def stream(self, request: SommRequest):  # pragma: no cover
        yield self.generate(request).text

    def health(self) -> ProviderHealth:
        return ProviderHealth(available=True, detail="offline demo fallback")

    def models(self) -> list[SommModel]:
        return [SommModel(name="demo-reliable-1", context_window=128000)]

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        return max(1, len(str(text)) // 4)


def run_demo(
    *,
    project: str = "demo",
    db_path: Path | None = None,
    keep_db: bool = False,
) -> dict[str, Any]:
    """Run the offline demo scenario against a real SQLite ledger."""
    from somm.client import SommLLM

    started = time.perf_counter()
    work_dir = Path(tempfile.mkdtemp(prefix="somm-demo-"))
    work_db = work_dir / "calls.sqlite"
    spool_dir = work_dir / "spool"

    if db_path is not None:
        target = Path(db_path).expanduser()
        resolved_db = target / "calls.sqlite" if target.exists() and target.is_dir() else target
        persisted = True
    else:
        resolved_db = work_db
        persisted = bool(keep_db)

    scenario_by_prompt = {s.prompt: s for s in _DEMO_SCENARIO}
    cfg = _DemoConfig(db_path=work_db, spool_dir=spool_dir, project=project)
    providers = [
        _DemoPrimaryProvider(scenario_by_prompt),
        _DemoFallbackProvider(scenario_by_prompt),
    ]

    call_results: list[dict[str, Any]] = []
    try:
        llm = SommLLM(config=cfg, providers=providers)
        try:
            for sample in _DEMO_SCENARIO:
                res = llm.generate(
                    prompt=sample.prompt,
                    workload=sample.workload,
                    raise_on_failure=True,
                )
                call_results.append(
                    {
                        "workload": sample.workload,
                        "provider": res.provider,
                        "model": res.model,
                        "outcome": "ok",
                        "fallback_used": res.provider == "demo-fallback",
                        "tokens_in": res.tokens_in,
                        "tokens_out": res.tokens_out,
                        "latency_ms": res.latency_ms,
                        "cost_usd": res.cost_usd,
                        "call_id": res.call_id,
                        "text": res.text,
                    }
                )
        finally:
            llm.close()
            llm.repo.close()

        rollup_rows = read.rollup(
            work_db,
            project=project,
            by=("workload", "provider", "model"),
            since_days=1,
        )
        totals_list = read.rollup(work_db, project=project, by=(), since_days=1)
        totals = totals_list[0] if totals_list else {
            "calls": 0,
            "ok": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "avg_latency_ms": None,
            "cost_usd": 0.0,
        }

        if db_path is not None:
            resolved_db.parent.mkdir(parents=True, exist_ok=True)
            with (
                contextlib.closing(sqlite3.connect(work_db)) as src_conn,
                contextlib.closing(sqlite3.connect(resolved_db)) as dst_conn,
            ):
                src_conn.backup(dst_conn)
            resolved_db.chmod(0o600)
    finally:
        if db_path is not None or not persisted:
            shutil.rmtree(work_dir, ignore_errors=True)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    total_attempts = int(totals.get("calls") or 0)
    ok_attempts = int(totals.get("ok") or 0)
    failed_attempts = total_attempts - ok_attempts

    return {
        "ok": True,
        "offline": True,
        "project": project,
        "db_path": str(resolved_db),
        "db_kept": persisted,
        "elapsed_ms": elapsed_ms,
        "workloads": sorted({s.workload for s in _DEMO_SCENARIO}),
        "calls": call_results,
        "rollup": rollup_rows,
        "summary": {
            "user_calls": len(call_results),
            "ledger_rows": total_attempts,
            "ok": ok_attempts,
            "failed_attempts": failed_attempts,
            "fallbacks": sum(1 for c in call_results if c["fallback_used"]),
            "tokens_in": int(totals.get("tokens_in") or 0),
            "tokens_out": int(totals.get("tokens_out") or 0),
            "avg_latency_ms": totals.get("avg_latency_ms"),
            "cost_usd": round(float(totals.get("cost_usd") or 0.0), 6),
            "status": "ok",
        },
    }


def _cmd_demo(args: argparse.Namespace) -> int:
    project = args.project or "demo"
    db_path = Path(args.db_path) if args.db_path else None
    result = run_demo(project=project, db_path=db_path, keep_db=args.keep_db)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    summary = result["summary"]
    kept_note = "kept" if result["db_kept"] else "ephemeral (pass --keep-db or --db-path to inspect)"
    print(f"somm demo — offline replay (0 API keys, {result['elapsed_ms']:.0f}ms)")
    print(f"ledger: {result['db_path']} ({kept_note})")
    print()
    print(
        f"{'workload':<12} {'provider':<15} {'model':<17} "
        f"{'rows':>4} {'ok':>4} {'fail':>4} {'tok_in':>7} {'tok_out':>7} {'avg_ms':>7}"
    )
    for row in result["rollup"]:
        rows_n = int(row.get("calls") or 0)
        ok_n = int(row.get("ok") or 0)
        fail_n = rows_n - ok_n
        avg_ms = "-" if row.get("avg_latency_ms") is None else f"{float(row['avg_latency_ms']):.0f}"
        print(
            f"{str(row.get('workload') or '-'):<12} "
            f"{str(row.get('provider') or '-'):<15} "
            f"{str(row.get('model') or '-'):<17} "
            f"{rows_n:>4} {ok_n:>4} {fail_n:>4} "
            f"{int(row.get('tokens_in') or 0):>7} "
            f"{int(row.get('tokens_out') or 0):>7} "
            f"{avg_ms:>7}"
        )
    print()
    print(
        f"summary: status={summary['status']} calls={summary['user_calls']} "
        f"ledger_rows={summary['ledger_rows']} ok={summary['ok']} "
        f"fallbacks={summary['fallbacks']} "
        f"tokens={summary['tokens_in']}in/{summary['tokens_out']}out "
        f"cost=${summary['cost_usd']:.4f}"
    )
    if result["db_kept"]:
        print(
            f'inspect: sqlite3 {result["db_path"]} '
            '"SELECT w.name AS workload, c.provider, c.model, c.outcome, '
            'c.tokens_in, c.tokens_out, c.latency_ms '
            'FROM calls c LEFT JOIN workloads w ON w.id = c.workload_id;"'
        )
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p_demo = sub.add_parser(
        "demo",
        help="run a zero-key offline replay into a real SQLite ledger",
        description=(
            "Run 3 deterministic offline calls across 2 workloads (triage, summarize), "
            "including 1 simulated rate-limit fallback, write them into a real SQLite "
            "ledger, and print the ledger path and rollup summary."
        ),
    )
    _common.add_project(p_demo)
    p_demo.add_argument(
        "--keep-db",
        action="store_true",
        help="keep the generated temporary SQLite ledger on disk for inspection",
    )
    p_demo.add_argument(
        "--db-path",
        default=None,
        help="write and keep the demo SQLite ledger at this path",
    )
    p_demo.add_argument(
        "--json",
        action="store_true",
        help="emit a machine-readable JSON summary",
    )
    p_demo.set_defaults(func=_cmd_demo)
