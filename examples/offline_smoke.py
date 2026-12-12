"""Zero-provider offline smoke example.

Runs a complete end-to-end call through ``SommLLM`` using a deterministic
in-memory provider stub — no API keys, no Ollama server, no network calls.
Verifies that telemetry lands in a temporary SQLite ledger and can be read
back through ``somm_core.read.rollup``.

Run:
    uv run python examples/offline_smoke.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from somm.client import SommLLM
from somm.providers.base import ProviderHealth, SommResponse
from somm_core import read
from somm_core.config import Config


class StubProvider:
    """Minimal deterministic provider for offline verification."""

    name = "stub"

    def generate(self, request):
        return SommResponse(
            text="pong",
            model=request.model or "stub-1",
            tokens_in=6,
            tokens_out=1,
            latency_ms=4,
            raw={"stub": True},
        )

    def stream(self, request):  # pragma: no cover
        yield "pong"

    def health(self):
        return ProviderHealth(available=True, detail="stub")

    def models(self):
        return ["stub-1"]

    def estimate_tokens(self, text: str, model: str) -> int:
        return max(1, len(text) // 4)


def run_smoke(work_dir: Path | None = None) -> dict:
    """Execute one call against a local SQLite ledger and return the rollup row."""
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="somm-smoke-") as tmp:
            return run_smoke(Path(tmp))

    cfg = Config()
    cfg.project = "smoke_demo"
    cfg.mode = "observe"
    cfg.db_dir = work_dir / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"

    llm = SommLLM(config=cfg, providers=[StubProvider()])
    try:
        result = llm.generate(
            prompt="Reply with exactly: pong",
            workload="ping",
            raise_on_failure=True,
        )
    finally:
        llm.close()

    rows = read.rollup(cfg.db_path, project="smoke_demo", by=("workload", "provider"), since_days=1)
    return {
        "text": result.text,
        "provider": result.provider,
        "model": result.model,
        "call_id": result.call_id,
        "rollup": rows,
    }


if __name__ == "__main__":
    summary = run_smoke()
    row = summary["rollup"][0]
    print(f"text={summary['text']!r} provider={summary['provider']} model={summary['model']}")
    print(
        f"ledger: workload={row['workload']} calls={row['calls']} ok={row['ok']} "
        f"tokens_in={row['tokens_in']} tokens_out={row['tokens_out']}"
    )
