"""A case id passed to generate_structured reaches every attempt, and
`somm calls-export` returns them as JSON lines."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

from pathlib import Path

from somm.cli import main
from somm.client import SommLLM
from somm.providers.base import ProviderHealth, SommResponse
from somm_core.config import Config
from somm_core.models import Call, Outcome
from somm_core.read import export_calls
from somm_core.repository import Repository


class ScriptedProvider:
    name = "fake"

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def generate(self, request):
        return SommResponse(
            text=self.texts.pop(0) if self.texts else "",
            model=request.model or "fake-model",
            tokens_in=7,
            tokens_out=3,
            latency_ms=5,
            raw={},
        )

    def stream(self, request):  # pragma: no cover
        yield

    def health(self):
        return ProviderHealth(available=True, detail="fake")

    def models(self):
        return []

    def estimate_tokens(self, text, model):
        return 1


def _tmp_config(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.project = "structured"
    cfg.mode = "observe"
    cfg.db_dir = tmp_path / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"
    return cfg


def test_generate_structured_stamps_correlation_on_every_attempt(tmp_path):
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    provider = ScriptedProvider(["not json", '{"x": 1}'])
    cfg = _tmp_config(tmp_path)
    llm = SommLLM(config=cfg, providers=[provider])
    try:
        value, result = llm.generate_structured(
            "go", schema=schema, workload="bench", provider="fake", correlation_id="case-1"
        )
    finally:
        llm.close()

    assert value == {"x": 1}
    rows = export_calls(cfg.db_path, cfg.project, correlation_id="case-1")
    assert [r["outcome"] for r in rows] == ["bad_json", "ok"]
    assert rows[-1]["id"] == result.call_id
    assert all(r["served"] == ["fake", "fake-model"] for r in rows)


def test_calls_export_cli_prints_json_lines(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repo = Repository(tmp_path / ".somm" / "calls.sqlite")
    for cid in ("case-9", "case-9:retry", "other"):
        repo.write_call(
            Call(
                id=str(uuid.uuid4()), ts=datetime.now(UTC), project="kb", workload_id=None,
                prompt_id=None, provider="minimax", model="MiniMax-M3", tokens_in=1,
                tokens_out=1, latency_ms=1, cost_usd=0.0, outcome=Outcome.OK,
                error_kind=None, prompt_hash="p", response_hash="r", correlation_id=cid,
            )
        )

    assert main(["calls-export", "--project", "kb", "--correlation-id", "case-9"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["correlation_id"] for r in lines] == ["case-9", "case-9:retry"]
    assert lines[0]["canonical_model_id"] == "minimax/MiniMax-M3"
    assert "routing_json" not in lines[0]
