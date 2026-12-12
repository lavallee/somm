"""Unit tests for the zero-credential offline `somm demo` CLI command."""

from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import stat
import time
from pathlib import Path

from somm.cli import main
from somm_core import read


def test_demo_human_output_ephemeral(capsys) -> None:
    started = time.perf_counter()
    rc = main(["demo"])
    elapsed = time.perf_counter() - started
    out = capsys.readouterr().out

    assert rc == 0
    assert elapsed < 2.0, f"somm demo took {elapsed:.2f}s (expected < 2s)"
    assert "somm demo — offline replay" in out
    assert "ledger:" in out
    assert "triage" in out
    assert "summarize" in out
    assert "demo-fast" in out
    assert "demo-fallback" in out
    assert "fallbacks=1" in out
    assert "status=ok" in out


def test_demo_json_output_and_ephemeral_cleanup(capsys) -> None:
    rc = main(["demo", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert payload["ok"] is True
    assert payload["offline"] is True
    assert payload["project"] == "demo"
    assert payload["db_kept"] is False
    assert payload["workloads"] == ["summarize", "triage"]
    assert len(payload["calls"]) == 3
    assert sum(1 for c in payload["calls"] if c["fallback_used"]) == 1

    summary = payload["summary"]
    assert summary["status"] == "ok"
    assert summary["user_calls"] == 3
    assert summary["ledger_rows"] == 3
    assert summary["ok"] == 3
    assert summary["fallbacks"] == 1
    assert summary["tokens_in"] == 176
    assert summary["tokens_out"] == 55
    assert not Path(payload["db_path"]).exists()


def test_demo_keep_db_persists_inspectable_ledger(capsys) -> None:
    rc = main(["demo", "--keep-db", "--json"])
    payload = json.loads(capsys.readouterr().out)
    db_path = Path(payload["db_path"])
    try:
        assert rc == 0
        assert payload["db_kept"] is True
        assert db_path.exists()
        rows = read.rollup(db_path, project="demo", by=("workload", "provider"), since_days=1)
        assert len(rows) == 2
        by_workload = {r["workload"]: r for r in rows}
        assert by_workload["triage"]["calls"] == 2
        assert by_workload["triage"]["provider"] == "demo-fast"
        assert by_workload["summarize"]["calls"] == 1
        assert by_workload["summarize"]["provider"] == "demo-fallback"
    finally:
        shutil.rmtree(db_path.parent, ignore_errors=True)


def test_demo_db_path_file_and_directory(tmp_path: Path, capsys) -> None:
    file_target = tmp_path / "custom-ledger.sqlite"
    rc = main(["demo", "--db-path", str(file_target), "--project", "custom_demo"])
    out = capsys.readouterr().out

    assert rc == 0
    assert str(file_target) in out
    assert "inspect: sqlite3" in out
    assert file_target.exists()
    assert stat.S_IMODE(file_target.stat().st_mode) == 0o600

    with contextlib.closing(sqlite3.connect(file_target)) as conn:
        rows = conn.execute(
            "SELECT w.name, c.provider, c.model, c.outcome, c.tokens_in, c.tokens_out "
            "FROM calls c LEFT JOIN workloads w ON w.id = c.workload_id "
            "ORDER BY c.rowid"
        ).fetchall()
    assert len(rows) == 3
    assert [r[0] for r in rows] == ["triage", "triage", "summarize"]
    assert [r[1] for r in rows] == ["demo-fast", "demo-fast", "demo-fallback"]
    assert all(r[3] == "ok" for r in rows)

    dir_target = tmp_path / "demo-dir"
    dir_target.mkdir()
    rc_dir = main(["demo", "--db-path", str(dir_target), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_dir == 0
    assert Path(payload["db_path"]) == dir_target / "calls.sqlite"
    assert (dir_target / "calls.sqlite").exists()


def test_demo_works_with_zero_api_keys(monkeypatch, capsys) -> None:
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "GEMINI_API_KEY",
        "MINIMAX_API_KEY",
        "PERPLEXITY_API_KEY",
        "SOMM_OLLAMA_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    rc = main(["demo", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["ok"] is True
    assert payload["summary"]["ok"] == 3
