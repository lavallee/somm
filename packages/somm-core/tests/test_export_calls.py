"""export_calls: case-joined per-call rows with requested, served and canonical ids."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

from somm_core.models import Call, Outcome
from somm_core.read import export_calls
from somm_core.repository import Repository


def _call(*, correlation_id=None, provider="openrouter", model="google/gemma-3-27b-it:free",
          first=None, ago_s=60, project="p") -> Call:
    route = {"route": {"mode": "pinned", "first": first, "served": [provider, model]}}
    return Call(
        id=str(uuid.uuid4()),
        ts=datetime.now(UTC) - timedelta(seconds=ago_s),
        project=project,
        workload_id=None,
        prompt_id=None,
        provider=provider,
        model=model,
        tokens_in=10,
        tokens_out=5,
        latency_ms=100,
        cost_usd=0.01,
        outcome=Outcome.OK,
        error_kind=None,
        prompt_hash="p",
        response_hash="r",
        correlation_id=correlation_id,
        routing_json=json.dumps(route) if first is not None else None,
    )


def test_correlation_matches_exact_and_namespaced_descendants_oldest_first(tmp_path):
    repo = Repository(tmp_path / "calls.sqlite")
    a = _call(correlation_id="case-7", ago_s=30)
    b = _call(correlation_id="case-7:retry", ago_s=20)
    repo.write_call(b)
    repo.write_call(a)
    repo.write_call(_call(correlation_id="case-70", ago_s=10))  # not a descendant
    repo.write_call(_call(correlation_id="case_7", ago_s=10))  # LIKE wildcard must not match
    repo.write_call(_call(correlation_id="case-7", project="other"))

    rows = export_calls(repo.db_path, "p", correlation_id="case-7")

    assert [r["id"] for r in rows] == [a.id, b.id]
    assert {r["correlation_id"] for r in rows} == {"case-7", "case-7:retry"}
    assert len(export_calls(repo.db_path, None, correlation_id="case-7")) == 3


def test_requested_served_and_canonical_ids(tmp_path):
    repo = Repository(tmp_path / "calls.sqlite")
    repo.write_call(
        _call(correlation_id="c1", first=["openrouter", "google/gemma-3-27b-it:free"])
    )
    repo.write_call(_call(correlation_id="c2", provider="claude-cli", model="sonnet"))
    repo.write_call(_call(correlation_id="c3", provider="minimax", model="MiniMax-M3"))

    (r1,) = export_calls(repo.db_path, "p", correlation_id="c1")
    assert r1["requested"] == ["openrouter", "google/gemma-3-27b-it:free"]
    assert r1["served"] == ["openrouter", "google/gemma-3-27b-it:free"]
    # No alias row yet: the spelling rule applies at read time.
    assert r1["canonical_model_id"] == "openrouter/google/gemma-3-27b-it"
    assert r1["canonical_source"] == "derived"
    assert r1["requested_canonical_model_id"] == "openrouter/google/gemma-3-27b-it"

    (r2,) = export_calls(repo.db_path, "p", correlation_id="c2")
    assert r2["requested"] is None  # row without a route record
    assert r2["canonical_source"] == "unresolved"

    (r3,) = export_calls(repo.db_path, "p", correlation_id="c3")
    assert (r3["canonical_model_id"], r3["canonical_source"]) == ("minimax/MiniMax-M3", "identity")


def test_alias_added_later_applies_to_old_rows(tmp_path):
    """A provider rename is one alias row; rows written before it follow it."""
    repo = Repository(tmp_path / "calls.sqlite")
    repo.write_call(_call(correlation_id="c", provider="minimax", model="MiniMax-M3-0601"))
    repo.set_model_alias("minimax/MiniMax-M3", "minimax", "MiniMax-M3-0601")

    (row,) = export_calls(repo.db_path, "p", correlation_id="c")
    assert row["canonical_model_id"] == "minimax/MiniMax-M3"
    assert row["canonical_source"] == "manual"


def test_window_and_limit(tmp_path):
    repo = Repository(tmp_path / "calls.sqlite")
    repo.write_call(_call(ago_s=60))
    repo.write_call(_call(ago_s=3 * 86400))
    assert len(export_calls(repo.db_path, "p", since_days=1)) == 1
    assert len(export_calls(repo.db_path, "p")) == 2
    assert len(export_calls(repo.db_path, "p", limit=1)) == 1
