"""Tests for billing plans: parsing, window math, pacing states,
fleet-wide usage, the registry, and the pace-aware router gate."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from somm_core.models import Call, Outcome
from somm_core.plans import (
    LimitStatus,
    PlanLimit,
    credit_refusals,
    limit_statuses,
    load_plans,
    plan_for,
    usage_in_window,
)
from somm_core.registry import fleet_db_paths, prune_registry, register_project
from somm_core.repository import Repository

NOW = datetime(2026, 7, 3, 12, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# plans.toml parsing


def _write_plans(tmp_path: Path, text: str, monkeypatch) -> None:
    p = tmp_path / "plans.toml"
    p.write_text(text)
    monkeypatch.setenv("SOMM_PLANS_PATH", str(p))


def test_load_plans_full(tmp_path, monkeypatch):
    _write_plans(
        tmp_path,
        """
        [minimax]
        mode = "metered"
        plan = "coding-pro"
        soft_target_pct = 75
        enforce = true
        [[minimax.limits]]
        window = "month"
        anchor_day = 12
        quota = 40.0
        unit = "usd_equiv"
        [[minimax.limits]]
        window = "5h"
        quota = 500
        unit = "requests"

        [gemini]
        mode = "payg"
        """,
        monkeypatch,
    )
    plans = load_plans()
    mm = plans["minimax"]
    assert mm.mode == "metered" and mm.enforce and mm.soft_target_pct == 75
    assert len(mm.limits) == 2
    assert mm.limits[0].anchor_day == 12
    assert plans["gemini"].mode == "payg"


def test_load_plans_missing_file_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("SOMM_PLANS_PATH", str(tmp_path / "absent.toml"))
    assert load_plans() == {}


@pytest.mark.parametrize(
    "body",
    [
        '[x]\nmode = "subscription"',  # bad mode
        '[x]\nmode = "metered"\n[[x.limits]]\nquota = 1\nunit = "calls"',  # bad unit
        '[x]\nmode = "metered"\n[[x.limits]]\nquota = 1\nwindow = "5x"',  # bad window
    ],
)
def test_load_plans_rejects_bad_config_loudly(tmp_path, monkeypatch, body):
    _write_plans(tmp_path, body, monkeypatch)
    with pytest.raises(ValueError):
        load_plans()


def test_plan_for_defaults():
    assert plan_for("ollama", {}).mode == "free"
    assert plan_for("claude-cli", {}).mode == "metered"
    assert plan_for("gemini", {}).mode == "payg"


# ---------------------------------------------------------------------------
# window math


def test_calendar_bounds_after_anchor():
    lim = PlanLimit(window="month", quota=1, anchor_day=1)
    start, end = lim.bounds(NOW)  # Jul 3, anchor day 1
    assert (start.month, start.day) == (7, 1)
    assert (end.month, end.day) == (8, 1)


def test_calendar_bounds_before_anchor_uses_previous_month():
    lim = PlanLimit(window="month", quota=1, anchor_day=12)
    start, end = lim.bounds(NOW)  # Jul 3 < Jul 12 → window began Jun 12
    assert (start.month, start.day) == (6, 12)
    assert (end.month, end.day) == (7, 12)


def test_rolling_bounds():
    lim = PlanLimit(window="5h", quota=1)
    start, end = lim.bounds(NOW)
    assert end == NOW and (end - start) == timedelta(hours=5)
    assert PlanLimit(window="1w", quota=1).window_seconds() == 7 * 86400


# ---------------------------------------------------------------------------
# pacing states


def _status(used_pct, elapsed_frac, rolling=False, soft=80.0):
    quota = 100.0
    if rolling:
        lim = PlanLimit(window="5h", quota=quota)
        start, end = NOW - timedelta(hours=5), NOW
    else:
        lim = PlanLimit(window="month", quota=quota, anchor_day=1)
        span = timedelta(days=30)
        start = datetime.now(UTC) - span * elapsed_frac
        end = start + span
    return LimitStatus(
        provider="p", plan_name="t", limit=lim, used=used_pct,
        window_start=start, window_end=end, soft_target_pct=soft,
    )


def test_calendar_over_pace_needs_both_burn_and_soft_target():
    # burning 2x but only 30% used → still ok (early-window burst)
    assert _status(30, 0.15).state == "ok"
    # past soft target AND ahead of the calendar → over_pace
    assert _status(85, 0.5).state == "over_pace"
    # past soft target but UNDER pace (85% used, 95% elapsed) → ok
    assert _status(85, 0.95).state == "ok"
    assert _status(101, 0.5).state == "exhausted"


def test_rolling_over_pace_is_soft_target_utilization():
    assert _status(79, 1, rolling=True).state == "ok"
    assert _status(81, 1, rolling=True).state == "over_pace"
    assert _status(100, 1, rolling=True).state == "exhausted"


# ---------------------------------------------------------------------------
# usage across fleet DBs + registry


def _db_with_calls(tmp_path: Path, name: str, provider: str, n: int, cost: float):
    repo = Repository(tmp_path / name)
    wl = repo.register_workload(name="w", project=name)
    for _ in range(n):
        repo.write_call(Call(
            id=str(uuid.uuid4()), ts=datetime.now(UTC), project=name,
            workload_id=wl.id, prompt_id=None, provider=provider, model="m",
            tokens_in=10, tokens_out=5, latency_ms=1, cost_usd=cost,
            outcome=Outcome.OK, error_kind=None, prompt_hash="h", response_hash="h",
        ))
    return tmp_path / name


def test_usage_sums_across_dbs_and_units(tmp_path):
    db1 = _db_with_calls(tmp_path, "a.sqlite", "minimax", 3, 0.5)
    db2 = _db_with_calls(tmp_path, "b.sqlite", "minimax", 2, 0.25)
    lim_req = PlanLimit(window="1d", quota=100, unit="requests")
    lim_usd = PlanLimit(window="1d", quota=100, unit="usd_equiv")
    lim_tok = PlanLimit(window="1d", quota=100, unit="tokens_total")
    assert usage_in_window([db1, db2], "minimax", lim_req) == 5
    assert usage_in_window([db1, db2], "minimax", lim_usd) == pytest.approx(2.0)
    assert usage_in_window([db1, db2], "minimax", lim_tok) == 75
    assert usage_in_window([db1, db2], "gemini", lim_req) == 0


def test_refusal_cache_expires_at_cutoff_and_handles_corruption(tmp_path, monkeypatch):
    db = tmp_path / "calls.sqlite"
    cache = tmp_path / "refusals.json"
    now = datetime(2026, 12, 3, 12, tzinfo=UTC)
    oldest, newest = now - timedelta(days=30), now - timedelta(hours=1)
    connect = sqlite3.connect
    with closing(connect(db)) as writer:
        writer.execute("CREATE TABLE calls(provider TEXT, ts TEXT, error_kind TEXT)")
        writer.executemany("INSERT INTO calls VALUES (?, ?, 'SommInsufficientCredit')",
                           [("gemini", t.isoformat()) for t in (oldest, newest)])
        writer.commit()

    query_count = 0

    def counted(*args, **kwargs):
        nonlocal query_count
        query_count += 1
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", counted)
    expected = [{"provider": "gemini", "count": 2, "last_at": newest.isoformat()}]
    assert credit_refusals([db], now=now, cache_path=cache) == expected
    assert credit_refusals([db], now=now, cache_path=cache) == expected
    assert query_count == 1
    later = now + timedelta(seconds=1)
    assert credit_refusals([db], now=later, cache_path=cache) == [dict(expected[0], count=1)]
    assert query_count == 2
    cache.write_text("broken JSON")
    assert credit_refusals([db], now=later, cache_path=cache) == [dict(expected[0], count=1)]
    assert json.loads(cache.read_text())["version"] == 1


def test_refusal_cache_invalidates_when_a_wal_writer_commits(tmp_path):
    db = tmp_path / "calls.sqlite"
    cache = tmp_path / "refusals.json"
    now = datetime(2026, 12, 3, 12, tzinfo=UTC)
    with closing(sqlite3.connect(db)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("CREATE TABLE calls(provider TEXT, ts TEXT, error_kind TEXT)")
        writer.commit()
        assert credit_refusals([db], now=now, cache_path=cache) == []
        assert json.loads(cache.read_text())["ledgers"][str(db)]["rows"] == []
        writer.execute("INSERT INTO calls VALUES ('gemini', ?, 'SommInsufficientCredit')", (now.isoformat(),))
        writer.commit()
        assert credit_refusals([db], now=now, cache_path=cache) == [
            {"provider": "gemini", "count": 1, "last_at": now.isoformat()},
        ]


def test_registry_roundtrip_and_pruning(tmp_path, monkeypatch):
    monkeypatch.setenv("SOMM_REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setenv("SOMM_REGISTRY_ALLOW_TMP", "1")
    db = _db_with_calls(tmp_path, "c.sqlite", "minimax", 1, 0.0)
    register_project("proj_c", db)
    register_project("gone", tmp_path / "never-existed.sqlite")
    paths = fleet_db_paths()
    assert db.resolve() in [p.resolve() for p in paths]
    assert len(paths) == 1  # vanished DB pruned


def test_prune_registry_drops_dead_paths_and_keeps_live(tmp_path, monkeypatch):
    monkeypatch.setenv("SOMM_REGISTRY_PATH", str(tmp_path / "registry.json"))
    live = _db_with_calls(tmp_path, "live.sqlite", "minimax", 1, 0.0)
    dead = tmp_path / "dead.sqlite"
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "projects": {
                    "live": {"db_path": str(live), "last_seen": "now"},
                    "dead": {"db_path": str(dead), "last_seen": "now"},
                }
            }
        ),
        encoding="utf-8",
    )

    assert prune_registry() == 1
    data = json.loads(registry.read_text(encoding="utf-8"))
    assert set(data["projects"]) == {"live"}
    assert data["projects"]["live"]["db_path"] == str(live)


def test_pytest_tmp_paths_not_registered_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("SOMM_REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.delenv("SOMM_REGISTRY_ALLOW_TMP", raising=False)
    db = _db_with_calls(tmp_path, "tmp.sqlite", "minimax", 1, 0.0)

    register_project("tmp-proj", db)

    registry = tmp_path / "registry.json"
    if registry.exists():
        data = json.loads(registry.read_text(encoding="utf-8"))
        assert data["projects"] == {}
    else:
        assert not registry.exists()


def test_limit_statuses_end_to_end(tmp_path, monkeypatch):
    _write_plans(
        tmp_path,
        '[minimax]\nmode = "metered"\nsoft_target_pct = 50\n'
        '[[minimax.limits]]\nwindow = "1d"\nquota = 4\nunit = "requests"',
        monkeypatch,
    )
    db = _db_with_calls(tmp_path, "d.sqlite", "minimax", 3, 0.0)
    (st,) = limit_statuses([db], load_plans())
    assert st.used == 3 and st.used_pct == 75.0
    assert st.state == "over_pace"  # rolling window past 50% soft target


# ---------------------------------------------------------------------------
# router gate


class _P:
    def __init__(self, name):
        self.name = name


def _governor(decisions: dict):
    class G:
        def decision(self, name):
            return decisions.get(name, "ok")
    return G()


def test_router_gate_orders_and_drops():
    from somm.providers.base import SommRequest
    from somm.routing import Router

    r = Router.__new__(Router)
    r.plan_governor = _governor({"minimax": "defer", "claude-cli": "block"})
    chain = [_P("minimax"), _P("ollama"), _P("claude-cli"), _P("gemini")]
    out = list(r._paced_candidates(chain, SommRequest(prompt="test"), []))
    assert [p.name for p in out] == ["ollama", "gemini", "minimax"]


def test_router_gate_none_is_passthrough():
    from somm.providers.base import SommRequest
    from somm.routing import Router

    r = Router.__new__(Router)
    r.plan_governor = None
    chain = [_P("a"), _P("b")]
    assert list(r._paced_candidates(chain, SommRequest(prompt="test"), [])) == chain


def test_router_gate_survives_broken_governor():
    from somm.providers.base import SommRequest
    from somm.routing import Router

    class Boom:
        def decision(self, name):
            raise RuntimeError("governor bug")

    r = Router.__new__(Router)
    r.plan_governor = Boom()
    chain = [_P("a")]
    assert list(r._paced_candidates(chain, SommRequest(prompt="test"), [])) == chain


# ---------------------------------------------------------------------------
# plan catalog


CATALOG_TOML = """
[minimax.coding-pro]
display = "MiniMax Coding Pro"
source = "https://example.test/pricing"
last_verified = "2026-07-01"
[[minimax.coding-pro.limits]]
window = "5h"
quota = 300
unit = "requests"
[[minimax.coding-pro.limits]]
window = "month"
quota = 40.0
unit = "usd_equiv"
"""


def test_load_catalog_from_path(tmp_path):
    from somm_core.plans import load_catalog

    p = tmp_path / "catalog.toml"
    p.write_text(CATALOG_TOML)
    cat = load_catalog(p)
    entry = cat["minimax/coding-pro"]
    assert entry.display == "MiniMax Coding Pro"
    assert len(entry.limits) == 2
    assert entry.age_days() is not None


def test_plans_inherit_catalog_limits(tmp_path, monkeypatch):
    from somm_core.plans import load_catalog

    catp = tmp_path / "catalog.toml"
    catp.write_text(CATALOG_TOML)
    _write_plans(
        tmp_path,
        '[minimax]\nmode = "metered"\ncatalog = "coding-pro"',
        monkeypatch,
    )
    plans = load_plans(catalog=load_catalog(catp))
    mm = plans["minimax"]
    assert mm.catalog_ref == "minimax/coding-pro"
    assert len(mm.limits) == 2
    assert mm.name == "MiniMax Coding Pro"


def test_explicit_limits_override_catalog(tmp_path, monkeypatch):
    from somm_core.plans import load_catalog

    catp = tmp_path / "catalog.toml"
    catp.write_text(CATALOG_TOML)
    _write_plans(
        tmp_path,
        '[minimax]\nmode = "metered"\ncatalog = "coding-pro"\n'
        '[[minimax.limits]]\nwindow = "1d"\nquota = 7\nunit = "requests"',
        monkeypatch,
    )
    plans = load_plans(catalog=load_catalog(catp))
    assert len(plans["minimax"].limits) == 1
    assert plans["minimax"].limits[0].quota == 7


def test_unknown_catalog_ref_raises(tmp_path, monkeypatch):
    from somm_core.plans import load_catalog

    catp = tmp_path / "catalog.toml"
    catp.write_text(CATALOG_TOML)
    _write_plans(
        tmp_path,
        '[minimax]\nmode = "metered"\ncatalog = "coding-ultra"',
        monkeypatch,
    )
    with pytest.raises(ValueError, match="coding-ultra"):
        load_plans(catalog=load_catalog(catp))


# ---------------------------------------------------------------------------
# payg budgets + burn rates (0.6.0)


def test_payg_budget_appears_in_statuses_and_governor(tmp_path, monkeypatch):
    _write_plans(
        tmp_path,
        '[gemini]\nmode = "payg"\nsoft_target_pct = 50\n'
        '[[gemini.limits]]\nwindow = "1d"\nquota = 3.0\nunit = "usd_equiv"',
        monkeypatch,
    )
    db = _db_with_calls(tmp_path, "g.sqlite", "gemini", 5, 0.5)  # $2.50 today
    (st,) = limit_statuses([db], load_plans())
    assert st.mode == "payg"
    assert st.used == pytest.approx(2.5)
    assert st.state == "over_pace"  # rolling window past 50% soft target

    from somm.plan_governor import PlanGovernor

    gov = PlanGovernor(load_plans(), lambda: [db])
    assert gov.decision("gemini") == "defer"


def test_free_and_limitless_plans_never_paced(tmp_path, monkeypatch):
    _write_plans(tmp_path, '[ollama]\nmode = "free"\n[minimax]\nmode = "metered"', monkeypatch)
    from somm.plan_governor import PlanGovernor

    gov = PlanGovernor(load_plans(), lambda: [])
    assert not gov.has_paceable_limits()
    assert gov.decision("ollama") == "ok"
    assert gov.decision("minimax") == "ok"


def test_payg_burn_rates(tmp_path, monkeypatch):
    from somm_core.plans import payg_burn_rates

    _write_plans(tmp_path, '[gemini]\nmode = "payg"\n[ollama]\nmode = "free"', monkeypatch)
    db = _db_with_calls(tmp_path, "b2.sqlite", "gemini", 4, 1.0)
    (b,) = payg_burn_rates([db], load_plans())
    assert b.provider == "gemini"
    assert b.spend_1d == pytest.approx(4.0)
    assert b.per_day == pytest.approx(4.0 / 7)
    assert b.projected_month == pytest.approx(4.0 / 7 * 30)


def test_recent_ok_calls_counts_only_ok(tmp_path):
    from somm_core.plans import recent_ok_calls

    db = _db_with_calls(tmp_path, "ok.sqlite", "minimax", 3, 0.0)
    assert recent_ok_calls([db], "minimax", hours=1) == 3
    assert recent_ok_calls([db], "gemini", hours=1) == 0


def test_plan_price_parses(tmp_path, monkeypatch):
    _write_plans(
        tmp_path,
        '[minimax]\nmode = "metered"\nprice = 50.0',
        monkeypatch,
    )
    assert load_plans()["minimax"].price_usd_month == 50.0
