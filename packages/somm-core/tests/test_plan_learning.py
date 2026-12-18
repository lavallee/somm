from __future__ import annotations

import dataclasses
import sqlite3
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from somm_core.models import Call, Outcome
from somm_core.plans import (
    Plan,
    PlanLimit,
    learn_observed_limits,
    limit_statuses,
    load_plans,
    observed_ceilings,
    payg_burn_rates,
    usage_in_window,
)
from somm_core.repository import Repository


def _call(call_id: str, ts: datetime, *, tokens: int, outcome: Outcome) -> Call:
    return Call(
        id=call_id,
        ts=ts,
        project="plans",
        workload_id=None,
        prompt_id=None,
        provider="claude-cli",
        model="sonnet",
        tokens_in=tokens,
        tokens_out=0,
        latency_ms=1,
        cost_usd=0.0,
        outcome=outcome,
        error_kind="RateLimitError" if outcome == Outcome.RATE_LIMIT else None,
        error_detail="quota exceeded" if outcome == Outcome.RATE_LIMIT else None,
        prompt_hash="p",
        response_hash="r",
    )


def test_observed_ceilings_do_not_count_calls_after_quota_event(tmp_path):
    repo = Repository(tmp_path / "calls.sqlite")
    # Relative to now: learning has a 90-day lookback, and a fixed calendar
    # date silently expires out of it.
    event_at = datetime.now(UTC) - timedelta(days=1)
    repo.write_call(
        _call("before", event_at - timedelta(minutes=10), tokens=100, outcome=Outcome.OK)
    )
    repo.write_call(_call("event", event_at, tokens=0, outcome=Outcome.RATE_LIMIT))
    repo.write_call(
        _call("after", event_at + timedelta(minutes=10), tokens=900, outcome=Outcome.OK)
    )

    ceilings = observed_ceilings(
        [repo.db_path],
        "claude-cli",
        windows=("5h",),
        units=("tokens_total",),
        now=event_at + timedelta(hours=1),
    )

    assert len(ceilings) == 1
    assert ceilings[0].estimate == 100


def test_underscored_usage_limit_text_counts_as_a_quota_event(tmp_path):
    # Observed 2026-12-17 from the chatgpt provider, as a bad request, not a 429.
    repo = Repository(tmp_path / "calls.sqlite")
    event_at = datetime.now(UTC) - timedelta(days=1)
    repo.write_call(
        _call("before", event_at - timedelta(minutes=10), tokens=250, outcome=Outcome.OK)
    )
    event = _call("event", event_at, tokens=0, outcome=Outcome.UPSTREAM_ERROR)
    repo.write_call(
        dataclasses.replace(
            event,
            error_kind="SommBadRequest",
            error_detail="ChatGPT inference failed: subscription_sharing_usage_limit_exceeded",
        )
    )
    ceilings = observed_ceilings(
        [repo.db_path],
        "claude-cli",
        windows=("5h",),
        units=("tokens_total",),
        now=event_at + timedelta(hours=1),
    )
    assert [c.estimate for c in ceilings] == [250]


def test_plan_usage_excludes_foreign_imports(tmp_path):
    repo = Repository(tmp_path / "calls.sqlite")
    now = datetime.now(UTC)
    native = _call("native", now, tokens=100, outcome=Outcome.OK)
    imported = _call("imported", now, tokens=900, outcome=Outcome.OK)
    imported.origin = "foreign_imported"
    imported.observation_role = "imported"
    imported.budget_eligible = False
    repo.write_call(native)
    repo.write_call(imported)

    used = usage_in_window(
        [repo.db_path],
        "claude-cli",
        PlanLimit(window="5h", quota=10_000, unit="tokens_total"),
        now=now,
    )

    assert used == 100


def test_quota_snapshot_reads_each_legacy_or_current_ledger_once(tmp_path):
    now = datetime.now(UTC)
    current = Repository(tmp_path / "current #1.sqlite")
    current.write_call(_call("local", now, tokens=100, outcome=Outcome.OK))
    imported = _call("imported", now, tokens=900, outcome=Outcome.OK)
    imported.budget_eligible = False
    current.write_call(imported)

    legacy = tmp_path / "legacy.sqlite"
    with sqlite3.connect(legacy) as conn:
        conn.execute("CREATE TABLE calls (provider TEXT, ts TEXT, tokens_in INTEGER, tokens_out INTEGER)")
        conn.execute("INSERT INTO calls VALUES ('claude_cli', ?, 4, 6)", (now.isoformat(),))
    plans = {"claude-cli": Plan(provider="claude-cli", mode="metered", limits=[
        PlanLimit(window="5h", quota=10, unit="requests"),
        PlanLimit(window="7d", quota=500, unit="tokens_total"),
    ])}
    with patch("somm_core.plans.sqlite3.connect", wraps=sqlite3.connect) as connect:
        status = limit_statuses([current.db_path, legacy, tmp_path / "missing.sqlite"], plans, now=now)
    assert connect.call_count == 3
    assert [limit.used for limit in status] == [2, 110]



def test_payg_burn_shares_queries_and_preserves_window_boundaries(tmp_path):
    now = datetime(2026, 12, 3, tzinfo=UTC)
    current = Repository(tmp_path / "current #1.sqlite")
    for label, offset, amount, eligible in (
        ("now", 0, 1, True), ("day", -1, 2, True), ("week", -7, 4, True),
        ("month", -30, 8, True), ("before", -31, 16, True),
        ("future", 1, 32, True), ("ineligible", 0, 64, False),
    ):
        call = _call(label, now + timedelta(days=offset), tokens=0, outcome=Outcome.OK)
        call.cost_usd = amount
        call.budget_eligible = eligible
        current.write_call(call)
    legacy = tmp_path / "legacy.sqlite"
    with sqlite3.connect(legacy) as conn:
        conn.execute("CREATE TABLE calls (provider TEXT, ts TEXT, cost_usd REAL)")
        conn.executemany("INSERT INTO calls VALUES (?, ?, ?)", [
            ("claude_cli", now.isoformat(), 1),
            ("independent", now.isoformat(), 500),
            ("free", now.isoformat(), 900),
        ])
    providers = {
        "claude-cli": Plan("claude-cli"),
        "independent": Plan("independent"),
        "free": Plan("free", mode="free"),
        "absent": Plan("absent"),
    }
    with patch("somm_core.plans.sqlite3.connect", wraps=sqlite3.connect) as connect:
        burn = payg_burn_rates([current.db_path, legacy, tmp_path / "missing.sqlite"], providers, now)
    assert connect.call_count == 3
    assert [(b.provider, b.spend_1d, b.spend_7d, b.spend_30d) for b in burn] == [
        ("independent", 500, 500, 500),
        ("claude-cli", 4, 8, 16),
    ]


def test_learn_observed_limits_writes_parseable_plans_toml(tmp_path):
    repo = Repository(tmp_path / "calls.sqlite")
    # Relative to now: learning has a 90-day lookback, and a fixed calendar
    # date silently expires out of it.
    event_at = datetime.now(UTC) - timedelta(days=1)
    repo.write_call(
        _call("before", event_at - timedelta(minutes=10), tokens=100, outcome=Outcome.OK)
    )
    repo.write_call(_call("event", event_at, tokens=0, outcome=Outcome.RATE_LIMIT))
    plans_path = tmp_path / "plans.toml"

    plans = {}
    updates = learn_observed_limits([repo.db_path], plans, path=plans_path)

    assert plans_path.exists()
    assert any(
        u.provider == "claude-cli"
        and u.window == "5h"
        and u.unit == "tokens_total"
        and u.new_quota == 100
        and u.action == "added"
        for u in updates
    )
    loaded = load_plans(path=plans_path)
    learned = [
        limit
        for limit in loaded["claude-cli"].limits
        if limit.window == "5h" and limit.unit == "tokens_total"
    ][0]
    assert learned.quota == 100
    assert learned.learned is True
    assert learned.source == "observed_429"
    assert learned.n_events == 1
