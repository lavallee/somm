"""Routing layer tests — tracker CRUD, Router fallback, cooldowns, circuit breaker.

No network. Uses FakeProvider instances that raise on command.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from somm.client import SommLLM
from somm.errors import (
    SommAuthError,
    SommBadRequest,
    SommInsufficientCredit,
    SommProvidersExhausted,
    SommRateLimited,
    SommTransientError,
)
from somm.providers.base import (
    ProviderHealth,
    SommChunk,
    SommModel,
    SommRequest,
    SommResponse,
)
from somm.routing import ProviderHealthTracker, Router
from somm_core import Outcome
from somm_core.config import Config
from somm_core.repository import Repository

# ---------------------------------------------------------------------------
# Helpers


def _tmp_repo(tmp_path: Path) -> Repository:
    cfg = Config()
    cfg.project = "rt"
    cfg.db_dir = tmp_path / ".somm"
    return Repository(cfg.db_path)


class ScriptedProvider:
    """Provider that plays from a script. Each call consumes one script entry.

    An entry is either a SommResponse (success) or an Exception instance.
    """

    def __init__(self, name: str, script: list) -> None:
        self.name = name
        self._script = list(script)
        self.calls = 0

    def generate(self, request: SommRequest) -> SommResponse:
        self.calls += 1
        if not self._script:
            raise AssertionError(f"{self.name}: no more script entries")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, request: SommRequest) -> Iterator[SommChunk]:  # pragma: no cover
        yield

    def health(self) -> ProviderHealth:
        return ProviderHealth(available=True)

    def models(self) -> list[SommModel]:
        return []

    def estimate_tokens(self, text: str, model: str) -> int:
        return 1


def _ok(text: str = "hello", model: str = "p1") -> SommResponse:
    return SommResponse(text=text, model=model, tokens_in=1, tokens_out=1, latency_ms=1, raw=None)


# ---------------------------------------------------------------------------
# ProviderHealthTracker


def test_tracker_default_is_healthy(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    h = tr.get("p1")
    assert h.cooldown_until is None
    assert h.consecutive_failures == 0
    assert not h.is_cooling()


def test_mark_failure_sets_cooldown(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    h = tr.mark_failure("p1", cooldown_s=60)
    assert h.is_cooling()
    assert h.consecutive_failures == 1
    # Second failure increments consecutive_failures
    h2 = tr.mark_failure("p1", cooldown_s=60)
    assert h2.consecutive_failures == 2


def test_mark_ok_clears_cooldown(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("p1", cooldown_s=60)
    tr.mark_ok("p1")
    h = tr.get("p1")
    assert not h.is_cooling()
    assert h.consecutive_failures == 0


def test_next_uncool_at_finds_soonest(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("p1", cooldown_s=300)
    tr.mark_failure("p2", cooldown_s=60)
    nxt = tr.next_uncool_at(["p1", "p2"])
    assert nxt is not None
    delta = (nxt - datetime.now(UTC)).total_seconds()
    assert 50 <= delta <= 65  # p2's cooldown


def test_cooldown_escalates_with_consecutive_failures(tmp_path):
    """The requested cooldown is the floor; every ten failures in a row double
    it, to a day at most. A withdrawn roster model stops costing a probe every
    two minutes and costs one a day instead."""
    from somm.routing import MAX_COOLDOWN_S, escalated_cooldown_s

    assert escalated_cooldown_s(60, 1) == 60
    assert escalated_cooldown_s(60, 10) == 60
    assert escalated_cooldown_s(60, 11) == 120
    assert escalated_cooldown_s(60, 21) == 240
    assert escalated_cooldown_s(60, 68166) == 60 * 2**10  # ten doublings is the most applied
    assert escalated_cooldown_s(120, 101) == MAX_COOLDOWN_S  # 120 * 2**10 would exceed the cap

    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    for _ in range(10):
        h = tr.mark_failure("openrouter", "dead-model", cooldown_s=60)
    remaining = (h.cooldown_until - datetime.now(UTC)).total_seconds()
    assert 50 <= remaining <= 65
    h = tr.mark_failure("openrouter", "dead-model", cooldown_s=60)
    remaining = (h.cooldown_until - datetime.now(UTC)).total_seconds()
    assert 110 <= remaining <= 125 and h.consecutive_failures == 11
    tr.mark_ok("openrouter", "dead-model")
    h = tr.mark_failure("openrouter", "dead-model", cooldown_s=60)
    assert h.consecutive_failures == 1


def test_dead_entries_are_long_failed_and_long_quiet(tmp_path):
    from somm.routing import dead_entries

    repo = _tmp_repo(tmp_path)
    with repo._open() as conn:
        conn.executemany(
            "INSERT INTO provider_health (provider, model, last_ok_at, consecutive_failures) "
            "VALUES (?, ?, ?, ?)",
            [
                ("openrouter", "openrouter/elephant-alpha", "2026-04-21T19:04:40+00:00", 68166),
                ("openrouter", "google/gemma-3-27b-it:free", None, 23862),
                ("openrouter", "nvidia/nemotron-3-super-120b-a12b:free", datetime.now(UTC).isoformat(), 150),
                ("minimax", "", "2026-01-01T00:00:00+00:00", 3),
            ],
        )
    dead = dead_entries(repo)
    assert [(d.provider, d.model) for d in dead] == [
        ("openrouter", "openrouter/elephant-alpha"),
        ("openrouter", "google/gemma-3-27b-it:free"),
    ]


def test_tracker_per_model_isolation(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("openrouter", "model-a", cooldown_s=60)
    # model-b is unaffected
    assert not tr.get("openrouter", "model-b").is_cooling()
    # provider-wide entry (model="") also unaffected
    assert not tr.get("openrouter").is_cooling()


# ---------------------------------------------------------------------------
# Router — happy path + fallback


def test_router_returns_first_success(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [_ok(model="p1-m")])
    p2 = ScriptedProvider("p2", [_ok(model="p2-m")])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi"))
    assert result.provider == "p1"
    assert result.response.model == "p1-m"
    assert p1.calls == 1
    assert p2.calls == 0


def test_router_falls_through_transient(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [SommTransientError("flaky", cooldown_s=5)])
    p2 = ScriptedProvider("p2", [_ok(model="p2-m")])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi"))
    assert result.provider == "p2"
    assert p1.calls == 1
    assert tr.get("p1").is_cooling()
    assert not tr.get("p2").is_cooling()


def test_router_falls_through_insufficient_credit(tmp_path):
    # A provider whose balance has lapsed must be skipped, not abort the chain.
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [SommInsufficientCredit("p1 out of credit")])
    p2 = ScriptedProvider("p2", [_ok(model="p2-m")])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi"))
    assert result.provider == "p2"
    assert p1.calls == 1
    # Lapsed provider is sidelined with a long cooldown (won't replenish soon).
    rec = tr.get("p1")
    assert rec.is_cooling()
    assert (rec.cooldown_until - datetime.now(UTC)).total_seconds() > 600


def test_router_raises_fatal_immediately(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [SommBadRequest("malformed")])
    p2 = ScriptedProvider("p2", [_ok()])
    r = Router([p1, p2], tr)

    with pytest.raises(SommBadRequest):
        r.dispatch(SommRequest(prompt="hi"))
    # p2 never called
    assert p2.calls == 0


def test_router_routes_past_auth_failure(tmp_path):
    """Issue #71: one bad key on the head of the chain must not fail every
    unpinned call when a healthy provider sits behind it."""
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("minimax", [SommAuthError("minimax auth failed (401)")])
    p2 = ScriptedProvider("gemini", [_ok(model="g"), _ok(model="g")])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi"))
    assert result.provider == "gemini"
    assert [name for name, _ in result.skipped] == ["minimax"]
    assert isinstance(result.skipped[0][1], SommAuthError)
    # The bad provider is cooled, so the next call does not re-hit it.
    assert tr.get("minimax").is_cooling()
    second = r.dispatch(SommRequest(prompt="hi"))
    assert second.provider == "gemini"
    assert second.skipped == []
    assert p1.calls == 1


def test_router_raises_auth_when_every_provider_rejects_its_key(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [SommAuthError("p1 bad key")])
    p2 = ScriptedProvider("p2", [SommAuthError("p2 bad key")])
    r = Router([p1, p2], tr)

    with pytest.raises(SommAuthError) as excinfo:
        r.dispatch(SommRequest(prompt="hi"), wait=30)
    assert "p1 bad key" in str(excinfo.value)
    assert "p1, p2" in str(excinfo.value)


def test_router_raises_auth_not_exhausted_when_rest_of_chain_is_cooling(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("p2", cooldown_s=300)
    p1 = ScriptedProvider("p1", [SommAuthError("p1 bad key")])
    p2 = ScriptedProvider("p2", [])
    r = Router([p1, p2], tr)

    with pytest.raises(SommAuthError, match="p1 bad key"):
        r.dispatch(SommRequest(prompt="hi"))


def test_router_skips_cooled_provider(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    # Pre-cool p1
    tr.mark_failure("p1", cooldown_s=300)
    p1 = ScriptedProvider("p1", [])  # no script — will error if called
    p2 = ScriptedProvider("p2", [_ok(model="p2-m")])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi"))
    assert result.provider == "p2"
    assert p1.calls == 0


def test_router_exhausted_when_all_cooled_too_long(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("p1", cooldown_s=3600)  # 1h cool
    tr.mark_failure("p2", cooldown_s=3600)
    p1 = ScriptedProvider("p1", [])
    p2 = ScriptedProvider("p2", [])
    r = Router([p1, p2], tr, exhausted_sleep_cap_s=5)

    with pytest.raises(SommProvidersExhausted):
        r.dispatch(SommRequest(prompt="hi"))
    assert p1.calls == 0
    assert p2.calls == 0


def test_router_all_cooled_wait_none_is_fail_fast(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("p1", cooldown_s=3)
    p1 = ScriptedProvider("p1", [])
    r = Router([p1], tr)

    def _unexpected_sleep(_seconds):
        raise AssertionError("wait=None must not sleep")

    monkeypatch.setattr("somm.routing.time.sleep", _unexpected_sleep)
    with pytest.raises(SommProvidersExhausted, match="next available"):
        r.dispatch(SommRequest(prompt="hi"), wait=None)
    assert p1.calls == 0


def test_router_retry_max_retries_positive_cooldown_without_deadline(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider(
        "p1",
        [
            SommTransientError("flaky", cooldown_s=30),
            SommTransientError("flaky", cooldown_s=30),
            _ok(model="p1-m"),
        ],
    )
    r = Router([p1], tr)

    result = r.dispatch(
        SommRequest(prompt="hi"),
        retry_max=2,
        retry_backoff_s=0.0,
    )

    assert result.provider == "p1"
    assert p1.calls == 3


def test_router_retry_max_exhaustion_without_deadline(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider(
        "p1",
        [
            SommTransientError("flaky", cooldown_s=30),
            SommTransientError("flaky", cooldown_s=30),
            SommTransientError("flaky", cooldown_s=30),
        ],
    )
    r = Router([p1], tr)

    with pytest.raises(SommProvidersExhausted):
        r.dispatch(
            SommRequest(prompt="hi"),
            retry_max=2,
            retry_backoff_s=0.0,
        )

    assert p1.calls == 3


def test_router_waits_until_cooldown_expires_then_succeeds(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    tr.mark_failure("p1", cooldown_s=3)
    p1 = ScriptedProvider("p1", [_ok(model="p1-m")])
    r = Router([p1], tr)

    now = 100.0
    sleeps: list[float] = []
    real_get = tr.get

    def fake_monotonic():
        return now

    def fake_sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def fake_get(provider, model=""):
        if now >= 103.0:
            tr.clear(provider, model)
        return real_get(provider, model)

    jitter_bounds: list[tuple[float, float]] = []

    def fake_jitter(low, high):
        jitter_bounds.append((low, high))
        return 1.0

    monkeypatch.setattr("somm.routing.time.monotonic", fake_monotonic)
    monkeypatch.setattr("somm.routing.time.sleep", fake_sleep)
    monkeypatch.setattr("somm.routing.random.uniform", fake_jitter)
    monkeypatch.setattr(tr, "get", fake_get)

    result = r.dispatch(SommRequest(prompt="hi"), wait=10)
    assert result.provider == "p1"
    assert p1.calls == 1
    assert len(sleeps) == 1
    assert 3.4 <= sleeps[0] <= 5.1
    assert jitter_bounds == [(0.5, 2.0)]


def test_chain_leaves_unused_paid_fallback_quota_unread(tmp_path, monkeypatch):
    from somm_core.plans import Plan, PlanLimit

    plans = {"minimax": Plan(provider="minimax", mode="metered", enforce=True,
                             limits=[PlanLimit(window="5h", quota=1, unit="requests")])}
    monkeypatch.setattr("somm.client.load_plans", lambda: plans)
    monkeypatch.setattr("somm.client.fleet_db_paths",
                        lambda **_kw: pytest.fail("unused paid fallback scanned the fleet"))
    cfg = Config(db_dir=tmp_path / "private-chain")
    local = ScriptedProvider("ollama", [_ok("local")])
    paid = ScriptedProvider("minimax", [])
    llm = SommLLM(config=cfg, providers=[local, paid])
    try:
        assert llm.generate("hello").provider == "ollama"
        assert paid.calls == 0
    finally:
        llm.close()


def test_chain_defers_spent_plan_and_skips_blocked_plan(tmp_path):
    from types import SimpleNamespace

    decisions = {"at-pace": "ok", "near-cap": "defer", "out-of-quota": "block"}
    first = ScriptedProvider("near-cap", [_ok("overflow")])
    blocked = ScriptedProvider("out-of-quota", [])
    healthy = ScriptedProvider("at-pace", [SommTransientError("temporary outage")])
    tracker = ProviderHealthTracker(_tmp_repo(tmp_path))
    router = Router([first, blocked, healthy], tracker,
                    plan_governor=SimpleNamespace(decision=decisions.__getitem__))
    route = {}
    assert router.dispatch(SommRequest(prompt="hi"), route=route).provider == "near-cap"
    assert healthy.calls == first.calls == 1 and blocked.calls == 0
    assert route["first"][0] == "at-pace"
    assert any(name == "out-of-quota" and reason == "plan_blocked"
               for name, _model, reason in route["skipped"])

    exhausted = Router([blocked], tracker,
                       plan_governor=SimpleNamespace(decision=decisions.__getitem__))
    with pytest.raises(SommProvidersExhausted, match="all providers blocked"):
        exhausted.dispatch(SommRequest(prompt="hi"))
    assert blocked.calls == 0


@pytest.mark.parametrize("first_paid_route", [None, "minimax"])
def test_quota_reads_follow_eligible_routes(tmp_path, monkeypatch, capsys, first_paid_route):
    from somm_core.models import Call
    from somm_core.plans import Plan, PlanLimit

    usage = _tmp_repo(tmp_path)
    usage.write_call(Call(
        id="paid-request", ts=datetime.now(UTC), project="rt", workload_id=None,
        prompt_id=None, provider="minimax", model="model", tokens_in=1, tokens_out=1,
        latency_ms=1, cost_usd=0, outcome=Outcome.OK, error_kind=None,
        prompt_hash="p", response_hash="r",
    ))
    plans = {"minimax": Plan(provider="minimax", mode="metered", enforce=True,
                             limits=[PlanLimit(window="5h", quota=1, unit="requests")])}
    reads = []

    def ledger_paths(**_kwargs):
        reads.append(usage.db_path)
        return [usage.db_path]

    monkeypatch.setattr("somm.client.load_plans", lambda: plans)
    monkeypatch.setattr("somm.client.fleet_db_paths", ledger_paths)
    monkeypatch.setattr("somm.plan_governor._warned_plan_pace", set())
    cfg = Config(db_dir=tmp_path / "private-client")
    paid = ScriptedProvider("minimax", [_ok("paid")])
    local = ScriptedProvider("ollama", [_ok("local")] * 3)
    llm = SommLLM(config=cfg, providers=[paid, local])
    try:
        assert reads == []
        assert llm.generate("hello", provider="ollama").text == "local"
        assert reads == []
        assert "minimax plan" not in capsys.readouterr().err

        first = llm.generate("hello", provider=first_paid_route)
        assert first.provider == (first_paid_route or "ollama")
        assert reads == [usage.db_path]
        assert "minimax plan" in capsys.readouterr().err

        assert llm.generate("hello").provider == "ollama"
        assert paid.calls == int(first_paid_route is not None)
        assert reads == [usage.db_path]
        assert "minimax plan" not in capsys.readouterr().err
    finally:
        llm.close()


def test_generate_wait_deadline_records_one_error_row(tmp_path, monkeypatch):
    cfg = Config()
    cfg.project = "rt-client"
    cfg.db_dir = tmp_path / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"
    p1 = ScriptedProvider("p1", [])
    llm = SommLLM(config=cfg, providers=[p1], on_error=lambda _e: None)

    now = 50.0
    sleeps: list[float] = []

    def fake_monotonic():
        return now

    def fake_sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr("somm.routing.time.monotonic", fake_monotonic)
    monkeypatch.setattr("somm.routing.time.sleep", fake_sleep)
    monkeypatch.setattr("somm.routing.random.uniform", lambda _lo, _hi: 1.0)
    monkeypatch.setattr(
        llm._writer,
        "submit",
        lambda call: llm.repo.write_calls_batch([call]),
    )

    try:
        llm._tracker.mark_failure("p1", cooldown_s=3600)
        with pytest.raises(SommProvidersExhausted) as exc_info:
            llm.generate("hi", workload="wait_deadline", wait=2)
        assert "after 2.0s" in str(exc_info.value)
        assert "next tracked cooldown expires" in str(exc_info.value)
        assert sum(sleeps) == pytest.approx(2.0)
        with llm.repo._open() as conn:
            rows = conn.execute(
                "SELECT outcome, error_kind, error_detail FROM calls"
            ).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == Outcome.EXHAUSTED.value
        assert rows[0][1] == "SommProvidersExhausted"
        assert "after 2.0s" in rows[0][2]
    finally:
        llm.close()


def test_generate_wait_env_and_explicit_fail_fast_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOMM_PROJECT", "wait-env")
    monkeypatch.setenv("SOMM_WAIT_ON_EXHAUSTED", "10")
    p1 = ScriptedProvider("p1", [_ok(model="p1-m")])
    llm = SommLLM(providers=[p1], on_error=lambda _e: None)

    now = 100.0
    release_at: float | None = 103.0
    sleeps: list[float] = []
    real_get = llm._tracker.get

    def fake_monotonic():
        return now

    def fake_sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def fake_get(provider, model=""):
        if release_at is not None and now >= release_at:
            llm._tracker.clear(provider, model)
        return real_get(provider, model)

    monkeypatch.setattr("somm.routing.time.monotonic", fake_monotonic)
    monkeypatch.setattr("somm.routing.time.sleep", fake_sleep)
    monkeypatch.setattr("somm.routing.random.uniform", lambda _lo, _hi: 1.0)
    monkeypatch.setattr(llm._tracker, "get", fake_get)

    try:
        llm._tracker.mark_failure("p1", cooldown_s=3)
        result = llm.generate("hi", workload="env_wait")
        assert result.outcome == Outcome.OK
        assert sleeps

        release_at = None
        sleeps.clear()
        llm._tracker.mark_failure("p1", cooldown_s=3600)
        result = llm.generate("hi", workload="env_wait_zero", wait=0)
        assert result.outcome == Outcome.EXHAUSTED
        assert sleeps == []

        result = llm.generate("hi", workload="env_wait_none", wait=None)
        assert result.outcome == Outcome.EXHAUSTED
        assert sleeps == []
    finally:
        llm.close()


def test_router_rate_limited_uses_retry_after(tmp_path):
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [SommRateLimited("429", retry_after_s=200)])
    p2 = ScriptedProvider("p2", [_ok()])
    r = Router([p1, p2], tr)

    r.dispatch(SommRequest(prompt="hi"))
    h1 = tr.get("p1")
    assert h1.cooldown_until is not None
    remaining = (h1.cooldown_until - datetime.now(UTC)).total_seconds()
    # ~200s retry-after
    assert 190 <= remaining <= 210


def test_router_empty_response_falls_through(tmp_path):
    """Empty responses trigger fallthrough to the next provider by default."""
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider(
        "p1",
        [SommResponse(text="   ", model="m", tokens_in=0, tokens_out=0, latency_ms=1)],
    )
    p2 = ScriptedProvider("p2", [_ok()])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi"))
    assert result.provider == "p2"  # p1 was empty → fell through to p2
    assert result.response.text.strip() != ""
    assert tr.get("p1").is_cooling()  # short cooldown on p1


def test_router_empty_response_accepted_with_allow_empty(tmp_path):
    """When allow_empty=True, empty responses are returned as-is."""
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider(
        "p1",
        [SommResponse(text="   ", model="m", tokens_in=0, tokens_out=0, latency_ms=1)],
    )
    p2 = ScriptedProvider("p2", [_ok()])
    r = Router([p1, p2], tr)

    result = r.dispatch(SommRequest(prompt="hi", allow_empty=True))
    assert result.provider == "p1"  # allow_empty=True — accept the empty response
    assert result.response.text.strip() == ""
    assert not tr.get("p1").is_cooling()  # no cooling — caller opted in


def test_router_circuit_break_after_n_failures(tmp_path):
    """After N consecutive failures on a provider, cooldown escalates."""
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    # Pre-seed 4 failures with near-zero cooldown so they've expired when
    # router runs — we want the 5th failure (from the router) to trigger
    # circuit break, not be skipped as still-cooling.
    for _ in range(4):
        tr.mark_failure("p1", cooldown_s=0.001)
    # Sanity: p1 should no longer be cooling
    import time as _t

    _t.sleep(0.01)
    assert not tr.get("p1").is_cooling()

    # Now a 5th failure from the router triggers the long cooldown.
    p1 = ScriptedProvider("p1", [SommTransientError("still bad", cooldown_s=1)])
    p2 = ScriptedProvider("p2", [_ok()])
    r = Router([p1, p2], tr, circuit_break_after=5, circuit_break_cooldown_s=1800)

    r.dispatch(SommRequest(prompt="hi"))
    h = tr.get("p1")
    assert h.consecutive_failures >= 5
    remaining = (h.cooldown_until - datetime.now(UTC)).total_seconds()
    assert remaining >= 1700  # long cooldown engaged


def test_router_clears_cooldown_after_success(tmp_path):
    """Successful call clears the (provider) cooldown + failure counter."""
    repo = _tmp_repo(tmp_path)
    tr = ProviderHealthTracker(repo)
    p1 = ScriptedProvider("p1", [SommTransientError("flaky", cooldown_s=5), _ok()])
    p2 = ScriptedProvider("p2", [_ok(model="p2-m")])
    r = Router([p1, p2], tr)

    # First call — p1 fails, p2 handles
    r.dispatch(SommRequest(prompt="hi"))
    assert tr.get("p1").is_cooling()

    # Simulate cooldown expiry by manually clearing
    tr.clear("p1")
    assert not tr.get("p1").is_cooling()

    # Second call — p1 succeeds, counter clears
    result = r.dispatch(SommRequest(prompt="hi2"))
    assert result.provider == "p1"
    assert tr.get("p1").consecutive_failures == 0


# ---------------------------------------------------------------------------
# Health bookkeeping after a success is best-effort. Before the fix, a
# `database is locked` from mark_ok() was raised inside the try that decides
# provider failure: the healthy provider was cooled for 60 s, the next
# provider was called and paid for, and the first answer was discarded.


def _locked(*_args, **_kwargs):
    import sqlite3

    raise sqlite3.OperationalError("database is locked")


def test_health_write_failure_after_success_returns_the_answer(tmp_path, monkeypatch):
    tr = ProviderHealthTracker(_tmp_repo(tmp_path))
    p1 = ScriptedProvider("p1", [_ok(text="paid answer")])
    p2 = ScriptedProvider("p2", [_ok(text="second purchase")])
    monkeypatch.setattr(tr, "mark_ok", _locked)

    result = Router([p1, p2], tr).dispatch(SommRequest(prompt="hi"))

    assert result.provider == "p1"
    assert result.response.text == "paid answer"
    assert (p1.calls, p2.calls) == (1, 0)
    assert not tr.get("p1").is_cooling()


def test_health_write_failure_after_empty_response_still_moves_on(tmp_path, monkeypatch):
    tr = ProviderHealthTracker(_tmp_repo(tmp_path))
    p1 = ScriptedProvider("p1", [_ok(text="")])
    p2 = ScriptedProvider("p2", [_ok(text="real")])
    monkeypatch.setattr(tr, "mark_failure", _locked)

    result = Router([p1, p2], tr).dispatch(SommRequest(prompt="hi"))

    assert result.provider == "p2"
    assert (p1.calls, p2.calls) == (1, 1)


def test_agenerate_health_write_failure_returns_the_answer(tmp_path, monkeypatch):
    import asyncio

    cfg = Config()
    cfg.project = "rt-health"
    cfg.mode = "observe"
    cfg.db_dir = tmp_path / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"
    p1 = ScriptedProvider("p1", [_ok(text="paid answer")])
    p2 = ScriptedProvider("p2", [_ok(text="second purchase")])
    llm = SommLLM(config=cfg, providers=[p1, p2], on_error=lambda _e: None)
    try:
        monkeypatch.setattr(llm._tracker, "mark_ok", _locked)
        result = asyncio.run(llm.agenerate("hi", workload="health_write"))
    finally:
        llm.close()
    assert result.text == "paid answer"
    assert (p1.calls, p2.calls) == (1, 0)


class _StreamingProvider(ScriptedProvider):
    def stream(self, request: SommRequest) -> Iterator[SommChunk]:
        self.calls += 1
        yield SommChunk(text="streamed ")
        yield SommChunk(text="answer", done=True)


def test_stream_health_write_failure_keeps_the_streamed_answer(tmp_path, monkeypatch):
    cfg = Config()
    cfg.project = "rt-health-stream"
    cfg.mode = "observe"
    cfg.db_dir = tmp_path / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"
    p1 = _StreamingProvider("p1", [])
    p2 = _StreamingProvider("p2", [])
    llm = SommLLM(config=cfg, providers=[p1, p2], on_error=lambda _e: None)
    try:
        monkeypatch.setattr(llm._tracker, "mark_ok", _locked)
        text = "".join(llm.stream("hi", workload="health_write_stream"))
        llm._writer.flush()
        with llm.repo._open() as conn:
            outcomes = [r[0] for r in conn.execute("SELECT outcome FROM calls")]
    finally:
        llm.close()
    assert text == "streamed answer"
    assert (p1.calls, p2.calls) == (1, 0)
    assert outcomes == [Outcome.OK.value]


# ---------------------------------------------------------------------------
# A retry policy with only `backoff_s` used to loop forever (retry_max None,
# no deadline): the audit probe was at 28 attempts after 3 s and counting.


def _always_transient(name: str, limit: int = 50) -> ScriptedProvider:
    return ScriptedProvider(name, [SommTransientError("flaky", cooldown_s=30)] * limit)


def test_backoff_only_retry_policy_stops_at_the_default_cap(tmp_path):
    from somm.routing import DEFAULT_POLICY_RETRY_MAX

    tr = ProviderHealthTracker(_tmp_repo(tmp_path))
    p1 = _always_transient("p1")
    with pytest.raises(SommProvidersExhausted, match="policy retries"):
        Router([p1], tr).dispatch(SommRequest(prompt="hi"), retry_backoff_s=0.0)
    assert DEFAULT_POLICY_RETRY_MAX == 3
    assert p1.calls == 1 + DEFAULT_POLICY_RETRY_MAX


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_invalid_retry_max_falls_back_to_the_default_cap(tmp_path, bad):
    from somm.routing import DEFAULT_POLICY_RETRY_MAX

    tr = ProviderHealthTracker(_tmp_repo(tmp_path))
    p1 = _always_transient("p1")
    with pytest.raises(SommProvidersExhausted):
        Router([p1], tr).dispatch(SommRequest(prompt="hi"), retry_max=bad, retry_backoff_s=0.0)
    assert p1.calls == 1 + DEFAULT_POLICY_RETRY_MAX


def test_backoff_only_workload_policy_terminates_through_generate(tmp_path):
    cfg = Config()
    cfg.project = "rt-retry"
    cfg.mode = "observe"
    cfg.db_dir = tmp_path / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"
    p1 = _always_transient("p1")
    llm = SommLLM(config=cfg, providers=[p1], on_error=lambda _e: None)
    try:
        wl = llm.repo.register_workload(name="retry_backoff_only", project="rt-retry")
        llm.repo.set_workload_policy(
            wl.id, {"fallback": [{"provider": "p1", "model": "m"}], "retry": {"backoff_s": 0.0}}
        )
        try:
            llm.generate("hi", workload="retry_backoff_only")
        except SommProvidersExhausted:
            pass
    finally:
        llm.close()
    assert 1 < p1.calls <= 4
