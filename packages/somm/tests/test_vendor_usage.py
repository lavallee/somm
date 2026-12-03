import json

from somm import vendor_usage as V


def _event(ts, used, reached=None, minutes=10080, resets=1794985745):
    return {"timestamp": ts, "type": "event_msg", "payload": {
        "type": "token_count", "info": {},
        "rate_limits": {"primary": {"used_percent": used, "window_minutes": minutes,
                                    "resets_at": resets},
                        "secondary": None, "plan_type": "pro",
                        "rate_limit_reached_type": reached,
                        "credits": {"has_credits": True, "balance": "12.5"}}}}


def _write(path, events, junk_first=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (['{"partial'] if junk_first else []) + [json.dumps(e) for e in events]
    path.write_text("\n".join(lines) + "\n")


def test_codex_reads_the_newest_rate_limits_event(tmp_path):
    log = tmp_path / "sessions/2026/11/13/rollout-a.jsonl"
    _write(log, [_event("2026-11-13T09:00:00Z", 2.0), {"type": "other"},
                 _event("2026-11-13T09:49:18Z", 4.0)], junk_first=True)
    [r] = V.codex_readings(tmp_path)
    assert r["provider"] == "codex-cli" and r["plan"] == "pro"
    assert r["window"] == "7d" and r["used_pct"] == 4.0
    assert r["observed_at"] == "2026-11-13T09:49:18Z"
    assert r["resets_at"].startswith("2026-11-")
    assert r["credits_balance"] == "12.5"


def test_codex_skips_sessions_without_limits_and_labels_windows(tmp_path):
    import os
    old = tmp_path / "sessions/a.jsonl"
    _write(old, [_event("2026-11-01T00:00:00Z", 50.0, minutes=300)])
    new = tmp_path / "sessions/b.jsonl"
    _write(new, [{"type": "session_meta"}])
    os.utime(old, (1, 1))
    [r] = V.codex_readings(tmp_path)
    assert r["window"] == "5h" and r["used_pct"] == 50.0


def test_claude_plan_observation_uses_verified_attempt_start_and_holds_overage(tmp_path):
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    started = (now - timedelta(minutes=12)).isoformat()
    finished = (now - timedelta(minutes=1)).isoformat()
    reset = (now + timedelta(days=6)).isoformat()
    start = tmp_path / "attempt-0-started.json"
    end = tmp_path / "attempt-0-finished.json"
    shared = {"schema": "fab.execution-receipt/v1", "attempt_id": "job:attempt:0", "backend": "claude-cli"}
    start.write_text(json.dumps({**shared, "occurred_at": started,
                                 "kind": "attempt_started"}))
    terminal = {**shared, "occurred_at": finished, "kind": "attempt_finished",
                "vendor_windows": [{"window": "7d", "used_pct": 42.0, "status": "allowed",
                                    "using_overage": True, "resets_at": reset}]}
    end.write_text(json.dumps(terminal))
    env = {"SOMM_CLAUDE_QUOTA_RECEIPT": str(end)}
    [reading] = V.claude_receipt_readings(env)
    assert reading["used_pct"] == 42 and reading["limit_reached"] == "overage"
    assert reading["observed_at"] == started
    assert reading["observation_time_basis"] == "attempt_started_lower_bound"
    assert reading["account_scope_verified"] is False
    end.write_text(json.dumps({**terminal, "attempt_id": "unrelated:attempt:0"}))
    assert V.claude_receipt_readings(env) == []


def test_claude_receipt_scope_must_match_current_seat(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta
    from subprocess import CompletedProcess

    from somm import claude_account

    status = {
        "loggedIn": True, "apiProvider": "firstParty", "authMethod": "claude.ai",
        "orgId": "fixture-org", "email": "first@example.test", "subscriptionType": "max",
    }
    env = {claude_account.SCOPE_KEY: "k" * 40}

    def run(command, **options):
        assert command[1:] == ["auth", "status", "--json"]
        assert claude_account.SCOPE_KEY not in options["env"]
        return CompletedProcess(command, 0, stdout=json.dumps(status))

    monkeypatch.setattr(claude_account.subprocess, "run", run)
    scope = claude_account.local_claude_scope(env)
    assert claude_account.valid_claude_scope(scope) and "first@example.test" not in scope
    now = datetime.now(UTC)
    common = {"schema": "fab.execution-receipt/v1", "attempt_id": "job:attempt:0", "backend": "claude-cli"}
    start = tmp_path / "attempt-0-started.json"
    finish = tmp_path / "attempt-0-finished.json"
    start.write_text(json.dumps({**common, "kind": "attempt_started",
                                 "occurred_at": (now-timedelta(minutes=2)).isoformat()}))
    finish.write_text(json.dumps({
        **common, "kind": "attempt_finished", "occurred_at": (now-timedelta(minutes=1)).isoformat(),
        "vendor_account_scope": scope, "vendor_windows": [{
            "window": "7d", "used_pct": 42, "status": "allowed", "using_overage": False,
            "resets_at": (now+timedelta(days=2)).isoformat(),
        }],
    }))
    env["SOMM_CLAUDE_QUOTA_RECEIPT"] = str(finish)
    assert V.claude_receipt_readings(env)[0]["account_scope_verified"] is True
    status["email"] = "other@example.test"
    assert V.claude_receipt_readings(env)[0]["account_scope_verified"] is False
    assert claude_account.local_claude_scope({**env, "ANTHROPIC_BASE_URL": "https://example.test"}) is None


def test_claude_index_picks_scope_and_preserves_overlap_holds(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    index = tmp_path / "quota.sqlite"
    first = "claude-seat-hmac-sha256/v1:" + "a" * 64
    other = "claude-seat-hmac-sha256/v1:" + "b" * 64

    def add(name, scope, start, end, used, status="allowed"):
        folder = tmp_path / name
        folder.mkdir()
        common = {"schema": "fab.execution-receipt/v1", "attempt_id": f"{name}:attempt:0",
                  "backend": "claude-cli"}
        (folder / "attempt-0-started.json").write_text(json.dumps({
            **common, "kind": "attempt_started", "occurred_at": (now-timedelta(minutes=start)).isoformat(),
        }))
        finish = folder / "attempt-0-finished.json"
        finish.write_text(json.dumps({
            **common, "kind": "attempt_finished", "occurred_at": (now-timedelta(minutes=end)).isoformat(),
            "vendor_account_scope": scope,
            "vendor_windows": [{"window": "7d", "used_pct": used, "status": status,
                                "using_overage": False, "resets_at": (now+timedelta(days=1)).isoformat()}],
        }))
        V.index_claude_quota_receipt(finish, index)
        return finish

    add("first-hold", first, 20, 12, 99, "rejected")
    concurrent = add("first-concurrent", first, 16, 10, 30)
    V.index_claude_quota_receipt(concurrent, index)
    add("second-allowed", other, 6, 5, 17)
    add("unbound", None, 3, 2, 0)
    current = first
    monkeypatch.setattr(V, "local_claude_scope", lambda _env: current)
    env = {"SOMM_CLAUDE_QUOTA_INDEX": str(index)}
    [row] = V.claude_receipt_readings(env)
    assert row["limit_reached"] == "rejected"
    add("first-later", first, 9, 8, 32)
    [row] = V.claude_receipt_readings(env)
    assert row["used_pct"] == 32 and row["limit_reached"] is None
    current = other
    assert V.claude_receipt_readings(env)[0]["used_pct"] == 17
    assert V.claude_receipt_readings({**env, "SOMM_CLAUDE_QUOTA_RECEIPT": str(concurrent)})[0][
        "account_scope_verified"
    ] is False
    current = None
    assert V.claude_receipt_readings(env) == []


def test_codex_without_a_home_is_empty(tmp_path):
    assert V.codex_readings(tmp_path / "missing") == []


def test_codex_explicit_refresh_prefers_live_reset_to_stale_exhaustion(tmp_path, monkeypatch, capsys):
    from somm.cli import main

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "codex/sessions/a.jsonl", [_event("2026-11-13T09:49:18Z", 100)])
    monkeypatch.setattr(V.time, "time", lambda: 1794980000)
    monkeypatch.setattr("somm.codex_account.account_rpc", lambda method, **_kwargs: {
        "rateLimits": {
            "limitId": "codex", "planType": "pro",
            "primary": {"windowDurationMins": 10080, "usedPercent": 0, "resetsAt": 1794986000},
            "secondary": {"windowDurationMins": 300, "usedPercent": True, "resetsAt": 1794984000},
            "credits": {"balance": "9.5", "ignored_account_data": "private"},
        },
        "rateLimitsByLimitId": {"another-product": {
            "primary": {"windowDurationMins": 300, "usedPercent": 99, "resetsAt": 1794984000},
        }},
    })
    main(["plans", "--windows-only"])
    [passive] = json.loads(capsys.readouterr().out)["vendor"]
    assert passive["used_pct"] == 100 and passive["source"] == "codex session log"

    main(["plans", "--windows-only", "--refresh-codex"])
    [live] = json.loads(capsys.readouterr().out)["vendor"]
    assert live["window"] == "7d" and live["used_pct"] == 0
    assert live["source"] == "codex account RPC"
    assert live["resets_at"] != passive["resets_at"]
    assert live["credits_balance"] == "9.5"
    assert "private" not in json.dumps(live)


def test_failed_codex_refresh_preserves_session_timestamp(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write(tmp_path / "sessions/a.jsonl", [_event("2026-11-13T09:49:18Z", 100)])

    def unavailable():
        raise TimeoutError("Codex account RPC timed out")

    monkeypatch.setattr(V, "live_codex_readings", unavailable)
    [row] = V.vendor_readings({}, refresh_codex=True)
    assert row["used_pct"] == 100 and row["source"] == "codex session log"
    assert row["observed_at"] == "2026-11-13T09:49:18Z"
    assert row["live_refresh"] == "unavailable"


def test_minimax_needs_a_key_and_reports_both_windows(monkeypatch):
    assert V.minimax_readings({}) == []
    import somm.providers.minimax as m
    monkeypatch.setattr(m, "plan_remains", lambda key: {"interval_used_pct": 10, "weekly_used_pct": 32})
    rs = V.minimax_readings({"MINIMAX_API_KEY": "k"})
    assert [(r["window"], r["used_pct"]) for r in rs] == [("5h", 10.0), ("7d", 32.0)]


def test_one_broken_reader_does_not_hide_the_others(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "minimax_readings", lambda env: 1 / 0)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write(tmp_path / "sessions/a.jsonl", [_event("2026-11-13T09:49:18Z", 4.0)])
    assert [r["provider"] for r in V.vendor_readings({})] == ["codex-cli"]


def test_deepseek_balance_parses_each_currency(monkeypatch):
    monkeypatch.setattr(V, "_request", lambda url, key, **k: {"is_available": True, "balance_infos": [
        {"currency": "USD", "total_balance": "12.50", "granted_balance": "2.50", "topped_up_balance": "10.00"}]})
    [b] = V.deepseek_balance({"DEEPSEEK_API_KEY": "k"})
    assert (b["provider"], b["balance"], b["granted"], b["available"]) == ("deepseek", 12.5, 2.5, True)
    assert V.deepseek_balance({}) == []


def test_openrouter_balance_is_purchased_minus_used(monkeypatch):
    monkeypatch.setattr(V, "_request", lambda url, key, **k: {"data": {"total_credits": 20, "total_usage": 7.25}})
    [b] = V.openrouter_balance({"OPENROUTER_API_KEY": "k"})
    assert b["balance"] == 12.75


def test_runpod_balance_and_spend_rate(monkeypatch):
    seen = {}

    def fake(url, key, body=None, **k):
        seen["body"] = body
        return {"data": {"myself": {"clientBalance": 41.2, "currentSpendPerHr": 0.69, "spendLimit": 80}}}

    monkeypatch.setattr(V, "_request", fake)
    [b] = V.runpod_balance({"RUNPOD_API_KEY": "k"})
    assert (b["balance"], b["spend_per_hr"]) == (41.2, 0.69)
    assert "clientBalance" in seen["body"]["query"]


def test_failed_balance_read_is_reported_not_hidden(monkeypatch):
    def boom(url, key, **k):
        raise OSError("HTTP 401")

    monkeypatch.setattr(V, "_request", boom)
    out = V.balances({"DEEPSEEK_API_KEY": "k"})
    assert out == [{"provider": "deepseek", "error": "OSError: HTTP 401", "observed_at": out[0]["observed_at"]}]


def test_plans_json_without_declared_plans_still_reports_vendor_and_balances(tmp_path, monkeypatch, capsys):
    import json as _json

    from somm.cli import main

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for k in ("MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "RUNPOD_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    _write(tmp_path / "codex/sessions/a.jsonl", [_event("2026-11-13T09:49:18Z", 4.0)])
    monkeypatch.chdir(tmp_path)
    try:
        main(["plans", "--json"])
    except SystemExit as e:
        assert e.code in (0, None)
    out = _json.loads(capsys.readouterr().out)
    assert out["limits"] == [] and out["balances"] == []
    assert out["vendor"][0]["provider"] == "codex-cli"


def test_vast_balance_keeps_only_money(monkeypatch):
    monkeypatch.setattr(V, "_request", lambda url, key, **k: {"id": 1, "email": "x@y", "balance": 17.5, "ssh_key": "k"})
    [b] = V.vast_balance({"VAST_API_KEY": "k"})
    assert b["balance"] == 17.5 and "email" not in json.dumps(b) and "x@y" not in json.dumps(b)
    assert V.vast_balance({}) == []


def test_access_only_providers_report_key_ok_without_balance(monkeypatch):
    monkeypatch.setattr(V, "_request", lambda url, key, **k: {"data": [{"id": "jev-1.13.0"}, {"id": "jev-latest"}]})
    out = {b["provider"]: b for b in V.balances({"TYPESAFE_API_KEY": "k", "SUBQ_API_KEY": "s"})}
    assert out["typesafe"]["balance"] is None and out["typesafe"]["key_ok"] is True
    assert out["typesafe"]["models"] == ["jev-1.13.0", "jev-latest"]
    assert "subq" in out


def test_credit_refusals_from_telemetry(tmp_path):
    import sqlite3
    from datetime import UTC, datetime, timedelta

    from somm_core.plans import credit_refusals

    now = datetime(2026, 11, 17, tzinfo=UTC)
    db = tmp_path / "calls.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE calls (provider TEXT, ts TEXT, outcome TEXT, error_kind TEXT)")
    rows = [("typesafe", (now - timedelta(days=1)).isoformat(), "error", "SommInsufficientCredit"),
            ("typesafe", (now - timedelta(days=2)).isoformat(), "error", "SommInsufficientCredit"),
            ("typesafe", (now - timedelta(days=40)).isoformat(), "error", "SommInsufficientCredit"),
            ("minimax", (now - timedelta(days=1)).isoformat(), "error", "SommTimeout")]
    conn.executemany("INSERT INTO calls VALUES (?,?,?,?)", rows)
    conn.commit()
    conn.close()
    [r] = credit_refusals([db, tmp_path / "missing.sqlite"], now=now)
    assert (r["provider"], r["count"]) == ("typesafe", 2)
    assert r["last_at"].startswith("2026-11-16")

    from somm_core.schema import _list_migrations

    index = next(path for version, path in _list_migrations() if version == 32)
    with sqlite3.connect(db) as conn:
        conn.executescript(index.read_text())
    assert credit_refusals([db, tmp_path / "missing.sqlite"], now=now) == [r]


def test_plans_windows_only_avoids_balance_and_spend_queries(tmp_path, monkeypatch, capsys):
    import pytest
    from somm.cli import main

    plans = tmp_path / "plans.toml"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SOMM_PLANS_PATH", str(plans))
    monkeypatch.chdir(tmp_path)
    def passive_vendor(*, refresh_codex):
        assert not refresh_codex
        return [{"provider": "example", "window": "7d"}]

    monkeypatch.setattr(V, "vendor_readings", passive_vendor)
    def forbidden(*_, **__):
        pytest.fail("the window projection queried balances or spending")
    monkeypatch.setattr(V, "balances", forbidden)
    monkeypatch.setattr("somm_core.plans.payg_burn_rates", forbidden)
    monkeypatch.setattr("somm_core.plans.credit_refusals", forbidden)
    for state in ("", '[example]\nmode="metered"\n[[example.limits]]\nwindow="7d"\nquota=10'):
        plans.write_text(state)
        assert main(["plans", "--windows-only"]) in (0, None)
        out = json.loads(capsys.readouterr().out)
        assert set(out) == {"scope", "limits", "vendor"}
        assert out["vendor"][0]["provider"] == "example"
        assert bool(out["limits"]) == bool(state)


def test_scoped_live_codex_projects_evidence_with_a_read_interval(monkeypatch):
    key = "a" * 40
    scope = "codex-seat-hmac-sha256/v1:" + "b" * 64

    def scoped(expected, *, timeout):
        assert expected == key
        assert timeout > 0
        return {"rateLimits":{"limitId":"codex","planType":"pro","primary":{
            "windowDurationMins":300,"usedPercent":98,"resetsAt":1794986000
        }}}, scope

    monkeypatch.setattr("somm.codex_account.scoped_rate_limits", scoped)
    instant = iter((1794980000,1794980001))
    monkeypatch.setattr(V.time, "time", lambda: next(instant))
    [window] = V.live_codex_readings(scope_key=key)
    assert window["window"] == "5h" and window["used_pct"] == 98
    assert window["account_scope"] == scope and window["account_scope_verified"] is True
    assert window["observation_finished_at"] > window["observed_at"]

def test_minimax_carries_provider_reset_and_ignores_inactive_window(monkeypatch):
    import io
    import time
    import urllib.request

    now = 1796307769
    monkeypatch.setattr(time, "time", lambda: now)
    fields = {
        "model_name": "general",
        "current_interval_remaining_percent": 89,
        "current_weekly_remaining_percent": 98,
        "start_time": 1796292000000,
        "end_time": 1796310000000,
        "weekly_start_time": 1795996800000,
        "weekly_end_time": 1796601600000,
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(
        json.dumps({"model_remains": [fields]}).encode()
    ))
    five, week = V.minimax_readings({"MINIMAX_API_KEY": "test"})
    assert (five["used_pct"], five["resets_at"]) == (11, "2026-12-03T15:00:00+00:00")
    assert (week["used_pct"], week["resets_at"]) == (2, "2026-12-07T00:00:00+00:00")
    fields["weekly_start_time"] = 1795392000000
    fields["weekly_end_time"] = 1795996800000
    five, week = V.minimax_readings({"MINIMAX_API_KEY": "test"})
    assert five["resets_at"] == "2026-12-03T15:00:00+00:00"
    assert week["used_pct"] == 2 and week["resets_at"] is None
