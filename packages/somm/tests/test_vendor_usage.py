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


def test_codex_without_a_home_is_empty(tmp_path):
    assert V.codex_readings(tmp_path / "missing") == []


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
    monkeypatch.setattr(V, "vendor_readings", lambda: [{"provider":"example", "window":"7d"}])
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
