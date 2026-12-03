"""What the vendors themselves say is left on a plan.

``somm plans`` meters usage from somm's own telemetry, which only sees calls that
went through somm. A subscription is shared with everything else on the account,
such as an interactive Codex session, so the vendor's own percentage is the
authority whenever one can be read. Readers here never make a call that spends
quota, and never refresh or rewrite anyone's credentials:

- **minimax**: ``GET /v1/token_plan/remains`` with ``MINIMAX_API_KEY``.
- **codex-cli**: the newest ``rate_limits`` event in Codex's own session logs
  (``$CODEX_HOME/sessions``). Passive and credential-free. It is only as fresh
  as the last Codex turn on this host, so every reading carries ``observed_at``.
  An explicit live refresh reads the active Codex login's quota via a read-only
  account RPC. This can see a reset before the next model turn.

Each reading is ``{provider, plan, window, used_pct, resets_at, observed_at,
source}`` plus provider extras. A reader that cannot see anything returns ``[]``.

``balances()`` reads prepaid pay-as-you-go accounts (DeepSeek, OpenRouter,
RunPod, Vast.ai) with each account's own API key, read-only. TypeSafe (Jev) and
SubQ publish no balance API: for them it reports whether the key works
(``balance`` is None, ``key_ok`` True), and ``somm_core.plans.credit_refusals``
reports calls refused for lack of credit.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from somm.claude_account import local_claude_scope, valid_claude_scope

CODEX_FILES_TO_SCAN = 20            # newest session logs, by mtime
CODEX_TAIL_BYTES = 2 * 1024 * 1024  # rate_limits rides on every token_count event


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, UTC).isoformat() if ts else None


def _window_label(minutes: int | None) -> str:
    if not minutes:
        return "?"
    if minutes % 1440 == 0:
        return f"{minutes // 1440}d"
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def minimax_readings(env: dict | None = None) -> list[dict]:
    from somm.providers.minimax import plan_remains

    key = (env if env is not None else os.environ).get("MINIMAX_API_KEY")
    live = plan_remains(key) if key else None
    if not live:
        return []
    now = datetime.now(UTC).isoformat()
    return [
        {"provider": "minimax", "plan": None, "window": window, "used_pct": float(live[period + "_used_pct"]),
         "resets_at": _iso(live.get(period + "_resets_at")), "observed_at": now,
         "source": "minimax token_plan/remains"}
        for window, period in (("5h", "interval"), ("7d", "weekly"))
    ]


def _find_rate_limits(event: dict) -> dict | None:
    payload = event.get("payload")
    if isinstance(payload, dict) and isinstance(payload.get("rate_limits"), dict):
        return payload["rate_limits"]
    return None


def _last_rate_limits(path: Path) -> tuple[dict, dict] | None:
    """(event, rate_limits) for the newest rate_limits event in one session log."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - CODEX_TAIL_BYTES))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        if '"rate_limits"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue            # the first line of a tail read may be partial
        limits = _find_rate_limits(event)
        if limits:
            return event, limits
    return None


def codex_readings(codex_home: str | os.PathLike | None = None) -> list[dict]:
    home = Path(codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        files = sorted((home / "sessions").rglob("*.jsonl"),
                       key=lambda p: p.stat().st_mtime, reverse=True)[:CODEX_FILES_TO_SCAN]
    except OSError:
        return []
    for path in files:
        found = _last_rate_limits(path)
        if not found:
            continue
        event, limits = found
        observed = event.get("timestamp") or _iso(path.stat().st_mtime)
        credits = limits.get("credits") if isinstance(limits.get("credits"), dict) else None
        out = []
        for slot in ("primary", "secondary"):
            w = limits.get(slot)
            if not isinstance(w, dict) or w.get("used_percent") is None:
                continue
            out.append({
                "provider": "codex-cli", "plan": limits.get("plan_type"),
                "window": _window_label(w.get("window_minutes")),
                "used_pct": float(w["used_percent"]),
                "resets_at": _iso(w.get("resets_at")),
                "observed_at": observed, "source": "codex session log",
                "limit_reached": limits.get("rate_limit_reached_type"),
                "credits_balance": (credits or {}).get("balance"),
            })
        return out
    return []


def live_codex_readings(*, timeout: float = 5.0, scope_key: str | None = None) -> list[dict]:
    """Current login's valid Codex windows, without starting a model turn."""
    from somm.codex_account import account_rpc, codex_rate_limit_roots, scoped_rate_limits

    observed_start = time.time()
    result, scope = (scoped_rate_limits(scope_key, timeout=timeout) if scope_key
                     else (account_rpc("account/rateLimits/read", timeout=timeout), None))
    now = time.time()
    windows: dict[str, dict] = {}
    for root in codex_rate_limit_roots(result):
        for slot in ("primary", "secondary"):
            window = root.get(slot)
            if not isinstance(window, dict):
                continue
            minutes = window.get("windowDurationMins")
            used = window.get("usedPercent")
            reset = window.get("resetsAt")
            if (type(minutes) is not int or minutes <= 0
                    or type(used) not in (float, int) or not 0 <= used <= 100
                    or type(reset) is not int or reset <= now):
                continue
            label = _window_label(minutes)
            if label in windows and windows[label]["used_pct"] >= used:
                continue
            try:
                resets_at = _iso(reset)
            except (OSError, OverflowError, ValueError):
                continue
            credits = root.get("credits")
            windows[label] = {
                "provider": "codex-cli", "plan": root.get("planType"), "window": label,
                "used_pct": float(used), "resets_at": resets_at, "observed_at": _iso(now),
                "source": "codex account RPC", "limit_reached": root.get("rateLimitReachedType"),
                "credits_balance": credits.get("balance") if isinstance(credits, dict) else None,
            }
            if scope is not None:
                windows[label].update(account_scope=scope, account_scope_verified=True,
                                      observed_at=_iso(observed_start), observation_finished_at=_iso(now))
    return list(windows.values())


def _codex_windows(refresh: bool, env: dict | None) -> list[dict]:
    if refresh:
        try:
            key = (os.environ if env is None else env).get("SOMM_CODEX_ACCOUNT_SCOPE_KEY")
            live = live_codex_readings(scope_key=key) if key else live_codex_readings()
        except (OSError, RuntimeError, TimeoutError, ValueError):
            live = []
        if live:
            return live
        return [{**row, "live_refresh": "unavailable"} for row in codex_readings()]
    return codex_readings()


def claude_receipt_readings(env: dict | None = None) -> list[dict]:
    """Read an explicit receipt, or select recent receipts for the active seat."""
    env = env if env is not None else os.environ
    if (raw := env.get("SOMM_CLAUDE_QUOTA_RECEIPT")):
        receipt = _read_claude_receipt(Path(raw).expanduser())
        if receipt is None:
            return []
        scope = local_claude_scope(env) if valid_claude_scope(receipt[2].get("vendor_account_scope")) else None
        return _claude_window_rows(receipt, scope)
    if (index := env.get("SOMM_CLAUDE_QUOTA_INDEX")) and (scope := local_claude_scope(env)):
        return _indexed_claude_windows(Path(index).expanduser(), scope)
    return []


def _read_claude_receipt(path: Path) -> tuple[datetime, datetime, dict] | None:
    if not path.name.endswith("-finished.json"):
        return None
    start_path = path.with_name(path.name.removesuffix("-finished.json") + "-started.json")
    try:
        with path.open(encoding="utf-8") as stream:
            end = json.load(stream)
        with start_path.open(encoding="utf-8") as stream:
            start = json.load(stream)
        lower = datetime.fromisoformat(start["occurred_at"])
        upper = datetime.fromisoformat(end["occurred_at"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if (lower.tzinfo is None or upper.tzinfo is None or not lower <= upper <= datetime.now(UTC)
            or start.get("kind") != "attempt_started" or end.get("kind") != "attempt_finished"
            or start.get("schema") != "fab.execution-receipt/v1" or end.get("schema") != start["schema"]
            or start.get("backend") != "claude-cli" or end.get("backend") != "claude-cli"
            or not start.get("attempt_id") or end.get("attempt_id") != start["attempt_id"]
            or not isinstance(end.get("vendor_windows"), list)):
        return None
    return lower.astimezone(UTC), upper.astimezone(UTC), end


def _claude_window_rows(receipt: tuple[datetime, datetime, dict], current_scope: str | None) -> list[dict]:
    lower, upper, end = receipt
    sealed_scope = end.get("vendor_account_scope")
    scope_verified = valid_claude_scope(sealed_scope) and current_scope == sealed_scope
    rows = []
    for item in end["vendor_windows"]:
        if not isinstance(item, dict) or item.get("window") not in ("5h", "7d"):
            continue
        used = item.get("used_pct")
        status = item.get("status")
        overage = item.get("using_overage")
        used_pct = used if type(used) in (int, float) and 0 <= used <= 100 else None
        try:
            resets = datetime.fromisoformat(item.get("resets_at"))
            if resets.tzinfo is None or resets <= lower:
                resets = None
        except (TypeError, ValueError):
            resets = None
        if status != "rejected" and (used_pct is None or resets is None):
            continue
        limit_reached = None
        if status == "rejected":
            limit_reached = "rejected"
        elif overage is True:
            limit_reached = "overage"
        elif overage is not False or status not in ("allowed", "allowed_warning"):
            limit_reached = "unverified"
        rows.append({
            "provider": "claude-cli", "plan": None, "window": item["window"],
            "used_pct": used_pct,
            "resets_at": resets.astimezone(UTC).isoformat() if resets else None,
            "observed_at": lower.astimezone(UTC).isoformat(),
            "observation_finished_at": upper.isoformat(),
            "observation_time_basis": "attempt_started_lower_bound",
            "limit_reached": limit_reached,
            "account_scope_verified": scope_verified,
            **({"account_scope": sealed_scope} if scope_verified else {}),
            "source": "claude code rate_limit_event via fab receipt",
        })
    return rows


def index_claude_quota_receipt(path: Path, index: Path) -> None:
    """Register pointers to an immutable Fab receipt, once per supplied window."""
    receipt = _read_claude_receipt(path)
    if receipt is None:
        return
    started, finished, payload = receipt
    scope = payload.get("vendor_account_scope")
    if not valid_claude_scope(scope):
        return
    rows = _claude_window_rows(receipt, scope)
    if not rows:
        return
    index.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(index, timeout=1)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS claude_receipts (
                scope TEXT NOT NULL, window TEXT NOT NULL, path TEXT NOT NULL,
                started TEXT NOT NULL, finished TEXT NOT NULL,
                PRIMARY KEY (scope, window, path)
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS claude_receipts_recent
            ON claude_receipts (scope, window, started DESC, finished DESC)
        """)
        db.execute("CREATE INDEX IF NOT EXISTS claude_receipts_finished ON claude_receipts (finished)")
        db.executemany(
            "INSERT OR IGNORE INTO claude_receipts VALUES (?, ?, ?, ?, ?)",
            [(scope, row["window"], str(path.resolve()), started.isoformat(), finished.isoformat())
             for row in rows],
        )
        db.execute("DELETE FROM claude_receipts WHERE finished < ?",
                   ((datetime.now(UTC) - timedelta(days=8)).isoformat(),))


def _indexed_claude_windows(index: Path, scope: str) -> list[dict]:
    results = []
    now = datetime.now(UTC)
    try:
        db = sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    except sqlite3.Error:
        return []
    with closing(db):
        db.execute("BEGIN")
        if not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'claude_receipts'"
        ).fetchone():
            return []
        for window, hours in (("5h", 5), ("7d", 168)):
            newest = None
            for (filename,) in db.execute("""
                SELECT path FROM claude_receipts WHERE scope = ? AND window = ?
                  AND finished > ? ORDER BY started DESC, finished DESC LIMIT 32
            """, (scope, window, (now - timedelta(hours=hours)).isoformat())):
                newest = _indexed_claude_observation(filename, scope, window, now)
                if newest is not None:
                    break
            if newest is None:
                continue
            # The precise time of each native event is unknown within the
            # attempt. A concurrent permissive reading must not erase a hold.
            latest_start = newest[0]
            overlapping = [newest]
            for (overlap_path,) in db.execute("""
                SELECT path FROM claude_receipts WHERE scope = ? AND window = ?
                  AND finished >= ? AND path != ?
            """, (scope, window, latest_start.isoformat(), filename)):
                observation = _indexed_claude_observation(overlap_path, scope, window, now)
                if observation is not None and observation[1] >= latest_start:
                    overlapping.append(observation)
            chosen = max(overlapping, key=lambda item: (
                bool(item[2]["limit_reached"]), item[2]["used_pct"] or 0, item[0],
            ))[2]
            results.append(chosen)
    return results


def _indexed_claude_observation(
    path: str, scope: str, window: str, now: datetime,
) -> tuple[datetime, datetime, dict] | None:
    receipt = _read_claude_receipt(Path(path))
    if receipt is None:
        return None
    for row in _claude_window_rows(receipt, scope):
        reset = row["resets_at"]
        if (row["window"] == window and row["account_scope_verified"]
                and (reset is None or datetime.fromisoformat(reset) > now)):
            return receipt[0], receipt[1], row
    return None


# --- prepaid balances ---------------------------------------------------------------
# Pay-as-you-go accounts stop when the balance hits zero, which no metered
# budget sees coming. Each reader is one read-only GET/POST with the account's own
# API key from the environment, and returns [] when the key is absent.

def _request(url: str, key: str, *, body: dict | None = None, timeout: float = 10.0) -> dict:
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json",
                 "Content-Type": "application/json", "User-Agent": "somm"},
        method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URLs
        return json.loads(resp.read(1024 * 1024))


def _now() -> str:
    return datetime.now(UTC).isoformat()


def deepseek_balance(env: dict) -> list[dict]:
    key = env.get("DEEPSEEK_API_KEY")
    if not key:
        return []
    data = _request("https://api.deepseek.com/user/balance", key)
    out = []
    for info in data.get("balance_infos") or []:
        out.append({
            "provider": "deepseek", "currency": info.get("currency"),
            "balance": float(info.get("total_balance") or 0),
            "granted": float(info.get("granted_balance") or 0),
            "topped_up": float(info.get("topped_up_balance") or 0),
            "available": bool(data.get("is_available")),
            "observed_at": _now(), "source": "deepseek /user/balance"})
    return out


def openrouter_balance(env: dict) -> list[dict]:
    key = env.get("OPENROUTER_API_KEY")
    if not key:
        return []
    data = (_request("https://openrouter.ai/api/v1/credits", key).get("data") or {})
    total, used = float(data.get("total_credits") or 0), float(data.get("total_usage") or 0)
    return [{"provider": "openrouter", "currency": "USD", "balance": round(total - used, 4),
             "purchased": total, "used": used, "observed_at": _now(),
             "source": "openrouter /api/v1/credits"}]


RUNPOD_QUERY = "query { myself { clientBalance currentSpendPerHr spendLimit } }"


def runpod_balance(env: dict) -> list[dict]:
    key = env.get("RUNPOD_API_KEY")
    if not key:
        return []
    me = ((_request("https://api.runpod.io/graphql", key, body={"query": RUNPOD_QUERY})
           .get("data") or {}).get("myself") or {})
    if "clientBalance" not in me:
        raise ValueError("runpod: no balance in response")
    return [{"provider": "runpod", "currency": "USD", "balance": float(me["clientBalance"] or 0),
             "spend_per_hr": float(me.get("currentSpendPerHr") or 0),
             "spend_limit": me.get("spendLimit"), "observed_at": _now(),
             "source": "runpod graphql myself"}]


def vast_balance(env: dict) -> list[dict]:
    key = env.get("VAST_API_KEY")
    if not key:
        return []
    user = _request("https://console.vast.ai/api/v0/users/current", key)
    # The response also carries the account's email and ssh key: keep only money.
    if "balance" not in user and "credit" not in user:
        raise ValueError("vast: no balance in response")
    balance = user.get("balance") if user.get("balance") is not None else user.get("credit")
    return [{"provider": "vast", "currency": "USD", "balance": float(balance or 0),
             "observed_at": _now(), "source": "vast /api/v0/users/current"}]


# Vendors with no balance API. A free, authenticated `GET /v1/models` proves the
# key works; credit exhaustion only shows up as refused calls (credit_refusals).
ACCESS_ONLY = {
    "typesafe": ("TYPESAFE_API_KEY", "https://api.typesafe.ai/v1/models"),
    "subq": ("SUBQ_API_KEY", "https://api.subq.ai/v1/models"),
}


def _access_reader(provider: str):
    env_key, url = ACCESS_ONLY[provider]

    def read(env: dict) -> list[dict]:
        key = env.get(env_key)
        if not key:
            return []
        data = _request(url, key)
        models = [m.get("id") for m in data.get("data") or [] if isinstance(m, dict)]
        return [{"provider": provider, "currency": None, "balance": None, "key_ok": True,
                 "models": [m for m in models if m][:20], "observed_at": _now(),
                 "source": f"{provider} GET /v1/models (no balance API)"}]

    read.__name__ = f"{provider}_balance"
    return read


BALANCE_READERS = (deepseek_balance, openrouter_balance, runpod_balance, vast_balance,
                   _access_reader("typesafe"), _access_reader("subq"))


def balances(env: dict | None = None) -> list[dict]:
    """Every prepaid balance this host has a key for. A failed read is reported,
    not hidden, so "no key" and "the API changed" stay distinguishable."""
    env = env if env is not None else dict(os.environ)
    out: list[dict] = []
    for reader in BALANCE_READERS:
        try:
            out += reader(env)
        except Exception as e:  # noqa: BLE001 - one account's failure must not hide the others
            out.append({"provider": reader.__name__.removesuffix("_balance"),
                        "error": f"{type(e).__name__}: {e}"[:200], "observed_at": _now()})
    return out


def vendor_readings(env: dict | None = None, *, refresh_codex: bool = False) -> list[dict]:
    """Every vendor-reported window this host can see. Never raises."""
    out: list[dict] = []
    for reader in (
        lambda: minimax_readings(env), lambda: _codex_windows(refresh_codex, env),
        lambda: claude_receipt_readings(env),
    ):
        try:
            out += reader()
        except Exception:  # noqa: BLE001 - one vendor's change must not hide the others
            continue
    return out
