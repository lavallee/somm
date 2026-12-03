"""Opaque coordinates for first-party Claude subscription seats."""

from __future__ import annotations

import hmac
import json
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

SCOPE_KEY = "SOMM_CLAUDE_ACCOUNT_SCOPE_KEY"
SCOPE_VERSION = "claude-seat-hmac-sha256/v1"
_AUTH_OVERRIDES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def local_claude_scope(
    env: Mapping[str, str], *, executable: str | None = None, cwd: str | None = None,
) -> str | None:
    """Read the active subscription and retain only its keyed coordinate."""
    key = env.get(SCOPE_KEY, "").encode()
    if len(key) < 32 or any(env.get(name) for name in _AUTH_OVERRIDES):
        return None
    child_env = {name: value for name, value in env.items() if name != SCOPE_KEY}
    try:
        result = subprocess.run(
            [executable or env.get("SOMM_CLAUDE_BIN") or "claude", "auth", "status", "--json"],
            env=child_env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, timeout=2, check=True,
        )
        status = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if (
        not isinstance(status, dict)
        or status.get("loggedIn") is not True
        or status.get("apiProvider") != "firstParty"
        or status.get("authMethod") != "claude.ai"
    ):
        return None
    identity = [status.get(field) for field in ("orgId", "email", "subscriptionType")]
    if not all(isinstance(value, str) and value.strip() for value in identity):
        return None
    data = json.dumps([SCOPE_VERSION, *(value.strip().casefold() for value in identity)]).encode()
    return f"{SCOPE_VERSION}:{hmac.digest(key, data, 'sha256').hex()}"


def valid_claude_scope(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(
        re.escape(SCOPE_VERSION) + r":[0-9a-f]{64}", value,
    ) is not None


def native_claude_subscription(path: Path, session_id: object) -> bool:
    """Check whether this session's initialization says it used the native seat."""
    if not isinstance(session_id, str) or not session_id:
        return False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(event, dict)
                and event.get("type") == "system"
                and event.get("subtype") == "init"
                and event.get("session_id") == session_id
            ):
                return event.get("served_by_anthropic") is True and event.get("apiKeySource") == "none"
    return False
