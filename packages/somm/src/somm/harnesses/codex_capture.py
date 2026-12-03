"""Join a completed Codex CLI capture to native turn metadata."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from .base import iter_json_events

_TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
_MAX_NATIVE_BYTES = 32 * 1024 * 1024


def _rollout_path(session_id: str, capture: Path) -> Path | None:
    try:
        identity = UUID(session_id)
        if str(identity) != session_id:
            return None
        dates = [datetime.fromtimestamp(capture.stat().st_mtime, UTC).date()]
        if identity.version == 7:
            dates.append(datetime.fromtimestamp((identity.int >> 80) / 1000, UTC).date())
        folders = {
            (date + timedelta(days=offset)).strftime("%Y/%m/%d")
            for date in dates
            for offset in (-1, 0, 1)
        }
        home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        found = {
            path
            for folder in folders
            for path in (home / "sessions" / folder).glob(f"rollout-*-{session_id}.jsonl")
        }
        found.update((home / "archived_sessions").glob(f"rollout-*-{session_id}.jsonl"))
        if len(found) != 1:
            return None
        path = found.pop()
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_NATIVE_BYTES:
            return None
        return path
    except (OSError, ValueError, OverflowError):
        return None


def _tokens(usage: object) -> tuple[int, ...] | None:
    if not isinstance(usage, dict):
        return None
    values = tuple(usage.get(key) for key in _TOKEN_KEYS)
    if any(type(value) is not int or value < 0 for value in values):
        return None
    return values


def native_turn_model(
    capture: Path, session_id: str, final_text: str, usage: object
) -> str | None:
    """Read model identity only from one unambiguous matching native turn."""
    expected = _tokens(usage)
    if not final_text or not expected or expected[0] == 0:
        return None
    path = _rollout_path(session_id, capture)
    if path is None:
        return None

    events = iter_json_events(path)
    header = next(events, {})
    meta = header.get("payload")
    if header.get("type") != "session_meta" or not isinstance(meta, dict):
        return None
    if meta.get("id") != session_id or meta.get("session_id", session_id) != session_id:
        return None

    active = None
    models: set[str] = set()
    total: tuple[int, ...] | None = None
    matches: list[str | None] = []
    for row in events:
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = row.get("type")
        event = payload.get("type") if kind == "event_msg" else None
        turn_id = payload.get("turn_id")
        if event == "task_started":
            active = turn_id if isinstance(turn_id, str) and turn_id else None
            models = set()
            total = (0,) * len(expected)
        elif active is not None and kind == "turn_context" and turn_id == active:
            model = payload.get("model")
            if isinstance(model, str) and 0 < len(model) <= 120 and model == model.strip():
                models.add(model)
        elif active is not None and event == "token_count" and isinstance(payload.get("info"), dict):
            counts = _tokens(payload["info"].get("last_token_usage"))
            total = tuple(a + b for a, b in zip(total, counts, strict=True)) if total and counts else None
        elif active is not None and event in {"task_complete", "turn_aborted"} and turn_id == active:
            message = payload.get("last_agent_message")
            if (event == "task_complete" and total == expected
                    and isinstance(message, str) and message.strip() == final_text):
                matches.append(next(iter(models)) if len(models) == 1 else None)
            active = None
    return matches[0] if len(matches) == 1 else None
