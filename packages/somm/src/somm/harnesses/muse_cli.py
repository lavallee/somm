"""Meta Muse Code CLI adapter for autonomous workspace tasks.

``muse exec --json`` emits session-envelope JSONL events with ``payload_type``
and ``payload`` fields: ``run.model.configured`` (requested model),
``run.lifecycle.started``, ``run.output.delta``, ``task.lifecycle.*``,
``run.usage`` (per-model token counts, call counts, and subscription
``allowance`` windows), and ``run.terminal.<state>`` (``completed``,
``failed``, etc.).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .base import (
    BaseHarness,
    HarnessCapabilities,
    HarnessCapabilityError,
    HarnessOutcome,
    HarnessRequest,
    classify_error_text,
    iter_json_events,
    read_capture,
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonneg_number(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0:
        return None
    return value


def _payload(event: dict[str, Any]) -> dict[str, Any]:
    raw = event.get("payload")
    return raw if isinstance(raw, dict) else {}


def _is_terminal_event(event: dict[str, Any]) -> bool:
    payload_type = event.get("payload_type")
    if isinstance(payload_type, str) and payload_type.startswith("run.terminal."):
        return True
    return _payload(event).get("kind") == "run_terminal"


def _is_usage_event(event: dict[str, Any]) -> bool:
    if event.get("payload_type") == "run.usage":
        return True
    return _payload(event).get("kind") == "run_usage"


def _has_flag(extra: Sequence[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in extra)


def iter_muse_events_from_text(stdout: str) -> Iterator[dict[str, Any]]:
    """Yield JSON object events from ``muse exec --json`` stdout text.

    Non-JSON preamble/warning lines (e.g. ``muse: workspace root: ...``) are
    skipped.
    """
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(event, dict):
            yield event


def _usage_dict_from_event(usage_event: dict[str, Any] | None) -> dict[str, int | float]:
    if usage_event is None:
        return {}
    payload = _payload(usage_event)
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        return {}
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    found = False
    for entry in models:
        if not isinstance(entry, dict):
            continue
        for key in totals:
            value = _nonneg_number(entry.get(key))
            if value is not None:
                totals[key] += int(value)
                found = True
    if not found:
        return {}
    out: dict[str, int | float] = dict(totals)
    # Normalized alias beside the native key so ledger._tokens() and
    # extract_cache_tokens() pick up cached prompt reads across adapters.
    out["cache_read_input_tokens"] = totals["cached_tokens"]
    calls = payload.get("calls")
    if _is_int(calls) and calls >= 0:
        out["calls"] = calls
    return out


def _served_model_from_usage_event(usage_event: dict[str, Any] | None) -> str | None:
    if usage_event is None:
        return None
    models = _payload(usage_event).get("models")
    if not isinstance(models, list):
        return None
    served = [
        entry
        for entry in models
        if isinstance(entry, dict)
        and isinstance(entry.get("model"), str)
        and entry["model"].strip()
    ]
    if len(served) == 1:
        return served[0]["model"].strip()
    if served:
        best = max(
            served,
            key=lambda entry: (
                entry.get("output_tokens") if _is_int(entry.get("output_tokens")) else 0,
                entry.get("calls") if _is_int(entry.get("calls")) else 0,
            ),
        )
        return best["model"].strip()
    return None


@dataclass(frozen=True, slots=True)
class MuseParsedRun:
    """Structured summary of a ``muse exec --json`` JSONL event stream."""

    event_count: int
    terminal: dict[str, Any] | None
    terminal_state: str
    terminal_reason: str
    final_text: str
    model: str | None
    usage: dict[str, int | float]
    session_id: str | None
    duration_ms: int | None
    http_status: int | None


def parse_muse_events(events: Iterable[dict[str, Any]]) -> MuseParsedRun:
    """Parse ``muse exec --json`` events in a single pass.

    Shared by :class:`MuseCLIHarness` and :class:`somm.providers.muse_cli.MuseCLIProvider`
    so usage, model, text, duration, and error metadata stay in lockstep.
    """
    event_count = 0
    terminal: dict[str, Any] | None = None
    usage_event: dict[str, Any] | None = None
    configured_model: str | None = None
    session_id: str | None = None
    fallback_session_id: str | None = None
    delta_chunks: list[str] = []
    start_us: int | None = None
    saw_lifecycle_started = False
    http_status: int | None = None

    for event in events:
        event_count += 1
        payload_type = event.get("payload_type")
        payload = _payload(event)

        if session_id is None:
            stream = event.get("stream")
            if isinstance(stream, dict):
                sid = stream.get("id")
                if sid:
                    if stream.get("kind") == "session":
                        session_id = str(sid)
                    elif fallback_session_id is None:
                        fallback_session_id = str(sid)

        if (
            payload_type == "run.model.configured"
            or payload.get("kind") == "run_model_configured"
        ):
            model_id = payload.get("model_id")
            if isinstance(model_id, str) and model_id.strip():
                configured_model = model_id.strip()

        if not saw_lifecycle_started and payload_type in {
            "run.lifecycle.started",
            "runtime.command.accepted",
        }:
            ts = event.get("recorded_at")
            if _is_int(ts) and ts > 0:
                start_us = ts
                if payload_type == "run.lifecycle.started":
                    saw_lifecycle_started = True

        if payload_type == "run.output.delta" or payload.get("kind") == "run_output_delta":
            text = payload.get("text")
            if isinstance(text, str):
                delta_chunks.append(text)

        if payload_type == "task.lifecycle.status":
            inner = payload.get("event")
            details = inner.get("details") if isinstance(inner, dict) else None
            facets = details.get("facets") if isinstance(details, dict) else None
            if isinstance(facets, list):
                for facet in facets:
                    if isinstance(facet, dict) and _is_int(facet.get("http_status")):
                        http_status = int(facet["http_status"])

        if _is_usage_event(event):
            usage_event = event

        if _is_terminal_event(event):
            terminal = event

    terminal_state = ""
    terminal_reason = ""
    final_text = ""
    duration_ms: int | None = None
    if terminal is not None:
        t_payload = _payload(terminal)
        terminal_state = str(t_payload.get("terminal") or "").lower()
        if not terminal_state:
            t_type = str(terminal.get("payload_type") or "")
            if t_type.startswith("run.terminal."):
                terminal_state = t_type.removeprefix("run.terminal.").lower()
        if isinstance(t_payload.get("reason"), str):
            terminal_reason = t_payload["reason"]
        t_text = t_payload.get("text")
        if isinstance(t_text, str) and t_text.strip():
            final_text = t_text.strip()
        end_us = terminal.get("recorded_at")
        if _is_int(end_us) and end_us > 0 and start_us is not None and end_us >= start_us:
            duration_ms = (end_us - start_us) // 1000

    if not final_text:
        final_text = "".join(delta_chunks).strip()

    model = _served_model_from_usage_event(usage_event) or configured_model
    usage = _usage_dict_from_event(usage_event)

    return MuseParsedRun(
        event_count=event_count,
        terminal=terminal,
        terminal_state=terminal_state,
        terminal_reason=terminal_reason,
        final_text=final_text,
        model=model,
        usage=usage,
        session_id=session_id or fallback_session_id,
        duration_ms=duration_ms,
        http_status=http_status,
    )


def classify_muse_terminal(
    state: str,
    reason: str,
    stderr_detail: str = "",
    http_status: int | None = None,
) -> tuple[HarnessOutcome, str]:
    """Classify a Muse terminal event into a :class:`HarnessOutcome` and detail."""
    if state == "completed":
        return HarnessOutcome.COMPLETED, ""
    if state in {"cancelled", "canceled", "interrupted"}:
        return HarnessOutcome.INTERRUPTED, reason
    lowered_reason = reason.lower()
    if state in {"max_steps", "max_model_steps", "turn_limit", "step_limit"} or any(
        token in lowered_reason
        for token in (
            "max model steps",
            "max_model_steps",
            "step limit",
            "turn limit",
            "max turns",
        )
    ):
        return HarnessOutcome.TURN_LIMIT, reason

    parts = [part for part in (reason.strip(), stderr_detail.strip()) if part]
    detail = "\n".join(parts)
    evidence = detail
    if http_status is not None:
        evidence = f"http_status={http_status}\n{evidence}"
    return classify_error_text(evidence) or HarnessOutcome.FAILED, detail


class MuseCLIHarness(BaseHarness):
    name = "muse-cli"
    executable = "muse"
    capabilities = HarnessCapabilities(
        resume=True,
        max_turns=True,
        reasoning_effort=True,
        reports_model=True,
        model_families=frozenset({"meta"}),
        ephemeral=True,
    )
    # The seat bills the Muse Code subscription (`muse login`); an API key in
    # the environment overrides account auth and bills API credits instead.
    scrub_env = ("META_API_KEY", "MODEL_API_KEY")

    def build_argv(self, request: HarnessRequest) -> list[str]:
        if request.session_id and request.session_id.startswith("-"):
            raise HarnessCapabilityError("muse-cli session id must not be an option")
        if request.ephemeral and request.session_id:
            raise HarnessCapabilityError("ephemeral muse-cli requests cannot resume a session")
        extra = [str(arg) for arg in request.extra]
        argv = [
            request.resolved_executable(self.executable),
            "exec",
            "--json",
            "--workspace",
            request.resolved_cwd(),
        ]
        if not _has_flag(extra, "--no-foreign-personal-context"):
            argv.append("--no-foreign-personal-context")
        if not _has_flag(extra, "--contributor-mode"):
            argv.extend(["--contributor-mode", "off"])
        if not _has_flag(extra, "--disable-request-user-input") and not _has_flag(
            extra, "--user-input-auto-resolve"
        ):
            argv.append("--disable-request-user-input")
        if not _has_flag(extra, "--disable-reminders"):
            argv.append("--disable-reminders")
        if not _has_flag(extra, "--context-compaction-strategy"):
            argv.extend(["--context-compaction-strategy", "prefix-extension-summary/v1"])
        if request.model:
            argv.extend(["--model", request.model])
        if request.reasoning_effort:
            argv.extend(["--reasoning-effort", request.reasoning_effort])
        if request.max_turns is not None:
            argv.extend(["--max-model-steps", str(int(request.max_turns))])
        if request.session_id:
            argv.extend(["--session-id", request.session_id])
        if request.ephemeral:
            argv.append("--no-session-log")
        if request.allow_unsafe:
            argv.append("--yolo")
        argv.extend(extra)
        # `--` ends option parsing so a prompt starting with "-" is positional.
        argv.extend(["--", request.prompt])
        return argv

    # --- parsers -----------------------------------------------------

    @staticmethod
    def parse_terminal(path: Path) -> dict | None:
        terminal = None
        for event in iter_json_events(path):
            if _is_terminal_event(event):
                terminal = event
        return terminal

    @staticmethod
    def parse_session_id(path: Path) -> str | None:
        fallback: str | None = None
        for event in iter_json_events(path):
            stream = event.get("stream")
            if not isinstance(stream, dict):
                continue
            sid = stream.get("id")
            if not sid:
                continue
            if stream.get("kind") == "session":
                return str(sid)
            if fallback is None:
                fallback = str(sid)
        return fallback

    @classmethod
    def extract_final_text(cls, path: Path) -> str:
        terminal = cls.parse_terminal(path)
        if terminal is not None:
            text = _payload(terminal).get("text")
            if isinstance(text, str) and text.strip():
                return text.strip()
        chunks: list[str] = []
        for event in iter_json_events(path):
            payload = _payload(event)
            if event.get("payload_type") == "run.output.delta" or payload.get("kind") == "run_output_delta":
                text = payload.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return "".join(chunks).strip()

    @staticmethod
    def _usage_event(path: Path) -> dict[str, Any] | None:
        latest = None
        for event in iter_json_events(path):
            if _is_usage_event(event):
                latest = event
        return latest

    @staticmethod
    def _configured_model(path: Path) -> str | None:
        configured: str | None = None
        for event in iter_json_events(path):
            payload = _payload(event)
            if (
                event.get("payload_type") == "run.model.configured"
                or payload.get("kind") == "run_model_configured"
            ):
                model_id = payload.get("model_id")
                if isinstance(model_id, str) and model_id.strip():
                    configured = model_id.strip()
        return configured

    def parse_model(self, path: Path, terminal: dict | None) -> str | None:
        served = _served_model_from_usage_event(self._usage_event(path))
        return served or self._configured_model(path)

    def parse_usage(self, path: Path, terminal: dict | None) -> dict:
        return _usage_dict_from_event(self._usage_event(path))

    def parse_turns(self, path: Path, terminal: dict | None) -> int | None:
        usage_event = self._usage_event(path)
        if usage_event is None:
            return None
        calls = _payload(usage_event).get("calls")
        return int(calls) if _is_int(calls) and calls > 0 else None

    def parse_duration_ms(self, path: Path, terminal: dict | None) -> int | None:
        if terminal is None:
            return None
        end_us = terminal.get("recorded_at")
        if not _is_int(end_us) or end_us <= 0:
            return None
        start_us: int | None = None
        for event in iter_json_events(path):
            if event.get("payload_type") in {"run.lifecycle.started", "runtime.command.accepted"}:
                ts = event.get("recorded_at")
                if _is_int(ts) and ts > 0:
                    start_us = ts
                    if event.get("payload_type") == "run.lifecycle.started":
                        break
        if start_us is None or end_us < start_us:
            return None
        return (end_us - start_us) // 1000

    def parse_vendor_windows(self, path: Path, session_id: str | None) -> list[dict[str, Any]]:
        usage_event = self._usage_event(path)
        if usage_event is None:
            return []
        allowance = _payload(usage_event).get("allowance")
        if not isinstance(allowance, dict):
            return []
        out: list[dict[str, Any]] = []
        for native, name in (("window", "5h"), ("weekly", "7d")):
            entry = allowance.get(native)
            if not isinstance(entry, dict):
                continue
            raw_pct = entry.get("used_percent")
            used_pct = (
                round(float(raw_pct), 6)
                if not isinstance(raw_pct, bool)
                and isinstance(raw_pct, (int, float))
                and 0 <= raw_pct <= 100
                else None
            )
            raw_reset = entry.get("resets_at_ms")
            resets_at: str | None = None
            if _is_int(raw_reset) and raw_reset > 0:
                try:
                    resets_at = datetime.fromtimestamp(raw_reset / 1000.0, UTC).isoformat()
                except (OSError, OverflowError, ValueError):
                    pass
            if used_pct is None and resets_at is None:
                continue
            status = "rejected" if used_pct is not None and used_pct >= 100 else "allowed"
            out.append({
                "window": name,
                "used_pct": used_pct,
                "resets_at": resets_at,
                "status": status,
                "using_overage": None,
                "source": "muse exec run.usage",
            })
        return out

    # --- classification ----------------------------------------------

    @staticmethod
    def _last_http_status(path: Path) -> int | None:
        status: int | None = None
        for event in iter_json_events(path):
            if event.get("payload_type") != "task.lifecycle.status":
                continue
            inner = _payload(event).get("event")
            details = inner.get("details") if isinstance(inner, dict) else None
            facets = details.get("facets") if isinstance(details, dict) else None
            if not isinstance(facets, list):
                continue
            for facet in facets:
                if isinstance(facet, dict) and _is_int(facet.get("http_status")):
                    status = int(facet["http_status"])
        return status

    def classify(
        self, terminal: dict, stdout_path: Path, stderr_path: Path
    ) -> tuple[HarnessOutcome, str]:
        payload = _payload(terminal)
        state = str(payload.get("terminal") or "").lower()
        if not state:
            payload_type = str(terminal.get("payload_type") or "")
            if payload_type.startswith("run.terminal."):
                state = payload_type.removeprefix("run.terminal.").lower()
        reason = payload.get("reason") if isinstance(payload.get("reason"), str) else ""
        stderr_detail = read_capture(stderr_path, tail=4000).strip()
        http_status = self._last_http_status(stdout_path)
        return classify_muse_terminal(state, reason, stderr_detail=stderr_detail, http_status=http_status)

    def classify_without_terminal(self, stdout_path, stderr_path, exit_code):
        outcome, detail = super().classify_without_terminal(stdout_path, stderr_path, exit_code)
        lowered = detail.lower()
        if any(token in lowered for token in ("max model steps", "max_model_steps", "step limit")):
            return HarnessOutcome.TURN_LIMIT, detail
        return outcome, detail
