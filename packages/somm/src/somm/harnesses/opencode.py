"""OpenCode CLI adapter for autonomous workspace tasks.

``opencode run --format json`` emits ``step_start`` / ``text`` / ``tool_use`` /
``step_finish`` events. Each ``step_finish.part`` carries a ``reason``,
``tokens`` (input/output/reasoning/cache) and a ``cost``. The served model
appears as ``metadata.model.{providerID,modelID}`` on message parts.
"""

from __future__ import annotations

import functools
import math
import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from .base import (
    BaseHarness,
    HarnessCapabilities,
    HarnessOutcome,
    HarnessRequest,
    HarnessResult,
    classify_error_text,
    iter_json_events,
    read_capture,
)

_VERSION = re.compile(r"(\d+)\.\d+")


@functools.lru_cache(maxsize=8)
def _major_version(executable: str, modified_ns: int) -> int | None:
    """The installed major version, or None when it cannot be determined."""
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = _VERSION.search(result.stdout) if result.returncode == 0 else None
    return int(match.group(1)) if match else None


def _uses_v2_cli(executable: str) -> bool:
    resolved = shutil.which(executable)
    if resolved is None:
        return False
    try:
        modified_ns = os.stat(resolved).st_mtime_ns
    except OSError:
        return False
    major = _major_version(resolved, modified_ns)
    return major is not None and major >= 2


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


class OpenCodeHarness(BaseHarness):
    name = "opencode"
    executable = "opencode"
    capabilities = HarnessCapabilities(
        resume=True,
        agent_selection=True,
        reports_cost=True,
        reports_model=True,
    )

    def build_argv(self, request: HarnessRequest) -> list[str]:
        executable = request.resolved_executable(self.executable)
        v2 = _uses_v2_cli(executable)
        argv = [executable, "run"]
        if v2:
            # 2.x attaches to a shared background service unless told otherwise.
            # A private server stays inside the caller's process tree.
            argv.append("--standalone")
        argv.extend(["--format", "json"])
        if request.allow_unsafe:
            argv.append("--auto" if v2 else "--dangerously-skip-permissions")
        if request.model:
            argv.extend(["--model", request.model])
        if request.agent:
            argv.extend(["--agent", request.agent])
        if request.session_id:
            argv.extend(["--session", request.session_id])
        if not v2:
            # 2.x removed --dir and runs in the process working directory.
            argv.extend(["--dir", request.resolved_cwd()])
        argv.extend(str(arg) for arg in request.extra)
        if not request.prompt_via_stdin or not v2:
            argv.extend(["--", request.prompt])
        return argv

    def prefer_prompt_transport(self, request: HarnessRequest) -> HarnessRequest:
        # OpenCode 2.2.5 duplicates the prompt when passed after `--`.
        if _uses_v2_cli(request.resolved_executable(self.executable)):
            return replace(request, prompt_via_stdin=True)
        return request

    def _prefer_stdin(self, request: HarnessRequest) -> HarnessRequest:
        return self.prefer_prompt_transport(request)

    def inspect(
        self,
        stdout_path: Path,
        stderr_path: Path,
        **kwargs,
    ) -> HarnessResult:
        result = super().inspect(stdout_path, stderr_path, **kwargs)
        if result.model:
            return result
        model = self._native_message_model(result.terminal_event)
        if model:
            return replace(result, model=model, model_source="opencode native assistant message")
        return result

    @staticmethod
    def _native_message_model(terminal: dict | None) -> str | None:
        if not terminal or terminal.get("type") != "step_finish":
            return None
        part = terminal.get("part")
        session = terminal.get("sessionID")
        message = part.get("messageID") if isinstance(part, dict) else None
        if not isinstance(session, str) or not session or not isinstance(message, str) or not message:
            return None
        data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        database = (data / "opencode" / "opencode.db").absolute()
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as conn:
                row = conn.execute(
                    """SELECT json_extract(data, '$.model.providerID'), json_extract(data, '$.model.id')
                       FROM session_message WHERE id = ? AND session_id = ? AND type = 'assistant'""",
                    (message, session),
                ).fetchone()
        except sqlite3.Error:
            return None
        if row and all(isinstance(value, str) and value for value in row):
            return "/".join(row)
        return None

    @staticmethod
    def parse_terminal(path: Path) -> dict | None:
        terminal = None
        for event in iter_json_events(path):
            if event.get("type") == "step_finish":
                terminal = event
        return terminal

    def parse_cost_usd(self, path: Path, terminal: dict | None) -> float | None:
        """Sum valid reported step costs, or None when none were reported."""
        total: float | None = None
        for event in iter_json_events(path):
            if event.get("type") != "step_finish":
                continue
            part = event.get("part")
            if not isinstance(part, dict):
                continue
            value = _number(part.get("cost"))
            if value is None:
                continue
            total = value if total is None else total + value
        return total

    def parse_billing_usage(self, path: Path, terminal: dict | None) -> dict:
        """Sum token categories across billable OpenCode steps.

        ``usage`` remains the terminal context snapshot used by callers. This
        separate rollup is suitable for approximate rate-card comparisons.
        """
        totals = {
            "steps": 0,
            "total": 0,
            "input": 0,
            "output": 0,
            "reasoning": 0,
            "cache": {"read": 0, "write": 0},
        }
        found = False
        for event in iter_json_events(path):
            if event.get("type") != "step_finish":
                continue
            part = event.get("part")
            if not isinstance(part, dict) or not isinstance(part.get("tokens"), dict):
                continue
            tokens = part["tokens"]
            found = True
            totals["steps"] += 1
            for key in ("total", "input", "output", "reasoning"):
                value = _number(tokens.get(key))
                if value is not None:
                    totals[key] += value
            cache = tokens.get("cache")
            if isinstance(cache, dict):
                for key in ("read", "write"):
                    value = _number(cache.get(key))
                    if value is not None:
                        totals["cache"][key] += value
        return totals if found else {}

    def parse_usage(self, path: Path, terminal: dict | None) -> dict:
        part = terminal.get("part") if isinstance(terminal, dict) else None
        tokens = part.get("tokens") if isinstance(part, dict) else None
        return dict(tokens) if isinstance(tokens, dict) else {}

    def parse_model(self, path: Path, terminal: dict | None) -> str | None:
        last: str | None = None
        for event in iter_json_events(path):
            for holder in (event, event.get("part")):
                if not isinstance(holder, dict):
                    continue
                meta = holder.get("metadata")
                model = meta.get("model") if isinstance(meta, dict) else None
                if isinstance(model, dict) and model.get("modelID"):
                    provider = model.get("providerID")
                    last = f"{provider}/{model['modelID']}" if provider else str(model["modelID"])
        return last

    @staticmethod
    def parse_session_id(path: Path) -> str | None:
        for event in iter_json_events(path):
            value = event.get("sessionID") or event.get("session_id")
            if not value and isinstance(event.get("part"), dict):
                value = event["part"].get("sessionID") or event["part"].get("session_id")
            if value:
                return str(value)
        return None

    @staticmethod
    def extract_final_text(path: Path) -> str:
        chunks: list[str] = []
        for event in iter_json_events(path):
            if event.get("type") != "text":
                continue
            part = event.get("part") if isinstance(event.get("part"), dict) else {}
            value = part.get("text") or event.get("text")
            if isinstance(value, str):
                chunks.append(value)
        return "".join(chunks).strip()

    def parse_turns(self, path: Path, terminal: dict | None) -> int | None:
        steps = sum(1 for e in iter_json_events(path) if e.get("type") == "step_finish")
        return steps or None

    def classify(self, terminal: dict, stdout_path: Path, stderr_path: Path):
        limit = _provider_limit(stdout_path)
        if limit is not None:
            return limit
        part = terminal.get("part") if isinstance(terminal.get("part"), dict) else {}
        reason = str(part.get("reason") or terminal.get("reason") or "").lower()
        if reason == "stop":
            return HarnessOutcome.COMPLETED, ""
        if reason == "length":
            return HarnessOutcome.TURN_LIMIT, ""
        if reason in {"error", "content-filter"}:
            detail = read_capture(stderr_path, tail=4000)
            fallback = HarnessOutcome.REFUSED if reason == "content-filter" else HarnessOutcome.FAILED
            return classify_error_text(detail) or fallback, detail
        if reason:
            detail = f"OpenCode ended on a non-terminal step reason: {reason!r}."
            stderr_detail = read_capture(stderr_path, tail=4000).strip()
            if stderr_detail:
                detail = f"{detail}\n{stderr_detail}"
            return HarnessOutcome.FAILED, detail
        return HarnessOutcome.UNKNOWN, ""

    def classify_without_terminal(self, stdout_path, stderr_path, exit_code):
        limit = _provider_limit(stdout_path)
        if limit is not None:
            return limit
        return super().classify_without_terminal(stdout_path, stderr_path, exit_code)


# A plan or seat window, not a momentary throttle. "rate limit" is deliberately
# absent: a bare rate limit keeps the generic RATE_LIMIT path.
_PLAN_LIMIT = re.compile(r"(?:spend|usage|session|weekly) limit", re.IGNORECASE)
_STATED_RESET = re.compile(r"\bresets?\b|retry[\s\-]?after", re.IGNORECASE)


def _trailing_error(path: Path) -> dict | None:
    """The ``error`` event that ended the run, if one came after the last step.

    OpenCode reports a provider refusal as a structured ``{"type": "error"}``
    event. When it arrives mid-run the last ``step_finish`` is a non-terminal
    ``tool-calls`` step, so the error event is the real terminal evidence.
    """
    last = None
    for event in iter_json_events(path):
        if event.get("type") in {"step_finish", "error"}:
            last = event
    if last is None or last.get("type") != "error":
        return None
    error = last.get("error")
    return error if isinstance(error, dict) else None


def _provider_limit(stdout_path: Path) -> tuple[HarnessOutcome, str] | None:
    """Classify a provider quota/plan-limit error event, mirroring claude-cli.

    Only the structured error event counts, never quoted tool output. A limit
    that states a reset is a RATE_LIMIT (the window will lift); one that does
    not is BUDGET_EXHAUSTED, so a runner does not spin retries against a plan
    that will not refill on its own.
    """
    error = _trailing_error(stdout_path)
    if error is None:
        return None
    kind = str(error.get("type") or error.get("name") or "")
    data = error.get("data") if isinstance(error.get("data"), dict) else {}
    message = str(error.get("message") or data.get("message") or "")
    if "quota" not in kind.lower() and not _PLAN_LIMIT.search(message):
        return None
    detail = f"{kind}: {message}" if kind else message
    if _STATED_RESET.search(message):
        return HarnessOutcome.RATE_LIMIT, detail
    return HarnessOutcome.BUDGET_EXHAUSTED, (
        detail + "\nplan limit with no stated refill time; no automatic increase"
    )
