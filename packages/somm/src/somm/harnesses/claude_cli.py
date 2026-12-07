"""Claude Code CLI adapter for autonomous workspace tasks.

``claude -p --output-format stream-json`` emits a ``system/init`` event (model,
``claude_code_version``), per-turn events, and one ``result`` event carrying
``total_cost_usd``, ``duration_ms``, ``num_turns``, inclusive ``usage``, and a
per-model ``modelUsage`` breakdown. All of it is read here; nothing is
guessed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from somm_core.parse import anthropic_prompt_tokens

from somm.claude_account import SCOPE_KEY

from .base import (
    BaseHarness,
    HarnessCapabilities,
    HarnessOutcome,
    HarnessRequest,
    classify_error_text,
    iter_json_events,
    read_capture,
    retry_after_from_text,
)


class ClaudeCLIHarness(BaseHarness):
    name = "claude-cli"
    executable = "claude"
    capabilities = HarnessCapabilities(
        resume=True,
        max_turns=True,
        reasoning_effort=True,
        reports_cost=True,
        reports_model=True,
        model_families=frozenset({"anthropic"}),
        prompt_via_stdin=True,
        append_system_prompt=True,
    )
    # The seat bills the subscription; a key in the environment would bill
    # the API account and attribute the spend to the wrong plan.
    scrub_env = ("ANTHROPIC_API_KEY", SCOPE_KEY)

    def build_argv(self, request: HarnessRequest) -> list[str]:
        # Two ways to hand over the prompt, chosen by the request like every
        # other adapter: on stdin when `prompt_via_stdin` is set (`-p` with no
        # argument reads stdin), otherwise as `-p`'s argument. A caller that
        # launches the process itself reads that flag to decide whether to
        # write stdin, so the adapter must not move the prompt on its own.
        # claude rejects a bare `--`, and a prompt starting with "-" would be
        # parsed as an option, so in argv such a prompt gets a leading space.
        argv = [request.resolved_executable(self.executable), "-p"]
        if not request.prompt_via_stdin:
            prompt = request.prompt
            argv.append(f" {prompt}" if prompt.startswith("-") else prompt)
        argv.extend(["--verbose", "--output-format", "stream-json"])
        if request.model:
            argv.extend(["--model", request.model])
        if request.reasoning_effort:
            argv.extend(["--effort", request.reasoning_effort])
        if request.max_turns is not None:
            argv.extend(["--max-turns", str(int(request.max_turns))])
        if request.allow_unsafe:
            argv.extend(["--permission-mode", "bypassPermissions"])
        if request.session_id:
            argv.extend(["--resume", request.session_id])
        if request.append_system_prompt:
            argv.extend(["--append-system-prompt", request.append_system_prompt])
        argv.extend(str(arg) for arg in request.extra)
        return argv

    # --- parsers -----------------------------------------------------

    @staticmethod
    def parse_terminal(path: Path) -> dict | None:
        terminal = None
        for event in iter_json_events(path):
            if event.get("type") == "result":
                terminal = event
        return terminal

    @staticmethod
    def parse_session_id(path: Path) -> str | None:
        for event in iter_json_events(path):
            value = event.get("session_id") or event.get("conversation_id")
            if value:
                return str(value)
        return None

    @classmethod
    def extract_final_text(cls, path: Path) -> str:
        terminal = cls.parse_terminal(path)
        if not terminal:
            return ""
        value = terminal.get("result") or terminal.get("text") or ""
        return value.strip() if isinstance(value, str) else ""

    @staticmethod
    def _init_event(path: Path) -> dict | None:
        for event in iter_json_events(path):
            if event.get("type") == "system" and event.get("subtype") == "init":
                return event
        return None

    def parse_model(self, path: Path, terminal: dict | None) -> str | None:
        # modelUsage is keyed by the model that actually answered, which is
        # the one to record; the init event names the one that was asked for.
        usage = terminal.get("modelUsage") if isinstance(terminal, dict) else None
        if isinstance(usage, dict) and usage:
            served = [k for k, v in usage.items() if isinstance(v, dict)]
            if len(served) == 1:
                return served[0]
            if served:
                # Several models (a subagent, a fallback): record the one that
                # did the most output; the breakdown stays in terminal_event.
                return max(served, key=lambda k: (usage[k].get("outputTokens") or 0))
        init = self._init_event(path)
        model = init.get("model") if init else None
        return str(model) if model else None

    def parse_version(self, path: Path, terminal: dict | None) -> str | None:
        init = self._init_event(path)
        value = init.get("claude_code_version") if init else None
        return str(value) if value else None

    def parse_usage(self, path: Path, terminal: dict | None) -> dict:
        usage = terminal.get("usage") if isinstance(terminal, dict) else None
        if not isinstance(usage, dict):
            return {}
        out = {k: v for k, v in usage.items() if isinstance(v, (int, float))}
        # The whole prompt, not just the uncached slice; see
        # somm_core.parse.anthropic_prompt_tokens.
        out["prompt_tokens_total"] = anthropic_prompt_tokens(usage)
        details = usage.get("output_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("thinking_tokens"), int):
            out["reasoning_tokens"] = details["thinking_tokens"]
        return out

    def parse_vendor_windows(self, path: Path, session_id: str | None) -> list[dict]:
        # These events do not reliably carry a timestamp. Retain their order
        # and let the receipt producer supply the attempt time bounds.
        if not session_id:
            return []
        latest: dict[str, dict] = {}
        try:
            with path.open(encoding="utf-8", errors="replace") as capture:
                for line in capture:
                    if '"rate_limit_event"' not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if (not isinstance(event, dict) or event.get("type") != "rate_limit_event"
                            or event.get("session_id") != session_id):
                        continue
                    info = event.get("rate_limit_info")
                    if isinstance(info, dict):
                        latest.update(_quota_windows(info))
        except OSError:
            return []
        return list(latest.values())

    def parse_cost_usd(self, path: Path, terminal: dict | None) -> float | None:
        value = terminal.get("total_cost_usd") if isinstance(terminal, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            return None
        return float(value)

    def parse_duration_ms(self, path: Path, terminal: dict | None) -> int | None:
        value = terminal.get("duration_ms") if isinstance(terminal, dict) else None
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def parse_turns(self, path: Path, terminal: dict | None) -> int | None:
        value = terminal.get("num_turns") if isinstance(terminal, dict) else None
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    def parse_retry_after(self, terminal: dict) -> float | None:
        if terminal.get("terminal_reason") == "api_error":
            return retry_after_from_text(str(terminal.get("result", "")))
        return None

    # --- classification ----------------------------------------------

    def classify(self, terminal: dict, stdout_path: Path, stderr_path: Path):
        subtype = str(terminal.get("subtype") or "").lower()
        reason = str(terminal.get("terminal_reason") or "").lower()
        if not terminal.get("is_error") and subtype == "success":
            return HarnessOutcome.COMPLETED, ""
        if subtype == "error_max_turns" or reason == "max_turns":
            return HarnessOutcome.TURN_LIMIT, ""
        if subtype == "error_max_budget_usd" or reason == "budget_exhausted":
            # The caller's --max-budget-usd cap, enforced client-side by the CLI.
            return HarnessOutcome.BUDGET_EXHAUSTED, (
                f"claude --max-budget-usd reached (total_cost_usd="
                f"{terminal.get('total_cost_usd')})"
            )
        if reason == "api_error":
            # Only a provider terminal error can establish a seat limit —
            # never quoted tool output in the transcript.
            message = str(terminal.get("result", ""))
            if _looks_like_seat_limit(message):
                if "reset" in message.lower():
                    return HarnessOutcome.RATE_LIMIT, message
                return HarnessOutcome.BUDGET_EXHAUSTED, (
                    message + "\nprovider limit without a reset; no automatic increase"
                )
        detail = read_capture(stderr_path, tail=4000)
        if not detail.strip():
            detail = str(terminal.get("result") or terminal.get("api_error_status") or "")
        return classify_error_text(detail) or HarnessOutcome.FAILED, detail

    def classify_without_terminal(self, stdout_path, stderr_path, exit_code):
        outcome, detail = super().classify_without_terminal(stdout_path, stderr_path, exit_code)
        lowered = detail.lower()
        if "max turns" in lowered or "turn limit" in lowered:
            return HarnessOutcome.TURN_LIMIT, detail
        return outcome, detail


def _looks_like_seat_limit(message: str) -> bool:
    import re

    return bool(re.search(r"(?:spend|usage|rate|session|weekly) limit", message, re.IGNORECASE))


def _quota_windows(info: dict) -> dict[str, dict]:
    unified = info.get("unifiedWindows")
    if not isinstance(unified, dict):
        unified = {}
    out = {}
    statuses = ("allowed", "allowed_warning", "rejected")
    overage = info.get("isUsingOverage")
    for native, name in (("five_hour", "5h"), ("seven_day", "7d")):
        value = unified.get(native)
        if not isinstance(value, dict):
            value = {}
        # A denial of a named window is meaningful without usage numbers.
        # Keep it from disappearing behind an earlier allowed observation.
        denied = (value.get("status") == "rejected"
                  or (info.get("status") == "rejected" and info.get("rateLimitType") == native))
        fraction = value.get("utilization")
        reset = value.get("resetsAt", info.get("resetsAt") if denied else None)
        used_pct = round(100 * fraction, 6) if type(fraction) in (int, float) and 0 <= fraction <= 1 else None
        resets_at = None
        if type(reset) is int and reset > 0:
            try:
                resets_at = datetime.fromtimestamp(reset, UTC).isoformat()
            except (OSError, OverflowError, ValueError):
                pass
        if not denied and (used_pct is None or resets_at is None):
            continue
        status = "rejected" if denied else value.get("status")
        out[name] = {
            "window": name,
            "used_pct": used_pct,
            "resets_at": resets_at,
            "status": status if status in statuses else None,
            "using_overage": overage if isinstance(overage, bool) else None,
            "source": "claude code rate_limit_event",
        }
    return out
