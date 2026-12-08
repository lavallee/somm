"""Reusable execution adapters for autonomous coding-agent harnesses.

The public API runs one attempt. Queueing, retry policy, inactivity watchdogs,
backend failover, verification, and release remain the caller's responsibility.

The result envelope is versioned (``ENVELOPE_VERSION``); see ``base.py``.
``record_attempt`` writes a finished attempt into the somm ledger so seat
spend and agent outcomes sit beside every other call.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime

from .base import (
    ENVELOPE_VERSION,
    AgentHarness,
    BaseHarness,
    HarnessCapabilities,
    HarnessCapabilityError,
    HarnessHandle,
    HarnessOutcome,
    HarnessRequest,
    HarnessResult,
    decode_json_events,
    elapsed_ms,
    infer_model_family,
    launch_process,
    retry_after_from_text,
    scrubbed_env,
)
from .claude_cli import ClaudeCLIHarness
from .codex import CodexHarness
from .ledger import DEFAULT_WORKLOAD, check_boundary, harness_route, record_attempt
from .muse_cli import MuseCLIHarness
from .opencode import OpenCodeHarness
from .pi import PiHarness

_CODEX = CodexHarness()
_MUSE = MuseCLIHarness()

_HARNESSES: dict[str, AgentHarness] = {
    "claude-cli": ClaudeCLIHarness(),
    "codex": _CODEX,
    "codex-cli": _CODEX,
    "muse": _MUSE,
    "muse-cli": _MUSE,
    "opencode": OpenCodeHarness(),
    "pi": PiHarness(),
}

CANONICAL_NAMES = ("claude-cli", "codex", "muse-cli", "opencode", "pi")


def get(name: str) -> AgentHarness:
    """Return a built-in harness adapter by stable name."""

    try:
        return _HARNESSES[name]
    except KeyError as error:
        raise ValueError(
            f"unknown harness {name!r}; expected one of {sorted(_HARNESSES)}"
        ) from error


def available() -> list[str]:
    """List canonical harness names whose executables are on PATH."""

    return [name for name in CANONICAL_NAMES if _HARNESSES[name].is_available()]


def capability_profile(name: str) -> dict:
    """A versioned record of what a harness can honor, for admission decisions
    that must not branch on the harness name."""

    adapter = get(name)
    return {
        "envelope_version": ENVELOPE_VERSION,
        "harness": adapter.name,
        "harness_version": getattr(adapter, "version", lambda: None)(),
        "available": adapter.is_available(),
        **adapter.capabilities.as_dict(),
    }


def validate_model(name: str, model: str | None) -> None:
    """Reject known cross-provider model requests before starting a process."""

    adapter = get(name)
    family = infer_model_family(model)
    supported = adapter.capabilities.model_families
    if family is not None and supported and family not in supported:
        raise HarnessCapabilityError(
            f"harness {name!r} supports model families {sorted(supported)!r}, "
            f"but model {model!r} belongs to {family!r}"
        )


def validate_request(name: str, request: HarnessRequest) -> None:
    """Validate a request against the harness's capabilities before launch.

    Fails closed: a field the adapter cannot translate is an error here, not
    something dropped on the floor. A runner that asks for ``max_turns`` on a
    harness without a turn cap would otherwise believe the cap was honored.
    """

    validate_model(name, request.model)
    caps = get(name).capabilities
    unsupported: list[str] = []
    if request.max_turns is not None and not caps.max_turns:
        unsupported.append("max_turns")
    if request.agent and not caps.agent_selection:
        unsupported.append("agent")
    if request.reasoning_effort and not caps.reasoning_effort:
        unsupported.append("reasoning_effort")
    if request.session_id and not caps.resume:
        unsupported.append("session_id")
    if request.prompt_via_stdin and not caps.prompt_via_stdin:
        unsupported.append("prompt_via_stdin")
    if request.allow_unsafe and not caps.permission_bypass:
        unsupported.append("allow_unsafe")
    if request.writable_roots and not caps.sandbox_modes:
        unsupported.append("writable_roots")
    if request.sandbox_mode is not None and request.sandbox_mode not in caps.sandbox_modes:
        unsupported.append(f"sandbox_mode={request.sandbox_mode!r}")
    if request.ephemeral and not caps.ephemeral:
        unsupported.append("ephemeral")
    if request.network_access is not None and not caps.network_sandbox:
        unsupported.append("network_access")
    if request.append_system_prompt and not caps.append_system_prompt:
        unsupported.append("append_system_prompt")
    if unsupported:
        raise HarnessCapabilityError(
            f"harness {name!r} cannot honor {', '.join(unsupported)}; "
            f"check capability_profile({name!r}) before launch"
        )


def start(
    name: str,
    request: HarnessRequest,
    *,
    workload: str | None = None,
    project: str | None = None,
    data_boundary: str | None = None,
) -> HarnessHandle:
    """Start one attempt and return immediately with its process handle.

    With a ``workload`` (or a ``data_boundary``), the harness's data tier is
    checked first; an attempt outside the boundary raises
    ``SommPrivacyViolation`` and nothing is launched.
    """

    validate_request(name, request)
    if workload is not None or data_boundary is not None:
        check_boundary(
            name, request, workload=workload, project=project, data_boundary=data_boundary
        )
    return get(name).start(request)


def inspect(
    name: str,
    stdout_path,
    stderr_path,
    *,
    exit_code: int | None = None,
    correlation_id: str | None = None,
    duration_ms: int | None = None,
    started_at: datetime | None = None,
    record: bool = False,
    request: HarnessRequest | None = None,
    project: str | None = None,
    workload: str = DEFAULT_WORKLOAD,
) -> HarnessResult:
    """Normalize a completed adapter capture without applying retry policy.

    ``started_at`` (from the handle) supplies ``duration_ms`` when the harness
    did not report one. ``record=True`` also writes the attempt to the ledger.
    """

    if duration_ms is None and started_at is not None:
        duration_ms = elapsed_ms(started_at)
    result = get(name).inspect(
        stdout_path,
        stderr_path,
        exit_code=exit_code,
        correlation_id=correlation_id,
        duration_ms=duration_ms,
    )
    if record:
        record_attempt(
            result, request=request, project=project, workload=workload, started_at=started_at
        )
    return result


def terminal_event(name: str, stdout_path):
    return get(name).parse_terminal(stdout_path)


def session_id(name: str, stdout_path) -> str | None:
    return get(name).parse_session_id(stdout_path)


def result_text(name: str, stdout_path) -> str:
    return get(name).extract_final_text(stdout_path)


def extract_final_text(capture: str) -> str | None:
    """Extract a final agent message from any built-in JSON event stream."""

    claude_result: str | None = None
    codex_result: str | None = None
    muse_result: str | None = None
    muse_chunks: list[str] = []
    opencode_chunks: list[str] = []
    pi_text: str | None = None
    for event in decode_json_events(capture):
        if event.get("type") == "result" and isinstance(event.get("result"), str):
            claude_result = event["result"]
        if event.get("type") == "item.completed":
            item = event.get("item") if isinstance(event.get("item"), dict) else {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                codex_result = item["text"]
        payload_type = event.get("payload_type")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if (
            (
                (isinstance(payload_type, str) and payload_type.startswith("run.terminal."))
                or payload.get("kind") == "run_terminal"
            )
            and isinstance(payload.get("text"), str)
            and payload["text"]
        ):
            muse_result = payload["text"]
        if (
            payload_type == "run.output.delta" or payload.get("kind") == "run_output_delta"
        ) and isinstance(payload.get("text"), str):
            muse_chunks.append(payload["text"])
        if event.get("type") == "text":
            part = event.get("part") if isinstance(event.get("part"), dict) else {}
            value = part.get("text") or event.get("text")
            if isinstance(value, str):
                opencode_chunks.append(value)
        if event.get("type") == "message_end":
            message = event.get("message") if isinstance(event.get("message"), dict) else {}
            if message.get("role") == "assistant":
                content = message.get("content") if isinstance(message.get("content"), list) else []
                pi_text = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
    if claude_result is not None:
        return claude_result
    if codex_result is not None:
        return codex_result
    if muse_result is not None:
        return muse_result
    if muse_chunks:
        return "".join(muse_chunks)
    if opencode_chunks:
        return "".join(opencode_chunks)
    if pi_text is not None:
        return pi_text
    return None


def extract_last_assistant_text(capture: str) -> str | None:
    """Return the last assistant text even when no terminal event exists."""

    last: str | None = None
    muse_chunks: list[str] = []
    for event in decode_json_events(capture):
        if event.get("type") == "assistant":
            message = event.get("message") if isinstance(event.get("message"), dict) else {}
            content = message.get("content") if isinstance(message.get("content"), list) else []
            text = "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
            if text:
                last = text
        if event.get("type") == "item.completed":
            item = event.get("item") if isinstance(event.get("item"), dict) else {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                last = item["text"]
        if event.get("type") == "message_end":
            message = event.get("message") if isinstance(event.get("message"), dict) else {}
            content = message.get("content") if isinstance(message.get("content"), list) else []
            if message.get("role") == "assistant":
                text = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
                if text:
                    last = text
        payload_type = event.get("payload_type")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if (
            payload_type == "run.output.delta" or payload.get("kind") == "run_output_delta"
        ) and isinstance(payload.get("text"), str):
            muse_chunks.append(payload["text"])
        if (
            (
                (isinstance(payload_type, str) and payload_type.startswith("run.terminal."))
                or payload.get("kind") == "run_terminal"
            )
            and isinstance(payload.get("text"), str)
            and payload["text"]
        ):
            last = payload["text"]
    if last is not None:
        return last
    if muse_chunks:
        return "".join(muse_chunks)
    return None


def is_event_stream(capture: str) -> bool:
    """Return whether a bounded capture sample contains typed JSON events."""

    lines = capture.splitlines()
    sample = "\n".join(lines[:5] + lines[-5:])
    return any("type" in event or "payload_type" in event for event in decode_json_events(sample))


def run(
    name: str,
    request: HarnessRequest,
    *,
    timeout: float | None = None,
    record: bool = False,
    project: str | None = None,
    workload: str | None = None,
    data_boundary: str | None = None,
) -> HarnessResult:
    """Run one attempt synchronously; never retries or selects a fallback.

    ``record=True`` writes the finished attempt to the somm ledger (under
    ``workload``, default ``harness_attempt``). When ``record`` is set or a
    ``workload``/``data_boundary`` is given, the harness's data tier is checked
    against that workload's boundary before launch; outside it,
    ``SommPrivacyViolation`` is raised and nothing runs.
    """

    validate_request(name, request)
    if record or workload is not None or data_boundary is not None:
        check_boundary(
            name,
            request,
            workload=workload or DEFAULT_WORKLOAD,
            project=project,
            data_boundary=data_boundary,
        )
    workload = workload or DEFAULT_WORKLOAD
    adapter = get(name)
    handle = adapter.start(request)
    started_at = getattr(handle, "started_at", None) or datetime.now(UTC)
    try:
        try:
            exit_code = handle.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            handle.proc.terminate()
            try:
                handle.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                handle.proc.kill()
                handle.proc.wait()
            raise
    finally:
        handle.close_captures()
    return inspect(
        name,
        handle.stdout_path,
        handle.stderr_path,
        exit_code=exit_code,
        correlation_id=request.correlation_id,
        started_at=started_at,
        record=record,
        request=request,
        project=project,
        workload=workload,
    )


__all__ = [
    "CANONICAL_NAMES",
    "DEFAULT_WORKLOAD",
    "ENVELOPE_VERSION",
    "AgentHarness",
    "BaseHarness",
    "ClaudeCLIHarness",
    "CodexHarness",
    "HarnessCapabilityError",
    "HarnessCapabilities",
    "HarnessHandle",
    "HarnessOutcome",
    "HarnessRequest",
    "HarnessResult",
    "MuseCLIHarness",
    "OpenCodeHarness",
    "PiHarness",
    "available",
    "capability_profile",
    "check_boundary",
    "decode_json_events",
    "extract_final_text",
    "extract_last_assistant_text",
    "get",
    "harness_route",
    "infer_model_family",
    "inspect",
    "is_event_stream",
    "launch_process",
    "record_attempt",
    "result_text",
    "retry_after_from_text",
    "run",
    "scrubbed_env",
    "session_id",
    "start",
    "terminal_event",
    "validate_model",
    "validate_request",
]
