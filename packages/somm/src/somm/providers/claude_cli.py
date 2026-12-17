"""Claude CLI provider — routes a workload to `claude -p` (Claude Code, headless).

A CLI executor rather than an API provider: it runs on the user's Claude Code *subscription*
seat (no metered API key), which is the point — it lets a caller segment quality-sensitive
workloads OFF the metered/gateway hot path onto a seat they already pay for. somm still gets full
telemetry: `claude -p --output-format json` reports the model actually used, token usage, cost,
and latency, which this adapter maps onto SommResponse.

Multi-turn messages and external tool calling are supported:
- ``messages`` (Somm's neutral multi-turn format) is rendered into a structured
  conversation transcript with system messages folded into the system prompt.
- ``tools`` and ``tool_choice`` declare caller-owned tools in the system prompt
  and constrain the CLI's reply with ``--json-schema`` (while keeping Claude
  Code's own built-in tools disabled via ``--tools ""``). The CLI executes no
  tools itself; it returns structured ``ToolCall`` entries for the caller.

Calls are lean by default: no built-in tools, no MCP servers, no settings sources, no
persisted session, and a neutral temporary cwd (no CLAUDE.md), so a one-word
prompt costs ~3.6k input tokens instead of ~34k. Configured extra_args replace
the lean flag set (the caller then owns it). With no model given the provider
uses DEFAULT_MODEL rather than the CLI's own (most expensive) default.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from somm_core.parse import anthropic_prompt_tokens

from somm.errors import SommBadRequest, SommTimeout, SommUpstream5xx
from somm.providers._cli_bin import resolve_cli_binary
from somm.providers.base import (
    ProviderHealth,
    SommChunk,
    SommModel,
    SommRequest,
    SommResponse,
    ToolCall,
    ToolCallDelta,
)

DEFAULT_MODEL = "claude-haiku-5-5"  # same inexpensive default as the anthropic provider
_warned_default = False


def _warn_default_model_once() -> None:
    """Say, once per process, that the seat is running the fallback model.

    Before 0.23 a call with no model ran whatever the CLI was configured for,
    often the most capable model. Falling back to a small one is cheaper but
    is a quality change a caller should hear about, not discover.
    """
    global _warned_default
    if _warned_default:
        return
    _warned_default = True
    import sys

    print(
        f"somm: claude-cli call with no model; using {DEFAULT_MODEL}. "
        "Pass model= or set SOMM_CLAUDE_CLI_MODEL to choose another.",
        file=sys.stderr,
    )
_LEAN_ARGS = ["--tools", "", "--strict-mcp-config", "--setting-sources", ""]
_NO_PERSIST = "--no-session-persistence"  # absent from old CLIs; see generate()
_MAX_INLINE_SYSTEM_BYTES = 64_000  # stay well under Linux MAX_ARG_STRLEN (128 KiB)


def _escape_attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _flatten_plain_content(content: Any) -> str:
    """Flatten a string or list of text blocks, rejecting image blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype in ("image", "image_url"):
                    raise SommBadRequest("claude-cli does not support image blocks")
                if btype == "thinking":
                    continue
                if "text" in block:
                    parts.append(str(block.get("text") or ""))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _render_message_content(msg: dict) -> tuple[str, bool]:
    """Render one Somm-neutral message body. Returns ``(text, has_tool_blocks)``."""
    role = str(msg.get("role") or "user").strip().lower()
    if role == "tool":
        call_id = _escape_attr(str(msg.get("tool_call_id") or msg.get("tool_use_id") or ""))
        body = _flatten_plain_content(msg.get("content"))
        return f'<tool_result tool_use_id="{call_id}">\n{body}\n</tool_result>', True

    content = msg.get("content")
    parts: list[str] = []
    has_tools = False

    if isinstance(content, str):
        if content:
            parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype in ("image", "image_url"):
                raise SommBadRequest("claude-cli does not support image blocks")
            if btype == "thinking":
                continue
            if btype in ("text", "input_text", "output_text", None):
                text = str(block.get("text") or "")
                if text:
                    parts.append(text)
            elif btype == "tool_use":
                has_tools = True
                call_id = _escape_attr(str(block.get("id") or ""))
                name = _escape_attr(str(block.get("name") or ""))
                args_json = json.dumps(block.get("input") or {}, ensure_ascii=False)
                parts.append(f'<tool_call id="{call_id}" name="{name}">\n{args_json}\n</tool_call>')
            elif btype == "tool_result":
                has_tools = True
                call_id = _escape_attr(str(block.get("tool_use_id") or ""))
                err_attr = ' is_error="true"' if block.get("is_error") else ""
                body = _flatten_plain_content(block.get("content"))
                parts.append(f'<tool_result tool_use_id="{call_id}"{err_attr}>\n{body}\n</tool_result>')
            else:
                text = str(block.get("text") or "")
                if text:
                    parts.append(text)
    elif content is not None:
        parts.append(str(content))

    # Defensive support for OpenAI-style assistant tool_calls field if passed directly.
    if role == "assistant" and isinstance(msg.get("tool_calls"), list):
        for tc in msg["tool_calls"]:
            if not isinstance(tc, dict):
                continue
            has_tools = True
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            call_id = _escape_attr(str(tc.get("id") or ""))
            name = _escape_attr(str(fn.get("name") or ""))
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                args_json = raw_args
            else:
                args_json = json.dumps(raw_args or {}, ensure_ascii=False)
            parts.append(f'<tool_call id="{call_id}" name="{name}">\n{args_json}\n</tool_call>')

    return "\n".join(parts), has_tools


def _prepare_conversation(request: SommRequest) -> tuple[str, str]:
    """Build ``(system_prompt, user_prompt)`` from ``request.messages`` or ``request.prompt``."""
    if request.messages is None:
        return request.system, _flatten_plain_content(request.prompt)

    if not request.messages:
        raise SommBadRequest("messages must not be empty")

    system_parts: list[str] = []
    if request.system:
        system_parts.append(request.system)

    turns: list[tuple[str, str, bool]] = []
    for msg in request.messages:
        if not isinstance(msg, dict):
            raise SommBadRequest("each message in messages must be a dict")
        role = str(msg.get("role") or "user").strip().lower()
        if role == "system":
            text = _flatten_plain_content(msg.get("content"))
            if text:
                system_parts.append(text)
            continue
        rendered, has_tools = _render_message_content(msg)
        turn_role = "user" if role == "tool" else role
        turns.append((turn_role, rendered, has_tools))

    if not turns:
        raise SommBadRequest("messages must include at least one non-system message")

    system_prompt = "\n\n".join(system_parts)

    # Single plain-text user turn needs no transcript framing.
    if len(turns) == 1 and turns[0][0] == "user" and not turns[0][2]:
        return system_prompt, turns[0][1]

    rendered_turns = [
        f'<turn role="{_escape_attr(role)}">\n{body}\n</turn>'
        for role, body, _ in turns
    ]
    transcript = (
        "[Conversation history — reply as the assistant to the latest turn.]\n\n"
        + "\n\n".join(rendered_turns)
    )
    return system_prompt, transcript


def _resolve_tools(request: SommRequest) -> tuple[list[dict], list[str], bool]:
    """Validate and normalize ``request.tools`` and ``request.tool_choice``.

    Returns ``(normalized_tools, allowed_names, require_tool)``.
    When ``normalized_tools`` is empty, tool-calling envelope mode is inactive.
    """
    if request.claude_cli_text_only and request.tools:
        raise SommBadRequest("claude_cli_text_only cannot be combined with tools")

    normalized: list[dict] = []
    seen: set[str] = set()
    for tool in request.tools or []:
        if not isinstance(tool, dict):
            raise SommBadRequest("each tool declaration must be a dict")
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SommBadRequest("each tool declaration must have a non-empty string name")
        if name in seen:
            continue
        seen.add(name)
        params = tool.get("parameters")
        if params is None:
            params = tool.get("input_schema")
        normalized.append({
            "name": name,
            "description": str(tool.get("description") or ""),
            "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
        })

    choice = request.tool_choice
    if choice is None or choice == "auto":
        allowed = [t["name"] for t in normalized]
        require = False
    elif choice == "none":
        return [], [], False
    elif choice in ("any", "required"):
        if not normalized:
            raise SommBadRequest(f"tool_choice={choice!r} requires at least one tool")
        allowed = [t["name"] for t in normalized]
        require = True
    elif isinstance(choice, dict) and choice.get("type") == "tool" and isinstance(choice.get("name"), str):
        forced = choice["name"]
        if forced not in seen:
            raise SommBadRequest(f"tool_choice names unknown tool {forced!r}")
        allowed = [forced]
        require = True
    else:
        raise SommBadRequest(f"unsupported tool_choice: {choice!r}")

    if normalized and isinstance(request.response_format, dict):
        rf_type = request.response_format.get("type")
        if rf_type in ("json_schema", "json_object"):
            raise SommBadRequest("claude-cli cannot combine tools with response_format")

    return normalized, allowed, require


def _tool_envelope_schema(allowed_names: list[str], require_tool: bool) -> dict[str, Any]:
    tool_calls_prop: dict[str, Any] = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": allowed_names},
                "arguments": {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        },
    }
    if require_tool:
        tool_calls_prop["minItems"] = 1
    return {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "tool_calls": tool_calls_prop,
        },
        "required": ["text", "tool_calls"],
        "additionalProperties": False,
    }


def _tool_system_instructions(
    tools: list[dict], allowed_names: list[str], require_tool: bool
) -> str:
    declarations = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    lines = [
        "External tools are available to you. You cannot run them directly; instead, return a JSON object "
        'matching {"text": "<string>", "tool_calls": [{"name": "<tool_name>", "arguments": {<object>}}]}.',
        "- To call one or more tools, add entries to `tool_calls` using the exact tool `name` and an `arguments` "
        "object matching that tool's `parameters` schema. Never invent tool results.",
        "- When no tool call is needed and you are ready to answer, put your complete reply in `text` and set "
        "`tool_calls` to [].",
    ]
    if require_tool:
        if len(allowed_names) == 1:
            lines.append(f'- You MUST call the tool "{allowed_names[0]}" in `tool_calls`.')
        else:
            lines.append("- You MUST include at least one tool call in `tool_calls`.")
    lines.append(f"Available tools (JSON): {declarations}")
    return "\n".join(lines)


def _parse_tool_envelope(
    data: dict[str, Any], allowed_names: list[str], require_tool: bool
) -> tuple[str, list[ToolCall]]:
    payload = data.get("structured_output")
    if payload is None:
        raw_result = data.get("result")
        if isinstance(raw_result, str) and raw_result.strip():
            try:
                payload = json.loads(raw_result)
            except json.JSONDecodeError as exc:
                raise SommUpstream5xx(
                    f"claude -p returned non-JSON tool envelope: {raw_result[:200]}"
                ) from exc
    if not isinstance(payload, dict):
        raise SommUpstream5xx("claude -p returned no structured_output for tool call envelope")

    text = payload.get("text")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        raise SommUpstream5xx("claude -p tool envelope 'text' must be a string")

    raw_calls = payload.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    elif not isinstance(raw_calls, list):
        raise SommUpstream5xx("claude -p tool envelope 'tool_calls' must be a list")

    allowed_set = set(allowed_names)
    parsed: list[ToolCall] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            raise SommUpstream5xx("claude -p tool_calls entry must be an object")
        name = item.get("name")
        if not isinstance(name, str) or name not in allowed_set:
            raise SommUpstream5xx(f"claude -p called unknown or disallowed tool {name!r}")
        raw_args = item.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args or "{}")
            except json.JSONDecodeError as exc:
                raise SommUpstream5xx(f"claude -p tool {name!r} returned non-JSON arguments") from exc
        elif raw_args is None:
            args = {}
        else:
            args = raw_args
        if not isinstance(args, dict):
            raise SommUpstream5xx(f"claude -p tool {name!r} arguments must be a JSON object")
        parsed.append(
            ToolCall(
                id=f"toolu_{uuid.uuid4().hex[:24]}",
                name=name,
                arguments=args,
                arguments_raw=json.dumps(args),
            )
        )

    if require_tool and not parsed:
        raise SommUpstream5xx("claude -p returned no tool_calls despite required tool_choice")

    return text, parsed


def _scratch_cwd() -> str:
    """Return a single stable empty scratch directory for ``claude -p``.

    A stable path keeps Claude Code's workspace-keyed prompt prefix identical
    across calls so Anthropic prompt caching can hit, while staying outside
    any repo so no CLAUDE.md or project files are loaded.
    """
    target = Path.home() / ".cache" / "somm" / "claude-cli-cwd"
    try:
        target.mkdir(parents=True, exist_ok=True)
        return str(target)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "somm-claude-cli-cwd"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            return str(fallback)
        except OSError:
            return tempfile.gettempdir()


class ClaudeCLIProvider:
    name = "claude-cli"

    def __init__(
        self,
        binary: str = "claude",
        default_model: str | None = None,   # None → DEFAULT_MODEL, never the CLI's own
        timeout: float = 600.0,
        extra_args: list[str] | None = None,
    ) -> None:
        self.binary = binary
        self.default_model = default_model or DEFAULT_MODEL
        self.timeout = timeout
        # Extra CLI flags appended to every invocation. A generator-only caller can pass
        # ["--tools", "", "--strict-mcp-config", "--disable-slash-commands",
        #  "--setting-sources", "project", "--no-session-persistence"] to drop the
        # ~28k-token tool/plugin/skill preamble the CLI otherwise loads per process
        # (measured 37k -> 9k prompt tokens on a one-word prompt, 2026-09-02).
        # When set they replace the built-in lean flags.
        self.extra_args = list(extra_args or [])

    def _prompt_text(self, request: SommRequest) -> str:
        _, prompt = _prepare_conversation(request)
        return prompt

    def generate(self, request: SommRequest) -> SommResponse:
        model = request.model or self.default_model
        if not request.model and self.default_model == DEFAULT_MODEL:
            _warn_default_model_once()
        if request.claude_cli_text_only and self.extra_args:
            raise SommBadRequest(
                "claude_cli_text_only cannot be combined with claude_cli_extra_args "
                "(including SOMM_CLAUDE_CLI_ARGS); remove the extra arguments"
            )

        tools, allowed_names, require_tool = _resolve_tools(request)
        system_prompt, prompt = _prepare_conversation(request)
        if tools:
            tool_note = _tool_system_instructions(tools, allowed_names, require_tool)
            system_prompt = f"{system_prompt}\n\n{tool_note}" if system_prompt else tool_note

        cmd = [self.binary, "-p", "--output-format", "json", "--model", model]
        temp_system_path: Path | None = None
        try:
            if system_prompt:
                if len(system_prompt.encode("utf-8")) <= _MAX_INLINE_SYSTEM_BYTES:
                    cmd += ["--system-prompt", system_prompt]
                else:
                    with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", suffix=".txt", delete=False
                    ) as tf:
                        tf.write(system_prompt)
                        temp_system_path = Path(tf.name)
                    cmd += ["--system-prompt-file", str(temp_system_path)]
            if request.claude_cli_text_only:
                cmd += _LEAN_ARGS
            else:
                cmd += self.extra_args or _LEAN_ARGS
            if tools:
                schema = _tool_envelope_schema(allowed_names, require_tool)
                cmd += ["--json-schema", json.dumps(schema, separators=(",", ":"))]

            # This provider exists to spend the SUBSCRIPTION seat. An ambient
            # ANTHROPIC_API_KEY (set for the API provider) silently takes auth
            # precedence inside the CLI and bills — or fails on — the API
            # account instead; shield the subprocess from it.
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_API_KEY")
            }
            timeout = request.timeout or self.timeout
            cwd = _scratch_cwd()
            t0 = time.monotonic()
            try:
                def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
                    return subprocess.run(
                        argv, input=prompt, capture_output=True, text=True,
                        timeout=timeout, cwd=cwd, env=env,
                    )

                # A provider call is a one-shot: leave no session transcript behind.
                proc = run(cmd + [_NO_PERSIST])
                if proc.returncode != 0 and f"unknown option '{_NO_PERSIST}'" in (proc.stderr or ""):
                    proc = run(cmd)  # CLI too old to know the flag
            except subprocess.TimeoutExpired as e:
                raise SommTimeout(f"claude -p timed out after {timeout:.0f}s") from e
            latency_ms = int((time.monotonic() - t0) * 1000)
        finally:
            if temp_system_path is not None:
                try:
                    temp_system_path.unlink(missing_ok=True)
                except OSError:
                    pass

        if proc.returncode != 0:
            raise SommUpstream5xx(f"claude -p exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-300:]}")
        out = proc.stdout.strip()
        try:
            data = json.loads(out)
        except json.JSONDecodeError as e:
            raise SommUpstream5xx(f"claude -p returned non-JSON: {out[:200]}") from e
        if data.get("is_error"):
            raise SommUpstream5xx(f"claude -p error: {data.get('result') or data.get('api_error_status')}")

        if tools:
            text, tool_calls = _parse_tool_envelope(data, allowed_names, require_tool)
            # Claude Code implements --json-schema via its internal StructuredOutput
            # tool, so raw stop_reason may say "tool_use" even when tool_calls is [].
            stop_reason = "tool_use" if tool_calls else "end_turn"
        else:
            text = data.get("result", "") or ""
            tool_calls = []
            stop_reason = data.get("stop_reason", "") or ""

        usage = data.get("usage") or {}
        model_usage = data.get("modelUsage") or {}
        # Claude Code may run an auxiliary Haiku pass with more output than
        # a short main answer. Prefer a confirmed pin, then the model carrying
        # the main prompt (including cache reads/writes), not the longest reply.
        actual_model = model if model in model_usage else next(
            (key for key, entry in model_usage.items()
             if model and (entry or {}).get("canonicalModel") == model),
            None,
        )
        if actual_model is None:
            prompt_volumes = {
                key: sum((entry or {}).get(field, 0) or 0 for field in (
                    "inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"
                ))
                for key, entry in model_usage.items()
            }
            has_prompt_volume = any(prompt_volumes.values())
            actual_model = max(
                model_usage,
                key=lambda key: prompt_volumes[key] if has_prompt_volume
                else (model_usage[key] or {}).get("outputTokens", 0),
                default=None,
            ) or model or "claude-cli"
        # The seat reports what it actually charged; prefer it over a computed
        # price. Absent (older CLI, or an error envelope) leaves cost_usd None
        # so the client falls back to its own pricing rather than recording $0.
        reported_cost = data.get("total_cost_usd")
        try:
            reported_cost = float(reported_cost) if reported_cost is not None else None
        except (TypeError, ValueError):
            reported_cost = None
        return SommResponse(
            text=text,
            model=actual_model,
            # Anthropic splits the prompt across uncached/cache-read/cache-write;
            # input_tokens alone reports 3 for a 6,429-token prompt.
            tokens_in=anthropic_prompt_tokens(usage),
            tokens_out=int(usage.get("output_tokens", 0)),
            latency_ms=int(data.get("duration_ms", latency_ms)),
            raw=data,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            cost_usd=reported_cost,
        )

    def stream(self, request: SommRequest) -> Iterator[SommChunk]:
        # No partial streaming via the JSON one-shot; deliver the whole result once.
        resp = self.generate(request)
        fragments = [
            ToolCallDelta(
                index=i,
                id=tc.id,
                name=tc.name,
                arguments=tc.arguments_raw or json.dumps(tc.arguments),
            )
            for i, tc in enumerate(resp.tool_calls)
        ]
        yield SommChunk(
            text=resp.text,
            done=True,
            model=resp.model,
            tool_calls=fragments,
            response=resp,
        )

    def health(self) -> ProviderHealth:
        # ``binary`` is normally the path the registry resolved; a bare name
        # (direct construction) is looked up the same way the registry does.
        if os.sep in self.binary:
            ok = os.path.isfile(self.binary) and os.access(self.binary, os.X_OK)
            detail = self.binary if ok else f"{self.binary} is not an executable file"
            return ProviderHealth(available=ok, detail=detail)
        lookup = resolve_cli_binary(self.binary, explicit=None, env_var="SOMM_CLAUDE_BIN")
        return ProviderHealth(available=lookup.found, detail=lookup.detail)

    def models(self) -> list[SommModel]:
        return [SommModel(name=self.default_model)] if self.default_model else []

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        from somm_core.parse import estimate_prompt_tokens

        return estimate_prompt_tokens(text, image_token_cost=1000)
