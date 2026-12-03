"""Tests for openai, minimax, anthropic adapters.

Shares the MockTransport pattern from test_openrouter.py. Exercises the
status-code classification, body-error handling, think-strip, auth path.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest
from somm.errors import (
    SommAuthError,
    SommBadRequest,
    SommInsufficientCredit,
    SommRateLimited,
    SommTransientError,
    SommUpstream5xx,
)
from somm.providers.anthropic import AnthropicProvider
from somm.providers.base import SommRequest
from somm.providers.minimax import MinimaxProvider
from somm.providers.openai import OpenAIProvider


def _patch_client(handler):
    transport = httpx.MockTransport(handler)

    class _MockedClient(httpx.Client):
        def __init__(self, *args, **kwargs):
            kwargs.pop("transport", None)
            super().__init__(*args, transport=transport, **kwargs)

    return _MockedClient


def test_claude_cli_runs_in_stable_scratch_cwd(monkeypatch, tmp_path):
    from somm.providers.claude_cli import ClaudeCLIProvider

    monkeypatch.setenv("HOME", str(tmp_path))
    cwds: list[Path] = []
    cmds: list[list[str]] = []
    inputs: list[str] = []

    def fake_run(cmd, *, input, capture_output, text, timeout, cwd, env):
        run_cwd = Path(cwd)
        assert run_cwd.is_dir()
        assert run_cwd == tmp_path / ".cache" / "somm" / "claude-cli-cwd"
        assert "ANTHROPIC_API_KEY" not in env
        cwds.append(run_cwd)
        cmds.append(cmd)
        inputs.append(input)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout='{"result":"ok","usage":{"input_tokens":1,"output_tokens":1}}',
            stderr="",
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-not-pass-through")
    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)

    provider = ClaudeCLIProvider(binary="claude")
    resp1 = provider.generate(SommRequest(prompt="hi", system="be terse"))
    resp2 = provider.generate(SommRequest(prompt="again"))

    assert resp1.text == "ok" and resp2.text == "ok"
    assert cwds[0] == cwds[1]
    assert cwds[0].exists()
    assert "--system-prompt" in cmds[0]
    assert cmds[0][cmds[0].index("--system-prompt") + 1] == "be terse"
    assert inputs[0] == "hi"
    assert "--system-prompt" not in cmds[1]
    assert inputs[1] == "again"


def test_claude_cli_scratch_cwd_falls_back_to_tempdir(monkeypatch, tmp_path):
    import tempfile

    from somm.providers.claude_cli import _scratch_cwd

    monkeypatch.setattr("somm.providers.claude_cli.Path.home", lambda: tmp_path / "home")
    real_mkdir = Path.mkdir

    def fail_home_cache(self, *args, **kwargs):
        if "claude-cli-cwd" in str(self) and str(tmp_path / "home") in str(self):
            raise PermissionError("read-only home")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_home_cache)
    cwd = _scratch_cwd()
    assert Path(cwd).is_dir()
    assert str(Path(tempfile.gettempdir())) in cwd


def test_codex_cli_parses_jsonl_usage_and_final_message(monkeypatch):
    import json

    from somm.providers.codex_cli import CodexCLIProvider
    from somm_core.parse import extract_cache_tokens

    events = [
        {"type": "thread.started", "thread_id": "t_1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "draft"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "final answer"}},
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 1200,
                "cached_input_tokens": 900,
                "output_tokens": 45,
                "reasoning_output_tokens": 10,
            },
        },
    ]
    jsonl = "\n".join(json.dumps(e) for e in events) + "\n"
    seen_cmd: list[str] = []

    def fake_run(cmd, *, input, capture_output, text, timeout, cwd, env):
        seen_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=jsonl, stderr="")

    monkeypatch.setattr("somm.providers.codex_cli.subprocess.run", fake_run)
    resp = CodexCLIProvider(binary="codex").generate(SommRequest(prompt="hi", model="gpt-5-codex"))

    assert "--json" in seen_cmd
    assert resp.text == "final answer"
    assert resp.tokens_in == 1200
    assert resp.tokens_out == 45
    assert resp.reasoning_tokens == 10
    assert extract_cache_tokens(resp.raw) == (900, None)


def test_codex_cli_turn_failed_raises_upstream_5xx(monkeypatch):
    import json

    from somm.providers.codex_cli import CodexCLIProvider

    jsonl = json.dumps({"type": "turn.failed", "error": {"message": "boom"}}) + "\n"

    def fake_run(cmd, *, input, capture_output, text, timeout, cwd, env):
        return subprocess.CompletedProcess(cmd, 0, stdout=jsonl, stderr="")

    monkeypatch.setattr("somm.providers.codex_cli.subprocess.run", fake_run)
    with pytest.raises(SommUpstream5xx, match="codex exec failed"):
        CodexCLIProvider(binary="codex").generate(SommRequest(prompt="hi"))


def test_openai_prompt_cache_key_auto_derived_and_override():
    import hashlib

    oai = OpenAIProvider(api_key="k", default_model="gpt-4o")
    system = "You are a precise classifier."
    expected_digest = hashlib.sha256(system.encode("utf-8")).hexdigest()[:12]

    # Auto-derived when workload is set on OpenAIProvider.
    payload = oai._build_payload(
        SommRequest(prompt="hi", system=system, workload="classify"), "gpt-4o"
    )
    assert payload["prompt_cache_key"] == f"somm:classify:{expected_digest}"

    # Explicit override wins.
    payload_explicit = oai._build_payload(
        SommRequest(
            prompt="hi", system=system, workload="classify", prompt_cache_key="custom:key"
        ),
        "gpt-4o",
    )
    assert payload_explicit["prompt_cache_key"] == "custom:key"

    # Omitted when neither workload nor explicit key is provided.
    payload_none = oai._build_payload(SommRequest(prompt="hi", system=system), "gpt-4o")
    assert "prompt_cache_key" not in payload_none


def test_openai_compat_non_openai_does_not_auto_derive_prompt_cache_key():
    mm = MinimaxProvider(api_key="k")

    # Not auto-derived on non-OpenAI compat servers even when workload is set.
    payload = mm._build_payload(
        SommRequest(prompt="hi", system="sys", workload="classify"), "MiniMax-M2.7"
    )
    assert "prompt_cache_key" not in payload

    # Explicit override is still forwarded.
    payload_explicit = mm._build_payload(
        SommRequest(prompt="hi", system="sys", workload="classify", prompt_cache_key="explicit-k"),
        "MiniMax-M2.7",
    )
    assert payload_explicit["prompt_cache_key"] == "explicit-k"


def test_codex_cli_runs_in_private_temp_cwd(monkeypatch):
    from somm.providers.codex_cli import CodexCLIProvider

    captured: dict[str, Path] = {}

    def fake_run(cmd, *, input, capture_output, text, timeout, cwd, env):
        run_cwd = Path(cwd)
        assert run_cwd.is_dir()
        assert run_cwd.name.startswith("somm-codex-cli-")
        assert "OPENAI_API_KEY" not in env
        captured["cwd"] = run_cwd
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setenv("OPENAI_API_KEY", "should-not-pass-through")
    monkeypatch.setattr("somm.providers.codex_cli.subprocess.run", fake_run)

    resp = CodexCLIProvider(binary="codex").generate(SommRequest(prompt="hi"))

    assert resp.text == "ok"
    assert captured["cwd"]
    assert not captured["cwd"].exists()


# ---------------------------------------------------------------------------
# OpenAI-compatible (covers openai + minimax + any gateway)


def _oai_ok_handler(content: str = "ok", usage=None):
    usage = usage or {"prompt_tokens": 5, "completion_tokens": 2}

    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": usage,
            },
        )

    return handler


def test_openai_happy_path(monkeypatch):
    monkeypatch.setattr(httpx, "Client", _patch_client(_oai_ok_handler("pong")))
    p = OpenAIProvider(api_key="sk-fake")
    resp = p.generate(SommRequest(prompt="hi"))
    assert resp.text == "pong"
    assert resp.model == "gpt-6-luna"
    assert resp.tokens_in == 5
    assert resp.tokens_out == 2


def test_openai_sends_bearer_and_system(monkeypatch):
    captured = {}

    def handler(request):
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    p.generate(SommRequest(prompt="hi", system="be brief"))
    assert captured["auth"] == "Bearer sk-fake"
    import json as _json

    body = _json.loads(captured["body"])
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"] == "be brief"
    assert body["messages"][1]["role"] == "user"


def test_openai_sends_response_format(monkeypatch):
    captured = {}

    def handler(request):
        import json as _json

        captured["body"] = _json.loads(request.read())
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "unit",
            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            "strict": True,
        },
    }
    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    p.generate(SommRequest(prompt="hi", response_format=response_format))

    assert captured["body"]["response_format"] == response_format


def test_openai_gpt5_uses_max_completion_tokens(monkeypatch):
    captured = {}

    def handler(request):
        import json as _json

        captured["body"] = _json.loads(request.read())
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    p.generate(SommRequest(prompt="hi", model="gpt-5.4", max_tokens=123))

    assert captured["body"]["max_completion_tokens"] == 123
    assert "max_tokens" not in captured["body"]


def test_openai_401_auth_error(monkeypatch):
    def handler(request):
        return httpx.Response(401, text="unauthorized")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-bad")
    with pytest.raises(SommAuthError):
        p.generate(SommRequest(prompt="hi"))


def test_openai_429_rate_limited(monkeypatch):
    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "90"}, text="slow")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    with pytest.raises(SommRateLimited) as exc_info:
        p.generate(SommRequest(prompt="hi"))
    assert exc_info.value.retry_after_s == 90.0


def test_openai_insufficient_quota_is_transient(monkeypatch):
    # Out of money is a billing state on this provider, not a bad key — the
    # router should skip it (transient), not abort the chain (fatal).
    def handler(request):
        return httpx.Response(
            429,
            json={"error": {"type": "insufficient_quota", "message": "quota"}},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    with pytest.raises(SommInsufficientCredit) as exc_info:
        p.generate(SommRequest(prompt="hi"))
    assert isinstance(exc_info.value, SommTransientError)
    assert not isinstance(exc_info.value, SommAuthError)
    assert exc_info.value.cooldown_s >= 600


def test_openai_5xx_transient(monkeypatch):
    def handler(request):
        return httpx.Response(503, text="down")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    with pytest.raises(SommUpstream5xx):
        p.generate(SommRequest(prompt="hi"))


def test_openai_think_stripped(monkeypatch):
    monkeypatch.setattr(
        httpx, "Client", _patch_client(_oai_ok_handler("<think>plan</think>answer"))
    )
    p = OpenAIProvider(api_key="sk-fake")
    resp = p.generate(SommRequest(prompt="hi"))
    assert resp.text == "answer"


def test_openai_404_bad_request(monkeypatch):
    def handler(request):
        return httpx.Response(404, text="model not found")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    with pytest.raises(SommBadRequest):
        p.generate(SommRequest(prompt="hi", model="nonexistent"))


# ---------------------------------------------------------------------------
# Minimax (same base class, different endpoint)


def test_minimax_uses_minimaxi_endpoint(monkeypatch):
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = MinimaxProvider(api_key="mm-fake")
    p.generate(SommRequest(prompt="hi"))
    assert "minimax.io" in captured["url"]


def test_minimax_default_model(monkeypatch):
    captured = {}

    def handler(request):
        import json as _json

        body = _json.loads(request.read())
        captured["model"] = body["model"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = MinimaxProvider(api_key="mm-fake")
    p.generate(SommRequest(prompt="hi"))
    assert captured["model"] == "MiniMax-M3"


# ---------------------------------------------------------------------------
# Anthropic (distinct Messages API)


def test_anthropic_happy_path(monkeypatch):
    def handler(request):
        assert request.headers["x-api-key"] == "sk-ant-fake"
        assert request.headers["anthropic-version"] == "2023-06-01"
        import json as _json

        body = _json.loads(request.read())
        # Anthropic: system is top-level, NOT in messages
        assert "system" not in [m.get("role") for m in body["messages"]]
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-4-5-20251001",
                "content": [{"type": "text", "text": "pong"}],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="sk-ant-fake")
    resp = p.generate(SommRequest(prompt="ping", system="be brief"))
    assert resp.text == "pong"
    assert resp.tokens_in == 3
    assert resp.tokens_out == 1
    assert resp.model.startswith("claude-")


def test_anthropic_system_prompt_top_level(monkeypatch):
    captured = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-4-5-20251001",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    p.generate(SommRequest(prompt="hi", system="be brief"))
    assert captured.get("system") == "be brief"
    assert len(captured["messages"]) == 1
    assert captured["messages"][0]["role"] == "user"


def test_anthropic_drops_thinking_blocks(monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "claude-opus-4-7",
                "content": [
                    {"type": "thinking", "thinking": "reasoning..."},
                    {"type": "text", "text": "answer"},
                ],
                "usage": {"input_tokens": 2, "output_tokens": 2},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    resp = p.generate(SommRequest(prompt="hi"))
    assert resp.text == "answer"
    assert "reasoning" not in resp.text


def test_anthropic_401_auth(monkeypatch):
    def handler(request):
        return httpx.Response(401, text="bad key")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="bad")
    with pytest.raises(SommAuthError):
        p.generate(SommRequest(prompt="hi"))


def test_anthropic_529_overloaded_is_transient(monkeypatch):
    from somm.errors import SommTransientError

    def handler(request):
        return httpx.Response(529, text="overloaded")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    with pytest.raises(SommTransientError):
        p.generate(SommRequest(prompt="hi"))


def test_anthropic_credit_balance_is_transient(monkeypatch):
    # Anthropic returns a 400 for an exhausted balance. It's a billing state,
    # not a malformed request, so it must be transient (router falls through),
    # NOT a fatal SommBadRequest that aborts the whole fallback chain.
    def handler(request):
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": (
                        "Your credit balance is too low to access the "
                        "Anthropic API. Please go to Plans & Billing to "
                        "upgrade or purchase credits."
                    ),
                },
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    with pytest.raises(SommInsufficientCredit) as exc_info:
        p.generate(SommRequest(prompt="hi"))
    assert isinstance(exc_info.value, SommTransientError)
    assert not isinstance(exc_info.value, SommBadRequest)


def test_anthropic_plain_400_still_fatal(monkeypatch):
    # A genuine malformed request (no billing wording) stays fatal — retrying
    # it on another provider would just fail again.
    def handler(request):
        return httpx.Response(400, text="invalid 'max_tokens': must be > 0")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    with pytest.raises(SommBadRequest):
        p.generate(SommRequest(prompt="hi"))


def test_anthropic_429_rate_limited(monkeypatch):
    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "45"}, text="slow")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    with pytest.raises(SommRateLimited) as exc_info:
        p.generate(SommRequest(prompt="hi"))
    assert exc_info.value.retry_after_s == 45.0


# ---------------------------------------------------------------------------
# Anthropic tool-calling (see docs/tool-calling.md)


_WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get current weather for a location.",
    "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
    },
}


def _anthropic_text_ok(content_text: str = "ok", stop_reason: str = "end_turn"):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-4-5-20251001",
                "content": [{"type": "text", "text": content_text}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
                "stop_reason": stop_reason,
            },
        )

    return handler


def test_anthropic_tools_renamed_to_input_schema(monkeypatch):
    """somm-neutral `parameters` is sent to Anthropic as `input_schema`."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _anthropic_text_ok()(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL]))

    assert "tools" in captured
    assert len(captured["tools"]) == 1
    tool = captured["tools"][0]
    assert tool["name"] == "get_weather"
    assert "input_schema" in tool
    assert "parameters" not in tool
    assert tool["input_schema"]["required"] == ["location"]


def test_anthropic_tool_choice_translations(monkeypatch):
    """tool_choice strings + explicit-tool dict translate to Anthropic shape."""
    captured: list = []

    def handler(request):
        import json as _json

        captured.append(_json.loads(request.read()).get("tool_choice"))
        return _anthropic_text_ok()(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL], tool_choice="auto"))
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL], tool_choice="any"))
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL], tool_choice="none"))
    p.generate(
        SommRequest(
            prompt="hi",
            tools=[_WEATHER_TOOL],
            tool_choice={"type": "tool", "name": "get_weather"},
        )
    )

    assert captured == [
        {"type": "auto"},
        {"type": "any"},
        {"type": "none"},
        {"type": "tool", "name": "get_weather"},
    ]


def test_anthropic_parses_tool_use_block(monkeypatch):
    """tool_use blocks in the response become ToolCall entries; stop_reason set."""

    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-6",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {
                        "type": "tool_use",
                        "id": "toolu_017abc",
                        "name": "get_weather",
                        "input": {"location": "SF"},
                    },
                ],
                "usage": {"input_tokens": 4, "output_tokens": 12},
                "stop_reason": "tool_use",
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    resp = p.generate(SommRequest(prompt="weather in SF?", tools=[_WEATHER_TOOL]))

    assert resp.text == "Let me check."
    assert resp.stop_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.id == "toolu_017abc"
    assert call.name == "get_weather"
    assert call.arguments == {"location": "SF"}


def test_anthropic_messages_overrides_prompt(monkeypatch):
    """SommRequest.messages takes precedence over prompt; multi-turn history is forwarded verbatim."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _anthropic_text_ok()(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    history = [
        {"role": "user", "content": "weather in SF?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "checking"},
                {
                    "type": "tool_use",
                    "id": "tu_01",
                    "name": "get_weather",
                    "input": {"location": "SF"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_01", "content": "62F sunny"},
            ],
        },
    ]
    p.generate(SommRequest(prompt="IGNORED", messages=history, tools=[_WEATHER_TOOL]))

    assert captured["messages"] == history


def test_anthropic_no_tools_no_field(monkeypatch):
    """Backward compat: empty tools list omits the field entirely."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _anthropic_text_ok()(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = AnthropicProvider(api_key="k")
    p.generate(SommRequest(prompt="hi"))

    assert "tools" not in captured
    assert "tool_choice" not in captured


# ---------------------------------------------------------------------------
# OpenAI-compat tool-calling (covers openai, minimax, openrouter, deepseek)


def _oai_tool_use_handler(
    *,
    text: str = "checking",
    tool_id: str = "call_abc",
    tool_name: str = "get_weather",
    arguments_json: str = '{"location": "SF"}',
    finish_reason: str = "tool_calls",
):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": text,
                            "tool_calls": [
                                {
                                    "id": tool_id,
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": arguments_json,
                                    },
                                }
                            ],
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 7},
            },
        )

    return handler


def test_openai_tools_wrapped_as_function(monkeypatch):
    """somm-neutral tool → OpenAI `{type:function, function:{...}}` shape."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _oai_ok_handler("ok")(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL]))

    assert len(captured["tools"]) == 1
    sent = captured["tools"][0]
    assert sent["type"] == "function"
    assert sent["function"]["name"] == "get_weather"
    assert sent["function"]["parameters"]["required"] == ["location"]


def test_openai_tool_choice_translations(monkeypatch):
    """tool_choice strings + explicit-tool dict translate to OpenAI shape."""
    captured: list = []

    def handler(request):
        import json as _json

        captured.append(_json.loads(request.read()).get("tool_choice"))
        return _oai_ok_handler("ok")(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL], tool_choice="auto"))
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL], tool_choice="any"))
    p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL], tool_choice="none"))
    p.generate(
        SommRequest(
            prompt="hi",
            tools=[_WEATHER_TOOL],
            tool_choice={"type": "tool", "name": "get_weather"},
        )
    )

    assert captured == [
        "auto",
        "required",
        "none",
        {"type": "function", "function": {"name": "get_weather"}},
    ]


def test_openai_parses_tool_calls(monkeypatch):
    """OpenAI tool_calls → ToolCall list with parsed JSON arguments; stop_reason normalized."""
    monkeypatch.setattr(httpx, "Client", _patch_client(_oai_tool_use_handler()))
    p = OpenAIProvider(api_key="sk-fake")
    resp = p.generate(SommRequest(prompt="weather?", tools=[_WEATHER_TOOL]))

    assert resp.text == "checking"
    assert resp.stop_reason == "tool_use"  # normalized from "tool_calls"
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.id == "call_abc"
    assert call.name == "get_weather"
    assert call.arguments == {"location": "SF"}
    assert call.arguments_raw == ""


def test_openai_malformed_tool_arguments_preserved(monkeypatch):
    """Bad JSON args don't crash; arguments_raw preserves the original for repair."""
    monkeypatch.setattr(
        httpx, "Client", _patch_client(_oai_tool_use_handler(arguments_json="{broken"))
    )
    p = OpenAIProvider(api_key="sk-fake")
    resp = p.generate(SommRequest(prompt="hi", tools=[_WEATHER_TOOL]))

    assert resp.tool_calls[0].arguments == {}
    assert resp.tool_calls[0].arguments_raw == "{broken"


@pytest.mark.parametrize(
    "finish_reason,expected_stop",
    [
        ("stop", "end_turn"),
        ("tool_calls", "tool_use"),
        ("function_call", "tool_use"),
        ("length", "max_tokens"),
        ("content_filter", "content_filter"),
        ("unrecognized", "unrecognized"),  # pass through, don't lie
    ],
)
def test_openai_finish_reason_normalization(monkeypatch, finish_reason, expected_stop):
    """OpenAI finish_reason values translate to somm-neutral stop_reason.

    Parametrized rather than looped — chained monkeypatch on httpx.Client
    creates a subclass wrapper stack where the innermost (oldest) transport
    wins, so a single-test loop reads the wrong handler.
    """
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    resp = p.generate(SommRequest(prompt="hi"))
    assert resp.stop_reason == expected_stop


def test_openai_translates_multi_turn_messages(monkeypatch):
    """Anthropic-shaped messages → OpenAI tool_calls + role:tool messages."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _oai_ok_handler("ok")(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    history = [
        {"role": "user", "content": "weather in SF?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "checking"},
                {
                    "type": "tool_use",
                    "id": "tu_01",
                    "name": "get_weather",
                    "input": {"location": "SF"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_01", "content": "62F sunny"},
            ],
        },
    ]
    p.generate(SommRequest(prompt="IGNORED", messages=history, tools=[_WEATHER_TOOL]))

    msgs = captured["messages"]
    # Plain-string user message unchanged
    assert msgs[0] == {"role": "user", "content": "weather in SF?"}
    # Assistant message gets text + tool_calls
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "checking"
    assert len(msgs[1]["tool_calls"]) == 1
    tc = msgs[1]["tool_calls"][0]
    assert tc["id"] == "tu_01"
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "get_weather"
    import json as _json

    assert _json.loads(tc["function"]["arguments"]) == {"location": "SF"}
    # tool_result becomes role:tool with tool_call_id
    assert msgs[2] == {"role": "tool", "tool_call_id": "tu_01", "content": "62F sunny"}


def test_openai_assistant_only_tool_calls_no_content(monkeypatch):
    """When assistant only emits tool_use blocks (no text), content=None."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _oai_ok_handler("ok")(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    history = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "tu_02", "name": "get_weather",
                 "input": {"location": "NYC"}},
            ],
        },
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_02", "content": "55F rain"},
        ]},
    ]
    p.generate(SommRequest(prompt="x", messages=history, tools=[_WEATHER_TOOL]))

    assistant_msg = captured["messages"][1]
    assert assistant_msg["content"] is None
    assert len(assistant_msg["tool_calls"]) == 1


def test_openai_no_tools_backward_compat(monkeypatch):
    """No tools = no tools/tool_choice fields in payload."""
    captured: dict = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return _oai_ok_handler("ok")(request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    p.generate(SommRequest(prompt="hi"))

    assert "tools" not in captured
    assert "tool_choice" not in captured


# ---------------------------------------------------------------------------
# Default provider chain reflects env keys


def test_default_provider_chain_only_local_when_no_keys(tmp_path, monkeypatch):
    from somm.client import SommLLM
    from somm_core.config import Config

    # Ensure no env keys leak into this test
    for k in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MINIMAX_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    cfg = Config()
    cfg.project = "chain-test"
    cfg.db_dir = tmp_path / ".somm"

    llm = SommLLM(config=cfg)
    try:
        names = [p.name for p in llm.providers]
        assert names == ["ollama"]
    finally:
        llm.close()


# ---------------------------------------------------------------------------
# Ollama — native `think: true` passthrough


def _ollama_ok_handler():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "message": {"content": "ok"},
                "prompt_eval_count": 3,
                "eval_count": 1,
            },
        )

    return handler


def test_ollama_omits_think_by_default(monkeypatch):
    """Default OllamaProvider config does not send `think`: true."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))

    p = OllamaProvider()
    p.generate(SommRequest(prompt="hi", system="", model="qwen2.5:7b",
                           temperature=0.2, max_tokens=10))

    assert "think" not in captured["payload"]


def test_ollama_sends_think_when_enabled(monkeypatch):
    """OllamaProvider(enable_think=True) sends `think`: true on generate."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))

    p = OllamaProvider(enable_think=True)
    p.generate(SommRequest(prompt="hi", system="", model="qwen3:14b",
                           temperature=0.2, max_tokens=10))

    assert captured["payload"].get("think") is True


def test_ollama_sends_keep_alive_by_default(monkeypatch):
    """Default OllamaProvider sends keep_alive="30m" so weights stay resident."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))

    p = OllamaProvider()
    p.generate(SommRequest(prompt="hi", system="", model="qwen2.5:7b",
                           temperature=0.2, max_tokens=10))

    assert captured["payload"].get("keep_alive") == "30m"


def test_ollama_sends_json_schema_format(monkeypatch):
    """Ollama uses its native `format` field for schema-constrained JSON."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": '{"ok":true}'}, "prompt_eval_count": 1, "eval_count": 1},
        )

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    monkeypatch.setattr(httpx, "Client", _patch_client(handler))

    p = OllamaProvider()
    p.generate(
        SommRequest(
            prompt="hi",
            model="qwen2.5:7b",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "unit", "schema": schema, "strict": True},
            },
        )
    )

    assert captured["payload"]["format"] == schema


def test_ollama_keep_alive_opt_out_with_empty_string(monkeypatch):
    """Passing keep_alive='' disables the knob (ollama uses its default)."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))

    p = OllamaProvider(keep_alive="")
    p.generate(SommRequest(prompt="hi", system="", model="qwen2.5:7b",
                           temperature=0.2, max_tokens=10))

    assert "keep_alive" not in captured["payload"]


def test_ollama_keep_alive_config_threads_through_client(tmp_path, monkeypatch):
    """SOMM_OLLAMA_KEEP_ALIVE=1h → Config → OllamaProvider.keep_alive."""
    from somm.client import SommLLM
    from somm.providers.ollama import OllamaProvider
    from somm_core.config import load as load_config

    monkeypatch.setenv("SOMM_OLLAMA_KEEP_ALIVE", "1h")
    cfg = load_config(cwd=tmp_path)
    cfg.db_dir = tmp_path / ".somm"
    assert cfg.ollama_keep_alive == "1h"

    llm = SommLLM(config=cfg)
    try:
        ollama_provider = next(p for p in llm.providers if isinstance(p, OllamaProvider))
        assert ollama_provider.keep_alive == "1h"
    finally:
        llm.close()


def test_ollama_model_residency_and_durations_across_call_paths(tmp_path, monkeypatch):
    import json

    from somm.client import SommLLM
    from somm_core.config import load as load_config
    from somm_core.read import search_calls

    (tmp_path / "pyproject.toml").write_text(
        '[tool.somm]\nproject = "timing-fixture"\ndb_dir = ".somm"\n'
        '[tool.somm.ollama_keep_alive_by_model]\n"qwen2.5:7b" = "5m"\n'
        '"nomic-embed-text" = ""\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("SOMM_PROVIDER_ORDER", "ollama")
    monkeypatch.setenv("SOMM_OLLAMA_KEEP_ALIVE", "1h")
    requests = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"models": []})
        payload = json.loads(request.content)
        requests.append(payload)
        if request.url.path == "/api/embeddings":
            return httpx.Response(
                200, json={"embedding": [0.5], "total_duration": 40, "load_duration": True}
            )
        response = {
            "message": {"content": "ok"},
            "total_duration": 60,
            "load_duration": 0,
            "prompt_eval_duration": -1,
            "eval_duration": 30,
            "unrelated_phase": 10,
            "prompt_eval_count": 1,
            "eval_count": 1,
            "done": True,
        }
        if payload["stream"]:
            return httpx.Response(200, text=json.dumps(response) + "\n")
        return httpx.Response(200, json=response)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    cfg = load_config(cwd=tmp_path)
    llm = SommLLM(config=cfg)
    try:
        result = llm.generate("hi", provider="ollama", model="qwen2.5:7b")
        assert result.text == "ok"
        assert "".join(llm.stream("hi", provider="ollama", model="qwen2.5:7b")) == "ok"
        assert llm.generate("hi", provider="ollama", model="other").text == "ok"
        assert llm.embed("hi").embedding == [0.5]
    finally:
        llm.close()

    rows = search_calls(llm.repo.db_path, cfg.project, since_days=None)
    assert [row.get("keep_alive") for row in requests] == ["5m", "5m", "1h", None]
    timings = [json.loads(row["routing_json"])["ollama_timing_ns"] for row in rows]
    assert timings.count({"total_duration": 60, "load_duration": 0, "eval_duration": 30}) == 3
    assert {"total_duration": 40} in timings
    requested = [json.loads(row["routing_json"]).get("ollama_keep_alive_requested") for row in rows]
    assert requested.count("5m") == 2
    assert requested.count("1h") == 1
    assert requested.count(None) == 1


def test_ollama_think_config_threads_through_client(tmp_path, monkeypatch):
    """SOMM_OLLAMA_THINK=1 → Config.ollama_think → OllamaProvider.enable_think."""
    from somm.client import SommLLM
    from somm.providers.ollama import OllamaProvider
    from somm_core.config import load as load_config

    monkeypatch.setenv("SOMM_OLLAMA_THINK", "1")
    cfg = load_config(cwd=tmp_path)
    cfg.db_dir = tmp_path / ".somm"
    assert cfg.ollama_think is True

    llm = SommLLM(config=cfg)
    try:
        ollama_provider = next(p for p in llm.providers if isinstance(p, OllamaProvider))
        assert ollama_provider.enable_think is True
    finally:
        llm.close()


# ---------------------------------------------------------------------------
# Ollama tool-calling (item 2 — native /api/chat tools field)


def test_ollama_sends_tools_openai_shape(monkeypatch):
    """somm-neutral tool → Ollama's OpenAI-shaped tools field on /api/chat."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OllamaProvider()
    p.generate(SommRequest(prompt="weather?", model="llama3.1:8b", tools=[_WEATHER_TOOL]))

    tools = captured["payload"]["tools"]
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "get_weather"
    assert tools[0]["function"]["parameters"]["required"] == ["location"]


def test_ollama_parses_tool_calls_args_already_dict(monkeypatch):
    """Ollama returns function.arguments as a dict (not JSON string); stop_reason=tool_use."""
    from somm.providers.ollama import OllamaProvider

    def handler(request):
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": {"location": "SF"}}}
                    ],
                },
                "done_reason": "stop",
                "prompt_eval_count": 4,
                "eval_count": 7,
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OllamaProvider()
    resp = p.generate(SommRequest(prompt="weather?", model="llama3.1:8b", tools=[_WEATHER_TOOL]))

    assert resp.stop_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.name == "get_weather"
    assert call.arguments == {"location": "SF"}  # dict, no json.loads
    assert call.arguments_raw == ""


def test_ollama_tool_choice_raises(monkeypatch):
    """Ollama has no tool_choice — passing one is a loud SommBadRequest."""
    from somm.providers.ollama import OllamaProvider

    # No transport patch needed: the raise happens before any HTTP call.
    p = OllamaProvider()
    with pytest.raises(SommBadRequest):
        p.generate(
            SommRequest(prompt="hi", model="llama3.1:8b",
                        tools=[_WEATHER_TOOL], tool_choice="any")
        )


def test_ollama_translates_multi_turn_messages(monkeypatch):
    """Anthropic-shaped messages → Ollama's OpenAI-style tool_calls + role:tool."""
    from somm.providers.ollama import OllamaProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"message": {"content": "62F"}, "prompt_eval_count": 1, "eval_count": 1},
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OllamaProvider()
    history = [
        {"role": "user", "content": "weather in SF?"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "tu_01", "name": "get_weather",
                 "input": {"location": "SF"}},
            ],
        },
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_01", "content": "62F sunny"},
        ]},
    ]
    p.generate(SommRequest(prompt="IGNORED", model="llama3.1:8b",
                           messages=history, tools=[_WEATHER_TOOL]))

    msgs = captured["payload"]["messages"]
    assert msgs[0] == {"role": "user", "content": "weather in SF?"}
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == {"location": "SF"}
    assert msgs[2] == {"role": "tool", "tool_name": "get_weather", "tool_call_id": "tu_01", "content": "62F sunny"}


# ---------------------------------------------------------------------------
# Gemini tool-calling (item 1 — inherited from OpenAICompatProvider)


def test_gemini_tools_pass_through_oai_compat(monkeypatch):
    """Gemini inherits OAI-compat tool support: tools wrapped, tool_choice
    translated, tool_calls parsed — no native functionDeclarations adapter."""
    from somm.providers.gemini import GeminiProvider

    captured: dict = {}

    def handler(request):
        import json as _json

        captured["payload"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_g1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"location": "SF"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 7},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = GeminiProvider(api_key="g-fake")
    resp = p.generate(
        SommRequest(prompt="weather?", tools=[_WEATHER_TOOL], tool_choice="any")
    )

    sent = captured["payload"]
    assert sent["tools"][0]["type"] == "function"
    assert sent["tools"][0]["function"]["name"] == "get_weather"
    assert sent["tool_choice"] == "required"  # "any" → OpenAI "required"
    assert resp.stop_reason == "tool_use"
    assert resp.tool_calls[0].name == "get_weather"
    assert resp.tool_calls[0].arguments == {"location": "SF"}


def test_default_provider_chain_includes_all_when_keys_set(tmp_path, monkeypatch):
    from somm.client import SommLLM
    from somm_core.config import Config

    cfg = Config()
    cfg.project = "chain-test-full"
    cfg.db_dir = tmp_path / ".somm"
    cfg.openrouter_api_key = "or-k"
    cfg.minimax_api_key = "mm-k"
    cfg.anthropic_api_key = "a-k"
    cfg.openai_api_key = "oai-k"

    llm = SommLLM(config=cfg)
    try:
        names = [p.name for p in llm.providers]
        # MiniMax leads configured routes; local Ollama is the final fallback.
        assert names == ["minimax", "openrouter", "anthropic", "openai", "ollama"]
    finally:
        llm.close()


def test_reasoning_effort_reaches_the_openai_compatible_payload():
    from somm.providers._openai_compat import OpenAICompatProvider
    from somm.providers.base import SommRequest

    provider = OpenAICompatProvider(
        api_key="k", base_url="https://example.com", default_model="deepseek-v4-flash"
    )

    # Absent by default: a provider that does not know the field must not be
    # sent one.
    plain = provider._build_payload(SommRequest(prompt="hi"), "deepseek-v4-flash")
    assert "reasoning_effort" not in plain

    # Present when the caller dials it. DeepSeek v4 accepts
    # none|minimal|low|medium|high|xhigh|max on flash as well as pro, so the
    # budget belongs on the request rather than being inferred from the name.
    dialled = provider._build_payload(
        SommRequest(prompt="hi", reasoning_effort="high"), "deepseek-v4-flash"
    )
    assert dialled["reasoning_effort"] == "high"


def test_every_generate_wrapper_can_dial_reasoning():
    import inspect

    from somm.client import SommLLM

    # The parameter reached the payload and SommLLM.generate, and stopped
    # there. The wrappers most callers actually use — a structured extraction
    # is not written against generate() — silently did not accept it, so a
    # caller passing it got a TypeError from a signature it never sees. Every
    # entry point that ends in a generate call takes the same dial.
    for name in (
        "generate",
        "agenerate",
        "generate_structured",
        "agenerate_structured",
        "extract_structured",
        "aextract_structured",
    ):
        parameters = inspect.signature(getattr(SommLLM, name)).parameters
        assert "reasoning_effort" in parameters, f"{name} cannot dial reasoning"


def test_a_flash_model_that_dials_reasoning_is_not_filtered_out_of_thinking(tmp_path):
    from somm.capabilities import model_has_capability
    from somm_core.repository import Repository

    repo = Repository(str(tmp_path / "somm.db"))

    # "-flash" used to mean non-thinking by name, which said the opposite of
    # what deepseek-v4-flash actually does.
    assert model_has_capability(repo, "deepseek", "deepseek-v4-flash", "thinking") is True
    assert model_has_capability(repo, "deepseek", "deepseek-v4-pro", "thinking") is True
    # Families that really are non-thinking keep their classification.
    assert model_has_capability(repo, "gemini", "gemini-2.5-flash", "thinking") is False


# ---------------------------------------------------------------------------
# One error ladder for every HTTP provider.


def test_ollama_connection_refused_is_transient(monkeypatch):
    """A local daemon that is not running used to escape as a raw httpx error
    the router could not classify."""
    from somm.errors import SommTransientError
    from somm.providers.ollama import OllamaProvider

    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    with pytest.raises(SommTransientError) as exc_info:
        OllamaProvider().generate(SommRequest(prompt="hi"))
    assert "unreachable" in str(exc_info.value)


def test_ollama_model_not_pulled_is_bad_request(monkeypatch):
    from somm.providers.ollama import OllamaProvider

    def handler(request):
        return httpx.Response(404, json={"error": "model 'nope' not found"})

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    with pytest.raises(SommBadRequest):
        OllamaProvider().generate(SommRequest(prompt="hi", model="nope"))


def test_openai_stream_429_keeps_retry_after(monkeypatch):
    from somm.errors import SommRateLimited

    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "77"}, text="slow down")

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    with pytest.raises(SommRateLimited) as exc_info:
        list(p.stream(SommRequest(prompt="hi")))
    assert exc_info.value.retry_after_s == 77.0


def test_deepseek_cache_hits_land_in_cache_tokens(monkeypatch):
    from somm_core.parse import extract_cache_tokens

    raw = {"usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 64}}
    assert extract_cache_tokens(raw) == (64, None)


def test_openai_reasoning_tokens_parsed(monkeypatch):
    usage = {
        "prompt_tokens": 5,
        "completion_tokens": 50,
        "completion_tokens_details": {"reasoning_tokens": 40},
    }
    monkeypatch.setattr(httpx, "Client", _patch_client(_oai_ok_handler("ok", usage)))
    resp = OpenAIProvider(api_key="sk-fake").generate(SommRequest(prompt="hi"))
    assert resp.reasoning_tokens == 40
    assert resp.cost_usd is None  # OpenAI states no cost; the client computes


# ---------------------------------------------------------------------------
# Structured-output shape per endpoint (issue #36).


def test_deepseek_sends_json_object_not_json_schema(monkeypatch):
    from somm.providers.deepseek import DeepSeekProvider

    captured = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    DeepSeekProvider(api_key="k").generate(
        SommRequest(
            prompt="hi",
            response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
        )
    )
    assert captured["response_format"] == {"type": "json_object"}


def test_openai_compat_downgrades_response_format_after_400(monkeypatch):
    """A gateway that 400s on json_schema gets json_object, then nothing; the
    lesson sticks for the provider object."""
    seen = []

    def handler(request):
        import json as _json

        body = _json.loads(request.read())
        seen.append(body.get("response_format"))
        if body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(
                400, json={"error": {"message": "This response_format type is unavailable now"}}
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    rf = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
    p.generate(SommRequest(prompt="hi", response_format=rf))
    p.generate(SommRequest(prompt="again", response_format=rf))
    assert seen == [rf, {"type": "json_object"}, {"type": "json_object"}]


def test_openai_compat_unrelated_400_is_not_downgraded(monkeypatch):
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "max_tokens too large"}})

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    p = OpenAIProvider(api_key="sk-fake")
    with pytest.raises(SommBadRequest):
        p.generate(SommRequest(prompt="hi", response_format={"type": "json_object"}))
    assert p._structured_mode == "json_schema"


# ---------------------------------------------------------------------------
# Anthropic, current API: effort and structured outputs in output_config,
# automatic caching, no sampling parameters on 4.7+.


def _anthropic_capture(monkeypatch):
    captured = {}

    def handler(request):
        import json as _json

        captured.update(_json.loads(request.read()))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "{}"}],
                "model": "claude-haiku-5-5",
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 40,
                    "output_tokens_details": {"thinking_tokens": 25},
                },
            },
        )

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    return captured


def test_anthropic_sends_effort_format_and_cache_control(monkeypatch):
    captured = _anthropic_capture(monkeypatch)
    resp = AnthropicProvider(api_key="k").generate(
        SommRequest(
            prompt="extract",
            reasoning_effort="low",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": {"type": "object"}, "strict": True},
            },
        )
    )
    assert captured["model"] == "claude-haiku-5-5"
    assert captured["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert captured["cache_control"] == {"type": "ephemeral"}
    # Claude 4.7+ rejects sampling parameters; none are sent.
    assert "temperature" not in captured
    assert resp.reasoning_tokens == 25


def test_anthropic_json_object_mode_is_not_forwarded(monkeypatch):
    captured = _anthropic_capture(monkeypatch)
    AnthropicProvider(api_key="k").generate(
        SommRequest(prompt="hi", response_format={"type": "json_object"})
    )
    assert "output_config" not in captured


def test_anthropic_auto_cache_can_be_turned_off(monkeypatch):
    captured = _anthropic_capture(monkeypatch)
    AnthropicProvider(api_key="k", auto_cache=False).generate(SommRequest(prompt="hi"))
    assert "cache_control" not in captured


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-haiku-4-5-20251001", True),
        ("claude-sonnet-4-6", True),
        ("claude-opus-4-7", False),
        ("claude-opus-4-8", False),
        ("claude-sonnet-5-5", False),
        ("claude-haiku-5-5", False),
        ("claude-fable-5-1", False),
        ("some-future-name", True),
    ],
)
def test_anthropic_temperature_gating(monkeypatch, model, expected):
    from somm.providers.anthropic import accepts_temperature

    assert accepts_temperature(model) is expected
    captured = _anthropic_capture(monkeypatch)
    AnthropicProvider(api_key="k").generate(SommRequest(prompt="hi", model=model, temperature=0.3))
    assert ("temperature" in captured) is expected


@pytest.mark.parametrize(
    "status, body",
    [
        (402, '{"error":{"message":"Insufficient Balance (request_id: x)"}}'),  # DeepSeek's wording
        (402, "payment required"),  # the status alone is enough
        (400, '{"error":{"message":"Insufficient Balance"}}'),  # the wording alone too
    ],
)
def test_exhausted_balance_is_a_credit_error_not_a_generic_transient(status, body):
    from somm.errors import classify_http_status

    with pytest.raises(SommInsufficientCredit) as exc_info:
        classify_http_status(status, body, provider="deepseek", model="deepseek-v4-flash")
    assert exc_info.value.cooldown_s >= 600


_MINIMAX_PLAN_EXHAUSTED = (
    '{"type":"error","error":{"type":"rate_limit_error","message":"Token Plan usage limit '
    'reached: Upgrade your Token Plan or purchase Credits for more usage. (2056)"}}'
)


@pytest.mark.parametrize(
    "body",
    [
        _MINIMAX_PLAN_EXHAUSTED,  # the production body, 2026-11-08
        '{"error":{"code":2056,"message":"quota gone"}}',  # the code alone
        '{"base_resp":{"status_code":2056,"status_msg":"x"}}',  # MiniMax 200-body shape
        "Token Plan usage limit reached (window)",  # the phrase alone, no code
    ],
)
def test_minimax_plan_exhaustion_on_429_is_credit_not_rate_limit(body):
    from somm.errors import classify_http_status

    with pytest.raises(SommInsufficientCredit) as exc_info:
        classify_http_status(429, body, provider="minimax", model="MiniMax-M3")
    assert exc_info.value.cooldown_s >= 600  # the #76 cooldown, not a 120s burst wait
    assert "minimax out of credit on MiniMax-M3" in str(exc_info.value)
    if "Token Plan" in body:
        assert "Token Plan usage limit reached" in str(exc_info.value)  # MiniMax's own words


def test_genuine_minimax_429_stays_a_rate_limit():
    from somm.errors import SommRateLimited, classify_http_status

    body = '{"type":"error","error":{"type":"rate_limit_error","message":"Too many requests (1002)"}}'
    with pytest.raises(SommRateLimited):
        classify_http_status(429, body, provider="minimax", model="MiniMax-M3")


def test_minimax_body_error_with_plan_code_is_credit():
    from somm.errors import classify_body_error

    with pytest.raises(SommInsufficientCredit):
        classify_body_error({"code": 2056, "message": "limit"}, provider="minimax", model="MiniMax-M3")


def test_plan_remains_reads_percentages_and_survives_a_bad_response(monkeypatch):
    import io
    import json
    import urllib.request

    from somm.providers.minimax import plan_remains

    body = {"model_remains": [
        {"model_name": "video", "current_interval_remaining_percent": 100,
         "current_weekly_remaining_percent": 100},
        {"model_name": "general", "current_interval_remaining_percent": 90,
         "current_weekly_remaining_percent": 68},
    ]}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(body).encode()))
    assert plan_remains("k") == {"interval_used_pct": 10, "weekly_used_pct": 32}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"{}"))
    assert plan_remains("k") is None


def test_ollama_replays_tool_arguments_and_correlates_parallel_results(monkeypatch):
    from somm.providers.ollama import OllamaProvider

    def handler(request):
        import json

        messages = json.loads(request.content)["messages"]
        assert [call["function"]["arguments"] for call in messages[0]["tool_calls"]] == [
            {"count": 2}, {},
        ]
        assert [msg["tool_name"] for msg in messages[1:]] == ["second", "first"]
        return httpx.Response(200, json={"message": {"content": "ok"}})

    monkeypatch.setattr(httpx, "Client", _patch_client(handler))
    history = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "first", "input": {"count": 2}},
            {"type": "tool_use", "id": "b", "name": "second", "input": {}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b", "content": "blue"},
            {"type": "tool_result", "tool_use_id": "a", "content": "green"},
        ]},
    ]
    OllamaProvider().generate(SommRequest(
        prompt="", messages=history, system="", model="local", temperature=0, max_tokens=10,
    ))
