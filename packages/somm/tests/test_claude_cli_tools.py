"""Tests for multi-turn messages and external tool calling on ClaudeCLIProvider."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from somm.errors import SommBadRequest, SommUpstream5xx
from somm.providers.base import SommRequest
from somm.providers.claude_cli import _MAX_INLINE_SYSTEM_BYTES, ClaudeCLIProvider

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
    },
}

TIME_TOOL = {
    "name": "get_time",
    "description": "Get current time.",
    "parameters": {"type": "object", "properties": {}},
}


def _fake_proc(cmd: list[str], payload: dict) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")


def test_single_user_message_folds_system_without_transcript_wrapper(monkeypatch):
    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["input"] = kwargs["input"]
        return _fake_proc(cmd, {"result": "hello back", "usage": {"input_tokens": 5, "output_tokens": 2}})

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    resp = ClaudeCLIProvider().generate(
        SommRequest(
            prompt="",
            system="Base system.",
            messages=[
                {"role": "system", "content": "Extra system."},
                {"role": "user", "content": "Hello"},
            ],
        )
    )
    assert resp.text == "hello back"
    assert resp.tool_calls == []
    assert seen["input"] == "Hello"
    assert "--json-schema" not in seen["cmd"]
    sys_prompt = seen["cmd"][seen["cmd"].index("--system-prompt") + 1]
    assert sys_prompt == "Base system.\n\nExtra system."


def test_multi_turn_with_tool_use_and_tool_result_renders_transcript(monkeypatch):
    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["input"] = kwargs["input"]
        return _fake_proc(
            cmd,
            {
                "stop_reason": "tool_use",  # CLI internal StructuredOutput stop_reason
                "structured_output": {"text": "It is 62°F and sunny in SF.", "tool_calls": []},
                "usage": {"input_tokens": 20, "output_tokens": 12},
            },
        )

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    resp = ClaudeCLIProvider().generate(
        SommRequest(
            prompt="",
            tools=[WEATHER_TOOL],
            messages=[
                {"role": "user", "content": "Weather in SF?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Checking."},
                        {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"location": "SF"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": "62°F sunny"},
                    ],
                },
            ],
        )
    )
    assert resp.text == "It is 62°F and sunny in SF."
    assert resp.tool_calls == []
    # Raw CLI stop_reason="tool_use" from StructuredOutput must NOT leak when tool_calls is empty.
    assert resp.stop_reason == "end_turn"
    assert '<turn role="user">\nWeather in SF?\n</turn>' in seen["input"]
    assert '<tool_call id="tu_1" name="get_weather">' in seen["input"]
    assert '{"location": "SF"}' in seen["input"]
    assert '<tool_result tool_use_id="tu_1">\n62°F sunny\n</tool_result>' in seen["input"]


def test_tool_calling_returns_tool_calls_and_disables_builtin_tools(monkeypatch):
    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _fake_proc(
            cmd,
            {
                "stop_reason": "tool_use",
                "structured_output": {
                    "text": "",
                    "tool_calls": [{"name": "get_weather", "arguments": {"location": "NYC"}}],
                },
                "usage": {"input_tokens": 10, "output_tokens": 15},
            },
        )

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    resp = ClaudeCLIProvider().generate(
        SommRequest(
            prompt="What is the weather in NYC?",
            tools=[WEATHER_TOOL, TIME_TOOL],
            tool_choice="auto",
        )
    )
    assert resp.text == ""
    assert resp.stop_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    tc = resp.tool_calls[0]
    assert tc.id.startswith("toolu_")
    assert tc.name == "get_weather"
    assert tc.arguments == {"location": "NYC"}
    assert json.loads(tc.arguments_raw) == {"location": "NYC"}

    # Built-in Claude Code tools remain disabled.
    tools_idx = seen["cmd"].index("--tools")
    assert seen["cmd"][tools_idx + 1] == ""
    schema = json.loads(seen["cmd"][seen["cmd"].index("--json-schema") + 1])
    assert schema["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"] == [
        "get_weather",
        "get_time",
    ]
    assert "minItems" not in schema["properties"]["tool_calls"]


def test_tool_choice_any_and_forced_tool_and_none(monkeypatch):
    schemas: list[dict | None] = []

    def fake_run(cmd, **kwargs):
        if "--json-schema" in cmd:
            schemas.append(json.loads(cmd[cmd.index("--json-schema") + 1]))
            return _fake_proc(
                cmd,
                {"structured_output": {"text": "", "tool_calls": [{"name": "get_time", "arguments": {}}]}},
            )
        schemas.append(None)
        return _fake_proc(cmd, {"result": "plain text answer"})

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    provider = ClaudeCLIProvider()

    # any -> minItems=1, all tools allowed
    r_any = provider.generate(SommRequest(prompt="hi", tools=[WEATHER_TOOL, TIME_TOOL], tool_choice="any"))
    assert len(r_any.tool_calls) == 1
    assert schemas[0]["properties"]["tool_calls"]["minItems"] == 1
    assert schemas[0]["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"] == [
        "get_weather",
        "get_time",
    ]

    # specific tool -> minItems=1, enum restricted to that tool
    r_one = provider.generate(
        SommRequest(
            prompt="hi",
            tools=[WEATHER_TOOL, TIME_TOOL],
            tool_choice={"type": "tool", "name": "get_time"},
        )
    )
    assert r_one.tool_calls[0].name == "get_time"
    assert schemas[1]["properties"]["tool_calls"]["minItems"] == 1
    assert schemas[1]["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"] == ["get_time"]

    # none -> no json schema, plain text answer
    r_none = provider.generate(SommRequest(prompt="hi", tools=[WEATHER_TOOL], tool_choice="none"))
    assert schemas[2] is None
    assert r_none.text == "plain text answer"
    assert r_none.tool_calls == []


def test_tool_envelope_falls_back_to_result_json_when_structured_output_absent(monkeypatch):
    def fake_run(cmd, **kwargs):
        return _fake_proc(
            cmd,
            {"result": json.dumps({"text": "done", "tool_calls": [{"name": "get_time", "arguments": {}}]})},
        )

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    resp = ClaudeCLIProvider().generate(SommRequest(prompt="now?", tools=[TIME_TOOL]))
    assert resp.text == "done"
    assert len(resp.tool_calls) == 1 and resp.tool_calls[0].name == "get_time"


def test_stream_emits_tool_call_deltas(monkeypatch):
    def fake_run(cmd, **kwargs):
        return _fake_proc(
            cmd,
            {
                "structured_output": {
                    "text": "Calling tool.",
                    "tool_calls": [{"name": "get_weather", "arguments": {"location": "Boston"}}],
                }
            },
        )

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    chunks = list(ClaudeCLIProvider().stream(SommRequest(prompt="weather?", tools=[WEATHER_TOOL])))
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.done is True
    assert chunk.text == "Calling tool."
    assert len(chunk.tool_calls) == 1
    assert chunk.tool_calls[0].name == "get_weather"
    assert json.loads(chunk.tool_calls[0].arguments) == {"location": "Boston"}
    assert chunk.response is not None and len(chunk.response.tool_calls) == 1


def test_large_system_prompt_uses_temp_file_and_cleans_up(monkeypatch):
    captured_path: list[Path] = []

    def fake_run(cmd, **kwargs):
        assert "--system-prompt" not in cmd
        idx = cmd.index("--system-prompt-file")
        p = Path(cmd[idx + 1])
        assert p.is_file()
        assert len(p.read_text(encoding="utf-8")) > _MAX_INLINE_SYSTEM_BYTES
        captured_path.append(p)
        return _fake_proc(cmd, {"result": "ok"})

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    big_system = "x" * (_MAX_INLINE_SYSTEM_BYTES + 100)
    resp = ClaudeCLIProvider().generate(SommRequest(prompt="hi", system=big_system))
    assert resp.text == "ok"
    assert captured_path and not captured_path[0].exists()


@pytest.mark.parametrize(
    "request_kwargs,match",
    [
        ({"prompt": "", "messages": []}, "must not be empty"),
        ({"prompt": "", "messages": [{"role": "system", "content": "only"}]}, "non-system"),
        (
            {"prompt": "", "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]},
            "image",
        ),
        ({"prompt": "hi", "tools": [TIME_TOOL], "claude_cli_text_only": True}, "claude_cli_text_only"),
        ({"prompt": "hi", "tool_choice": "any"}, "at least one tool"),
        (
            {"prompt": "hi", "tools": [TIME_TOOL], "tool_choice": {"type": "tool", "name": "nope"}},
            "unknown tool",
        ),
        (
            {
                "prompt": "hi",
                "tools": [TIME_TOOL],
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
            },
            "response_format",
        ),
    ],
)
def test_validation_errors_raise_bad_request(request_kwargs, match):
    with pytest.raises(SommBadRequest, match=match):
        ClaudeCLIProvider().generate(SommRequest(**request_kwargs))


@pytest.mark.parametrize(
    "payload,tool_choice,match",
    [
        ({"result": "not json"}, "auto", "non-JSON"),
        ({"structured_output": {"text": "", "tool_calls": [{"name": "evil", "arguments": {}}]}}, "auto", "disallowed"),
        ({"structured_output": {"text": "", "tool_calls": [{"name": "get_time", "arguments": [1, 2]}]}}, "auto", "JSON object"),
        ({"structured_output": {"text": "no tool", "tool_calls": []}}, "any", "no tool_calls"),
    ],
)
def test_malformed_tool_envelope_raises_upstream_error(monkeypatch, payload, tool_choice, match):
    monkeypatch.setattr(
        "somm.providers.claude_cli.subprocess.run",
        lambda cmd, **kwargs: _fake_proc(cmd, payload),
    )
    with pytest.raises(SommUpstream5xx, match=match):
        ClaudeCLIProvider().generate(SommRequest(prompt="hi", tools=[TIME_TOOL], tool_choice=tool_choice))


def test_chat_completions_proxy_multi_turn_tool_loop(monkeypatch, tmp_path):
    """End-to-end /v1/chat/completions round-trip over claude-cli with tools."""
    from somm_core.config import Config
    from somm_service.app import create_app
    from starlette.testclient import TestClient

    calls: list[dict] = []

    def fake_run(cmd, **kwargs):
        calls.append({"cmd": cmd, "input": kwargs["input"]})
        if len(calls) == 1:
            return _fake_proc(
                cmd,
                {
                    "stop_reason": "tool_use",
                    "structured_output": {
                        "text": "",
                        "tool_calls": [{"name": "get_time", "arguments": {}}],
                    },
                    "usage": {"input_tokens": 30, "output_tokens": 10},
                },
            )
        return _fake_proc(
            cmd,
            {
                "stop_reason": "tool_use",
                "structured_output": {"text": "It is 15:30 EST.", "tool_calls": []},
                "usage": {"input_tokens": 45, "output_tokens": 8},
            },
        )

    monkeypatch.setattr("somm.providers.claude_cli.subprocess.run", fake_run)
    monkeypatch.setenv("SOMM_SERVICE_TOKEN", "tok")

    cfg = Config(db_dir=tmp_path, spool_dir=tmp_path / "spool", claude_cli_bin="/usr/bin/env")
    app = create_app(config=cfg)
    headers = {"Authorization": "Bearer tok"}
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get current time.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    with TestClient(app) as client:
        r1 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "claude-cli/claude-opus-5-5",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": "What time is it?"},
                ],
                "tools": openai_tools,
            },
        )
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["choices"][0]["finish_reason"] == "tool_calls"
        tc = b1["choices"][0]["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "get_time"

        r2 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "claude-cli/claude-opus-5-5",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": "What time is it?"},
                    b1["choices"][0]["message"],
                    {"role": "tool", "tool_call_id": tc["id"], "content": "15:30 EST"},
                ],
                "tools": openai_tools,
            },
        )
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["choices"][0]["finish_reason"] == "stop"
        assert b2["choices"][0]["message"]["content"] == "It is 15:30 EST."
        assert '<tool_result tool_use_id="' in calls[1]["input"]
        assert "15:30 EST" in calls[1]["input"]
