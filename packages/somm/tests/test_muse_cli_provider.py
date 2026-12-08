"""Unit tests for the Meta Muse Code CLI provider (``muse-cli``)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from somm import SommLLM
from somm.errors import (
    SommAuthError,
    SommBadRequest,
    SommEmptyResponse,
    SommModelNotFound,
    SommRateLimited,
    SommTimeout,
    SommUpstream5xx,
)
from somm.providers import MuseCLIProvider
from somm.providers.base import SommRequest
from somm.providers.muse_cli import _scratch_cwd
from somm.providers.registry import build_pinned_only_providers, cli_binary_lookup
from somm_core.config import Config, load
from somm_core.parse import extract_cache_tokens


def _muse_event(
    payload_type: str,
    payload: dict,
    *,
    session_id: str = "01a2569a-cf0c-7890-8c2c-fb0588dd87f8",
    stream_kind: str = "session",
    recorded_at: int = 1796749318086514,
) -> dict:
    return {
        "schema_version": 1,
        "id": "01a2569a-d7c6-77d2-9d96-bb4456e650b6",
        "stream": {"kind": stream_kind, "id": session_id},
        "sequence": 1,
        "recorded_at": recorded_at,
        "record_type": "event",
        "durability": "durable",
        "payload_type": payload_type,
        "payload_schema_version": 1,
        "payload": payload,
    }


def _jsonl(*events: dict) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


def _success_stream(
    text: str = "OK",
    *,
    model: str = "muse-spark-1.3",
    input_tokens: int = 20229,
    cached_tokens: int = 18000,
    output_tokens: int = 17,
    reasoning_tokens: int = 7,
) -> str:
    return (
        "muse: workspace root: /tmp/work (cwd default)\n"
        + _jsonl(
            _muse_event(
                "run.model.configured",
                {"kind": "run_model_configured", "model_id": model, "provider_id": "meta"},
                recorded_at=1796749318000000,
            ),
            _muse_event(
                "run.lifecycle.started",
                {"kind": "run_started", "prompt": "hi"},
                recorded_at=1796749318100000,
            ),
            _muse_event(
                "run.output.delta",
                {"kind": "run_output_delta", "text": text},
                recorded_at=1796749319000000,
            ),
            _muse_event(
                "run.usage",
                {
                    "kind": "run_usage",
                    "calls": 1,
                    "models": [
                        {
                            "model": model,
                            "calls": 1,
                            "input_tokens": input_tokens,
                            "cached_tokens": cached_tokens,
                            "output_tokens": output_tokens,
                            "reasoning_tokens": reasoning_tokens,
                        }
                    ],
                },
                stream_kind="exec.usage",
                recorded_at=1796749319600000,
            ),
            _muse_event(
                "run.terminal.completed",
                {"kind": "run_terminal", "terminal": "completed", "reason": None, "text": text},
                recorded_at=1796749319600000,
            ),
        )
    )


def test_muse_cli_provider_argv_env_scrubbing_and_usage(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("META_API_KEY", "secret-meta")
    monkeypatch.setenv("MODEL_API_KEY", "secret-model")
    monkeypatch.setenv("KEEP_ME", "yes")

    seen: dict[str, object] = {}

    def fake_run(cmd, *, capture_output, text, timeout, cwd, env):
        seen["cmd"] = cmd
        seen["cwd"] = cwd
        seen["env"] = env
        return subprocess.CompletedProcess(cmd, 0, stdout=_success_stream("OK"), stderr="")

    monkeypatch.setattr("somm.providers.muse_cli.subprocess.run", fake_run)

    provider = MuseCLIProvider(binary="muse")
    resp = provider.generate(
        SommRequest(
            prompt="Reply with exactly: OK",
            system="Be concise.",
            model="muse-spark-1.3",
            reasoning_effort="low",
        )
    )

    expected_cwd = str(tmp_path / ".cache" / "somm" / "muse-cli-cwd")
    assert seen["cwd"] == expected_cwd
    assert seen["cmd"] == [
        "muse",
        "exec",
        "--json",
        "--workspace",
        expected_cwd,
        "--preset",
        "empty",
        "--no-foreign-personal-context",
        "--contributor-mode",
        "off",
        "--disable-request-user-input",
        "--disable-reminders",
        "--no-session-log",
        "--model",
        "muse-spark-1.3",
        "--reasoning-effort",
        "low",
        "--",
        "Be concise.\n\nReply with exactly: OK",
    ]
    env = seen["env"]
    assert isinstance(env, dict)
    assert "META_API_KEY" not in env
    assert "MODEL_API_KEY" not in env
    assert env["KEEP_ME"] == "yes"

    assert resp.text == "OK"
    assert resp.model == "muse-spark-1.3"
    assert resp.tokens_in == 20229
    assert resp.tokens_out == 17
    assert resp.reasoning_tokens == 7
    assert resp.latency_ms == 1500
    assert resp.stop_reason == "completed"
    assert extract_cache_tokens(resp.raw) == (18000, None)
    assert resp.raw["usage"]["cached_tokens"] == 18000
    assert resp.raw["usage"]["cache_read_input_tokens"] == 18000


def test_muse_cli_provider_multi_turn_messages_and_tool_rejection(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    seen_prompts: list[str] = []

    def fake_run(cmd, **kwargs):
        seen_prompts.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout=_success_stream("4"), stderr="")

    monkeypatch.setattr("somm.providers.muse_cli.subprocess.run", fake_run)
    provider = MuseCLIProvider(binary="muse")

    resp = provider.generate(
        SommRequest(
            prompt="ignored when messages is set",
            system="You are a math tutor.",
            messages=[
                {"role": "system", "content": "Answer with a number only."},
                {"role": "user", "content": [{"type": "text", "text": "2 + 2?"}]},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "Confirm."},
            ],
        )
    )
    assert resp.text == "4"
    assert seen_prompts[0] == (
        "You are a math tutor.\n\n"
        "Answer with a number only.\n\n"
        "User: 2 + 2?\n\n"
        "Assistant: 4\n\n"
        "User: Confirm."
    )

    with pytest.raises(SommBadRequest, match="tool"):
        provider.generate(
            SommRequest(prompt="hi", tools=[{"name": "t", "description": "d", "parameters": {}}])
        )
    with pytest.raises(SommBadRequest, match="tool"):
        provider.generate(
            SommRequest(
                prompt="",
                messages=[{"role": "assistant", "content": [{"type": "tool_use", "name": "t"}]}],
            )
        )


def test_muse_cli_provider_output_schema_temp_file_and_cleanup(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    captured_schema_path: list[Path] = []
    captured_schema_body: list[dict] = []

    def fake_run(cmd, **kwargs):
        idx = cmd.index("--output-schema")
        path = Path(cmd[idx + 1])
        assert path.is_file()
        captured_schema_path.append(path)
        captured_schema_body.append(json.loads(path.read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_success_stream('{"answer":"OK"}'), stderr=""
        )

    monkeypatch.setattr("somm.providers.muse_cli.subprocess.run", fake_run)
    provider = MuseCLIProvider(binary="muse")
    resp = provider.generate(
        SommRequest(
            prompt="Return answer=OK",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ans", "strict": True, "schema": schema},
            },
        )
    )
    assert resp.text == '{"answer":"OK"}'
    assert captured_schema_body == [schema]
    assert not captured_schema_path[0].exists()


def test_muse_cli_provider_large_prompt_uses_prompt_file(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    large_prompt = "x" * 105_000
    seen_path: list[Path] = []

    def fake_run(cmd, **kwargs):
        idx = cmd.index("--prompt-file")
        path = Path(cmd[idx + 1])
        assert path.read_text(encoding="utf-8") == large_prompt
        seen_path.append(path)
        return subprocess.CompletedProcess(cmd, 0, stdout=_success_stream("OK"), stderr="")

    monkeypatch.setattr("somm.providers.muse_cli.subprocess.run", fake_run)
    resp = MuseCLIProvider(binary="muse").generate(SommRequest(prompt=large_prompt))
    assert resp.text == "OK"
    assert not seen_path[0].exists()


@pytest.mark.parametrize(
    ("http_status", "reason", "exc_cls"),
    [
        (404, "model `missing` does not exist", SommModelNotFound),
        (401, "authentication failed", SommAuthError),
        (429, "rate limit exceeded, retry-after: 45", SommRateLimited),
        (503, "upstream overloaded", SommUpstream5xx),
    ],
)
def test_muse_cli_provider_error_mapping(monkeypatch, tmp_path, http_status, reason, exc_cls):
    monkeypatch.setenv("HOME", str(tmp_path))
    stdout = _jsonl(
        _muse_event(
            "task.lifecycle.status",
            {
                "kind": "task_lifecycle",
                "event": {
                    "kind": "status",
                    "details": {
                        "facets": [{"kind": "external_attempt", "http_status": http_status}]
                    },
                },
            },
        ),
        _muse_event(
            "run.terminal.failed",
            {"kind": "run_terminal", "terminal": "failed", "reason": reason, "text": ""},
        ),
    )

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout=stdout, stderr="")

    monkeypatch.setattr("somm.providers.muse_cli.subprocess.run", fake_run)
    with pytest.raises(exc_cls) as exc_info:
        MuseCLIProvider(binary="muse").generate(SommRequest(prompt="hi", model="muse-spark-1.3"))
    if exc_cls is SommRateLimited:
        assert exc_info.value.retry_after_s == 45.0


def test_muse_cli_provider_timeout_empty_and_stream(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))

    def fake_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout=5)

    monkeypatch.setattr("somm.providers.muse_cli.subprocess.run", fake_timeout)
    with pytest.raises(SommTimeout):
        MuseCLIProvider(binary="muse", timeout=5).generate(SommRequest(prompt="hi"))

    empty_stdout = _jsonl(
        _muse_event(
            "run.terminal.completed",
            {"kind": "run_terminal", "terminal": "completed", "reason": None, "text": ""},
        )
    )
    monkeypatch.setattr(
        "somm.providers.muse_cli.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=empty_stdout, stderr=""),
    )
    with pytest.raises(SommEmptyResponse):
        MuseCLIProvider(binary="muse").generate(SommRequest(prompt="hi"))

    resp = MuseCLIProvider(binary="muse").generate(SommRequest(prompt="hi", allow_empty=True))
    assert resp.text == ""

    monkeypatch.setattr(
        "somm.providers.muse_cli.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=_success_stream("hi!"), stderr=""),
    )
    chunks = list(MuseCLIProvider(binary="muse").stream(SommRequest(prompt="hi")))
    assert len(chunks) == 1
    assert chunks[0].done is True
    assert chunks[0].text == "hi!"
    assert chunks[0].response is not None
    assert chunks[0].response.model == "muse-spark-1.3"


def test_muse_cli_provider_scratch_cwd_fallback_and_registry(monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr("somm.providers.muse_cli.Path.home", lambda: tmp_path / "home")
    real_mkdir = Path.mkdir

    def fail_home_cache(self, *args, **kwargs):
        if "muse-cli-cwd" in str(self) and str(tmp_path / "home") in str(self):
            raise PermissionError("read-only home")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_home_cache)
    cwd = _scratch_cwd()
    assert Path(cwd).is_dir()
    assert str(Path(tempfile.gettempdir())) in cwd

    monkeypatch.setenv("SOMM_MUSE_BIN", "/opt/muse/bin/muse")
    monkeypatch.setenv("SOMM_MUSE_CLI_MODEL", "muse-spark-1.3")
    cfg = load(cwd=tmp_path)
    assert cfg.muse_cli_bin == "/opt/muse/bin/muse"
    assert cfg.muse_cli_model == "muse-spark-1.3"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_bin = bin_dir / "muse"
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)

    cfg2 = Config(project="muse-reg")
    cfg2.db_dir = tmp_path / ".somm"
    cfg2.spool_dir = cfg2.db_dir / "spool"
    cfg2.muse_cli_bin = str(fake_bin)
    cfg2.muse_cli_model = "muse-spark-1.3"

    lookup = cli_binary_lookup("muse-cli", cfg2)
    assert lookup.found and lookup.path == str(fake_bin)

    built = build_pinned_only_providers(cfg2)
    assert "muse-cli" in built
    p = built["muse-cli"]
    assert isinstance(p, MuseCLIProvider)
    assert p.binary == str(fake_bin)
    assert p.default_model == "muse-spark-1.3"
    assert p.health().available is True
    assert [m.name for m in p.models()] == ["muse-spark-1.3"]

    llm = SommLLM(providers=[], config=cfg2)
    assert llm._pick_provider("muse-cli").name == "muse-cli"
    llm.close()
