"""Unit tests for the Meta Muse Code CLI harness (``muse-cli``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from somm import harnesses
from somm.harnesses import (
    HarnessCapabilityError,
    HarnessOutcome,
    HarnessRequest,
    MuseCLIHarness,
)
from somm_core.aliases import canonical_provider
from somm_core.boundary import HARNESS_PROVIDERS
from somm_core.config import Config
from somm_core.plans import plan_for


def _request(tmp_path: Path, **overrides) -> HarnessRequest:
    values = {
        "prompt": "Reply with exactly: OK",
        "cwd": tmp_path,
        "capture_dir": tmp_path / "capture",
        "allow_unsafe": False,
    }
    values.update(overrides)
    return HarnessRequest(**values)


def _write(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body)
    return path


def _stream(*events: dict) -> str:
    return "\n".join(json.dumps(event) for event in events) + "\n"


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


def test_muse_cli_registration_and_capabilities() -> None:
    adapter = harnesses.get("muse-cli")
    assert isinstance(adapter, MuseCLIHarness)
    assert harnesses.get("muse") is adapter
    assert "muse-cli" in harnesses.CANONICAL_NAMES
    assert adapter.name == "muse-cli"
    assert adapter.executable == "muse"
    assert adapter.scrub_env == ("META_API_KEY", "MODEL_API_KEY")

    caps = adapter.capabilities
    assert caps.max_turns is True
    assert caps.reasoning_effort is True
    assert caps.ephemeral is True
    assert caps.reports_model is True
    assert caps.reports_usage is True
    assert caps.reports_cost is False
    assert caps.permission_bypass is True
    assert caps.resume is True
    assert caps.prompt_via_stdin is False
    assert caps.model_families == frozenset({"meta"})

    profile = harnesses.capability_profile("muse-cli")
    assert profile["harness"] == "muse-cli"
    assert profile["model_families"] == ["meta"]


@pytest.mark.parametrize(
    "model",
    [None, "muse-spark-1.3", "muse-wonder-1.0", "meta/muse-spark-1.3", "llama-4", "future-model"],
)
def test_muse_cli_accepts_meta_or_unknown_models(model: str | None) -> None:
    harnesses.validate_model("muse-cli", model)


@pytest.mark.parametrize(
    ("harness_name", "model", "family"),
    [
        ("muse-cli", "claude-sonnet-4-5", "anthropic"),
        ("muse-cli", "sonnet", "anthropic"),
        ("muse-cli", "gpt-5.6", "openai"),
        ("muse-cli", "o3", "openai"),
        ("claude-cli", "muse-spark-1.3", "meta"),
        ("codex", "muse-spark-1.3", "meta"),
    ],
)
def test_muse_cli_rejects_cross_provider_models(
    harness_name: str, model: str, family: str
) -> None:
    with pytest.raises(HarnessCapabilityError, match=family):
        harnesses.validate_model(harness_name, model)


def test_muse_cli_build_argv_safe_and_unsafe(tmp_path: Path) -> None:
    adapter = harnesses.get("muse-cli")
    req = _request(
        tmp_path,
        prompt="-starts-with-dash",
        model="muse-spark-1.3",
        reasoning_effort="medium",
        max_turns=6,
        ephemeral=True,
        allow_unsafe=False,
        extra=("--disable-web-tools",),
    )
    harnesses.validate_request("muse-cli", req)
    argv = adapter.build_argv(req)
    assert argv == [
        "muse",
        "exec",
        "--json",
        "--workspace",
        str(tmp_path.resolve()),
        "--no-foreign-personal-context",
        "--contributor-mode",
        "off",
        "--disable-request-user-input",
        "--disable-reminders",
        "--context-compaction-strategy",
        "prefix-extension-summary/v1",
        "--model",
        "muse-spark-1.3",
        "--reasoning-effort",
        "medium",
        "--max-model-steps",
        "6",
        "--no-session-log",
        "--disable-web-tools",
        "--",
        "-starts-with-dash",
    ]
    assert "--yolo" not in argv

    unsafe_argv = adapter.build_argv(_request(tmp_path, allow_unsafe=True))
    assert "--yolo" in unsafe_argv


def test_muse_cli_build_argv_session_id_and_extra_overrides(tmp_path: Path) -> None:
    adapter = harnesses.get("muse-cli")
    sid = "01a2569a-cf0c-7890-8c2c-fb0588dd87f8"
    req = _request(
        tmp_path,
        session_id=sid,
        extra=(
            "--no-foreign-personal-context",
            "--contributor-mode",
            "on",
            "--user-input-auto-resolve",
            "--disable-reminders",
            "--context-compaction-strategy=summary-preserved-suffix/v1",
        ),
    )
    harnesses.validate_request("muse-cli", req)
    argv = adapter.build_argv(req)
    assert argv.count("--no-foreign-personal-context") == 1
    assert argv.count("--contributor-mode") == 1
    assert argv[argv.index("--contributor-mode") + 1] == "on"
    assert "--disable-request-user-input" not in argv
    assert "--user-input-auto-resolve" in argv
    assert argv.count("--disable-reminders") == 1
    assert "--context-compaction-strategy=summary-preserved-suffix/v1" in argv
    assert "prefix-extension-summary/v1" not in argv
    assert argv[argv.index("--session-id") + 1] == sid

    with pytest.raises(HarnessCapabilityError, match="option"):
        adapter.build_argv(_request(tmp_path, session_id="--bad"))
    with pytest.raises(HarnessCapabilityError, match="ephemeral"):
        adapter.build_argv(_request(tmp_path, ephemeral=True, session_id=sid))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("agent", "build"),
        ("prompt_via_stdin", True),
        ("sandbox_mode", "workspace-write"),
        ("network_access", False),
        ("append_system_prompt", "extra"),
    ],
)
def test_muse_cli_validate_request_rejects_unsupported_fields(
    tmp_path: Path, field: str, value: object
) -> None:
    req = _request(tmp_path, **{field: value})
    with pytest.raises(HarnessCapabilityError, match=field):
        harnesses.validate_request("muse-cli", req)


def test_muse_cli_start_scrubs_meta_and_model_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("META_API_KEY", "secret-meta")
    monkeypatch.setenv("MODEL_API_KEY", "secret-model")
    monkeypatch.setenv("KEEP_ME", "yes")
    captured: dict[str, object] = {}

    def fake_launch(argv, request, *, env=None, stdin_data=None, start_new_session=False):
        captured["argv"] = argv
        captured["env"] = env
        return object()

    monkeypatch.setattr("somm.harnesses.base.launch_process", fake_launch)
    harnesses.get("muse-cli").start(_request(tmp_path))

    env = captured["env"]
    assert isinstance(env, dict)
    assert "META_API_KEY" not in env
    assert "MODEL_API_KEY" not in env
    assert env["KEEP_ME"] == "yes"


def test_muse_cli_inspect_parses_real_success_stream(tmp_path: Path) -> None:
    sid = "01a2569a-cf0c-7890-8c2c-fb0588dd87f8"
    stdout_text = (
        "muse: workspace root: /tmp/work (cwd default)\n"
        + _stream(
            _muse_event(
                "run.model.configured",
                {
                    "kind": "run_model_configured",
                    "model_id": "muse-spark-1.3",
                    "provider_id": "meta",
                },
                session_id=sid,
                recorded_at=1796749318086522,
            ),
            _muse_event(
                "run.lifecycle.started",
                {"kind": "run_started", "prompt": "Reply with exactly: OK"},
                session_id=sid,
                recorded_at=1796749318192079,
            ),
            _muse_event(
                "run.output.delta",
                {"kind": "run_output_delta", "text": "OK"},
                session_id=sid,
                recorded_at=1796749321053358,
            ),
            _muse_event(
                "run.usage",
                {
                    "kind": "run_usage",
                    "calls": 2,
                    "completed_calls": 2,
                    "failed_calls": 0,
                    "cancelled_calls": 0,
                    "models": [
                        {
                            "model": "muse-spark-1.3",
                            "calls": 2,
                            "input_tokens": 35590,
                            "cached_tokens": 12000,
                            "output_tokens": 17,
                            "reasoning_tokens": 7,
                        }
                    ],
                    "allowance": {
                        "as_of_ms": 1796749323367,
                        "source": "stream",
                        "tier": "Muse Code High Usage",
                        "window": {"resets_at_ms": 1796767318000, "used_percent": 12.5},
                        "weekly": {"resets_at_ms": 1797206400000, "used_percent": 100},
                    },
                },
                session_id=sid,
                stream_kind="exec.usage",
                recorded_at=1796749323465320,
            ),
            _muse_event(
                "run.terminal.completed",
                {
                    "kind": "run_terminal",
                    "terminal": "completed",
                    "reason": None,
                    "text": "OK",
                },
                session_id=sid,
                recorded_at=1796749323465320,
            ),
        )
    )
    stdout = _write(tmp_path, "stdout", stdout_text)
    stderr = _write(tmp_path, "stderr", "")

    result = harnesses.inspect("muse-cli", stdout, stderr, exit_code=0)
    assert result.harness == "muse-cli"
    assert result.outcome is HarnessOutcome.COMPLETED
    assert result.final_text == "OK"
    assert result.session_id == sid
    assert result.model == "muse-spark-1.3"
    assert result.turns == 2
    assert result.duration_ms == (1796749323465320 - 1796749318192079) // 1000
    assert result.cost_usd is None
    assert result.usage == {
        "input_tokens": 35590,
        "output_tokens": 17,
        "cached_tokens": 12000,
        "cache_read_input_tokens": 12000,
        "reasoning_tokens": 7,
        "calls": 2,
    }
    assert result.vendor_windows == [
        {
            "window": "5h",
            "used_pct": 12.5,
            "resets_at": "2026-12-08T22:01:58+00:00",
            "status": "allowed",
            "using_overage": None,
            "source": "muse exec run.usage",
        },
        {
            "window": "7d",
            "used_pct": 100.0,
            "resets_at": "2026-12-14T00:00:00+00:00",
            "status": "rejected",
            "using_overage": None,
            "source": "muse exec run.usage",
        },
    ]

    assert harnesses.is_event_stream(stdout_text) is True
    assert harnesses.extract_final_text(stdout_text) == "OK"
    assert harnesses.extract_last_assistant_text(stdout_text) == "OK"


def test_muse_cli_multi_model_and_delta_fallback(tmp_path: Path) -> None:
    stdout = _write(
        tmp_path,
        "stdout",
        _stream(
            _muse_event("run.output.delta", {"kind": "run_output_delta", "text": "part 1 "}),
            _muse_event("run.output.delta", {"kind": "run_output_delta", "text": "part 2"}),
            _muse_event(
                "run.usage",
                {
                    "kind": "run_usage",
                    "calls": 3,
                    "models": [
                        {
                            "model": "muse-ember-1.1",
                            "calls": 1,
                            "input_tokens": 100,
                            "cached_tokens": 10,
                            "output_tokens": 20,
                            "reasoning_tokens": 0,
                        },
                        {
                            "model": "muse-wonder-1.0",
                            "calls": 2,
                            "input_tokens": 500,
                            "cached_tokens": 200,
                            "output_tokens": 150,
                            "reasoning_tokens": 40,
                        },
                    ],
                },
                stream_kind="exec.usage",
            ),
            _muse_event(
                "run.terminal.completed",
                {"kind": "run_terminal", "terminal": "completed", "reason": None, "text": ""},
            ),
        ),
    )
    result = harnesses.inspect("muse-cli", stdout, _write(tmp_path, "stderr", ""), exit_code=0)
    assert result.outcome is HarnessOutcome.COMPLETED
    assert result.final_text == "part 1 part 2"
    assert result.model == "muse-wonder-1.0"
    assert result.usage["input_tokens"] == 600
    assert result.usage["output_tokens"] == 170
    assert result.usage["cached_tokens"] == 210
    assert result.usage["reasoning_tokens"] == 40


@pytest.mark.parametrize(
    ("terminal_state", "reason", "http_status", "expected"),
    [
        (
            "failed",
            "model `nonexistent-model-xyz` does not exist or you lack access",
            404,
            HarnessOutcome.FAILED,
        ),
        ("failed", "rate limit exceeded, retry-after: 30", 429, HarnessOutcome.RATE_LIMIT),
        ("failed", "authentication failed", 401, HarnessOutcome.AUTH_ERROR),
        ("failed", "upstream overloaded", 503, HarnessOutcome.PROVIDER_ERROR),
        ("failed", "max model steps reached (6)", None, HarnessOutcome.TURN_LIMIT),
        ("max_steps", "reached limit", None, HarnessOutcome.TURN_LIMIT),
        ("cancelled", "user cancelled", None, HarnessOutcome.INTERRUPTED),
    ],
)
def test_muse_cli_error_classification(
    tmp_path: Path,
    terminal_state: str,
    reason: str,
    http_status: int | None,
    expected: HarnessOutcome,
) -> None:
    events = [
        _muse_event(
            "run.model.configured",
            {"kind": "run_model_configured", "model_id": "muse-spark-1.3"},
        ),
    ]
    if http_status is not None:
        events.append(
            _muse_event(
                "task.lifecycle.status",
                {
                    "kind": "task_lifecycle",
                    "event": {
                        "kind": "status",
                        "details": {
                            "facets": [
                                {"kind": "external_attempt", "http_status": http_status}
                            ]
                        },
                    },
                },
            )
        )
    events.append(
        _muse_event(
            f"run.terminal.{terminal_state}",
            {
                "kind": "run_terminal",
                "terminal": terminal_state,
                "reason": reason,
                "text": "",
            },
        )
    )
    stdout = _write(tmp_path, "stdout", _stream(*events))
    stderr = _write(tmp_path, "stderr", "")
    result = harnesses.inspect("muse-cli", stdout, stderr, exit_code=1)
    assert result.outcome is expected
    assert result.model == "muse-spark-1.3"
    assert reason in result.detail
    if expected is HarnessOutcome.RATE_LIMIT:
        assert result.retry_after_s == 30.0


def test_muse_cli_without_terminal_and_agent_blocked(tmp_path: Path) -> None:
    stdout = _write(tmp_path, "stdout", "")
    stderr = _write(tmp_path, "stderr", "fatal: max model steps exceeded")
    result = harnesses.inspect("muse-cli", stdout, stderr, exit_code=1)
    assert result.outcome is HarnessOutcome.TURN_LIMIT

    stuck_stdout = _write(
        tmp_path,
        "stdout",
        _stream(
            _muse_event(
                "run.terminal.completed",
                {
                    "kind": "run_terminal",
                    "terminal": "completed",
                    "reason": None,
                    "text": "<stuck>need credentials</stuck>",
                },
            )
        ),
    )
    stuck = harnesses.inspect("muse-cli", stuck_stdout, _write(tmp_path, "stderr", ""), exit_code=0)
    assert stuck.outcome is HarnessOutcome.AGENT_BLOCKED
    assert "need credentials" in stuck.detail


def test_muse_cli_ledger_boundary_plans_and_aliases(tmp_path: Path) -> None:
    assert HARNESS_PROVIDERS["muse-cli"] == "muse-cli"
    assert HARNESS_PROVIDERS["muse"] == "muse-cli"
    assert harnesses.harness_route("muse-cli").tier.value == "unvetted"
    assert plan_for("muse-cli", {}).mode == "metered"
    assert canonical_provider("muse_cli") == "muse-cli"

    cfg = Config(project="muse-test")
    cfg.db_dir = tmp_path / ".somm"
    cfg.spool_dir = cfg.db_dir / "spool"
    result = harnesses.HarnessResult(
        harness="muse-cli",
        outcome=HarnessOutcome.COMPLETED,
        model="muse-spark-1.3",
        final_text="OK",
        session_id="01a2569a-cf0c-7890-8c2c-fb0588dd87f8",
        usage={
            "input_tokens": 35590,
            "output_tokens": 17,
            "cached_tokens": 12000,
            "cache_read_input_tokens": 12000,
            "reasoning_tokens": 7,
        },
        duration_ms=5273,
    )
    call = harnesses.record_attempt(result, config=cfg)
    assert call.provider == "muse-cli"
    assert call.model == "muse-spark-1.3"
    assert call.origin == "harness"
    assert (call.tokens_in, call.tokens_out, call.cache_tokens_in, call.reasoning_tokens) == (
        35590,
        17,
        12000,
        7,
    )
