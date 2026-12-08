"""Meta Muse Code CLI provider — routes a workload to ``muse exec --json``.

Sibling to ``claude_cli`` and ``codex_cli``: a subscription-seat CLI executor,
not a metered-API provider. It runs on the user's Muse Code subscription
(``muse login``), scrubbing ``META_API_KEY`` and ``MODEL_API_KEY`` so ambient
API keys cannot override account auth.

Calls are lean by default: ``--preset empty``, ``--no-foreign-personal-context``,
``--contributor-mode off``, ``--disable-request-user-input``,
``--disable-reminders``, ``--no-session-log``, and a stable empty scratch
workspace directory so prompt prefixes stay cacheable across calls without
loading repository files or skills.

JSONL event parsing (usage, cached tokens, reasoning tokens, served model,
duration, and error classification) is shared with
:mod:`somm.harnesses.muse_cli` to avoid parser drift.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from somm.errors import (
    SommAuthError,
    SommBadRequest,
    SommEmptyResponse,
    SommInsufficientCredit,
    SommModelNotFound,
    SommRateLimited,
    SommTimeout,
    SommUpstream5xx,
)
from somm.harnesses.base import HarnessOutcome, classify_error_text, retry_after_from_text
from somm.harnesses.muse_cli import (
    MuseParsedRun,
    classify_muse_terminal,
    iter_muse_events_from_text,
    parse_muse_events,
)
from somm.providers._cli_bin import resolve_cli_binary
from somm.providers.base import (
    ProviderHealth,
    SommChunk,
    SommModel,
    SommRequest,
    SommResponse,
)

# Linux caps a single argv string at 128 KiB (MAX_ARG_STRLEN); switch to
# ``--prompt-file`` well below that limit.
_ARGV_PROMPT_LIMIT = 100_000

_SCRUB_ENV = ("META_API_KEY", "MODEL_API_KEY")

_LEAN_ARGS = (
    "--preset",
    "empty",
    "--no-foreign-personal-context",
    "--contributor-mode",
    "off",
    "--disable-request-user-input",
    "--disable-reminders",
    "--no-session-log",
)


def _scratch_cwd() -> str:
    """Return a single stable empty scratch directory for ``muse exec``.

    A stable path keeps workspace-keyed prompt prefixes identical across calls
    so prompt caching can hit, while staying outside any repository so no
    project instructions or skills are loaded.
    """
    target = Path.home() / ".cache" / "somm" / "muse-cli-cwd"
    try:
        target.mkdir(parents=True, exist_ok=True)
        return str(target)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "somm-muse-cli-cwd"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            return str(fallback)
        except OSError:
            return tempfile.gettempdir()


def _flatten_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype in {"tool_use", "tool_result"}:
                    raise SommBadRequest(
                        "muse-cli does not support tool calling — route tool workloads "
                        "to anthropic/openai-compat"
                    )
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif block is not None:
                parts.append(str(block))
        return "\n".join(parts)
    return "" if content is None else str(content)


def _json_schema_from_response_format(response_format: dict | None) -> dict[str, Any] | None:
    if not isinstance(response_format, dict):
        return None
    rf_type = response_format.get("type")
    if rf_type == "json_schema":
        inner = response_format.get("json_schema")
        if isinstance(inner, dict) and isinstance(inner.get("schema"), dict):
            return inner["schema"]
        return None
    if rf_type == "json_object":
        return {"type": "object"}
    return None


def _raise_for_muse_error(
    parsed: MuseParsedRun | None,
    stderr: str,
    stdout: str,
    returncode: int,
    model: str,
) -> None:
    stderr_tail = stderr.strip()[-2000:]
    if parsed is not None and parsed.terminal is not None:
        outcome, detail = classify_muse_terminal(
            parsed.terminal_state,
            parsed.terminal_reason,
            stderr_detail=stderr_tail,
            http_status=parsed.http_status,
        )
        http_status = parsed.http_status
    else:
        detail = (stderr_tail or stdout.strip()[-2000:] or f"exit {returncode}").strip()
        http_status = parsed.http_status if parsed is not None else None
        evidence = f"http_status={http_status}\n{detail}" if http_status is not None else detail
        outcome = classify_error_text(evidence) or HarnessOutcome.FAILED

    msg = f"muse exec failed: {detail}" if detail else f"muse exec exit {returncode}"
    if http_status == 404:
        raise SommModelNotFound(msg, model=model)
    if outcome is HarnessOutcome.AUTH_ERROR:
        raise SommAuthError(msg)
    if outcome is HarnessOutcome.RATE_LIMIT:
        retry_after = retry_after_from_text(detail)
        raise SommRateLimited(
            msg,
            retry_after_s=120.0 if retry_after is None else retry_after,
            model=model,
        )
    if outcome is HarnessOutcome.BUDGET_EXHAUSTED:
        raise SommInsufficientCredit(msg, model=model)
    if outcome is HarnessOutcome.INPUT_ERROR:
        raise SommBadRequest(msg)
    raise SommUpstream5xx(msg, model=model)


class MuseCLIProvider:
    name = "muse-cli"

    def __init__(
        self,
        binary: str = "muse",
        default_model: str | None = None,
        timeout: float = 600.0,
    ) -> None:
        self.binary = binary
        self.default_model = default_model
        self.timeout = timeout

    def _prompt_text(self, request: SommRequest) -> str:
        if request.tools or request.tool_choice is not None:
            raise SommBadRequest(
                "muse-cli does not support tool calling — route tool workloads "
                "to anthropic/openai-compat"
            )
        if request.messages is not None:
            system_parts: list[str] = []
            if request.system:
                system_parts.append(request.system)
            turns: list[str] = []
            for msg in request.messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "user").strip().lower()
                text = _flatten_content(msg.get("content", ""))
                if role == "system":
                    if text:
                        system_parts.append(text)
                else:
                    turns.append(f"{role.capitalize()}: {text}")
            prefix = "\n\n".join(system_parts)
            body = "\n\n".join(turns)
            if prefix and body:
                return f"{prefix}\n\n{body}"
            return prefix or body

        p = _flatten_content(request.prompt)
        return f"{request.system}\n\n{p}" if request.system else p

    def generate(self, request: SommRequest) -> SommResponse:
        model = request.model or self.default_model
        prompt_text = self._prompt_text(request)
        schema = _json_schema_from_response_format(request.response_format)
        cwd = _scratch_cwd()
        timeout = request.timeout or self.timeout
        env = {k: v for k, v in os.environ.items() if k not in _SCRUB_ENV}

        temp_paths: list[Path] = []
        try:
            cmd = [self.binary, "exec", "--json", "--workspace", cwd, *_LEAN_ARGS]
            if model:
                cmd += ["--model", model]
            if request.reasoning_effort and request.reasoning_effort.strip():
                cmd += ["--reasoning-effort", request.reasoning_effort.strip()]
            if schema is not None:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    prefix="somm-muse-schema-",
                    suffix=".json",
                    delete=False,
                ) as sf:
                    json.dump(schema, sf)
                    schema_path = Path(sf.name)
                temp_paths.append(schema_path)
                cmd += ["--output-schema", str(schema_path)]

            if len(prompt_text.encode("utf-8", "ignore")) > _ARGV_PROMPT_LIMIT:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    prefix="somm-muse-prompt-",
                    suffix=".txt",
                    delete=False,
                ) as pf:
                    pf.write(prompt_text)
                    prompt_path = Path(pf.name)
                temp_paths.append(prompt_path)
                cmd += ["--prompt-file", str(prompt_path)]
            else:
                cmd += ["--", prompt_text]

            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=cwd,
                    env=env,
                )
            except subprocess.TimeoutExpired as e:
                raise SommTimeout(f"muse exec timed out after {timeout:.0f}s") from e
            latency_ms = int((time.monotonic() - t0) * 1000)
        finally:
            for path in temp_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

        parsed = parse_muse_events(iter_muse_events_from_text(proc.stdout))
        served_model = parsed.model or model or "muse-cli"

        if proc.returncode != 0 or (
            parsed.terminal is not None and parsed.terminal_state != "completed"
        ):
            _raise_for_muse_error(
                parsed if parsed.event_count > 0 else None,
                proc.stderr or "",
                proc.stdout or "",
                proc.returncode,
                served_model,
            )

        from somm_core.parse import estimate_prompt_tokens

        if parsed.event_count > 0:
            text = parsed.final_text
            if not text and not request.allow_empty:
                raise SommEmptyResponse("muse exec produced no output")

            usage = parsed.usage
            tokens_in = (
                int(usage["input_tokens"])
                if "input_tokens" in usage
                else estimate_prompt_tokens(prompt_text, image_token_cost=0)
            )
            tokens_out = (
                int(usage["output_tokens"])
                if "output_tokens" in usage
                else estimate_prompt_tokens(text, image_token_cost=0)
            )
            reasoning_tokens = (
                int(usage["reasoning_tokens"]) if "reasoning_tokens" in usage else None
            )

            raw: dict[str, Any] = {"stdout_chars": len(text)}
            if parsed.session_id:
                raw["session_id"] = parsed.session_id
            if parsed.terminal is not None:
                raw["terminal"] = parsed.terminal
            if usage:
                raw_usage: dict[str, Any] = dict(usage)
                cached = int(usage.get("cached_tokens", 0))
                raw_usage.setdefault("cache_read_input_tokens", cached)
                raw_usage.setdefault("prompt_tokens_details", {"cached_tokens": cached})
                raw["usage"] = raw_usage

            return SommResponse(
                text=text,
                model=served_model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=parsed.duration_ms if parsed.duration_ms is not None else latency_ms,
                raw=raw,
                stop_reason=parsed.terminal_state,
                reasoning_tokens=reasoning_tokens,
            )

        # Plain-text fallback when stdout is not JSONL.
        text = proc.stdout.strip()
        if not text and not request.allow_empty:
            raise SommEmptyResponse("muse exec produced no output")

        return SommResponse(
            text=text,
            model=served_model,
            tokens_in=estimate_prompt_tokens(prompt_text, image_token_cost=0),
            tokens_out=estimate_prompt_tokens(text, image_token_cost=0),
            latency_ms=latency_ms,
            raw={"stdout_chars": len(text)},
        )

    def stream(self, request: SommRequest) -> Iterator[SommChunk]:
        resp = self.generate(request)
        yield SommChunk(text=resp.text, done=True, model=resp.model, response=resp)

    def health(self) -> ProviderHealth:
        if os.sep in self.binary:
            ok = os.path.isfile(self.binary) and os.access(self.binary, os.X_OK)
            detail = self.binary if ok else f"{self.binary} is not an executable file"
            return ProviderHealth(available=ok, detail=detail)
        lookup = resolve_cli_binary(self.binary, explicit=None, env_var="SOMM_MUSE_BIN")
        return ProviderHealth(available=lookup.found, detail=lookup.detail)

    def models(self) -> list[SommModel]:
        return [SommModel(name=self.default_model)] if self.default_model else []

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        from somm_core.parse import estimate_prompt_tokens

        return estimate_prompt_tokens(text, image_token_cost=1000)
