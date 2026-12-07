"""Codex CLI provider — routes a workload to `codex exec` (OpenAI Codex CLI, headless).

Sibling to claude_cli: a subscription-seat CLI executor, not a metered-API provider. Same intent
(segment a workload onto a seat you already pay for) and same single-shot text-gen contract.

BEST-EFFORT / lightly exercised: `codex exec` prints the final answer to stdout but does not emit
a structured usage envelope the way `claude -p --output-format json` does, so token counts are
ESTIMATED (not reported) and cost is left to somm's pricing table. Verify the invocation against
the installed codex when its seat is live before leaning on it.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Iterator

from somm.errors import SommBadRequest, SommEmptyResponse, SommTimeout, SommUpstream5xx
from somm.providers._cli_bin import resolve_cli_binary
from somm.providers.base import (
    ProviderHealth,
    SommChunk,
    SommModel,
    SommRequest,
    SommResponse,
)


def _int_or_none(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _parse_codex_jsonl(stdout: str) -> tuple[str, dict | None, dict | None] | None:
    """Parse ``codex exec --json`` JSONL output.

    Returns ``(text, usage, failed_event)`` when at least one JSON object event
    was parsed, or ``None`` when stdout is plain non-JSON text (graceful
    fallback for older CLIs or plain-text mocks).
    """
    parsed_events = 0
    final_text: str | None = None
    usage: dict | None = None
    failed_event: dict | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        parsed_events += 1
        etype = event.get("type")
        if etype == "item.completed":
            item = event.get("item")
            if (
                isinstance(item, dict)
                and item.get("type") == "agent_message"
                and isinstance(item.get("text"), str)
            ):
                final_text = item["text"]
        elif etype == "turn.completed":
            event_usage = event.get("usage")
            if isinstance(event_usage, dict):
                usage = event_usage
        elif etype == "turn.failed":
            failed_event = event
    if parsed_events == 0:
        return None
    return (final_text or "").strip(), usage, failed_event


class CodexCLIProvider:
    name = "codex-cli"

    def __init__(
        self,
        binary: str = "codex",
        default_model: str | None = None,
        timeout: float = 600.0,
    ) -> None:
        self.binary = binary
        self.default_model = default_model
        self.timeout = timeout

    def _prompt_text(self, request: SommRequest) -> str:
        if request.tools or request.messages is not None or request.tool_choice is not None:
            raise SommBadRequest("codex-cli is single-shot text generation; no tools/multi-turn")
        p = request.prompt
        if not isinstance(p, str):
            p = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in p)
        return f"{request.system}\n\n{p}" if request.system else p

    def generate(self, request: SommRequest) -> SommResponse:
        model = request.model or self.default_model
        cmd = [self.binary, "exec", "--json", "--skip-git-repo-check"]
        if model:
            cmd += ["-m", model]
        cmd += ["-"]  # read the prompt from stdin
        # Seat-billing, same rationale as claude-cli: an ambient
        # OPENAI_API_KEY would flip the CLI to API-key billing.
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        prompt_text = self._prompt_text(request)
        timeout = request.timeout or self.timeout
        t0 = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="somm-codex-cli-") as cwd:
                proc = subprocess.run(
                    cmd, input=prompt_text, capture_output=True, text=True,
                    timeout=timeout, cwd=cwd, env=env,
                )
        except subprocess.TimeoutExpired as e:
            raise SommTimeout(f"codex exec timed out after {timeout:.0f}s") from e
        latency_ms = int((time.monotonic() - t0) * 1000)

        if proc.returncode != 0:
            raise SommUpstream5xx(f"codex exec exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-300:]}")

        from somm_core.parse import estimate_prompt_tokens

        parsed = _parse_codex_jsonl(proc.stdout)
        if parsed is not None:
            text, usage, failed_event = parsed
            if failed_event is not None and not text:
                raise SommUpstream5xx(
                    f"codex exec failed: {failed_event.get('error') or failed_event}"
                )
            if not text and not request.allow_empty:
                raise SommEmptyResponse("codex exec produced no output")

            tokens_in = _int_or_none(usage.get("input_tokens")) if usage else None
            tokens_out = _int_or_none(usage.get("output_tokens")) if usage else None
            cached_in = _int_or_none(usage.get("cached_input_tokens")) if usage else None
            reasoning_out = _int_or_none(usage.get("reasoning_output_tokens")) if usage else None

            raw: dict = {"stdout_chars": len(text)}
            if usage is not None:
                raw_usage: dict = dict(usage)
                if cached_in is not None:
                    raw_usage.setdefault("prompt_tokens_details", {"cached_tokens": cached_in})
                raw["usage"] = raw_usage

            return SommResponse(
                text=text,
                model=model or "codex-cli",
                tokens_in=(
                    tokens_in
                    if tokens_in is not None
                    else estimate_prompt_tokens(prompt_text, image_token_cost=0)
                ),
                tokens_out=(
                    tokens_out
                    if tokens_out is not None
                    else estimate_prompt_tokens(text, image_token_cost=0)
                ),
                latency_ms=latency_ms,
                raw=raw,
                reasoning_tokens=reasoning_out,
            )

        # Plain-text fallback when stdout is not JSONL.
        text = proc.stdout.strip()
        if not text and not request.allow_empty:
            raise SommEmptyResponse("codex exec produced no output")

        return SommResponse(
            text=text,
            model=model or "codex-cli",
            tokens_in=estimate_prompt_tokens(prompt_text, image_token_cost=0),
            tokens_out=estimate_prompt_tokens(text, image_token_cost=0),
            latency_ms=latency_ms,
            raw={"stdout_chars": len(text)},
        )

    def stream(self, request: SommRequest) -> Iterator[SommChunk]:
        resp = self.generate(request)
        yield SommChunk(text=resp.text, done=True, model=resp.model, response=resp)

    def health(self) -> ProviderHealth:
        # ``binary`` is normally the path the registry resolved; a bare name
        # (direct construction) is looked up the same way the registry does.
        if os.sep in self.binary:
            ok = os.path.isfile(self.binary) and os.access(self.binary, os.X_OK)
            detail = self.binary if ok else f"{self.binary} is not an executable file"
            return ProviderHealth(available=ok, detail=detail)
        lookup = resolve_cli_binary(self.binary, explicit=None, env_var="SOMM_CODEX_BIN")
        return ProviderHealth(available=lookup.found, detail=lookup.detail)

    def models(self) -> list[SommModel]:
        return [SommModel(name=self.default_model)] if self.default_model else []

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        from somm_core.parse import estimate_prompt_tokens

        return estimate_prompt_tokens(text, image_token_cost=1000)
