"""Shared HTTP call logic for OpenAI-compatible /v1/chat/completions endpoints.

Used by OpenAIProvider (api.openai.com), MinimaxProvider (api.minimaxi.com),
and any future third-party provider that implements the same wire format
(Groq, Together, Fireworks, vLLM, LM Studio, custom internal gateways).

Classifies HTTP status codes into the SommError hierarchy so the router
treats every provider uniformly. Each subclass just overrides `name`,
`base_url`, and optionally `extra_headers()`.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import TYPE_CHECKING

import httpx
from somm_core.parse import (
    extract_reported_cost,
    reasoning_tokens_from_usage,
    strip_think_block,
)

from somm.errors import (
    SommBadRequest,
    SommTimeout,
    SommTransientError,
    classify_body_error,
    classify_http_status,
)
from somm.providers._http import (
    SharedClient,
    close_shared_client,
    request_timeout,
    shared_client,
)
from somm.providers.base import (
    ProviderHealth,
    SommChunk,
    SommModel,
    SommRequest,
    SommResponse,
    ToolCall,
    ToolCallDelta,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


class OpenAICompatProvider:
    """Base class for OpenAI-compatible chat-completion endpoints.

    Subclasses set: `name`, `base_url`, `default_model`, and (optionally)
    `extra_headers()`. This class handles request shape, status-code
    classification, think-stripping, and token/usage parsing.
    """

    name: str = "openai-compat"
    base_url: str = "https://api.example.com/v1"
    default_model: str = ""
    # How this endpoint takes a structured-output request. "json_schema" sends
    # the schema in response_format; "json_object" sends only the JSON-mode
    # flag (the schema still rides in the system prompt, and
    # generate_structured validates); "prompt" sends nothing. An endpoint
    # that 400s on response_format is downgraded one rung at runtime and the
    # lesson is kept for the life of the provider object, so a bake-off does
    # not report a model as "12/12 invalid output" because the gateway never
    # let the request reach it (issue #36).
    structured_output_mode: str = "json_schema"
    _STRUCTURED_LADDER = ("json_schema", "json_object", "prompt")

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError(f"{self.name} requires an api_key")
        self.api_key = api_key
        if base_url is not None:
            self.base_url = base_url.rstrip("/")
        if default_model is not None:
            self.default_model = default_model
        self.timeout = timeout
        self._structured_mode = self.structured_output_mode
        self._http = SharedClient()

    def close(self) -> None:
        """Close the pooled HTTP connections. The provider stays usable: the
        next call opens a new client."""
        close_shared_client(self)

    # ------------------------------------------------------------------

    def _chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _models_url(self) -> str:
        return f"{self.base_url}/models"

    def _auth_header(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def extra_headers(self) -> dict[str, str]:
        """Subclasses override to add provider-specific headers (e.g. openrouter referer)."""
        return {}

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        h.update(self._auth_header())
        h.update(self.extra_headers())
        return h

    def _build_payload(self, request: SommRequest, model: str) -> dict:
        # Multi-turn `messages` overrides single-turn `prompt`. The somm-neutral
        # message shape mirrors Anthropic; here we translate to OpenAI's
        # tool_calls / tool message conventions.
        messages: list[dict] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        if request.messages is not None:
            messages.extend(_translate_messages_to_openai(request.messages))
        else:
            messages.append({"role": "user", "content": _translate_content_to_openai(request.prompt)})
        payload = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        if _uses_max_completion_tokens(model):
            payload["max_completion_tokens"] = payload.pop("max_tokens")
        if request.tools:
            payload["tools"] = [_translate_tool_to_openai(t) for t in request.tools]
        if request.tool_choice is not None:
            payload["tool_choice"] = _translate_tool_choice_to_openai(request.tool_choice)
        if request.response_format is not None:
            translated = _translate_response_format(request.response_format, self._structured_mode)
            if translated is not None:
                payload["response_format"] = translated
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        cache_key = _resolve_prompt_cache_key(request, auto_derive=(self.name == "openai"))
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        return payload

    # ------------------------------------------------------------------

    def generate(self, request: SommRequest) -> SommResponse:
        model = request.model or self.default_model
        if not model:
            raise SommBadRequest(f"{self.name}: no model configured or requested")

        t0 = time.monotonic()
        while True:
            payload = self._build_payload(request, model)
            try:
                resp = shared_client(self).post(
                    self._chat_url(),
                    headers=self._headers(),
                    json=payload,
                    timeout=request_timeout(request.timeout or self.timeout),
                )
            except httpx.TimeoutException as e:
                raise SommTimeout(f"{self.name} timeout on {model}: {e}", cooldown_s=60.0) from e
            except httpx.RequestError as e:
                raise SommTransientError(
                    f"{self.name} network error on {model}: {e}", cooldown_s=30.0
                ) from e

            try:
                self._classify_status(resp, model)
                data = resp.json()
                if isinstance(data, dict) and data.get("error"):
                    self._raise_body_error(data["error"], model)
            except SommBadRequest as exc:
                if self._downgrade_structured_mode(request, exc):
                    continue
                raise
            break
        latency_ms = int((time.monotonic() - t0) * 1000)

        choices = data.get("choices") or []
        if not choices:
            raise SommTransientError(f"{self.name}: no choices on {model}", cooldown_s=15.0)
        choice = choices[0]
        message = choice.get("message") or {}
        raw_text = message.get("content") or ""
        text = strip_think_block(raw_text)

        tool_calls = _parse_openai_tool_calls(message.get("tool_calls") or [])
        stop_reason = _normalize_finish_reason(choice.get("finish_reason"))
        # Thinking models (DeepSeek v4) return chain-of-thought here; it must be
        # echoed back on the assistant turn in subsequent calls (see
        # _translate_messages_to_openai), or DeepSeek 400s on turn 2.
        reasoning_content = message.get("reasoning_content") or ""

        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", 0) or 0)
        tokens_out = int(usage.get("completion_tokens", 0) or 0)

        return SommResponse(
            text=text,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            raw=data,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            reasoning_content=reasoning_content,
            reasoning_tokens=reasoning_tokens_from_usage(usage),
            # A gateway that states what it charged (OpenRouter's usage.cost)
            # beats a token-times-price estimate; the client records the
            # basis as "reported" when this is set.
            cost_usd=extract_reported_cost(data),
            max_tokens_sent=payload.get("max_tokens", payload.get("max_completion_tokens")),
        )

    def _downgrade_structured_mode(self, request: SommRequest, exc: SommBadRequest) -> bool:
        """A 400 that blames response_format means the endpoint cannot take the
        structured-output shape we sent. Step down one rung and say so; the
        caller's request is retried. False when there is nothing to step down."""
        if request.response_format is None or "response_format" not in str(exc).lower():
            return False
        ladder = self._STRUCTURED_LADDER
        try:
            rung = ladder.index(self._structured_mode)
        except ValueError:
            return False
        if rung + 1 >= len(ladder):
            return False
        self._structured_mode = ladder[rung + 1]
        logging.getLogger("somm.providers").info(
            "%s rejected response_format (%s); using %s for the rest of this session",
            self.name,
            str(exc)[:120],
            self._structured_mode,
        )
        return True

    def _classify_status(self, resp: httpx.Response, model: str) -> None:
        if 200 <= resp.status_code < 300:
            return
        classify_http_status(
            resp.status_code, resp.text, provider=self.name, model=model,
            headers=getattr(resp, "headers", None),
        )

    def _raise_body_error(self, err: dict | str, model: str) -> None:
        classify_body_error(err, provider=self.name, model=model)

    # ------------------------------------------------------------------

    # Ask for a usage report on the last stream chunk. An endpoint that
    # rejects the option is retried without it for the rest of the session.
    stream_include_usage: bool = True

    def stream(self, request: SommRequest) -> Iterator[SommChunk]:
        """SSE streaming for OpenAI-compatible endpoints.

        Yields text, reasoning and tool-call deltas as they arrive; the final
        chunk carries the whole answer as a :class:`SommResponse` (usage when
        the endpoint reports it, tool calls, stop reason, a raw body shaped
        like the non-streaming one). A stream that ends with neither
        ``[DONE]`` nor a finish reason was cut off and raises. ``<think>``
        stripping of the deltas is the library's concern (SommLLM.stream).
        """
        model = request.model or self.default_model
        if not model:
            raise SommBadRequest(f"{self.name}: no model configured or requested")
        t0 = time.monotonic()
        while True:
            payload = self._build_payload(request, model)
            payload["stream"] = True
            if self.stream_include_usage:
                payload["stream_options"] = {"include_usage": True}
            try:
                with shared_client(self).stream(
                    "POST",
                    self._chat_url(),
                    headers=self._headers(),
                    json=payload,
                    timeout=request_timeout(request.timeout or self.timeout),
                ) as resp:
                    if resp.status_code != 200:
                        try:
                            text = resp.read().decode("utf-8", errors="replace")[:200]
                        except Exception:
                            text = ""
                        # Keep the headers: a 429 mid-stream carries Retry-After too.
                        fake = httpx.Response(resp.status_code, headers=resp.headers, text=text)
                        try:
                            self._classify_status(fake, model)
                        except SommBadRequest as exc:
                            if self.stream_include_usage and "stream_options" in str(exc).lower():
                                self.stream_include_usage = False
                                continue
                            if self._downgrade_structured_mode(request, exc):
                                continue
                            raise
                        return
                    yield from self._read_sse(resp.iter_lines(), model, payload, t0)
                    return
            except httpx.TimeoutException as e:
                raise SommTimeout(f"{self.name} stream timeout on {model}: {e}",
                                  cooldown_s=60.0) from e
            except httpx.RequestError as e:
                raise SommTransientError(
                    f"{self.name} stream network error on {model}: {e}", cooldown_s=30.0
                ) from e

    def _read_sse(self, lines, model: str, payload: dict, t0: float) -> Iterator[SommChunk]:
        """``data: {...}`` frames to chunks; the final one carries the answer."""
        import json

        content: list[str] = []
        reasoning: dict[str, list[str]] = {}
        calls: dict[int, dict] = {}
        top: dict = {}
        usage: dict = {}
        finish: str | None = None
        for raw_line in lines:
            line = raw_line.strip() if isinstance(raw_line, str) else raw_line
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                self._raise_body_error(event["error"], model)
            top.update({k: v for k, v in event.items() if k not in ("choices", "usage")})
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            finish = choice.get("finish_reason") or finish
            piece = delta.get("content") or ""
            thought = ""
            for key in ("reasoning_content", "reasoning"):
                if isinstance(delta.get(key), str) and delta[key]:
                    thought = delta[key]
                    reasoning.setdefault(key, []).append(thought)
            fragments = []
            for tc in delta.get("tool_calls") or []:
                index = tc.get("index")
                if not isinstance(index, int):
                    # No index: a fragment with an id starts a call, one
                    # without continues the last.
                    index = len(calls) if tc.get("id") else max(calls, default=0)
                fn = tc.get("function") or {}
                slot = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                slot["id"] = slot["id"] or str(tc.get("id") or "")
                slot["name"] = slot["name"] or str(fn.get("name") or "")
                slot["arguments"] += fn.get("arguments") or ""
                fragments.append(ToolCallDelta(
                    index, id=str(tc.get("id") or ""), name=str(fn.get("name") or ""),
                    arguments=fn.get("arguments") or "",
                ))
            if piece:
                content.append(piece)
            if piece or thought or fragments:
                yield SommChunk(text=piece, reasoning=thought, tool_calls=fragments)
        else:
            if finish is None:
                raise SommTransientError(
                    f"{self.name} stream on {model} ended before [DONE]", cooldown_s=15.0
                )

        message: dict = {"role": "assistant", "content": "".join(content)}
        for key, parts in reasoning.items():
            message[key] = "".join(parts)
        if calls:
            message["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for _, c in sorted(calls.items())
            ]
        raw = {**top, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
               "usage": usage}
        response = SommResponse(
            text=strip_think_block(message["content"]),
            model=model,
            tokens_in=int(usage.get("prompt_tokens", 0) or 0),
            tokens_out=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=int((time.monotonic() - t0) * 1000),
            raw=raw,
            tool_calls=_parse_openai_tool_calls(message.get("tool_calls") or []),
            stop_reason=_normalize_finish_reason(finish),
            reasoning_content=message.get("reasoning_content") or "",
            reasoning_tokens=reasoning_tokens_from_usage(usage),
            cost_usd=extract_reported_cost(raw),
            max_tokens_sent=payload.get("max_tokens", payload.get("max_completion_tokens")),
        )
        yield SommChunk(text="", done=True, model=model, response=response)

    def health(self) -> ProviderHealth:
        try:
            r = shared_client(self).get(
                self._models_url(), headers=self._auth_header(), timeout=request_timeout(5.0)
            )
            r.raise_for_status()
            return ProviderHealth(available=True, detail=f"{self.base_url} reachable")
        except Exception as e:
            return ProviderHealth(available=False, detail=str(e))

    def models(self) -> list[SommModel]:
        try:
            r = shared_client(self).get(
                self._models_url(), headers=self._auth_header(), timeout=request_timeout(10.0)
            )
            r.raise_for_status()
            data = r.json()
        except Exception:
            return [SommModel(name=self.default_model)] if self.default_model else []
        out: list[SommModel] = []
        for m in data.get("data", []):
            name = m.get("id") or m.get("model")
            if name:
                out.append(SommModel(name=name, context_window=m.get("context_length")))
        return out

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        from somm_core.parse import estimate_prompt_tokens

        # OpenAI: ~85 for low-res image + tiles for hi-res. Use a middling
        # estimate; a precise tokenizer lives behind `somm[tokenizers]` later.
        return estimate_prompt_tokens(text, image_token_cost=700)


def _translate_response_format(response_format: dict, mode: str) -> dict | None:
    """Shape a structured-output hint for what the endpoint accepts."""
    if mode == "prompt":
        return None
    if mode == "json_object" and response_format.get("type") == "json_schema":
        return {"type": "json_object"}
    return response_format


def _translate_tool_to_openai(tool: dict) -> dict:
    """somm-neutral → OpenAI tool wrapping."""
    function: dict = {"name": tool["name"]}
    if "description" in tool:
        function["description"] = tool["description"]
    if "parameters" in tool:
        function["parameters"] = tool["parameters"]
    return {"type": "function", "function": function}


def _translate_tool_choice_to_openai(choice: str | dict) -> str | dict:
    """somm-neutral → OpenAI tool_choice."""
    if choice == "auto":
        return "auto"
    if choice == "any":
        return "required"
    if choice == "none":
        return "none"
    if isinstance(choice, dict) and choice.get("type") == "tool":
        return {"type": "function", "function": {"name": choice["name"]}}
    raise ValueError(f"unrecognized tool_choice: {choice!r}")


def _translate_messages_to_openai(messages: list[dict]) -> list[dict]:
    """somm-neutral (Anthropic-shaped) → OpenAI messages.

    Translation rules:
    - Assistant message with text + tool_use blocks → single assistant
      message with `content` (concatenated text) and `tool_calls` array.
      OpenAI accepts an empty/None content when tool_calls are present.
    - User message with tool_result blocks → one `{role:"tool", ...}`
      message per tool_result. Any non-tool_result blocks in the same
      message are emitted as a separate user message that follows
      (preserves ordering).
    """
    import json as _json

    out: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")

        if role == "assistant" and isinstance(content, list):
            text_parts: list[str] = []
            tool_calls_payload: list[dict] = []
            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    args = block.get("input") or {}
                    tool_calls_payload.append(
                        {
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": _json.dumps(args),
                            },
                        }
                    )
            assistant_msg: dict = {"role": "assistant"}
            joined = "".join(text_parts)
            # OpenAI requires either content or tool_calls; allow content=None
            # when only tool_calls are present (matches OpenAI's docs).
            assistant_msg["content"] = joined if joined else None
            if tool_calls_payload:
                assistant_msg["tool_calls"] = tool_calls_payload
            # Thinking models (DeepSeek v4) require the prior turn's
            # reasoning_content echoed back, carried as a top-level key on the
            # somm-neutral assistant message by the somm_langchain adapter.
            if msg.get("reasoning_content"):
                assistant_msg["reasoning_content"] = msg["reasoning_content"]
            if msg.get("reasoning_details"):
                assistant_msg["reasoning_details"] = msg["reasoning_details"]
            out.append(assistant_msg)
            continue

        if role == "user" and isinstance(content, list):
            # Split tool_results into separate `role:tool` messages; keep
            # any other blocks in a trailing user message.
            other_blocks: list[dict] = []
            for block in content:
                if block.get("type") == "tool_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": _stringify_tool_result(block.get("content", "")),
                        }
                    )
                else:
                    other_blocks.append(block)
            if other_blocks:
                out.append({"role": "user", "content": _translate_content_to_openai(other_blocks)})
            continue

        # Plain text content or system message — forward unchanged.
        out.append(msg)
    return out


def _translate_content_to_openai(content: str | list) -> str | list:
    """somm-neutral (Anthropic-shaped) content blocks → OpenAI content parts.

    `image_prompt()` builds `{"type": "image", "source": {...}}`; every
    OpenAI-compatible endpoint wants `{"type": "image_url", "image_url":
    {"url": ...}}` instead, and Gemini 400s on the native shape (issue #70).
    Base64 sources become data URLs; url sources pass their URL through.
    Blocks already in OpenAI shape, and plain strings, are left alone.
    """
    if not isinstance(content, list):
        return content
    out: list = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "image":
            source = block.get("source") or {}
            if source.get("type") == "base64":
                media_type = source.get("media_type") or "image/png"
                url = f"data:{media_type};base64,{source.get('data', '')}"
            elif source.get("type") == "url":
                url = source.get("url", "")
            else:
                out.append(block)
                continue
            out.append({"type": "image_url", "image_url": {"url": url}})
        else:
            out.append(block)
    return out


def _stringify_tool_result(content: str | list | dict) -> str:
    """OpenAI's tool message wants a string; somm-neutral allows blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    import json as _json

    return _json.dumps(content)


def _parse_openai_tool_calls(raw_tool_calls: list[dict]) -> list[ToolCall]:
    """OpenAI tool_calls → somm ToolCall list.

    OpenAI sends `arguments` as a JSON string; parse it. Malformed JSON
    surfaces as `arguments={}` with `arguments_raw` populated so the
    caller can repair or re-prompt rather than silently corrupt the loop.
    """
    import json as _json

    out: list[ToolCall] = []
    for entry in raw_tool_calls:
        fn = entry.get("function") or {}
        raw_args = fn.get("arguments") or ""
        try:
            args = _json.loads(raw_args) if raw_args else {}
            arguments_raw = ""
        except _json.JSONDecodeError:
            args = {}
            arguments_raw = raw_args
        out.append(
            ToolCall(
                id=str(entry.get("id", "")),
                name=str(fn.get("name", "")),
                arguments=args,
                arguments_raw=arguments_raw,
            )
        )
    return out


_OPENAI_FINISH_REASON_TO_SOMM: dict[str, str] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",  # legacy single-call form
    "length": "max_tokens",
    "content_filter": "content_filter",
}


def _normalize_finish_reason(reason: str | None) -> str:
    if not reason:
        return ""
    return _OPENAI_FINISH_REASON_TO_SOMM.get(reason, reason)


def _uses_max_completion_tokens(model: str) -> bool:
    """Newer OpenAI reasoning/chat models reject legacy `max_tokens`."""
    return model.lower().startswith(("gpt-5", "o1", "o3", "o4"))


def _resolve_prompt_cache_key(request: SommRequest, *, auto_derive: bool) -> str | None:
    """Return the OpenAI `prompt_cache_key` to send, if any.

    An explicit ``request.prompt_cache_key`` is always honored. Otherwise,
    when ``auto_derive`` is True (OpenAI / ChatGPT) and a workload is known,
    derive a stable short key ``somm:<workload>:<sha256(system)[:12]>`` so
    requests sharing a workload and system prompt route to the same cache
    shard.
    """
    if request.prompt_cache_key:
        return request.prompt_cache_key
    if not auto_derive:
        return None
    workload = request.workload or (request.metadata or {}).get("somm_workload")
    if not workload:
        return None
    digest = hashlib.sha256((request.system or "").encode("utf-8")).hexdigest()[:12]
    return f"somm:{workload}:{digest}"
