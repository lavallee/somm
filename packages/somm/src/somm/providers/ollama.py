"""Ollama provider — local first-party adapter.

Native ``/api/chat`` (generate, streaming, tools, structured ``format``) and
``/api/embeddings``. ``<think>`` block stripping applies before returning
``.text``; tokens_out counts only non-think content.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator

import httpx
from somm_core.parse import strip_think_block

from somm.errors import (
    SommBadRequest,
    SommInputTooLong,
    SommTimeout,
    SommTransientError,
    classify_http_status,
)
from somm.providers._http import (
    SharedClient,
    close_shared_client,
    request_timeout,
    shared_client,
)
from somm.providers._openai_compat import (
    _translate_messages_to_openai,
    _translate_tool_to_openai,
)
from somm.providers.base import (
    ProviderHealth,
    SommChunk,
    SommEmbedRequest,
    SommEmbedResponse,
    SommModel,
    SommRequest,
    SommResponse,
    ToolCall,
    ToolCallDelta,
)


def _observed_keep_alive(payload: dict) -> str | None:
    value = payload.get("keep_alive")
    if isinstance(value, str) and len(value) <= 32 and re.fullmatch(
        r"[+-]?(?:\d+|(?:\d+(?:\.\d+)?(?:ns|us|µs|μs|ms|s|m|h))+)", value
    ):
        return value
    return None


class OllamaProvider:
    name = "ollama"

    DEFAULT_EMBED_MODEL = "nomic-embed-text"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "qwen3:8b",
        default_embed_model: str = DEFAULT_EMBED_MODEL,
        timeout: float = 120.0,
        enable_think: bool = False,
        keep_alive: str = "30m",
        keep_alive_by_model: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.default_embed_model = default_embed_model
        self.timeout = timeout
        # When True, sets `"think": true` on the ollama request. Ollama 0.5+
        # uses this to opt reasoning-capable models (qwen3, deepseek-r1, etc.)
        # into their native thinking mode. Post-hoc <think> stripping still
        # runs regardless.
        self.enable_think = enable_think
        # Pinned resident window for the model. Ollama's default (~5 min)
        # evicts weights from GPU between sparse calls, paying the model-
        # load cost on the next request. For workload chains that
        # interleave many small calls (classifier+synthesis+evaluator) this
        # shows up as slow outliers — a single call in the middle takes
        # 10x its median because the model just got loaded back into VRAM.
        # Use "0" to opt out, or e.g. "1h" for long-running batches.
        self.keep_alive = keep_alive
        self.keep_alive_by_model = dict(keep_alive_by_model or {})
        self._http = SharedClient()

    def _apply_keep_alive(self, payload: dict, model: str) -> None:
        window = self.keep_alive_by_model.get(model, self.keep_alive)
        if window:
            payload["keep_alive"] = window

    def _client(self) -> httpx.Client:
        """The HTTP client every request goes through.

        Kept as a method because callers wrap or replace it: to fake HTTP in
        a test, or to adjust a request on its way out. It returns the
        provider's one reusable client.
        """
        return shared_client(self)

    def close(self) -> None:
        """Close the pooled HTTP connections; the next call opens new ones."""
        close_shared_client(self)

    def _post(
        self, client: httpx.Client, path: str, payload: dict, model: str,
        timeout: float | None = None,
    ) -> dict:
        """POST and classify. A local daemon fails in a few ways — not running
        (connection refused), model not pulled (404), out of memory (500) — and
        each used to escape as a raw httpx exception the router could not
        classify. They are somm errors like any other provider's."""
        try:
            resp = client.post(
                f"{self.base_url}{path}", json=payload,
                timeout=request_timeout(timeout or self.timeout),
            )
        except httpx.TimeoutException as e:
            raise SommTimeout(f"ollama timeout on {model}: {e}", cooldown_s=60.0, model=model) from e
        except httpx.RequestError as e:
            raise SommTransientError(
                f"ollama unreachable at {self.base_url}: {e}", cooldown_s=30.0, model=model
            ) from e
        if not (200 <= resp.status_code < 300):
            if path == "/api/embeddings" and resp.status_code in (400, 500):
                # The legacy endpoint maps this caller error to HTTP 500.
                # Keep the provider-specific text check here, before generic
                # HTTP classification, so callers can handle the typed result.
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                if isinstance(body, dict) and body.get("error") == "the input length exceeds the context length":
                    error = SommInputTooLong(f"ollama input exceeds the context length on {model}")
                    error.status_code = resp.status_code
                    raise error
            hint = None
            if resp.status_code == 404:
                hint = (
                    f"ollama model {model!r} unavailable (404). Run ollama pull {model}, "
                    "or use ollama list and set SOMM_OLLAMA_MODEL / [tool.somm].ollama_model "
                    "to an installed model (or pass --model)."
                )
            classify_http_status(
                resp.status_code, resp.text, provider=self.name, model=model,
                headers=getattr(resp, "headers", None), detail=hint,
            )
        return resp.json()

    def generate(self, request: SommRequest) -> SommResponse:
        model = request.model or self.default_model

        # Ollama has no tool_choice knob (as of 0.20.x — it always lets the
        # model decide). Raise rather than silently drop a forced-tool
        # request, matching the spec's no-silent-drop rule
        # (docs/tool-calling.md): the router then falls through to a
        # provider that can honor it.
        if request.tool_choice is not None:
            raise SommBadRequest(
                "ollama does not support tool_choice; omit it or route to a "
                "provider that does (anthropic, openai-compat)"
            )

        payload: dict = {
            "model": model,
            "messages": _ollama_messages(request),
            "stream": False,
            "options": {
                "temperature": request.temperature,
                # Thinking models (gemma4, etc.) wrap reasoning in
                # <think>...</think> blocks that consume budget before
                # the actual response. 3x headroom with a 1024 floor
                # prevents empty responses after think-block stripping.
                "num_predict": (
                    request.max_tokens
                    if request.exact_max_tokens
                    else max(request.max_tokens * 3, 1024)
                ),
            },
        }
        if self.enable_think:
            payload["think"] = True
        self._apply_keep_alive(payload, model)
        if request.tools:
            # Ollama 0.4+ accepts OpenAI-shaped tool declarations on
            # /api/chat. The box runs 0.20.x, well past that floor.
            payload["tools"] = [_translate_tool_to_openai(t) for t in request.tools]
        if request.response_format is not None:
            ollama_format = _ollama_response_format(request.response_format)
            if ollama_format is not None:
                payload["format"] = ollama_format

        t0 = time.monotonic()
        # The per-call timeout is passed only when set, so a _post override
        # with the older four-argument signature keeps working.
        per_call = {"timeout": request.timeout} if request.timeout else {}
        data = self._post(self._client(), "/api/chat", payload, model, **per_call)
        latency_ms = int((time.monotonic() - t0) * 1000)

        message = data.get("message") or {}
        raw_text = message.get("content") or ""
        clean_text = strip_think_block(raw_text)

        tool_calls = _parse_ollama_tool_calls(message.get("tool_calls") or [])
        stop_reason = _normalize_ollama_done_reason(
            data.get("done_reason"), has_tool_calls=bool(tool_calls)
        )

        # Ollama returns prompt_eval_count (tokens_in) + eval_count (tokens_out).
        tokens_in = int(data.get("prompt_eval_count", 0))
        tokens_out = int(data.get("eval_count", 0))

        return SommResponse(
            text=clean_text,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            raw=data,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            max_tokens_sent=payload["options"]["num_predict"],
            ollama_keep_alive_requested=_observed_keep_alive(payload),
        )

    def stream(self, request: SommRequest) -> Iterator[SommChunk]:
        """Native ollama streaming over ``/api/chat`` (JSON lines).

        Sends what :meth:`generate` sends — ``messages``, tools, ``format``,
        images — and yields text, thinking and tool-call deltas; the line
        with ``done: true`` becomes the final chunk, carrying the answer with
        ollama's own token counts. A stream that ends without it was cut off
        and raises. ``<think>`` stripping is the library's concern.
        """

        model = request.model or self.default_model
        if request.tool_choice is not None:
            raise SommBadRequest(
                "ollama does not support tool_choice; omit it or route to a "
                "provider that does (anthropic, openai-compat)"
            )
        payload: dict = {
            "model": model,
            "messages": _ollama_messages(request),
            "stream": True,
            "options": {
                "temperature": request.temperature,
                "num_predict": (
                    request.max_tokens
                    if request.exact_max_tokens
                    else max(request.max_tokens * 3, 1024)
                ),
            },
        }
        if self.enable_think:
            payload["think"] = True
        self._apply_keep_alive(payload, model)
        if request.tools:
            payload["tools"] = [_translate_tool_to_openai(t) for t in request.tools]
        if request.response_format is not None:
            ollama_format = _ollama_response_format(request.response_format)
            if ollama_format is not None:
                payload["format"] = ollama_format

        t0 = time.monotonic()
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        try:
            with self._client().stream(
                "POST", f"{self.base_url}/api/chat", json=payload,
                timeout=request_timeout(request.timeout or self.timeout),
            ) as resp:
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    classify_http_status(
                        resp.status_code, body, provider=self.name, model=model,
                        headers=resp.headers,
                        detail=(f"ollama model {model!r} unavailable (404). Run ollama pull {model}."
                                if resp.status_code == 404 else None),
                    )
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    message = data.get("message") or {}
                    text = message.get("content") or ""
                    thinking = message.get("thinking") or ""
                    calls = message.get("tool_calls") or []
                    fragments = [
                        ToolCallDelta(
                            len(tool_calls) + i,
                            id=str(c.get("id", "")),
                            name=str((c.get("function") or {}).get("name", "")),
                            arguments=json.dumps((c.get("function") or {}).get("arguments") or {}),
                        )
                        for i, c in enumerate(calls)
                    ]
                    tool_calls.extend(calls)
                    text_parts.append(text)
                    if text or thinking or fragments:
                        yield SommChunk(text=text, reasoning=thinking, tool_calls=fragments)
                    if data.get("done"):
                        parsed = _parse_ollama_tool_calls(tool_calls)
                        yield SommChunk(text="", done=True, model=model, response=SommResponse(
                            text=strip_think_block("".join(text_parts)),
                            model=model,
                            tokens_in=int(data.get("prompt_eval_count", 0) or 0),
                            tokens_out=int(data.get("eval_count", 0) or 0),
                            latency_ms=int((time.monotonic() - t0) * 1000),
                            raw=data,
                            tool_calls=parsed,
                            stop_reason=_normalize_ollama_done_reason(
                                data.get("done_reason"), has_tool_calls=bool(parsed)
                            ),
                            max_tokens_sent=payload["options"]["num_predict"],
                            ollama_keep_alive_requested=_observed_keep_alive(payload),
                        ))
                        return
        except httpx.TimeoutException as e:
            raise SommTimeout(f"ollama stream timeout on {model}: {e}", cooldown_s=60.0,
                              model=model) from e
        except httpx.RequestError as e:
            raise SommTransientError(
                f"ollama unreachable at {self.base_url}: {e}", cooldown_s=30.0, model=model
            ) from e
        raise SommTransientError(f"ollama stream on {model} ended before done", cooldown_s=15.0,
                                 model=model)

    def embed(self, request: SommEmbedRequest) -> SommEmbedResponse:
        """POST /api/embeddings. Single-string input only — batch is the
        caller's concern (loop with caching)."""
        model = request.model or self.default_embed_model
        payload = {"model": model, "prompt": request.text}
        self._apply_keep_alive(payload, model)

        t0 = time.monotonic()
        data = self._post(
            self._client(), "/api/embeddings", payload, model, timeout=request.timeout_s,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        embedding = data.get("embedding") or []
        if not isinstance(embedding, list) or not embedding:
            # Caller surfaces as Outcome.UPSTREAM_ERROR; SommLLM.embed handles.
            raise ValueError(f"ollama returned no embedding: {str(data)[:200]}")
        # Approximate input tokens — ollama's embed endpoint doesn't report
        # them, but we want a non-zero signal in calls.tokens_in.
        from somm_core.parse import estimate_prompt_tokens

        tokens_in = estimate_prompt_tokens(request.text, image_token_cost=0)
        return SommEmbedResponse(
            embedding=embedding,
            model=model,
            tokens_in=tokens_in,
            latency_ms=latency_ms,
            raw=data,
        )

    def health(self) -> ProviderHealth:
        try:
            r = self._client().get(f"{self.base_url}/api/tags", timeout=request_timeout(2.0))
            r.raise_for_status()
            return ProviderHealth(available=True, detail=f"{self.base_url} ok")
        except Exception as e:
            return ProviderHealth(available=False, detail=str(e))

    def models(self) -> list[SommModel]:
        try:
            r = self._client().get(f"{self.base_url}/api/tags", timeout=request_timeout(5.0))
            r.raise_for_status()
            data = r.json()
        except Exception:
            return []
        out: list[SommModel] = []
        for m in data.get("models", []):
            name = m.get("name") or m.get("model")
            if name:
                out.append(SommModel(name=name))
        return out

    def estimate_tokens(self, text: str | list[dict], model: str) -> int:
        # 4-char-per-token approximation. Real tokenizers live behind
        # `somm[tokenizers]`. Vision models (llava, etc.) get a rough
        # per-image addend — good enough for latency/cost tracking.
        from somm_core.parse import estimate_prompt_tokens

        return estimate_prompt_tokens(text, image_token_cost=1000)


def _ollama_response_format(response_format: dict) -> dict | str | None:
    if response_format.get("type") == "json_object":
        return "json"
    if response_format.get("type") != "json_schema":
        return None
    schema = response_format.get("json_schema", {}).get("schema")
    return schema if isinstance(schema, dict) else None


def _parse_ollama_tool_calls(raw_tool_calls: list[dict]) -> list[ToolCall]:
    """Ollama tool_calls → somm ToolCall list.

    Unlike OpenAI (which sends `arguments` as a JSON string), Ollama returns
    `function.arguments` already parsed as a dict — so no json.loads and no
    `arguments_raw` repair path. Ollama also doesn't assign tool-call ids, so
    `id` is usually empty; the tool-use loop correlates by name/order.
    """
    out: list[ToolCall] = []
    for entry in raw_tool_calls:
        fn = entry.get("function") or {}
        args = fn.get("arguments")
        out.append(
            ToolCall(
                id=str(entry.get("id", "")),
                name=str(fn.get("name", "")),
                arguments=args if isinstance(args, dict) else {},
            )
        )
    return out


_OLLAMA_DONE_REASON_TO_SOMM: dict[str, str] = {
    "stop": "end_turn",
    "length": "max_tokens",
}


def _normalize_ollama_done_reason(reason: str | None, *, has_tool_calls: bool) -> str:
    """Ollama `done_reason` → somm-neutral stop_reason.

    Ollama reports `done_reason="stop"` even when the turn is a tool call, so
    presence of tool_calls is the authoritative signal for `tool_use`.
    """
    if has_tool_calls:
        return "tool_use"
    if not reason:
        return ""
    return _OLLAMA_DONE_REASON_TO_SOMM.get(reason, reason)


def _ollama_messages(request: SommRequest) -> list[dict]:
    history = request.messages if request.messages is not None else [{"role": "user", "content": request.prompt}]
    result = [{"role": "system", "content": request.system}] if request.system else []
    names = {}
    for message in _translate_messages_to_openai(history):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError as exc:
                        raise SommBadRequest("Ollama tool arguments must be a JSON object") from exc
                if not isinstance(arguments, dict):
                    raise SommBadRequest("Ollama tool arguments must be a JSON object")
                calls.append({**call, "function": {**function, "arguments": arguments}})
                if call.get("id"):
                    names[call["id"]] = function["name"]
            message = {**message, "tool_calls": calls}
        elif message.get("role") == "tool" and message.get("tool_call_id") in names:
            message = {**message, "tool_name": names[message["tool_call_id"]]}
        result.append(_to_ollama_message(message))
    return result


def _to_ollama_message(msg: dict) -> dict:
    """Content blocks → Ollama's `content` string plus `images` list.

    /api/chat takes text in `content` and base64 images (no data-URL prefix)
    in a sibling `images` array; it rejects a list of content parts. Accepts
    both somm's neutral image block and the OpenAI `image_url` shape. Ollama
    cannot fetch a remote image, so a URL source is a bad request the router
    can route past rather than a silent drop.
    """
    content = msg.get("content")
    if not isinstance(content, list):
        return msg
    texts: list[str] = []
    images: list[str] = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            texts.append(block.get("text", ""))
        elif btype == "image":
            source = block.get("source") or {}
            if source.get("type") != "base64":
                raise SommBadRequest("ollama needs inline image bytes, not an image URL")
            images.append(source.get("data", ""))
        elif btype == "image_url":
            image_url = block.get("image_url")
            url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url or "")
            if not (url.startswith("data:") and ";base64," in url):
                raise SommBadRequest("ollama needs inline image bytes, not an image URL")
            images.append(url.split(";base64,", 1)[1])
    out = {k: v for k, v in msg.items() if k != "content"}
    out["content"] = "\n".join(t for t in texts if t)
    if images:
        out["images"] = [*msg.get("images", []), *images]
    return out
