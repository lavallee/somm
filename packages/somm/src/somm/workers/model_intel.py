"""Model-intel worker — scrapes models.dev and OpenRouter, probes ollama.

Sources:
  - OpenRouter /api/v1/models — authoritative pricing + context windows.
    Public endpoint (no API key required for listing).
  - ollama /api/tags — locally-installed models; price=0.
  - models.dev — first-party provider prices, including cache rates.

The offline floor is the wheel's bundled snapshot, synced by
`somm_core.pricing.sync_bundled_pricing`; this worker only layers live
sources on top of it.

Writes to `model_intel` via `somm_core.pricing.write_intel`. Failures on
any source don't poison the cache — last-good entries remain valid.

Run manually: `somm-serve admin refresh-intel`
Or automatically via the service's scheduler loop (D3d).
"""

from __future__ import annotations

import logging
from time import monotonic
from typing import TYPE_CHECKING

import httpx
from somm_core.pricing import write_intel

if TYPE_CHECKING:
    from somm_core.repository import Repository


_log = logging.getLogger("somm.workers.model_intel")


# models.dev provider id → somm provider name. OpenRouter rows come from
# OpenRouter's own catalog (fresher, and the route ids match exactly), and
# ollama-cloud ids do not match local tags, so neither is taken from here.
MODELS_DEV_PROVIDERS: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "deepseek": "deepseek",
    "minimax": "minimax",
    "google": "gemini",
    "perplexity": "perplexity",
}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class ModelIntelWorker:
    """Refreshes the `model_intel` table from models.dev + OpenRouter + ollama."""

    name = "model_intel"

    def __init__(
        self,
        repo: Repository,
        openrouter_url: str = "https://openrouter.ai/api/v1/models",
        ollama_url: str = "http://localhost:11434",
        timeout: float = 10.0,
        models_dev_url: str = "https://models.dev/api.json",
    ) -> None:
        self.repo = repo
        self.openrouter_url = openrouter_url
        self.models_dev_url = models_dev_url
        self.ollama_url = ollama_url.rstrip("/")
        self.timeout = timeout

    def run_once(self) -> dict:
        """Refresh intel from all sources. Returns a summary dict."""
        summary = {
            "openrouter": 0,
            "ollama": 0,
            "models_dev": 0,
            "errors": [],
        }
        for fn, key in (
            (self._refresh_models_dev, "models_dev"),
            (self._refresh_openrouter, "openrouter"),
            (self.refresh_ollama, "ollama"),
        ):
            try:
                summary[key] = fn()
            except Exception as e:
                _log.warning("model_intel %s failed: %s", key, e)
                summary["errors"].append(f"{key}: {e}")
        # Fresh routes get their canonical identities in the same pass, so the
        # sommelier never ranks `claude-opus-5[1m]` and `claude-opus-5` as
        # two models.
        try:
            from somm_core.aliases import seed_model_aliases

            summary["aliases"] = seed_model_aliases(self.repo)
        except Exception as e:  # noqa: BLE001
            _log.warning("model_intel alias seeding failed: %s", e)
            summary["errors"].append(f"aliases: {e}")
        return summary

    # ------------------------------------------------------------------

    def _refresh_models_dev(self) -> int:
        """models.dev — MIT-licensed catalog with cache/reasoning prices, modalities,
        reasoning dials, structured-output and tool flags, release dates, and a
        canonical id per route. It covers the first-party providers somm routes
        to, which OpenRouter's catalog (its own marketplace) does not."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(self.models_dev_url)
                r.raise_for_status()
                data = r.json()
        except Exception as e:
            raise RuntimeError(f"models.dev fetch failed: {e}") from e
        if not isinstance(data, dict):
            raise RuntimeError("models.dev: unexpected payload shape")

        n = 0
        for source_provider, somm_provider in MODELS_DEV_PROVIDERS.items():
            entry = data.get(source_provider)
            models = entry.get("models") if isinstance(entry, dict) else None
            if not isinstance(models, dict):
                continue
            for model_id, m in models.items():
                if not isinstance(m, dict) or not model_id:
                    continue
                cost = m.get("cost") if isinstance(m.get("cost"), dict) else {}
                limit = m.get("limit") if isinstance(m.get("limit"), dict) else {}
                caps = {
                    "models_dev": {
                        "canonical_model_id": m.get("canonical_model_id"),
                        "family": m.get("family"),
                        "cost": cost,
                        "modalities": m.get("modalities"),
                        "reasoning": m.get("reasoning"),
                        "reasoning_options": m.get("reasoning_options"),
                        "structured_output": m.get("structured_output"),
                        "tool_call": m.get("tool_call"),
                        "attachment": m.get("attachment"),
                        "open_weights": m.get("open_weights"),
                        "release_date": m.get("release_date"),
                        "last_updated": m.get("last_updated"),
                        "status": m.get("status"),
                        "knowledge": m.get("knowledge"),
                        "limit": limit,
                    }
                }
                write_intel(
                    self.repo,
                    provider=somm_provider,
                    model=str(model_id),
                    price_in_per_1m=_number(cost.get("input")),
                    price_out_per_1m=_number(cost.get("output")),
                    context_window=int(limit["context"]) if isinstance(limit.get("context"), int) else None,
                    capabilities=caps,
                    source="models_dev",
                    cache_read_per_1m=_number(cost.get("cache_read")),
                    cache_write_per_1m=_number(cost.get("cache_write")),
                )
                n += 1
        return n

    def _refresh_openrouter(self) -> int:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(self.openrouter_url)
                r.raise_for_status()
                data = r.json()
        except Exception as e:
            raise RuntimeError(f"openrouter fetch failed: {e}") from e

        n = 0
        for m in data.get("data", []):
            model_id = m.get("id")
            if not model_id:
                continue
            pricing = m.get("pricing") or {}
            # OpenRouter gives prices as string dollars-per-token; convert to
            # per-1M. Unknown-pricing sentinels ("-1" on meta-models) parse to
            # None and propagate through as NULL so downstream comparisons
            # don't treat them as cheap.
            _in = _parse_price_per_token(pricing.get("prompt"))
            _out = _parse_price_per_token(pricing.get("completion"))
            price_in = _in * 1_000_000 if _in is not None else None
            price_out = _out * 1_000_000 if _out is not None else None
            ctx = m.get("context_length")
            caps = {
                "top_provider": m.get("top_provider"),
                "architecture": m.get("architecture"),
                "modality": m.get("modality"),
            }
            write_intel(
                self.repo,
                provider="openrouter",
                model=model_id,
                price_in_per_1m=price_in,
                price_out_per_1m=price_out,
                context_window=ctx,
                capabilities=caps,
                source="openrouter",
            )
            n += 1
        return n

    def refresh_ollama(self) -> int:
        """Refresh local metadata without pulling or running any models."""
        with httpx.Client(timeout=self.timeout) as client:
            response = client.get(f"{self.ollama_url}/api/tags")
            response.raise_for_status()
            models = response.json()["models"]
            if not isinstance(models, list):
                raise ValueError("ollama models must be a list")
            # Keep enrichment bounded independently of the installed catalog size.
            deadline = monotonic() + self.timeout
            count = 0
            for item in models:
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or item.get("model")
                if not isinstance(name, str) or not name.strip() or _remote_ollama_model(name, item):
                    continue
                details = item.get("details") or {}
                if not isinstance(details, dict):
                    details = {}
                capabilities = {
                    "size": item.get("size"),
                    "family": details.get("family"),
                    "format": details.get("format"),
                    "parameter_size": details.get("parameter_size"),
                }
                remaining = deadline - monotonic()
                metadata = _ollama_model_metadata(client, self.ollama_url, name, remaining)
                if _remote_ollama_model(name, metadata):
                    continue
                native_caps = metadata.get("capabilities")
                if isinstance(native_caps, list) and native_caps and all(
                    isinstance(value, str) for value in native_caps
                ):
                    capabilities.update({
                        "text": "completion" in native_caps,
                        "embedding": "embedding" in native_caps,
                        "vision": "vision" in native_caps,
                        "tools": "tools" in native_caps,
                        "thinking": "thinking" in native_caps,
                    })
                context_window = None
                model_info = metadata.get("model_info")
                if isinstance(model_info, dict):
                    architecture = model_info.get("general.architecture")
                    length = model_info.get(f"{architecture}.context_length")
                    if type(length) is int and length > 0:
                        context_window = length
                write_intel(
                    self.repo,
                    provider="ollama",
                    model=name,
                    price_in_per_1m=0.0,
                    price_out_per_1m=0.0,
                    context_window=context_window,
                    capabilities=capabilities,
                    source="ollama-local",
                )
                count += 1
        return count


def _remote_ollama_model(name: str, metadata: dict) -> bool:
    return bool(
        name.lower().endswith((":cloud", "-cloud"))
        or metadata.get("remote_model")
        or metadata.get("remote_host")
    )


def _ollama_model_metadata(
    client: httpx.Client, base_url: str, model: str, remaining: float,
) -> dict:
    if remaining <= 0:
        return {}
    try:
        response = client.post(f"{base_url}/api/show", json={"model": model}, timeout=min(remaining, 1.0))
        response.raise_for_status()
        metadata = response.json()
    except (httpx.HTTPError, ValueError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _parse_price_per_token(raw) -> float | None:
    """OpenRouter gives prices as strings like '0.0000006'. Returns USD per
    token, or None when the price is unknown / sentinel.

    OpenRouter uses "-1" as a sentinel for variable or dynamic pricing (e.g.,
    `openrouter/auto`, `openrouter/bodybuilder` — router meta-models whose
    effective price depends on which backend is chosen at inference time).
    Treat those as unknown rather than literal negative prices — otherwise
    downstream "cheaper than X" logic will pick them as ultra-cheap.
    """
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if v < 0:
        return None
    return v
