"""Shadow-eval worker — re-runs sampled production calls through a gold model
to build a real-world quality signal.

Design:
- OFF by default. Per-workload opt-in via `repo.set_shadow_config(...)`.
- privacy_class=private workloads are BANNED from shadow-eval — the gate is
  enforced by the `shadow_candidates` view (schema v2) AND defense-in-depth
  here in Python (counted in ``private_skipped``).
- Data boundary: the gold route, and every judge route, must be admissible
  for the graded workload's boundary (somm_core.boundary). A workload whose
  gold route is outside it is skipped (``boundary_skipped``); an
  inadmissible judge is refused and recorded in the receipt, never called.
- Budget ceiling: per-workload `budget_usd_daily`. Worker sums the cost_usd
  of today's eval_results rows and stops sampling that workload when it
  hits the cap.
- Graders (v0.3b): structural (JSON field overlap) + text similarity
  (word-bigram Jaccard). Judge model is opt-in + deferred to v0.3b+1.
- Crash-safe: a sample is claimed by one atomic insert of a 'pending'
  eval_results row; placeholders older than the lease window are swept at
  the start of each run so a dead worker's samples resurface.
- Failure is missing evidence, never a score: an unparseable judge reply has
  no judge score and is counted; a gold route that is not configured, is
  outside the boundary, or keeps failing leaves its samples ungraded and is
  reported in ``shadow_broken``.

Shadow config shape (stored as JSON on workloads.shadow_config_json):

    {
        "gold_provider": "openrouter",
        "gold_model":    "google/gemma-3-27b-it:free",
        "sample_rate":   0.02,
        "budget_usd_daily": 2.0,
        "max_grades_per_run": 20
    }
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

from somm_core.cost import UNKNOWN_COST_SOURCE
from somm_core.cost import computed_cost_kind as _cost_kind
from somm_core.cost import pricing_version as _pricing_version
from somm_core.graders import (
    build_binary_judge_prompt,
    grade_response_pair,
    normalize_binary_criteria,
    parse_binary_judge_response,
)
from somm_core.models import Call, Outcome
from somm_core.parse import extract_cache_tokens, stable_hash
from somm_core.pricing import cost_for_call, free_route, known_prices
from somm_core.repository import Repository

if TYPE_CHECKING:
    from somm.providers.base import SommProvider

_log = logging.getLogger("somm.workers.shadow_eval")

GOLD_FAILURE_LIMIT = 3
"""Consecutive failed gold attempts after which a workload's shadow config is
reported broken and not retried until ``GOLD_COOLDOWN`` has passed."""
GOLD_COOLDOWN = timedelta(hours=24)


@dataclass(slots=True)
class ShadowConfig:
    gold_provider: str
    gold_model: str
    sample_rate: float = 0.02
    budget_usd_daily: float = 1.0
    max_grades_per_run: int = 20
    judge: dict | None = None  # {"provider": ..., "model": ...} — v0.3b+1

    @classmethod
    def from_dict(cls, data: dict) -> ShadowConfig:
        return cls(
            gold_provider=data["gold_provider"],
            gold_model=data["gold_model"],
            sample_rate=float(data.get("sample_rate", 0.02)),
            budget_usd_daily=float(data.get("budget_usd_daily", 1.0)),
            max_grades_per_run=int(data.get("max_grades_per_run", 20)),
            judge=data.get("judge"),
        )


@dataclass(slots=True)
class EvalOutcome:
    call_id: str
    structural_score: float | None
    text_similarity_score: float | None
    judge_score: float | None
    gold_response_hash: str | None
    judge_reason: dict | None = None
    notes: list[str] = field(default_factory=list)


class ShadowEvalWorker:
    """Sampled shadow-eval grader. Writes eval_results rows."""

    name = "shadow_eval"

    def __init__(
        self,
        repo: Repository,
        providers: list[SommProvider],
        lease_window_s: int = 600,
    ) -> None:
        self.repo = repo
        self.providers = {p.name: p for p in providers}
        self.lease_window_s = lease_window_s

    def run_once(self) -> dict:
        """Grade a batch of un-graded sampled calls. Returns a summary dict.

        ``shadow_broken`` maps a workload name to why its gold route cannot
        grade (not configured, outside the data boundary, or failing
        ``GOLD_FAILURE_LIMIT`` times in a row); its samples stay ungraded
        and eligible. ``warnings`` holds lines the loop prints as-is."""
        summary: dict = {
            "workloads_considered": 0,
            "calls_graded": 0,
            "budget_skipped": 0,
            "private_skipped": 0,
            "boundary_skipped": 0,
            "judge_attempts": 0,
            "judge_unusable": 0,
            "shadow_broken": {},
            "warnings": [],
            "errors": [],
        }

        swept = self._sweep_stale_leases()
        if swept:
            _log.info("shadow: swept %d stale grading lease(s)", swept)

        candidates = self._fetch_candidates()
        by_workload: dict[str, list[dict]] = {}
        for c in candidates:
            by_workload.setdefault(c["workload_id"], []).append(c)

        for workload_id, calls in by_workload.items():
            summary["workloads_considered"] += 1
            name = calls[0].get("workload_name") or workload_id[:10]
            try:
                cfg_raw = self.repo.get_shadow_config(workload_id)
                if not cfg_raw:
                    continue
                cfg = ShadowConfig.from_dict(cfg_raw)

                # Privacy defense-in-depth: the view already filters private
                # workloads; check again here so either defense alone holds.
                if any(
                    str(c.get("privacy_class") or "").lower() == "private" for c in calls
                ) or self._workload_is_private(workload_id):
                    summary["private_skipped"] += len(calls)
                    continue
                boundary = self._boundary_for(calls[0])
                if not boundary.is_default and not self._admits(
                    boundary, cfg.gold_provider, cfg.gold_model
                ):
                    summary["boundary_skipped"] += len(calls)
                    summary["shadow_broken"][name] = (
                        f"gold route {cfg.gold_provider}/{cfg.gold_model} is outside "
                        f"data boundary {boundary.tier.value}"
                    )
                    continue
                if cfg.gold_provider not in self.providers:
                    summary["shadow_broken"][name] = (
                        f"gold_provider {cfg.gold_provider!r} not configured"
                    )
                    continue
                broken = self._gold_streak(workload_id, cfg)
                if broken is not None:
                    summary["shadow_broken"][name] = broken
                    continue
                self._boundary = boundary

                # Budget check
                spent = self._shadow_spent_today(workload_id)
                remaining = cfg.budget_usd_daily - spent
                if remaining <= 0:
                    summary["budget_skipped"] += len(calls)
                    _log.info("shadow: workload %s over budget ($%.4f)", workload_id, spent)
                    continue

                # Candidates already passed the capture-time sample gate
                # (rate applied once, in the library) — here we only cap
                # the per-run batch, deterministically ordered.
                attempts = unusable = 0
                sampled = _deterministic_sample(calls, 1.0, cfg.max_grades_per_run)
                for call_row in sampled:
                    eval_result_id = self._claim_lease(call_row["call_id"])
                    if eval_result_id is None:
                        continue
                    try:
                        outcome = self._grade_call(call_row, cfg, eval_result_id)
                    except Exception as e:
                        # The gold route failed: the sample goes back to the
                        # pool and this workload waits for the next run, so a
                        # dead route costs one attempt per run, not one per
                        # sample. The streak decides when it counts as broken.
                        _log.warning("shadow: grade failed for %s: %s", call_row["call_id"], e)
                        summary["errors"].append(f"{name}: {e}")
                        self._release_lease(call_row["call_id"])
                        broken = self._gold_streak(workload_id, cfg)
                        if broken is not None:
                            summary["shadow_broken"][name] = broken
                        break
                    self._write_result(call_row, cfg, outcome, eval_result_id)
                    summary["calls_graded"] += 1
                    tried, failed = _judge_tally(outcome.judge_reason)
                    attempts += tried
                    unusable += failed
                    spent = self._shadow_spent_today(workload_id)
                    if spent >= cfg.budget_usd_daily:
                        break
                summary["judge_attempts"] += attempts
                summary["judge_unusable"] += unusable
                if attempts and unusable * 2 > attempts:
                    summary["warnings"].append(
                        f"{name}: {unusable} of {attempts} judge replies could not be "
                        "used (unparseable, failed or refused); those samples have no "
                        "judge score, which is missing evidence, not low quality"
                    )
            except Exception as e:
                _log.warning("shadow: workload %s failed: %s", workload_id, e)
                summary["errors"].append(f"{workload_id}: {e}")

        for name, why in summary["shadow_broken"].items():
            summary["warnings"].append(f"{name}: shadow config broken: {why}")
        return summary

    def _gold_streak(self, workload_id: str, cfg: ShadowConfig) -> str | None:
        """Why this workload's gold route counts as broken, or None.

        Read from the ledger, not kept in memory: the gold attempts are
        already ``shadow_gold`` call rows. ``GOLD_FAILURE_LIMIT`` failures in
        a row with no success between them is broken; it is probed again
        once the latest failure is ``GOLD_COOLDOWN`` old, and one success
        ends the streak."""
        with self.repo._open() as conn:
            rows = conn.execute(
                "SELECT outcome, ts, error_detail FROM calls "
                "WHERE workload_id = ? AND observation_role = 'shadow_gold' "
                "AND provider = ? AND (outcome = 'ok' OR model = ?) "
                "ORDER BY ts DESC LIMIT ?",
                (workload_id, cfg.gold_provider, cfg.gold_model, GOLD_FAILURE_LIMIT),
            ).fetchall()
        if len(rows) < GOLD_FAILURE_LIMIT or any(r[0] == "ok" for r in rows):
            return None
        latest = _parse_ts(rows[0][1])
        if latest is not None and datetime.now(UTC) - latest >= GOLD_COOLDOWN:
            return None
        return (
            f"gold route {cfg.gold_provider}/{cfg.gold_model} failed "
            f"{GOLD_FAILURE_LIMIT} consecutive times (last: {rows[0][2] or rows[0][0]}); "
            f"retried after {int(GOLD_COOLDOWN.total_seconds() // 3600)}h"
        )

    # ------------------------------------------------------------------
    # Privacy and data boundary

    _boundary = None

    def _workload_is_private(self, workload_id: str) -> bool:
        with self.repo._open() as conn:
            row = conn.execute(
                "SELECT privacy_class FROM workloads WHERE id = ?", (workload_id,)
            ).fetchone()
        return bool(row) and str(row[0]).lower() == "private"

    def _boundary_for(self, call_row: dict):
        from somm_core.boundary import resolve_boundary

        wl = None
        if call_row.get("workload_name"):
            wl = self.repo.workload_by_name(call_row["workload_name"], call_row["project"])
        return resolve_boundary(wl, project=call_row.get("project"))

    def _route_tier(self, provider_name: str, model: str):
        from somm_core.boundary import classify

        from somm.boundary import base_url_of

        provider = self.providers.get(provider_name)
        return classify(
            provider_name,
            model,
            base_url=base_url_of(provider) if provider is not None else None,
        )

    def _admits(self, boundary, provider_name: str, model: str) -> bool:
        from somm_core.boundary import admit

        return admit(self._route_tier(provider_name, model), boundary.tier)

    # ------------------------------------------------------------------
    # Candidate sourcing

    def _fetch_candidates(self) -> list[dict]:
        # Only calls with captured bodies are gradable: sample_rate is
        # applied ONCE, at capture time in the library (0.7.0+). Historical
        # candidates that predate body capture are simply never considered
        # rather than churned into "samples not captured" results.
        # Text calls only: a decide row's sample is graded by
        # somm.decide.grade_decisions, and a grading call (shadow_gold /
        # shadow_judge, e.g. that grader's) is never itself graded.
        with self.repo._open() as conn:
            rows = conn.execute(
                "SELECT sc.call_id, sc.ts, sc.project, sc.workload_id, sc.provider, sc.model, "
                "sc.prompt_hash, sc.response_hash, sc.workload_name, sc.privacy_class, "
                "sc.shadow_config_json FROM shadow_candidates sc "
                "JOIN calls c ON c.id = sc.call_id "
                "WHERE EXISTS (SELECT 1 FROM samples s WHERE s.call_id = sc.call_id) "
                "AND c.kind IS NULL "
                "AND COALESCE(c.observation_role, 'production') "
                "NOT IN ('shadow_gold', 'shadow_judge') "
                "ORDER BY sc.ts DESC LIMIT 500"
            ).fetchall()
        return [
            {
                "call_id": r[0],
                "ts": r[1],
                "project": r[2],
                "workload_id": r[3],
                "provider": r[4],
                "model": r[5],
                "prompt_hash": r[6],
                "response_hash": r[7],
                "workload_name": r[8],
                "privacy_class": r[9],
                "shadow_config_json": r[10],
            }
            for r in rows
        ]

    def _shadow_spent_today(self, workload_id: str) -> float:
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        with self.repo._open() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0)
                FROM calls
                WHERE workload_id = ? AND date(ts) = ?
                  AND observation_role IN ('shadow_gold', 'shadow_judge')
                  AND budget_eligible != 0
                """,
                (workload_id, today),
            ).fetchone()
        try:
            return float(row[0] or 0.0)
        except (ValueError, TypeError):
            return 0.0

    # ------------------------------------------------------------------
    # Lease + write

    def _claim_lease(self, call_id: str) -> int | None:
        """Claim a sample for grading. Returns its eval-result id when acquired.

        One statement: SQLite takes the write lock before an INSERT reads, so
        the "no eval row yet" check and the placeholder insert cannot
        interleave with another worker's. Until 0.24 this was a SELECT then
        an INSERT, and two workers could both claim a sample and both pay
        for its gold call. Stale placeholders are removed by
        ``_sweep_stale_leases`` at the start of each run, so a crashed
        worker's sample becomes claimable again there, not here."""
        with self.repo._open() as conn:
            cur = conn.execute(
                "INSERT INTO eval_results (call_id, gold_model, grading_started_at) "
                "SELECT ?, 'pending', ? "
                "WHERE NOT EXISTS (SELECT 1 FROM eval_results WHERE call_id = ?)",
                (call_id, datetime.now(UTC).isoformat(), call_id),
            )
            return int(cur.lastrowid) if cur.rowcount == 1 else None

    def _release_lease(self, call_id: str) -> None:
        """Delete the lease placeholder outright.

        The shadow_candidates view excludes calls with ANY eval_results
        row, so a kept-but-released lease would permanently orphan the
        captured sample — a transient gold failure (429, timeout) must
        put the candidate back in the pool, not bury it."""
        with self.repo._open() as conn:
            conn.execute(
                "DELETE FROM eval_results WHERE call_id = ? "
                "AND gold_model = 'pending' AND structural_score IS NULL "
                "AND judge_score IS NULL",
                (call_id,),
            )

    def _sweep_stale_leases(self) -> int:
        """Self-heal leases from workers that died mid-grade: a 'pending'
        placeholder past the lease window is deleted so its candidate
        resurfaces. Returns rows swept."""
        stale_before = datetime.now(UTC) - timedelta(seconds=self.lease_window_s)
        with self.repo._open() as conn:
            cur = conn.execute(
                "DELETE FROM eval_results WHERE gold_model = 'pending' "
                "AND structural_score IS NULL AND judge_score IS NULL "
                "AND (grading_started_at IS NULL OR grading_started_at < ?)",
                (stale_before.isoformat(),),
            )
            return cur.rowcount

    def _write_result(
        self,
        call_row: dict,
        cfg: ShadowConfig,
        outcome: EvalOutcome,
        eval_result_id: int,
    ) -> None:
        # judge_reason remains a display projection. Monetary truth lives in
        # the linked shadow_gold/shadow_judge Call rows and is merely summed
        # here for compatibility with older consumers.
        with self.repo._open() as conn:
            auxiliary_cost = float(
                conn.execute(
                    "SELECT COALESCE(SUM(cost_usd), 0) FROM calls "
                    "WHERE eval_result_id = ? AND observation_role "
                    "IN ('shadow_gold', 'shadow_judge')",
                    (eval_result_id,),
                ).fetchone()[0]
                or 0.0
            )
        notes = [{"cost_usd": auxiliary_cost, "cost_projection": "linked_calls"}]
        notes.extend({"note": n} for n in outcome.notes)
        if outcome.judge_reason is not None:
            notes.append({"judge": outcome.judge_reason})
        with self.repo._open() as conn:
            conn.execute(
                """
                UPDATE eval_results SET
                    gold_model = ?,
                    gold_response_hash = ?,
                    structural_score = ?,
                    embedding_score = ?,
                    judge_score = ?,
                    judge_reason = ?,
                    grading_started_at = NULL,
                    ts = CURRENT_TIMESTAMP
                WHERE id = ? AND call_id = ?
                """,
                (
                    cfg.gold_model,
                    outcome.gold_response_hash,
                    outcome.structural_score,
                    outcome.text_similarity_score,  # embedding_score column reused
                    outcome.judge_score,
                    json.dumps(notes),
                    eval_result_id,
                    call_row["call_id"],
                ),
            )
        if eval_result_id is not None:
            score = (
                outcome.judge_score
                if outcome.judge_score is not None
                else outcome.structural_score
                if outcome.structural_score is not None
                else outcome.text_similarity_score
            )
            self.repo.record_eval_receipt(
                receipt_type="shadow_eval",
                eval_result_id=eval_result_id,
                call_id=call_row["call_id"],
                score=score,
                payload={
                    "source": "shadow_eval",
                    "call_id": call_row["call_id"],
                    "gold_provider": cfg.gold_provider,
                    "gold_model": cfg.gold_model,
                    "gold_response_hash": outcome.gold_response_hash,
                    "structural_score": outcome.structural_score,
                    "text_similarity_score": outcome.text_similarity_score,
                    "judge_score": outcome.judge_score,
                    "judge": outcome.judge_reason,
                    "notes": notes,
                },
            )

    # ------------------------------------------------------------------
    # Grading

    def _grade_call(self, call_row: dict, cfg: ShadowConfig, eval_result_id: int) -> EvalOutcome:
        from somm.providers.base import SommRequest

        # Fetch the original prompt body + response text — we stored hashes,
        # so we need prompt/response from the samples table IF it was captured.
        prompt, response = self._fetch_bodies(call_row["call_id"])
        if prompt is None or response is None:
            return EvalOutcome(
                call_id=call_row["call_id"],
                structural_score=None,
                text_similarity_score=None,
                judge_score=None,
                gold_response_hash=None,
                notes=["samples not captured — shadow needs per-workload sample opt-in"],
            )

        # run_once checks both before claiming; these guards keep the
        # method safe on its own. Raising releases the lease, so a sample is
        # never finalized with no gold answer.
        provider = self.providers.get(cfg.gold_provider)
        if provider is None:
            raise RuntimeError(f"gold_provider {cfg.gold_provider!r} not configured")
        boundary = self._boundary
        if (
            boundary is not None
            and not boundary.is_default
            and not self._admits(boundary, cfg.gold_provider, cfg.gold_model)
        ):
            raise RuntimeError(f"refused: gold route outside data boundary {boundary.tier.value}")
        gold_request = SommRequest(
            prompt=prompt,
            messages=_captured_messages(prompt),
            model=cfg.gold_model,
            **self._production_params(call_row["call_id"]),
        )
        try:
            gold = provider.generate(gold_request)
        except Exception as exc:
            self._record_auxiliary_call(
                call_row=call_row,
                eval_result_id=eval_result_id,
                role="shadow_gold",
                index=0,
                provider=cfg.gold_provider,
                model=cfg.gold_model,
                prompt=prompt,
                error=exc,
            )
            raise
        gold_call = self._record_auxiliary_call(
            call_row=call_row,
            eval_result_id=eval_result_id,
            role="shadow_gold",
            index=0,
            provider=cfg.gold_provider,
            model=cfg.gold_model,
            prompt=prompt,
            response=gold,
        )
        gold_text = gold.text

        scores = grade_response_pair(response, gold_text, judge=cfg.judge)
        judge_score = scores.judge_score
        judge_reason = None
        judge_notes: list[str] = []
        if cfg.judge:
            judge_score, judge_reason, judge_notes = self._run_judge(
                original_prompt=prompt,
                production_text=response,
                gold_text=gold_text,
                judge_cfg=cfg.judge,
                call_row=call_row,
                eval_result_id=eval_result_id,
            )

        return EvalOutcome(
            call_id=call_row["call_id"],
            structural_score=scores.structural_score,
            text_similarity_score=scores.text_similarity_score,
            judge_score=judge_score,
            gold_response_hash=stable_hash(gold_text),
            judge_reason=judge_reason,
            notes=[
                *self._contract_notes(call_row, response),
                f"gold_call_id={gold_call.id}",
                f"gold_tokens_in={gold.tokens_in}",
                f"gold_tokens_out={gold.tokens_out}",
                *scores.notes,
                *judge_notes,
            ],
        )

    def _contract_notes(self, call_row: dict, response: str) -> list[str]:
        """Reference-free check of the production response against the
        workload's declared output schema. Needs no gold answer, so it is the
        correctness signal when the gold route only supplies similarity. Never
        raises: a bad schema is a note, not a failed grade."""
        from somm_core.contracts import check_contract, declared

        try:
            with self.repo._open() as conn:
                row = conn.execute(
                    "SELECT output_schema_json FROM workloads WHERE id = ?",
                    (call_row["workload_id"],),
                ).fetchone()
            schema = json.loads(row[0]) if row and row[0] else None
            if not declared(schema):
                return []
            res = check_contract(schema, response)
        except Exception as exc:  # noqa: BLE001 - grading must survive a bad contract
            return [f"contract=error:{type(exc).__name__}"]
        out = ["contract=pass" if res.ok else "contract=fail"]
        out.extend(f"contract_failure={f}" for f in res.failures[:3])
        if res.unchecked:
            out.append(f"contract_unchecked={','.join(res.unchecked[:5])}")
        return out

    def _production_params(self, call_id: str) -> dict:
        """The sampling params the production call asked for.

        The replay used to hard-code temperature 0 and 1024 tokens. Rows
        written before the client recorded params (both NULL) keep those
        defaults. A sample captured since schema 31 also carries the rest of
        the request (system prompt, tools, tool choice, response format,
        reasoning effort) in ``samples.request_json``; when it is there the
        gold model is asked the same request, not just the same prompt."""
        with self.repo._open() as conn:
            row = conn.execute(
                "SELECT temperature, max_tokens FROM calls WHERE id = ?", (call_id,)
            ).fetchone()
            try:
                captured = conn.execute(
                    "SELECT request_json FROM samples WHERE call_id = ?", (call_id,)
                ).fetchone()
            except sqlite3.Error:  # a ledger older than schema 31
                captured = None
        temperature, max_tokens = row if row else (None, None)
        params: dict[str, Any] = {
            "temperature": 0.0 if temperature is None else float(temperature),
            "max_tokens": 1024 if not max_tokens else int(max_tokens),
        }
        try:
            request = json.loads(captured[0]) if captured and captured[0] else {}
        except (TypeError, ValueError):
            request = {}
        for key in ("system", "tools", "tool_choice", "response_format", "reasoning_effort"):
            if request.get(key):
                params[key] = request[key]
        for key in ("temperature", "max_tokens"):
            if request.get(key) is not None:
                params[key] = request[key]
        return params

    def _fetch_bodies(self, call_id: str) -> tuple[str | None, str | None]:
        with self.repo._open() as conn:
            row = conn.execute(
                "SELECT prompt_body, response_body FROM samples WHERE call_id = ?",
                (call_id,),
            ).fetchone()
        if not row:
            return None, None
        return row[0], row[1]

    def _run_judge(
        self,
        *,
        original_prompt: str,
        production_text: str,
        gold_text: str,
        judge_cfg: dict,
        call_row: dict,
        eval_result_id: int,
    ) -> tuple[float | None, dict | None, list[str]]:
        from somm.providers.base import SommRequest

        try:
            criteria = normalize_binary_criteria(judge_cfg.get("criteria"))
            specs = _judge_specs(judge_cfg)
        except ValueError as exc:
            return None, {"error": str(exc)}, [f"judge_config_error={exc}"]

        prompt = build_binary_judge_prompt(
            original_prompt=original_prompt,
            production_text=production_text,
            gold_text=gold_text,
            criteria=criteria,
        )
        receipts: list[dict[str, Any]] = []
        notes: list[str] = []
        for index, spec in enumerate(specs):
            provider_name = spec.get("provider")
            model = spec.get("model")
            if not provider_name or not model:
                receipts.append({"error": "judge provider and model are required", "spec": spec})
                continue
            boundary = self._boundary
            if (
                boundary is not None
                and not boundary.is_default
                and not self._admits(boundary, str(provider_name), str(model))
            ):
                route = self._route_tier(str(provider_name), str(model))
                receipts.append(
                    {
                        "provider": provider_name,
                        "model": model,
                        "error": (
                            f"refused: judge route is {route.tier.value}, outside data "
                            f"boundary {boundary.tier.value}"
                        ),
                    }
                )
                continue
            provider = self.providers.get(str(provider_name))
            if provider is None:
                receipts.append(
                    {
                        "provider": provider_name,
                        "model": model,
                        "error": f"judge_provider {provider_name!r} not configured",
                    }
                )
                continue
            try:
                response = provider.generate(
                    SommRequest(
                        prompt=prompt,
                        model=str(model),
                        temperature=0.0,
                        max_tokens=int(
                            spec.get("max_tokens") or judge_cfg.get("max_tokens") or 512
                        ),
                    )
                )
                judge_call = self._record_auxiliary_call(
                    call_row=call_row,
                    eval_result_id=eval_result_id,
                    role="shadow_judge",
                    index=index,
                    provider=str(provider_name),
                    model=str(model),
                    prompt=prompt,
                    response=response,
                )
                parsed = parse_binary_judge_response(response.text, criteria)
                receipts.append(
                    {
                        "call_id": judge_call.id,
                        "provider": provider_name,
                        "model": model,
                        "tokens_in": response.tokens_in,
                        "tokens_out": response.tokens_out,
                        "result": parsed,
                    }
                )
            except Exception as exc:  # noqa: BLE001 — a judge failure should not drop base grades
                judge_call = self._record_auxiliary_call(
                    call_row=call_row,
                    eval_result_id=eval_result_id,
                    role="shadow_judge",
                    index=index,
                    provider=str(provider_name),
                    model=str(model),
                    prompt=prompt,
                    error=exc,
                )
                notes.append(f"judge_error={type(exc).__name__}: {exc}")
                receipts.append(
                    {
                        "call_id": judge_call.id,
                        "provider": provider_name,
                        "model": model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        # A reply that could not be parsed carries score None: it is no
        # verdict, never a fail, and it is counted rather than averaged in.
        usable = [
            r for r in receipts
            if isinstance(r.get("result"), dict) and r["result"].get("score") is not None
        ]
        unusable = len(receipts) - len(usable)
        if not usable:
            return None, {
                "criteria": [c.name for c in criteria],
                "judges": receipts,
                "unusable": unusable,
            }, notes

        aggregate = _aggregate_judge_votes(criteria, usable)
        aggregate["mode"] = "panel" if len(usable) > 1 else "single"
        aggregate["judges"] = receipts
        aggregate["unusable"] = unusable
        return float(aggregate["score"]), aggregate, notes

    def _record_auxiliary_call(
        self,
        *,
        call_row: dict,
        eval_result_id: int,
        role: str,
        index: int,
        provider: str,
        model: str,
        prompt: str,
        response=None,
        error: Exception | None = None,
    ) -> Call:
        """Persist one actual gold/judge request as an idempotent Call row."""
        call_id = str(
            uuid5(
                NAMESPACE_URL,
                ":".join(
                    (
                        "somm-shadow",
                        call_row["call_id"],
                        str(eval_result_id),
                        role,
                        str(index),
                        provider,
                        model,
                    )
                ),
            )
        )
        existing = self.repo.get_call(call_id)
        if existing is not None:
            return existing

        raw = response.raw if response is not None else None
        request_id, billing_id = _provider_custody(raw)
        actual_model = str(response.model) if response is not None else model
        tokens_in = int(response.tokens_in) if response is not None else 0
        tokens_out = int(response.tokens_out) if response is not None else 0
        reported_cost = _reported_cost(raw)
        cache_read, cache_write = extract_cache_tokens(raw)
        if reported_cost is None:
            cost_usd = cost_for_call(
                self.repo, provider, actual_model, tokens_in, tokens_out,
                cache_read_tokens=cache_read, cache_write_tokens=cache_write,
            )
            if known_prices(self.repo, provider, actual_model) is None and not free_route(
                provider, actual_model
            ):
                cost_basis, cost_accuracy, cost_source = "unknown", "unknown", UNKNOWN_COST_SOURCE
            else:
                cost_basis, cost_accuracy, cost_source = "computed", "estimated", "somm:model_intel"
        else:
            cost_usd = reported_cost
            cost_basis = "reported"
            cost_accuracy = "actual"
            cost_source = f"{provider}:response"
        call = Call(
            id=call_id,
            ts=datetime.now(UTC),
            project=call_row["project"],
            workload_id=call_row["workload_id"],
            prompt_id=None,
            provider=provider,
            model=actual_model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=int(response.latency_ms) if response is not None else 0,
            cost_usd=cost_usd,
            outcome=Outcome.OK if error is None else Outcome.UPSTREAM_ERROR,
            error_kind=type(error).__name__ if error is not None else None,
            error_detail=str(error) if error is not None else None,
            prompt_hash=stable_hash(prompt),
            response_hash=(
                stable_hash(response.text)
                if response is not None
                else stable_hash(
                    {
                        "error_kind": type(error).__name__ if error is not None else "unknown",
                        "error_detail": str(error) if error is not None else "",
                    }
                )
            ),
            parent_call_id=call_row["call_id"],
            cache_tokens_in=cache_read,
            cache_tokens_out=cache_write,
            cost_basis=cost_basis,
            cost_kind=_cost_kind(provider),
            cost_accuracy=cost_accuracy,
            cost_source=cost_source,
            pricing_version=_pricing_version(self.repo, provider, actual_model),
            observation_role=role,
            source_call_id=call_row["call_id"],
            eval_result_id=eval_result_id,
            provider_request_id=request_id,
            billing_id=billing_id,
            origin="native",
            budget_eligible=True,
            data_tier=self._route_tier(provider, actual_model).tier.value,
        )
        self.repo.write_call(call)
        return call


# ---------------------------------------------------------------------------
# Helpers


def _deterministic_sample(calls: list[dict], rate: float, cap: int) -> list[dict]:
    """Pick the first N calls where hash(call_id) < rate * MAX_HASH. Stable."""
    import hashlib

    if rate >= 1.0:
        return calls[:cap]
    if rate <= 0:
        return []
    threshold = int(rate * (2**32))
    picked = []
    for c in calls:
        h = int.from_bytes(hashlib.sha256(c["call_id"].encode()).digest()[:4], "big")
        if h < threshold:
            picked.append(c)
            if len(picked) >= cap:
                break
    return picked


def _captured_messages(prompt_body: str) -> list[dict] | None:
    """The message list a sample was captured from, or None for a plain prompt.

    The client stores a messages call as ``json.dumps(messages)``; replaying
    that string as a prompt sent the gold model a JSON document instead of
    the conversation."""
    if not prompt_body.startswith("["):
        return None
    try:
        parsed = json.loads(prompt_body)
    except ValueError:
        return None
    if (
        isinstance(parsed, list)
        and parsed
        and all(isinstance(m, dict) and "role" in m and "content" in m for m in parsed)
    ):
        return parsed
    return None


def _judge_tally(judge_reason: dict | None) -> tuple[int, int]:
    """(judge replies attempted, replies that gave no usable verdict)."""
    if not judge_reason:
        return 0, 0
    judges = judge_reason.get("judges")
    if not isinstance(judges, list):
        return 1, 1  # the judge config itself was invalid
    return len(judges), int(judge_reason.get("unusable", 0))


def _judge_specs(judge_cfg: dict) -> list[dict]:
    """Return one or more judge model specs.

    Supported shapes:
      {"provider": "openrouter", "model": "..."}
      {"panel": [{"provider": "ollama", "model": "a"}, ...]}

    A panel lets cheap judges vote before the user reaches for a frontier
    judge. Each panel item inherits top-level max_tokens when unset.
    """

    panel = judge_cfg.get("panel") or judge_cfg.get("ensemble")
    if panel is None:
        return [
            {
                "provider": judge_cfg.get("provider"),
                "model": judge_cfg.get("model"),
                "max_tokens": judge_cfg.get("max_tokens"),
            }
        ]
    if not isinstance(panel, list) or not panel:
        raise ValueError("judge panel must be a non-empty list")
    out: list[dict] = []
    for idx, item in enumerate(panel):
        if not isinstance(item, dict):
            raise ValueError(f"judge panel[{idx}] must be an object")
        spec = dict(item)
        if "max_tokens" not in spec and "max_tokens" in judge_cfg:
            spec["max_tokens"] = judge_cfg["max_tokens"]
        out.append(spec)
    return out


def _aggregate_judge_votes(criteria, receipts: list[dict[str, Any]]) -> dict:
    rows = []
    for criterion in criteria:
        votes = []
        reasons = []
        for receipt in receipts:
            result = receipt["result"]
            by_name = {
                row["name"]: row
                for row in result.get("criteria", [])
                if isinstance(row, dict) and "name" in row
            }
            row = by_name.get(criterion.name)
            if row is None:
                continue
            passed = bool(row.get("pass"))
            votes.append(passed)
            if row.get("reason"):
                reasons.append(
                    {
                        "provider": receipt.get("provider"),
                        "model": receipt.get("model"),
                        "pass": passed,
                        "reason": row.get("reason"),
                    }
                )
        votes_for = sum(1 for vote in votes if vote)
        votes_total = len(votes)
        rows.append(
            {
                "name": criterion.name,
                "pass": votes_total > 0 and votes_for > votes_total / 2,
                "votes_for": votes_for,
                "votes_total": votes_total,
                "reasons": reasons,
            }
        )
    score = sum(1 for row in rows if row["pass"]) / len(rows)
    return {"criteria": rows, "score": score}


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt
    except (ValueError, TypeError):
        return None


def _provider_custody(raw: dict | None) -> tuple[str | None, str | None]:
    if not isinstance(raw, dict):
        return None, None
    request_id = next(
        (
            str(raw[key])
            for key in ("request_id", "requestId", "response_id", "id")
            if raw.get(key) not in (None, "")
        ),
        None,
    )
    billing_id = next(
        (
            str(raw[key])
            for key in ("billing_id", "billingId", "invoice_id")
            if raw.get(key) not in (None, "")
        ),
        None,
    )
    return request_id, billing_id


def _reported_cost(raw: dict | None) -> float | None:
    if not isinstance(raw, dict):
        return None
    values = [raw.get("cost_usd"), raw.get("cost")]
    usage = raw.get("usage")
    if isinstance(usage, dict):
        values.extend((usage.get("cost_usd"), usage.get("cost")))
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    return None


