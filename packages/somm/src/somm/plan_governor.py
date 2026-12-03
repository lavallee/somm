"""Pace-aware routing decisions from billing plans.

Translates metered-plan pacing (somm_core.plans) into a per-provider
routing decision the Router consults on every dispatch:

- ``ok``    — route normally.
- ``defer`` — deprioritize: try only after every in-pace provider has
  failed. Fires when a limit is meaningfully into its quota (past the
  plan's soft target) AND burning faster than the window is passing,
  or when a limit is exhausted but the plan isn't enforced.
- ``block`` — skip entirely: a limit is exhausted and the plan says
  ``enforce = true``.

Decisions are TTL-cached (default 60s) because computing them means
read-only scans of every fleet database — cheap, but not per-call
cheap. Paced limits are metered vendor quotas AND payg self-imposed
budgets (same math, real dollars); free providers are always ``ok`` —
their constraint is rate limits, which cooldowns already handle.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

from somm_core.plans import LimitStatus, Plan, limit_statuses, plan_for

Decision = str  # 'ok' | 'defer' | 'block'

_warned_plan_pace: set[str] = set()


def _warn_if_off_pace(status: LimitStatus) -> None:
    if status.state == "ok" or status.provider in _warned_plan_pace:
        return
    _warned_plan_pace.add(status.provider)
    try:
        prefix = f"[somm] {status.provider} plan {status.plan_name or '(metered)'}"
        if status.limit.is_rolling():
            usage = (
                f"local ledger usage is {status.used_pct:.0f}% of the configured "
                f"rolling {status.limit.window} {status.limit.unit} limit"
            )
        else:
            usage = (
                f"{status.used_pct:.0f}% of {status.limit.window} {status.limit.unit} quota used "
                f"with {100 - status.elapsed_pct:.0f}% of the window left "
                f"(pace {status.pace_ratio:.1f}x)"
            )
        print(f"{prefix}: {usage}. See `somm plans` for provider quota readings.", file=sys.stderr)
    except Exception:
        # Advisory output must never bypass a routing limit.
        pass


class PlanGovernor:
    def __init__(
        self,
        plans: dict[str, Plan],
        db_paths_fn: Callable[[], list[Path]],
        ttl_s: float = 60.0,
    ) -> None:
        self.plans = plans
        self._db_paths_fn = db_paths_fn
        self.ttl_s = ttl_s
        self._cache: dict[str, tuple[float, Decision]] = {}

    def has_paceable_limits(self) -> bool:
        """Any plan with limits to pace against — metered vendor quotas
        or payg self-imposed budgets."""
        return any(p.mode != "free" and p.limits for p in self.plans.values())

    def statuses(self, provider: str | None = None) -> list[LimitStatus]:
        providers = [provider] if provider else None
        try:
            return limit_statuses(self._db_paths_fn(), self.plans, providers=providers)
        except Exception:
            return []

    def decision(self, provider: str) -> Decision:
        now = time.monotonic()
        cached = self._cache.get(provider)
        if cached and cached[0] > now:
            return cached[1]
        result = self._decide(provider)
        self._cache[provider] = (now + self.ttl_s, result)
        return result

    def _decide(self, provider: str) -> Decision:
        plan = plan_for(provider, self.plans)
        if plan.mode == "free" or not plan.limits:
            return "ok"
        worst: Decision = "ok"
        for st in self.statuses(provider):
            _warn_if_off_pace(st)
            if st.state == "exhausted":
                return "block" if plan.enforce else "defer"
            if st.state == "over_pace":
                worst = "defer"
        return worst
