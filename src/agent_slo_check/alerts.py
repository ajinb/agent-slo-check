"""Will your alerts fire, how often are they wrong, and how long do they take?"""

from __future__ import annotations

import math
import random
import statistics
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class BurnAlert:
    severity: str
    long_hours: float
    short_hours: float
    burn: float


# Google SRE Workbook, chapter 5, table 5-8.
WORKBOOK = (
    BurnAlert("page", 1, 5 / 60, 14.4),
    BurnAlert("page", 6, 0.5, 6),
    BurnAlert("ticket", 72, 6, 1),
)


@dataclass(frozen=True)
class Judge:
    """catches: share of bad runs it marks bad. false_alarms: share of good runs it marks bad."""

    catches: float = 1.0
    false_alarms: float = 0.0

    def observed_bad(self, true_bad: float) -> float:
        return true_bad * self.catches + (1 - true_bad) * self.false_alarms


@dataclass(frozen=True)
class Reach:
    alert: BurnAlert
    threshold: float
    can_fire: bool
    only_by_luck: bool


def lowest_objective(burn: float) -> float:
    """At or below this objective, an alert at this burn rate needs 100% bad runs or more."""
    return 1 - 1 / burn


def reach(
    objective: float, judge: Judge = Judge(), alerts: tuple[BurnAlert, ...] = WORKBOOK
) -> list[Reach]:
    out = []
    for a in alerts:
        threshold = a.burn * (1 - objective)
        possible = threshold < 1 - 1e-12
        out.append(Reach(a, threshold, possible, possible and threshold >= judge.catches))
    return out


@dataclass(frozen=True)
class PointsRule:
    """A running score: a bad run adds points, a good run takes one off, never below zero.

    This is a CUSUM chart with whole-number scores. It needs one counter and no time windows.
    """

    bad_points: int
    page_at: int

    def mean_runs_to_page(self, bad: float) -> float:
        """Exact average number of runs from a score of zero to a page."""
        if bad <= 0:
            return math.inf
        if bad >= 1:
            return float(math.ceil(self.page_at / self.bad_points))
        good, h, b = 1 - bad, self.page_at, self.bad_points
        # E[s] = 1 + good*E[s-1] + bad*E[s+b], with E[s] = 0 from h up. Write E[s] = u*x + v
        # where x = E[h-1], walk down to s = 0, then close the loop there.
        u, v = [0.0] * (h + b), [0.0] * (h + b)
        u[h - 1] = 1.0
        for s in range(h - 1, 0, -1):
            u[s - 1] = (u[s] - bad * u[s + b]) / good
            v[s - 1] = (v[s] - 1 - bad * v[s + b]) / good
        denominator = bad * (u[0] - u[b])
        if denominator <= 0:
            return math.inf
        x = (1 - bad * (v[0] - v[b])) / denominator
        return u[0] * x + v[0]


def design_points_rule(
    healthy_bad: float, degraded_bad: float, runs_between_false_pages: float
) -> PointsRule:
    """Smallest page level that keeps false pages at least this many runs apart on average."""
    if not 0 <= healthy_bad < degraded_bad <= 1:
        raise ValueError("the degraded agent must look worse than the healthy one")
    p0 = min(max(healthy_bad, 1e-4), 1 - 1e-4)
    p1 = min(max(degraded_bad, 2e-4), 1 - 1e-4)
    ratio = math.log(p1 / p0) / -math.log((1 - p1) / (1 - p0))
    bad_points = max(1, round(ratio))
    page_at = 1
    while PointsRule(bad_points, page_at).mean_runs_to_page(healthy_bad) < runs_between_false_pages:
        page_at += 1
        if page_at > 5000:
            raise ValueError("healthy and degraded are too close to tell apart")
    return PointsRule(bad_points, page_at)


@dataclass(frozen=True)
class Outcome:
    false_per_30_days: float
    detected: float
    median_hours: float | None


def simulate(
    objective: float,
    runs_per_day: float,
    healthy_bad: float,
    degraded_bad: float,
    trials: int = 100,
    days: float = 14,
    seed: int = 0,
    alerts: tuple[BurnAlert, ...] = WORKBOOK,
) -> dict[str, Outcome]:
    """Replay burn-rate alerts over random traffic.

    Each trial runs `days` healthy, then `days` degraded. Alerts are evaluated when a run ends.
    The first three healthy days fill the windows and are not counted. An alert that was already
    firing when the agent degraded does not count as detecting anything until it fires afresh.
    """
    rng = random.Random(seed)
    severities = sorted({a.severity for a in alerts})
    false = {s: 0 for s in severities}
    delays: dict[str, list[float]] = {s: [] for s in severities}
    warmup, change, end = 72.0, 72.0 + days * 24, 72.0 + 2 * days * 24
    rate = runs_per_day / 24
    for _ in range(trials):
        windows = [
            (a, a.burn * (1 - objective), [[deque(), 0, h] for h in (a.long_hours, a.short_hours)])
            for a in alerts
        ]
        firing = {s: False for s in severities}
        found: dict[str, float] = {}
        now = 0.0
        while True:
            now += rng.expovariate(rate)
            if now > end or len(found) == len(severities):
                break
            bad = rng.random() < (healthy_bad if now < change else degraded_bad)
            state = {s: False for s in severities}
            for a, threshold, pair in windows:
                over = True
                for w in pair:
                    events = w[0]
                    events.append((now, bad))
                    w[1] += bad
                    while events[0][0] <= now - w[2]:
                        w[1] -= events.popleft()[1]
                    over = over and w[1] / len(events) > threshold + 1e-12
                state[a.severity] = state[a.severity] or over
            for s in severities:
                if state[s] and not firing[s]:
                    if now >= change:
                        found.setdefault(s, now - change)
                    elif now >= warmup:
                        false[s] += 1
                firing[s] = state[s]
        for s, hours in found.items():
            delays[s].append(hours)
    return {
        s: Outcome(
            false[s] / trials / days * 30,
            len(delays[s]) / trials,
            statistics.median(delays[s]) if delays[s] else None,
        )
        for s in severities
    }
