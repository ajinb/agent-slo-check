"""Is the agent meeting its objective? Allows for judge error and for repeated tasks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from . import stats
from .records import Run, by_task


@dataclass
class Report:
    objective: float
    runs: int
    tasks: int
    effective_runs: float
    raw: float
    estimate: float
    low: float
    high: float
    audited: int
    verdict: str
    judge_wrong_on_good: float | None = None
    judge_wrong_on_bad: float | None = None
    judge_catches: float | None = None  # share of truly bad runs it marks bad
    judge_false_alarms: float | None = None  # share of truly good runs it marks bad
    warnings: list[str] = field(default_factory=list)

    @property
    def budget_spent_raw(self) -> float:
        return (1 - self.raw) / (1 - self.objective)

    @property
    def budget_spent(self) -> float:
        return (1 - self.estimate) / (1 - self.objective)


def verdict(low: float, high: float, objective: float) -> str:
    if low >= objective:
        return "MET"
    if high < objective:
        return "MISSED"
    return "CANNOT TELL"


def check(runs: Sequence[Run], objective: float) -> Report:
    """Estimate the true success rate with a 95% interval, and compare it to the objective.

    With audits, this is a two-phase estimate: the judge splits all runs into "good" and "bad",
    and the audits say how often each side is right. Audits must be picked at random within each
    side. The two sides can be sampled at different rates.

    The variance is computed from per-task totals, so it picks up both kinds of clustering: runs
    of a task succeeding together, and the judge being wrong about the same tasks. It becomes an
    effective number of runs, and the interval is exact binomial at that size (Korn-Graubard).
    """
    if not runs:
        raise ValueError("no runs to check")
    if not 0 < objective < 1:
        raise ValueError("objective must be between 0 and 1, for example 0.9")

    groups = by_task(runs)
    n, k = len(runs), len(groups)
    raw = sum(r.judged for r in runs) / n
    share = {True: raw, False: 1 - raw}
    audited = [r for r in runs if r.truth is not None]
    warnings: list[str] = []
    if k < 20 and n > k:
        warnings.append(f"only {k} different tasks, so the interval is rough")
    if not audited:
        warnings.append("no audited runs, so this trusts the judge completely")

    right = {True: 1.0, False: 0.0}  # share of truly good runs on each side of the judge
    smooth = dict(right)
    count = {True: 0, False: 0}
    unseen = 0.0  # variance the per-task totals cannot show: a side with no audited surprises
    for side in (True, False):
        picked = [r for r in audited if r.judged is side]
        if not audited or share[side] == 0:
            continue
        m = count[side] = len(picked)
        good = sum(bool(r.truth) for r in picked)
        if not m:
            warnings.append(
                f"no audits of runs judged {'good' if side else 'bad'}, "
                "so that side is a guess and the interval is wide"
            )
        else:
            right[side] = good / m
        tasks = len(by_task(picked))
        smooth[side] = (good + 0.5) / (m + 1)
        if good in (0, m):
            near = (tasks * right[side] + 0.5) / (tasks + 1)
            unseen += share[side] ** 2 * near * (1 - near) / (tasks + 1)

    estimate = sum(share[s] * right[s] for s in share)
    centre = sum(share[s] * smooth[s] for s in share)
    totals = []
    for group in groups.values():
        z = sum(right[r.judged] - estimate for r in group) / n
        for r in group:
            if r.truth is not None:
                z += share[r.judged] * (r.truth - right[r.judged]) / count[r.judged]
        totals.append(z)
    clustered = k / (k - 1) * sum(z * z for z in totals) + unseen if k > 1 else 0.0
    independent = sum(share[s] * (right[s] - estimate) ** 2 for s in share) / n + sum(
        share[s] ** 2 * smooth[s] * (1 - smooth[s]) / (count[s] + 1) for s in share if audited
    )
    variance = max(clustered, independent)
    p = estimate if 0 < estimate < 1 else centre
    if variance > 0 and k > 1 and 0 < p < 1:
        n_eff = min(n, p * (1 - p) / variance)
        few_tasks = (stats.t_quantile(max(n - 1, 1)) / stats.t_quantile(k - 1)) ** 2
    else:  # every run looked the same, so count tasks rather than runs
        n_eff = stats.effective_n([[r.judged for r in g] for g in groups.values()], 1.0)
        few_tasks = 1.0
    both_sides = all(count[s] or not share[s] for s in share) and audited
    missed, caught = share[True] * (1 - right[True]), share[False] * (1 - right[False])
    low, high = stats.clopper_pearson(estimate * n_eff * few_tasks, n_eff * few_tasks)
    return Report(
        objective,
        n,
        k,
        n_eff,
        raw,
        estimate,
        low,
        high,
        len(audited),
        verdict(low, high, objective),
        judge_wrong_on_good=1 - right[True] if count[True] else None,
        judge_wrong_on_bad=right[False] if count[False] else None,
        judge_catches=caught / (caught + missed) if both_sides and caught + missed else None,
        judge_false_alarms=share[False] * right[False] / estimate
        if both_sides and estimate
        else None,
        warnings=warnings,
    )
