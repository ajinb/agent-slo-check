"""What does another attempt buy? Measured from tasks that were run more than once."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .records import Run, by_task


@dataclass(frozen=True)
class RetryRow:
    attempts: int
    tasks: int
    if_independent: float
    retry_every_failure: float
    retry_visible_errors: float
    all_attempts_good: float


def _falling(n: int, k: int) -> float:
    out = 1.0
    for i in range(k):
        out *= n - i
    return out


def retry_table(runs: Sequence[Run], max_attempts: int = 3) -> list[RetryRow]:
    """Average over tasks with at least `max_attempts` runs, using every order of those runs.

    retry_every_failure needs something that knows each run failed. retry_visible_errors only
    retries runs that failed out loud; a wrong answer that looked fine is accepted and ends it.
    """
    pools = []
    for group in by_task(runs).values():
        if len(group) < max_attempts:
            continue
        good = loud = right = 0
        for r in group:
            ok = r.judged if r.truth is None else r.truth
            right += ok
            loud += r.errored
            good += ok and not r.errored
        pools.append((len(group), right, good, loud))
    if not pools:
        raise ValueError(f"no task has {max_attempts} or more runs, so retries cannot be measured")

    t = len(pools)
    p = sum(right / m for m, right, _, _ in pools) / t
    rows = []
    for k in range(1, max_attempts + 1):
        every = visible = always = 0.0
        for m, right, good, loud in pools:
            every += 1 - _falling(m - right, k) / _falling(m, k)
            always += _falling(right, k) / _falling(m, k)
            visible += sum(_falling(loud, j) / _falling(m, j) * good / (m - j) for j in range(k))
        rows.append(RetryRow(k, t, 1 - (1 - p) ** k, every / t, visible / t, always / t))
    return rows
