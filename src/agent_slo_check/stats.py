"""The small amount of statistics this needs, with no dependencies."""

from __future__ import annotations

import math
from collections.abc import Sequence


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b), by continued fraction (Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - betainc(b, a, 1 - x)
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return front * h / a


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(good: float, n: float, confidence: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval. Accepts fractional counts, so it works on effective sizes."""
    alpha = 1 - confidence
    low = 0.0 if good <= 0 else beta_ppf(alpha / 2, good, n - good + 1)
    high = 1.0 if good >= n else beta_ppf(1 - alpha / 2, good + 1, n - good)
    return low, high


def icc(groups: Sequence[Sequence[bool]]) -> float | None:
    """How much runs of the same task agree with each other: 0 is not at all, 1 is always.

    One-way ANOVA estimator, clipped to [0, 1]. None when the data cannot tell you: no task was
    run twice, or every run had the same result.
    """
    n, k = sum(len(g) for g in groups), len(groups)
    good = sum(sum(g) for g in groups)
    if k < 2 or n == k or good in (0, n):
        return None
    p = good / n
    rates = [(len(g), sum(g) / len(g)) for g in groups]
    between = sum(m * (r - p) ** 2 for m, r in rates) / (k - 1)
    within = sum(m * r * (1 - r) for m, r in rates) / (n - k)
    m0 = (n - sum(m * m for m, _ in rates) / n) / (k - 1)
    return min(1.0, max(0.0, (between - within) / (between + (m0 - 1) * within)))


def effective_n(groups: Sequence[Sequence[bool]], rho: float | None = None) -> float:
    """How many independent runs these clustered runs are worth (Kish design effect).

    When agreement within a task cannot be measured, assume the worst (rho = 1) rather than
    claim more evidence than there is.
    """
    n = sum(len(g) for g in groups)
    typical = sum(len(g) ** 2 for g in groups) / n
    if rho is None:
        rho = icc(groups)
    if rho is None:
        rho = 1.0
    return n / (1 + (typical - 1) * rho)


def t_quantile(df: float, confidence: float = 0.95) -> float:
    """Two-sided Student t quantile."""
    x = beta_ppf(1 - confidence, df / 2, 0.5)
    return math.sqrt(df * (1 - x) / x)
