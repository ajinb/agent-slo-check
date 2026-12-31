import random

import pytest

from agent_slo_check.estimate import check
from agent_slo_check.records import Run


def runs(good, bad, **kw):
    return [Run(task=f"g{i}", judged=True, **kw) for i in range(good)] + [
        Run(task=f"b{i}", judged=False, **kw) for i in range(bad)
    ]


def test_without_audits_the_estimate_is_the_raw_rate_and_says_so():
    r = check(runs(90, 10), objective=0.8)
    assert r.raw == pytest.approx(0.9)
    assert r.estimate == pytest.approx(0.9)
    assert not r.audited
    assert any("audit" in w for w in r.warnings)


def test_verdicts():
    assert check(runs(990, 10), objective=0.9).verdict == "MET"
    assert check(runs(500, 500), objective=0.9).verdict == "MISSED"
    assert check(runs(18, 2), objective=0.9).verdict == "CANNOT TELL"


def test_a_lenient_judge_is_corrected_downwards():
    # The judge passes 950 of 1,000 runs, but audits show it is wrong on 1 in 5 of those.
    data = []
    for i in range(1000):
        judged = i < 950
        audited = i < 200 or i >= 950
        truth = None
        if audited:
            truth = (i % 5 != 0) if judged else False
        data.append(Run(task=f"t{i}", judged=judged, truth=truth))
    r = check(data, objective=0.9)
    assert r.raw == pytest.approx(0.95)
    assert r.estimate == pytest.approx(0.76, abs=0.001)
    assert r.verdict == "MISSED"
    # 240 of 1,000 runs were bad: 190 passed by the judge and 50 caught by it.
    assert r.judge_catches == pytest.approx(50 / 240, abs=0.001)
    assert r.judge_false_alarms == pytest.approx(0.0)
    assert r.budget_spent_raw == pytest.approx(0.5)
    assert r.budget_spent == pytest.approx(2.4, abs=0.02)


def test_an_unaudited_side_is_reported_not_ignored():
    data = [Run(task=f"t{i}", judged=i < 80, truth=True if i < 40 else None) for i in range(100)]
    r = check(data, objective=0.9)
    assert any("judged bad" in w for w in r.warnings)
    assert r.high - r.low > 0.1


def test_repeating_the_same_tasks_widens_the_interval():
    spread = [Run(task=f"t{i}", judged=i % 10 != 0) for i in range(500)]
    copies = [Run(task=f"t{i % 50}", judged=(i % 50) % 10 != 0) for i in range(500)]
    a, b = check(spread, objective=0.9), check(copies, objective=0.9)
    assert a.raw == b.raw
    assert (b.high - b.low) > 2 * (a.high - a.low)
    assert b.effective_runs == pytest.approx(49)  # 50 tasks, less one for the mean


def test_empty_input_is_an_error():
    with pytest.raises(ValueError):
        check([], objective=0.9)


@pytest.mark.parametrize("objective", [0, 1, 1.2, -0.1])
def test_objective_must_be_a_fraction(objective):
    with pytest.raises(ValueError):
        check(runs(9, 1), objective=objective)


def test_interval_covers_the_truth_with_a_bad_judge_and_repeated_tasks():
    """The point of the tool: 95% intervals that hold when runs cluster and the judge errs."""
    rng = random.Random(20261230)
    true_rate, hits, naive_hits, trials = 0.8, 0, 0, 300
    for _ in range(trials):
        data = []
        for t in range(150):
            p = rng.betavariate(true_rate * 2, (1 - true_rate) * 2)  # ICC = 1/3
            for _ in range(5):
                good = rng.random() < p
                judged = rng.random() < (0.95 if good else 0.60)  # lenient: passes 60% of bad runs
                audit = rng.random() < (0.2 if judged else 0.5)
                data.append(Run(task=str(t), judged=judged, truth=good if audit else None))
        r = check(data, objective=0.9)
        hits += r.low <= true_rate <= r.high
        half = 1.96 * (r.raw * (1 - r.raw) / len(data)) ** 0.5
        naive_hits += abs(r.raw - true_rate) <= half
    assert hits / trials >= 0.92
    assert naive_hits / trials < 0.05  # the raw judge score is confidently wrong
