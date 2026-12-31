import itertools

import pytest

from agent_slo_check.records import Run
from agent_slo_check.retries import retry_table


def task(name, outcomes):
    """g = good, e = visible error, s = silent failure"""
    return [Run(task=name, judged=o == "g", truth=o == "g", errored=o == "e") for o in outcomes]


def brute(outcomes, k):
    """Try every ordering of k different runs and follow the two retry policies."""
    oracle = visible = allgood = n = 0
    for order in itertools.permutations(outcomes, k):
        n += 1
        oracle += "g" in order
        allgood += all(o == "g" for o in order)
        for o in order:
            if o == "e":
                continue
            visible += o == "g"
            break
    return oracle / n, visible / n, allgood / n


@pytest.mark.parametrize("outcomes", ["ggess", "eeegs", "sssss", "ggggg", "geese"])
def test_matches_brute_force_over_every_order(outcomes):
    rows = retry_table(task("t", outcomes), max_attempts=3)
    for k, row in enumerate(rows, start=1):
        oracle, visible, allgood = brute(outcomes, k)
        assert row.retry_every_failure == pytest.approx(oracle)
        assert row.retry_visible_errors == pytest.approx(visible)
        assert row.all_attempts_good == pytest.approx(allgood)


def test_independence_overstates_retries_when_tasks_are_hard_or_easy():
    data = []
    for i in range(10):
        data += task(f"easy{i}", "gggg") + task(f"hard{i}", "ssss")
    rows = retry_table(data, max_attempts=3)
    assert rows[2].if_independent == pytest.approx(0.875)
    assert rows[2].retry_every_failure == pytest.approx(0.5)


def test_silent_failures_get_no_second_attempt():
    rows = retry_table(task("t", "gsss"), max_attempts=3)
    assert [r.retry_visible_errors for r in rows] == pytest.approx([0.25, 0.25, 0.25])
    assert rows[2].retry_every_failure > 0.7


def test_only_tasks_with_enough_runs_are_used():
    data = task("a", "ggs") + task("b", "g")
    rows = retry_table(data, max_attempts=3)
    assert rows[0].tasks == 1


def test_no_task_with_enough_runs_is_an_error():
    with pytest.raises(ValueError):
        retry_table(task("a", "g"), max_attempts=3)
