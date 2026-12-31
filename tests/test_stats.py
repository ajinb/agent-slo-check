import math
import random

import pytest

from agent_slo_check import stats


def test_betainc_known_values():
    assert stats.betainc(2, 3, 0.5) == pytest.approx(0.6875, abs=1e-10)
    assert stats.betainc(1, 1, 0.3) == pytest.approx(0.3, abs=1e-10)
    assert stats.betainc(5, 2, 0.0) == 0.0
    assert stats.betainc(5, 2, 1.0) == 1.0


def test_beta_ppf_inverts_betainc():
    for a, b, q in [(2, 3, 0.1), (0.5, 0.5, 0.9), (40, 7, 0.025), (300, 12, 0.975)]:
        assert stats.betainc(a, b, stats.beta_ppf(q, a, b)) == pytest.approx(q, abs=1e-8)


def test_clopper_pearson_textbook_values():
    low, high = stats.clopper_pearson(0, 20)
    assert low == 0.0
    assert high == pytest.approx(1 - 0.025 ** (1 / 20), abs=1e-8)
    low, high = stats.clopper_pearson(5, 50)
    assert low == pytest.approx(0.03327, abs=1e-4)
    assert high == pytest.approx(0.21814, abs=1e-4)
    assert stats.clopper_pearson(20, 20)[1] == 1.0


def test_icc_is_one_when_every_task_always_gives_the_same_result():
    groups = [[True] * 5, [False] * 5, [True] * 5, [False] * 5]
    assert stats.icc(groups) == pytest.approx(1.0)


def test_icc_is_near_zero_for_independent_runs():
    rng = random.Random(1)
    groups = [[rng.random() < 0.8 for _ in range(10)] for _ in range(800)]
    assert stats.icc(groups) < 0.02


def test_icc_is_undefined_without_repeats_or_without_variation():
    assert stats.icc([[True], [False], [True]]) is None
    assert stats.icc([[True, True], [True, True]]) is None


def test_effective_n_shrinks_to_the_number_of_tasks_when_runs_are_copies():
    groups = [[True] * 10, [False] * 10, [True] * 10, [False] * 10]
    assert stats.effective_n(groups) == pytest.approx(4.0)


def test_effective_n_assumes_the_worst_when_nothing_has_failed():
    # No failures means the clustering cannot be measured, so do not claim 40 independent runs.
    assert stats.effective_n([[True] * 10 for _ in range(4)]) == pytest.approx(4.0)


def test_effective_n_is_the_run_count_when_no_task_repeats():
    assert stats.effective_n([[True], [False], [True]]) == pytest.approx(3.0)


def test_effective_n_never_exceeds_the_run_count():
    rng = random.Random(2)
    groups = [[rng.random() < 0.5 for _ in range(4)] for _ in range(50)]
    assert stats.effective_n(groups) <= 200
    assert math.isfinite(stats.effective_n(groups))


def test_t_quantile_known_values():
    assert stats.t_quantile(10) == pytest.approx(2.228139, abs=1e-5)
    assert stats.t_quantile(1) == pytest.approx(12.7062, abs=1e-3)
