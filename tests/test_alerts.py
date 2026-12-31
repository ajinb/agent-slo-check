import random

import pytest

from agent_slo_check import alerts


def test_fast_page_cannot_fire_at_ninety_percent():
    # Google's SRE Workbook gives this exact case under "Extreme Availability Goals".
    fast, slow, ticket = alerts.reach(objective=0.90)
    assert fast.threshold == pytest.approx(1.44)
    assert not fast.can_fire
    assert slow.can_fire
    assert ticket.can_fire


def test_cutoffs_where_each_workbook_alert_stops_working():
    assert alerts.lowest_objective(14.4) == pytest.approx(1 - 1 / 14.4)
    assert alerts.lowest_objective(6) == pytest.approx(5 / 6)
    assert not alerts.reach(objective=0.93)[0].can_fire
    assert alerts.reach(objective=0.931)[0].can_fire


def test_a_judge_that_misses_failures_lowers_the_ceiling():
    fast = alerts.reach(objective=0.94, judge=alerts.Judge(catches=0.8))[0]
    assert fast.threshold == pytest.approx(0.864)
    assert fast.can_fire
    assert fast.only_by_luck  # even a total outage only shows up as 80% bad


def test_judge_turns_a_true_rate_into_an_observed_one():
    j = alerts.Judge(catches=0.8, false_alarms=0.05)
    assert j.observed_bad(0.0) == pytest.approx(0.05)
    assert j.observed_bad(1.0) == pytest.approx(0.8)


def test_points_rule_run_lengths_match_simulation():
    rule = alerts.PointsRule(bad_points=6, page_at=20)
    for p in (0.08, 0.35):
        exact = rule.mean_runs_to_page(p)
        rng, total, trials = random.Random(7), 0, 4000
        for _ in range(trials):
            s = n = 0
            while s < rule.page_at:
                n += 1
                s = s + rule.bad_points if rng.random() < p else max(0, s - 1)
            total += n
        assert exact == pytest.approx(total / trials, rel=0.06)


def test_points_rule_edge_cases():
    rule = alerts.PointsRule(bad_points=5, page_at=5)
    assert rule.mean_runs_to_page(0.1) == pytest.approx(10)  # one bad run pages
    assert rule.mean_runs_to_page(1.0) == pytest.approx(1)
    assert rule.mean_runs_to_page(0.0) == float("inf")


def test_designed_rule_respects_the_false_page_limit_and_is_the_smallest_that_does():
    rule = alerts.design_points_rule(
        healthy_bad=0.05, degraded_bad=0.25, runs_between_false_pages=6000
    )
    assert rule.mean_runs_to_page(0.05) >= 6000
    smaller = alerts.PointsRule(rule.bad_points, rule.page_at - 1)
    assert smaller.mean_runs_to_page(0.05) < 6000
    assert rule.mean_runs_to_page(0.25) < 60


def test_design_rejects_a_degradation_that_is_not_worse():
    with pytest.raises(ValueError):
        alerts.design_points_rule(healthy_bad=0.2, degraded_bad=0.2, runs_between_false_pages=100)


def test_simulated_workbook_alerts_page_quickly_for_a_big_outage_at_high_traffic():
    out = alerts.simulate(
        objective=0.99, runs_per_day=20000, healthy_bad=0.002, degraded_bad=0.5, trials=5, days=3
    )
    assert out["page"].detected == 1.0
    assert out["page"].median_hours < 1
    assert out["page"].false_per_30_days < 1


def test_simulation_is_repeatable():
    kw = {"objective": 0.95, "runs_per_day": 100, "healthy_bad": 0.02, "degraded_bad": 0.3}
    kw |= {"trials": 10, "days": 5}
    assert alerts.simulate(**kw) == alerts.simulate(**kw)
