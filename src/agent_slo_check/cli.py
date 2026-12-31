"""Command line for agent-slo-check."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from . import __version__, alerts, demo, estimate, retries
from .records import Run, load


def fraction(text: str) -> float:
    try:
        value = float(text.rstrip("%")) / 100 if text.endswith("%") else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} should look like 0.9 or 90%")
    return value


def positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be above zero")
    return value


def pct(x: float) -> str:
    return f"{x:.1%}"


def show_check(r: estimate.Report) -> str:
    out = [
        f"objective              {pct(r.objective)}",
        (
            f"runs                   {r.runs} across {r.tasks} tasks, "
            f"worth about {r.effective_runs:.0f} independent runs"
        ),
        f"judge says             {pct(r.raw)} good",
    ]
    if r.audited:
        out.append(f"after {r.audited:4d} audits      {pct(r.estimate)} good")
    if r.judge_wrong_on_good is not None:
        out.append(f"judged good, was bad   {pct(r.judge_wrong_on_good)}")
    if r.judge_wrong_on_bad is not None:
        out.append(f"judged bad, was good   {pct(r.judge_wrong_on_bad)}")
    if r.judge_catches is not None:
        out.append(f"judge catches          {pct(r.judge_catches)} of bad runs")
    if r.judge_false_alarms is not None:
        out.append(f"judge false alarms     {pct(r.judge_false_alarms)} of good runs")
    out.append(f"95% interval           {pct(r.low)} to {pct(r.high)}")
    spent = f"{r.budget_spent:.1f}x"
    if r.audited:
        spent += f" (the judge alone would say {r.budget_spent_raw:.1f}x)"
    out.append(f"error budget spent     {spent}")
    out.append(f"verdict                {r.verdict}")
    out += [f"note: {w}" for w in r.warnings]
    return "\n".join(out)


def show_retries(rows: list[retries.RetryRow], runs: list[Run]) -> str:
    out = [
        f"{rows[0].tasks} tasks with at least {rows[-1].attempts} runs each",
        "",
        "attempts   if independent   retry every failure   retry visible errors   all good",
    ]
    for r in rows:
        out.append(
            f"{r.attempts:8d}   {pct(r.if_independent):>14}   {pct(r.retry_every_failure):>19}   "
            f"{pct(r.retry_visible_errors):>20}   {pct(r.all_attempts_good):>8}"
        )
    unaudited = sum(r.truth is None for r in runs)
    if unaudited:
        out.append(
            f"note: {unaudited} of {len(runs)} runs have no audit, so the judge's verdict stands in "
            "for the truth and these numbers share its bias"
        )
    return "\n".join(out)


def hours(h: float) -> str:
    return (
        f"{h * 60:.0f} minutes" if h < 1 else f"{h:.1f} hours" if h < 72 else f"{h / 24:.1f} days"
    )


def show_alerts(a: argparse.Namespace) -> str:
    objective, judge = a.objective, alerts.Judge(a.judge_catches, a.judge_false_alarms)
    budget = 1 - objective
    healthy = budget / 2 if a.healthy is None else 1 - a.healthy
    degraded = min(1.0, budget * 3) if a.degraded is None else 1 - a.degraded
    seen_ok, seen_bad = judge.observed_bad(healthy), judge.observed_bad(degraded)
    out = [
        f"objective {pct(objective)}, {a.runs_per_day:g} runs a day",
        f"healthy   {pct(1 - healthy)} good, shows up as {pct(seen_ok)} bad",
        f"degraded  {pct(1 - degraded)} good, shows up as {pct(seen_bad)} bad",
        "",
        "SRE Workbook burn-rate alerts",
    ]
    for r in alerts.reach(objective, judge):
        x = r.alert
        if not r.can_fire:
            note = "can never fire"
        elif r.only_by_luck:
            note = f"even a total outage only looks {pct(judge.catches)} bad, so it fires by luck"
        else:
            note = "can fire"
        window = f"{x.long_hours:g}h" if x.long_hours < 72 else f"{x.long_hours / 24:g}d"
        out.append(
            f"  {x.severity:<6} {x.burn:>4g}x over {window:<3} needs {pct(r.threshold):>6} bad: {note}"
        )
    result = alerts.simulate(
        objective, a.runs_per_day, seen_ok, seen_bad, trials=a.trials, days=a.days
    )
    out += [
        "",
        f"Simulated over {a.trials} trials, {a.days:g} days healthy then {a.days:g} degraded",
    ]
    for name, o in result.items():
        found = f"caught {o.detected:.0%}"
        if o.median_hours is not None:
            found += f", median {hours(o.median_hours)}"
        out.append(
            f"  {name:<6} {found}; {o.false_per_30_days:.1f} false per 30 days while healthy"
        )
    if seen_ok >= budget:
        out.append(
            f"  note: with this judge a healthy agent looks like it burns {seen_ok / budget:.1f}x budget"
        )
    try:
        rule = alerts.design_points_rule(seen_ok, seen_bad, a.false_page_every * a.runs_per_day)
    except ValueError as e:
        return "\n".join(out + ["", f"No points rule: {e}"])
    to_page = rule.mean_runs_to_page(seen_bad)
    quiet = rule.mean_runs_to_page(seen_ok) / a.runs_per_day
    out += [
        "",
        "A points rule for the same job",
        (
            f"  bad run: +{rule.bad_points} points. good run: -1, never below 0. "
            f"page at {rule.page_at} and reset."
        ),
        (
            f"  pages after {to_page:.0f} runs on average once degraded "
            f"(about {hours(to_page / a.runs_per_day * 24)})"
        ),
        f"  one false page every {quiet:.0f} days on average while healthy",
    ]
    return "\n".join(out)


def run_demo() -> str:
    runs: list[Run] = demo.synthetic_runs()
    alert_args = argparse.Namespace(
        objective=0.9,
        runs_per_day=200.0,
        healthy=None,
        degraded=None,
        judge_catches=1.0,
        judge_false_alarms=0.0,
        trials=30,
        days=14.0,
        false_page_every=30.0,
    )
    return "\n".join(
        [
            "A synthetic support agent (invented data): 120 tickets, 5 runs each, a lenient judge.",
            "",
            "1. Is it meeting a 90% objective?   agent-slo-check check runs.jsonl --objective 90%",
            "",
            show_check(estimate.check(runs, 0.9)),
            "",
            "2. What would retries buy?   agent-slo-check retries runs.jsonl",
            "",
            show_retries(retries.retry_table(runs, 3), runs),
            "",
            "3. Would the alerts work?   agent-slo-check alerts --objective 90% --runs-per-day 200",
            "",
            show_alerts(alert_args),
        ]
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-slo-check", description="Can you trust your AI agent's SLO?"
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="is the agent meeting its objective, and can you tell?")
    c.add_argument("runs", help="JSONL or CSV file with one run per line")
    c.add_argument("--objective", type=fraction, required=True, help="for example 0.9 or 90%%")
    c.add_argument("--json", action="store_true", help="print the report as JSON")
    c.add_argument(
        "--gate", action="store_true", help="exit 1 if missed and 3 if it cannot tell, for CI"
    )

    a = sub.add_parser("alerts", help="will burn-rate alerts work at this objective and traffic?")
    a.add_argument("--objective", type=fraction, required=True)
    a.add_argument("--runs-per-day", type=positive, required=True)
    a.add_argument("--healthy", type=fraction, help="success rate when healthy")
    a.add_argument("--degraded", type=fraction, help="success rate you want to be paged for")
    a.add_argument("--judge-catches", type=fraction, default=1.0, help="bad runs it marks bad")
    a.add_argument(
        "--judge-false-alarms", type=fraction, default=0.0, help="good runs it marks bad"
    )
    a.add_argument("--false-page-every", type=positive, default=30.0, metavar="DAYS")
    a.add_argument("--trials", type=int, default=100)
    a.add_argument("--days", type=positive, default=14.0)

    r = sub.add_parser("retries", help="what would another attempt buy?")
    r.add_argument("runs")
    r.add_argument("--max-attempts", type=int, default=3)

    sub.add_parser("demo", help="run everything on synthetic data, offline")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "check":
            report = estimate.check(load(args.runs), args.objective)
            if args.json:
                data = dataclasses.asdict(report)
                data["budget_spent"] = report.budget_spent
                data["budget_spent_raw"] = report.budget_spent_raw
                print(json.dumps(data, indent=2))
            else:
                print(show_check(report))
            if args.gate:
                return {"MET": 0, "MISSED": 1}.get(report.verdict, 3)
        elif args.command == "alerts":
            if not 0 < args.objective < 1:
                raise ValueError("objective must be between 0 and 1, for example 0.9")
            print(show_alerts(args))
        elif args.command == "retries":
            data = load(args.runs)
            print(show_retries(retries.retry_table(data, args.max_attempts), data))
        else:
            print(run_demo())
    except FileNotFoundError as e:
        print(f"agent-slo-check: no such file: {e.filename}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"agent-slo-check: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
