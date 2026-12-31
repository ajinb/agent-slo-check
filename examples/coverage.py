"""Do the 95% intervals contain the truth 95% of the time?

Simulates agents with a known success rate, a judge with known errors and repeated tasks, then
counts how often three intervals contain the truth:

  raw       the judge's score with the usual binomial interval (what a dashboard implies)
  audited   audits used, but repeated tasks treated as independent runs
  tool      what agent-slo-check reports

Run: python examples/coverage.py [trials]
"""

import random
import sys
from concurrent.futures import ProcessPoolExecutor

from agent_slo_check.estimate import check
from agent_slo_check.records import Run

TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SCENARIOS = [  # true rate, agreement within a task, tasks, runs per task, judge passes good/bad
    (0.80, 0.33, 150, 5, 0.95, 0.60),
    (0.80, 0.00, 750, 1, 0.95, 0.60),
    (0.95, 0.33, 150, 5, 0.97, 0.50),
    (0.95, 0.60, 60, 10, 0.97, 0.50),
    (0.50, 0.60, 60, 10, 0.95, 0.30),
    (0.99, 0.20, 200, 5, 0.98, 0.50),
    (0.90, 0.33, 25, 8, 1.00, 0.00),
]


def draw(rng, rate, rho, tasks, per_task, pass_good, pass_bad):
    out = []
    for t in range(tasks):
        p = rate if rho == 0 else rng.betavariate(rate * (1 / rho - 1), (1 - rate) * (1 / rho - 1))
        for _ in range(per_task):
            good = rng.random() < p
            judged = rng.random() < (pass_good if good else pass_bad)
            audit = rng.random() < (0.2 if judged else 0.5)
            out.append(Run(str(t), judged, good if audit else None))
    return out


def row(i):
    sc = SCENARIOS[i]
    rate, rho, tasks, per_task, pg, pb = sc
    rng = random.Random(1000 + i)
    raw = naive = tool = width = 0.0
    for _ in range(TRIALS):
        runs = draw(rng, *sc)
        r = check(runs, 0.9)
        # Same data with every run given its own task name: clustering is ignored.
        f = check([Run(str(j), x.judged, x.truth) for j, x in enumerate(runs)], 0.9)
        half = 1.96 * (r.raw * (1 - r.raw) / len(runs)) ** 0.5
        raw += abs(r.raw - rate) <= half
        naive += f.low <= rate <= f.high
        tool += r.low <= rate <= r.high
        width += r.high - r.low
    n = TRIALS
    return (
        f"{rate:9.0%}  {rho:9.2f}  {tasks:5d} x {per_task:<4d}  {pg:12.0%} / {pb:<8.0%}"
        f"  {raw / n:6.1%}  {naive / n:7.1%}  {tool / n:5.1%}  {width / n:5.3f}"
    )


def main():
    print(f"{TRIALS} trials per row, 95% intervals\n")
    print(
        "true rate  agreement  tasks x runs  judge passes good/bad     raw  audited   tool  width"
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        for line in pool.map(row, range(len(SCENARIOS))):
            print(line)


if __name__ == "__main__":
    main()
