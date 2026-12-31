"""A synthetic support agent, so the tool can be tried with no data and no API key."""

from __future__ import annotations

import json
import random

from .records import Run


def synthetic_runs(tasks: int = 120, per_task: int = 5, seed: int = 7) -> list[Run]:
    """An invented agent that succeeds about 82% of the time, scored by a lenient judge.

    Some tasks are much harder than others. One failure in five is visible (an error or a
    timeout) and the rest look like normal answers. The judge passes 95% of good runs and 55%
    of silent failures. 20% of runs judged good and 50% of runs judged bad are audited.
    """
    rng = random.Random(seed)
    out = []
    for t in range(tasks):
        p = rng.betavariate(0.82 * 1.5, 0.18 * 1.5)
        for _ in range(per_task):
            good = rng.random() < p
            errored = not good and rng.random() < 0.2
            judged = not errored and rng.random() < (0.95 if good else 0.55)
            audit = rng.random() < (0.2 if judged else 0.5)
            out.append(Run(f"ticket-{t:03d}", judged, good if audit else None, errored))
    return out


def as_jsonl(runs: list[Run]) -> str:
    lines = []
    for r in runs:
        row = {"task": r.task, "judged": "good" if r.judged else "bad"}
        if r.truth is not None:
            row["truth"] = "good" if r.truth else "bad"
        if r.errored:
            row["errored"] = True
        lines.append(json.dumps(row))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(as_jsonl(synthetic_runs()), end="")
