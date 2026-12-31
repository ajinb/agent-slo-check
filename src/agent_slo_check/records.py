"""Agent runs, and how to read them from JSONL or CSV."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

GOOD = {"good", "pass", "passed", "true", "yes", "ok", "1", "1.0"}
BAD = {"bad", "fail", "failed", "false", "no", "0", "0.0"}


@dataclass(frozen=True)
class Run:
    """One agent run.

    task     what was attempted. Runs of the same task tend to fail together.
    judged   what your everyday signal says: an LLM judge, a heuristic, "it finished".
    truth    what a careful check says, for the runs that had one. None means not audited.
    errored  the run failed in a way the caller could see (exception, timeout, gave up).
    """

    task: str
    judged: bool
    truth: bool | None = None
    errored: bool = False


def _flag(value: object, field: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "":
        return None
    if text in GOOD:
        return True
    if text in BAD:
        return False
    raise ValueError(f"{field}: expected good/bad or true/false, got {value!r}")


def from_rows(rows: Iterable[tuple[int, dict]]) -> list[Run]:
    out = []
    for line, row in rows:
        try:
            if not isinstance(row, dict):
                raise ValueError("expected an object with named fields")  # noqa: TRY004
            task = row.get("task")
            if task is None or str(task).strip() == "":
                raise ValueError("task is missing")
            judged, truth = _flag(row.get("judged"), "judged"), _flag(row.get("truth"), "truth")
            if judged is None:
                judged = truth
            if judged is None:
                raise ValueError("needs judged or truth")
            errored = bool(_flag(row.get("errored"), "errored"))
        except ValueError as e:
            raise ValueError(f"line {line}: {e}") from None
        out.append(Run(str(task), judged, truth, errored))
    return out


def load(path: str) -> list[Run]:
    p = Path(path)
    with p.open(newline="", encoding="utf-8") as f:
        if p.suffix.lower() == ".csv":
            reader = csv.DictReader(f)
            return from_rows((reader.line_num, row) for row in reader)
        rows = []
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as e:
                raise ValueError(f"line {i}: not valid JSON ({e.msg})") from None
        return from_rows(rows)


def by_task(runs: Iterable[Run]) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = {}
    for r in runs:
        groups.setdefault(r.task, []).append(r)
    return groups
