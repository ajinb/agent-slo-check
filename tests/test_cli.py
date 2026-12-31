import json

import pytest

from agent_slo_check import cli
from agent_slo_check.records import load


def write(tmp_path, rows, name="runs.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def test_load_jsonl_and_csv(tmp_path):
    p = write(
        tmp_path, [{"task": "a", "judged": "good", "truth": False}, {"task": "b", "judged": 0}]
    )
    a, b = load(p)
    assert (a.judged, a.truth, b.judged, b.truth) == (True, False, False, None)
    c = tmp_path / "runs.csv"
    c.write_text("task,judged,truth,errored\na,pass,,false\nb,fail,bad,true\n")
    a, b = load(str(c))
    assert (a.judged, a.truth, a.errored) == (True, None, False)
    assert (b.judged, b.truth, b.errored) == (False, False, True)


def test_truth_alone_is_enough(tmp_path):
    (a,) = load(write(tmp_path, [{"task": "a", "truth": True}]))
    assert a.judged is True


def test_bad_rows_name_the_line(tmp_path):
    with pytest.raises(ValueError, match="line 2"):
        load(write(tmp_path, [{"task": "a", "judged": True}, {"judged": True}]))
    with pytest.raises(ValueError, match="line 1.*maybe"):
        load(write(tmp_path, [{"task": "a", "judged": "maybe"}]))


def test_check_command_and_gate(tmp_path, capsys):
    p = write(tmp_path, [{"task": str(i), "judged": i % 2 == 0} for i in range(400)])
    assert cli.main(["check", p, "--objective", "0.9"]) == 0
    assert "MISSED" in capsys.readouterr().out
    assert cli.main(["check", p, "--objective", "0.9", "--gate"]) == 1
    p = write(tmp_path, [{"task": str(i), "judged": True} for i in range(10)])
    assert cli.main(["check", p, "--objective", "0.9", "--gate"]) == 3


def test_check_json(tmp_path, capsys):
    p = write(tmp_path, [{"task": str(i), "judged": True} for i in range(400)])
    cli.main(["check", p, "--objective", "0.9", "--json"])
    assert json.loads(capsys.readouterr().out)["verdict"] == "MET"


def test_alerts_command(capsys):
    args = ["alerts", "--objective", "0.9", "--runs-per-day", "200", "--trials", "5"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "can never fire" in out
    assert "points" in out


def test_percentages_are_accepted_for_objectives(capsys):
    assert cli.main(["alerts", "--objective", "90%", "--runs-per-day", "200", "--trials", "3"]) == 0


def test_missing_file_is_a_clean_error(capsys):
    assert cli.main(["check", "nope.jsonl", "--objective", "0.9"]) == 2
    assert "nope.jsonl" in capsys.readouterr().err


def test_demo_runs(capsys):
    assert cli.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "synthetic" in out


def test_retries_says_when_the_judge_stands_in_for_the_truth(tmp_path, capsys):
    p = write(tmp_path, [{"task": "a", "judged": True}] * 3)
    assert cli.main(["retries", p]) == 0
    assert "3 of 3 runs have no audit" in capsys.readouterr().out
    p = write(tmp_path, [{"task": "a", "truth": True}] * 3)
    cli.main(["retries", p])
    assert "no audit" not in capsys.readouterr().out
