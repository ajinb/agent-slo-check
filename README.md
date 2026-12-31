# agent-slo-check

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

**Can you trust your AI agent's SLO?**

Setting a target for an agent is easy. The number behind it is where things go wrong:

- **The judge is wrong sometimes.** Success is usually scored by an LLM or a heuristic, and its mistakes land in your error budget.
- **Runs are not independent.** Five runs of the same hard task tend to fail together, so 600 runs tell you less than 600 different tasks would.
- **Some alerts can never fire.** At a 90% objective, the usual 14.4x burn-rate page needs 144% of runs to be bad.
- **Retries miss quiet failures.** You can only retry a failure you noticed.

This tool checks all four from a file of runs. It has no dependencies, makes no network calls and needs no API key.

## Try it

```bash
git clone https://github.com/ajinb/agent-slo-check
cd agent-slo-check
pip install -e .
agent-slo-check demo
```

The demo uses invented data: a support agent, 120 tickets, 5 runs each, and a lenient judge.

## 1. Is the agent meeting its objective?

```bash
agent-slo-check check examples/support-agent.jsonl --objective 90%
```

```
objective              90.0%
runs                   600 across 120 tasks, worth about 112 independent runs
judge says             86.5% good
after  148 audits      81.4% good
judged good, was bad   8.9%
judged bad, was good   19.1%
judge catches          58.6% of bad runs
judge false alarms     3.2% of good runs
95% interval           72.8% to 88.2%
error budget spent     1.9x (the judge alone would say 1.4x)
verdict                MISSED
```

The judge says 86.5%. The audits say it passes some bad runs and fails some good ones, and the interval shows how sure you can be. The "112 independent runs" covers both problems: repeated tasks, and a judge that only 148 audits can vouch for. The verdict is `MET`, `MISSED` or `CANNOT TELL`. Add `--gate` in CI to exit 1 on a miss and 3 when there isn't enough evidence.

## 2. Would the alerts work?

```bash
agent-slo-check alerts --objective 90% --runs-per-day 200 --healthy 95% --degraded 70%
```

```
objective 90.0%, 200 runs a day
healthy   95.0% good, shows up as 5.0% bad
degraded  70.0% good, shows up as 30.0% bad

SRE Workbook burn-rate alerts
  page   14.4x over 1h  needs 144.0% bad: can never fire
  page      6x over 6h  needs  60.0% bad: can fire
  ticket    1x over 3d  needs  10.0% bad: can fire

Simulated over 100 trials, 14 days healthy then 14 degraded
  page   caught 2%, median 10.1 days; 0.0 false per 30 days while healthy
  ticket caught 100%, median 13.7 hours; 0.0 false per 30 days while healthy

A points rule for the same job
  bad run: +6 points. good run: -1, never below 0. page at 22 and reset.
  pages after 19 runs on average once degraded (about 2.3 hours)
  one false page every 31 days on average while healthy
```

The first part checks the three alerts Google's SRE Workbook recommends as a starting point (chapter 5, table 5-8). The Workbook itself says the fast page could never fire at a 90% target. Below about 93.1%, even a total outage can't set it off.

The points rule at the end is a CUSUM chart with whole numbers. It needs one counter and no time windows, so it suits low traffic. Its averages are exact, not simulated.

If your judge makes mistakes, pass them in, for example `--judge-catches 80% --judge-false-alarms 5%`. The `check` command estimates both from your audits.

## 3. What would another attempt buy?

```bash
agent-slo-check retries examples/support-agent.jsonl
```

```
120 tasks with at least 3 runs each

attempts   if independent   retry every failure   retry visible errors   all good
       1            86.5%                 86.5%                  86.5%      86.5%
       2            98.2%                 95.8%                  88.9%      77.2%
       3            99.8%                 98.3%                  89.1%      70.6%
note: 452 of 600 runs have no audit, so the judge's verdict stands in for the truth and these numbers share its bias
```

- **if independent** is the textbook `1 - (1 - p)^k`.
- **retry every failure** is the best case. It needs something that knows each run failed.
- **retry visible errors** retries only runs that failed out loud. A wrong answer that looked fine is accepted.
- **all good** is the chance that every attempt works, often written pass^k.

## Your data

One run per line, as JSONL or CSV:

```json
{"task": "ticket-041", "judged": "good", "truth": "bad", "errored": false}
```

| Field | Needed | Meaning |
|---|---|---|
| `task` | yes | What was attempted. Give repeated runs of the same task the same value |
| `judged` | yes, unless `truth` is set | What your everyday signal says |
| `truth` | for audited runs | What a careful check says |
| `errored` | for `retries` | The run failed in a way the caller could see |

**Pick audits at random** within the runs judged good, and at random within the runs judged bad. The two rates can differ. Auditing only the runs that looked suspicious will bias the result.

## Do the intervals hold up?

`python examples/coverage.py 1000` simulates agents with a known success rate and counts how often each 95% interval contains it:

```
1000 trials per row, 95% intervals

true rate  agreement  tasks x runs  judge passes good/bad     raw  audited   tool  width
      80%       0.33    150 x 5              95% / 60%         0.1%    92.7%  96.2%  0.135
      80%       0.00    750 x 1              95% / 60%         0.0%    96.3%  96.3%  0.115
      95%       0.33    150 x 5              97% / 50%        91.4%    93.5%  97.3%  0.073
      95%       0.60     60 x 10             97% / 50%        79.8%    85.7%  98.7%  0.118
      50%       0.60     60 x 10             95% / 30%         1.1%    79.8%  95.9%  0.244
      99%       0.20    200 x 5              98% / 50%        10.6%    98.1%  99.0%  0.040
      90%       0.33     25 x 8             100% / 0%         68.3%    92.3%  99.7%  0.236
```

`raw` is the judge's score with the usual binomial interval. `audited` uses the audits but treats repeated tasks as independent. `tool` is what this reports. It runs wide with few tasks (99.7% at 25 tasks), so it will say `CANNOT TELL` more often than it strictly has to.

## Limits

- It treats `truth` as correct. If your auditors disagree with each other, that error is not in the interval.
- It describes the runs you gave it. If production tasks differ from those, so will the success rate.
- `alerts` assumes runs arrive at random and fail independently. Failures that come in bursts will cause more false pages than it says.
- `retries` assumes attempts are separate. A retry that repeats a side effect, such as a second refund, is a cost it does not count.

## Related tools

- [agent-sre](https://microsoft.github.io/agent-governance-toolkit/tutorials/05-agent-reliability/), in Microsoft's Agent Governance Toolkit, tracks SLOs and error budgets at runtime, with circuit breakers and cost limits.
- [sloeval](https://github.com/abhinavcdev/sloeval) turns an SLO spec for LLM systems into Prometheus rules and Grafana dashboards.
- [eval-compare](https://github.com/ajinb/eval-compare) compares two eval runs case by case.

Those run or compare your SLOs. This one checks whether the numbers can support them.

## Background

- [What Is Agent Reliability Engineering?](https://cloudandsre.com/blog/what-is-agent-reliability-engineering/) One bug, ten attempts, five fixes ([video](https://youtu.be/Qrw-ZdAZRmU)).
- [90% of the Agent's Runs Finished. Fewer Than Half Worked.](https://cloudandsre.com/blog/agent-sli-finished-is-not-worked/) Why the signal matters more than the target ([video](https://youtu.be/L0K6KqYtYRU)).

## Method

- Success rate: two-phase (double) sampling, with the judge as the cheap first phase and audits as the second.
- Interval: variance from per-task totals, turned into an effective sample size, then an exact binomial interval at that size (Korn and Graubard, 1998).
- Points rule: Bernoulli CUSUM with integer scores. Average run lengths come from solving the chain directly.
- Retries: averages over every order of the runs each task already has, so nothing is resampled.

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
```

Apache-2.0. Built by [Ajin Baby](https://github.com/ajinb), who writes at [cloudandsre.com](https://cloudandsre.com).
