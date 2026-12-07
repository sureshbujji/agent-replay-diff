# agent-replay-diff — Replay Agent Trajectories, Diff Tool Calls, Measure Flakiness

A QA harness for a question every agent team eventually asks: *"is my agent
flaky, or is it just this run?"* `agent-replay-diff` replays the same agent
task K times under different seeds, diffs the tool-call trajectories
step-by-step against a baseline, and reports **outcome flake rate**,
**tool-sequence divergence**, and **which steps diverge first**.

No API keys, no network, no models: a seeded toy coding-assistant simulator
(`agent_replay_diff/sim_agent.py`) stands in for the LLM agent, so every
number below is bit-for-bit reproducible. Point `replay()` at your own agent
and trajectory logs for the real thing.

## What it does

- `agent_replay_diff/trajectory.py` — `Trajectory` / `Step` model: ordered
  `(thought, tool_name, tool_args, tool_result)` steps plus a final answer;
  JSON and JSONL save/load.
- `agent_replay_diff/diff.py` — LCS-based alignment of two tool-call
  sequences: matched / substituted / inserted / deleted steps, argument-level
  diffs (`arg 'b': 2.1 -> 2`), normalized edit distance, first-divergence
  index.
- `agent_replay_diff/replay.py` — run one task K times under different seeds;
  builds a `ReplayReport` with outcome flake rate (fraction of runs disagreeing
  with the majority outcome), mean normalized sequence distance vs baseline,
  mean first-divergence step, and per-step flake counts ("which tool call is
  the flaky one").
- `agent_replay_diff/sim_agent.py` — seeded toy agent with a `flake_p` knob:
  at high flakiness it takes pointless `lookup` detours (structural flake) and
  rounds operands (argument flake → wrong answers).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py        # replay 3 tasks x 25 runs at flake_p 0.0 and 0.4
pytest -q            # 11 tests
```

`run.py` saves replayed trajectories to `trajectories/` and the aggregate
numbers to `results/summary.json`.

## Results (25 runs per task, seeds 1000–1024)

| task | flake_p | outcome flake | mean sequence distance | first divergence (avg) |
| ---- | ------- | ------------- | ---------------------- | ---------------------- |
| arith-1 (`3.7 * 2.1`) | 0.0 | 0.000 | 0.000 | n/a |
| arith-2 (`100 / 4.0`) | 0.0 | 0.000 | 0.000 | n/a |
| arith-3 (`12.5 + 8.75`) | 0.0 | 0.000 | 0.000 | n/a |
| arith-1 (`3.7 * 2.1`) | 0.4 | 0.400 | 0.208 | step 0.7 |
| arith-2 (`100 / 4.0`) | 0.4 | 0.000 | 0.208 | step 1.0 |
| arith-3 (`12.5 + 8.75`) | 0.4 | 0.400 | 0.208 | step 0.7 |

The interesting row is **arith-2 at flake_p 0.4**: outcome flake is *zero*
(rounding 100 and 4.0 changes nothing) yet the sequence distance is 0.208 —
the agent wanders through pointless `lookup` detours before converging. An
outcome-only eval would call this agent stable; the trajectory diff shows it
isn't. Example captured diff:

```
baseline: arith-1 (1 tool calls)
candidate: arith-1 (1 tool calls)
matched=1 divergent=0 insertions=0 deletions=0 normalized_distance=0.00
  step 0 arg 'a': 3.7 -> 4
  step 0 arg 'b': 2.1 -> 2
```

Structural distance is zero here, but the argument-level diff catches the
rounded operands that produced the wrong answer (`8` instead of `7.77`).

## Using it on a real agent

1. Record trajectories: wrap your agent loop to emit
   `Trajectory(task_id, expected_outcome, steps)` and `save_trajectory()` them
   as JSONL.
2. Call `replay(agent_factory, task_id, question, expected, runs=N)` where
   `agent_factory(seed)` returns a fresh agent — vary temperature or seed per
   run.
3. Read the report: fix steps with the highest flake counts first; assert
   `outcome_flake_rate == 0` in CI for regression gating.

## License

MIT — see [LICENSE](LICENSE).
