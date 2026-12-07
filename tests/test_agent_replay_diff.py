"""Tests for agent_replay_diff. All deterministic — no network, no API keys."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_replay_diff import (  # noqa: E402
    Step,
    Trajectory,
    diff_trajectories,
    first_divergence_index,
    load_trajectories,
    outcome_flake_rate,
    replay,
    save_trajectory,
    step_diff_report,
    tool_sequence_edit_distance,
)
from agent_replay_diff.sim_agent import SimAgent  # noqa: E402


def make_traj(tool_calls, final="ok", expected="ok", task_id="t"):
    steps = [Step(thought="", tool_name=name, tool_args=args, tool_result="r")
             for name, args in tool_calls]
    steps.append(Step(thought="", tool_name="answer", tool_args={"text": final},
                      tool_result=final, is_final_answer=True))
    return Trajectory(task_id=task_id, expected_outcome=expected, steps=steps)


def test_diff_identical_trajectories():
    a = make_traj([("calc", {"a": 1}), ("lookup", {"q": "x"})])
    b = make_traj([("calc", {"a": 1}), ("lookup", {"q": "x"})])
    d = diff_trajectories(a, b)
    assert d.normalized_distance == 0.0
    assert d.first_divergence is None
    assert d.arg_diffs == []
    assert first_divergence_index(a, b) is None


def test_diff_arg_change_flagged():
    a = make_traj([("calc", {"a": 1, "b": 2})])
    b = make_traj([("calc", {"a": 1, "b": 3})])
    d = diff_trajectories(a, b)
    assert d.normalized_distance == 0.0  # structure identical
    assert len(d.arg_diffs) == 1
    idx, key, va, vb = d.arg_diffs[0]
    assert (idx, key, va, vb) == (0, "b", 2, 3)
    assert first_divergence_index(a, b) == 0
    report = step_diff_report(a, b, d)
    assert "arg 'b'" in report


def test_diff_extra_tool_call():
    a = make_traj([("calc", {})])
    b = make_traj([("lookup", {}), ("calc", {})])
    d = diff_trajectories(a, b)
    assert d.insertions == 1
    assert d.normalized_distance == 0.5  # 1 edit over max(1, 2)
    assert first_divergence_index(a, b) == 1  # candidate insertion past baseline end


def test_diff_tool_substitution():
    a = make_traj([("calc", {}), ("lookup", {})])
    b = make_traj([("calc", {}), ("search", {})])
    d = diff_trajectories(a, b)
    assert d.divergent == 1 and d.matches == 1
    assert d.normalized_distance == 0.5
    assert first_divergence_index(a, b) == 1


def test_outcome_flake_rate():
    trajs = [make_traj([], final=f, expected="ok") for f in ["ok", "ok", "bad", "ok"]]
    assert outcome_flake_rate(trajs) == 0.25
    assert outcome_flake_rate([make_traj([], final="ok", expected="ok")]) == 0.0
    assert outcome_flake_rate([]) == 0.0


def test_tool_sequence_edit_distance_symmetric():
    a = make_traj([("calc", {}), ("lookup", {})])
    b = make_traj([("calc", {})])
    assert tool_sequence_edit_distance(a, b) == tool_sequence_edit_distance(b, a) == 0.5


def test_replay_deterministic_agent_has_zero_flake():
    report, trajs = replay(lambda seed: SimAgent(flake_p=0.0, seed=seed),
                           "t", "What is 3.7 * 2.1?", "7.77", runs=10, base_seed=7)
    assert report.outcome_flake_rate == 0.0
    assert report.mean_sequence_distance == 0.0
    assert report.mean_first_divergence is None
    assert len(trajs) == 10
    assert all(t.outcome == "PASS" for t in trajs)


def test_replay_flaky_agent_detected():
    report, trajs = replay(lambda seed: SimAgent(flake_p=0.9, seed=seed),
                           "t", "What is 3.7 * 2.1?", "7.77", runs=10, base_seed=7)
    # heavy flakiness: wrong (rounded) answers fail against the true expected
    assert report.outcome_flake_rate > 0.0
    assert report.mean_sequence_distance > 0.0  # detour lookup added
    assert report.mean_first_divergence is not None


def test_replay_report_text():
    report, _ = replay(lambda seed: SimAgent(flake_p=0.0, seed=seed),
                       "t", "What is 2 + 2?", "4", runs=5, base_seed=1)
    text = report.to_text()
    assert "outcome_flake_rate" in text and "runs: 5" in text


def test_trajectory_roundtrip_json_and_jsonl():
    a = make_traj([("calc", {"a": 1})], final="1", expected="1", task_id="x")
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "one.json")
        save_trajectory(a, p1)
        (back,) = load_trajectories(p1)
        assert back.task_id == "x" and back.final_answer == "1"
        p2 = os.path.join(td, "two.jsonl")
        with open(p2, "w") as f:
            f.write(json.dumps(a.to_dict()) + "\n" + json.dumps(a.to_dict()) + "\n")
        assert len(load_trajectories(p2)) == 2


def test_sim_agent_seeded_reproducible():
    t1 = SimAgent(flake_p=0.5, seed=42).run("t", "What is 3.7 * 2.1?", "7.77")
    t2 = SimAgent(flake_p=0.5, seed=42).run("t", "What is 3.7 * 2.1?", "7.77")
    assert [s.tool_name for s in t1.steps] == [s.tool_name for s in t2.steps]
    assert t1.final_answer == t2.final_answer
    # unknown question -> single lookup step doubles as the final answer
    t3 = SimAgent(seed=1).run("q", "pi", "3.14159")
    assert t3.tool_sequence == [] and t3.final_answer == "3.14159"
