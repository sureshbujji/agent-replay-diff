"""A tiny deterministic-with-seed coding-assistant simulator.

The agent answers arithmetic questions with two tools, ``calc`` and
``lookup``. With probability ``flake_p`` it takes a distracting detour
(calls ``lookup`` first, or passes rounded/wrong args), which QA can use to
measure flakiness. The simulator is seeded, so every run is reproducible.

This stands in for a real LLM agent: replay.py records its trajectories and
re-runs them to quantify non-determinism, with zero API keys or network.
"""

from __future__ import annotations

import random
import re

from .trajectory import Step, Trajectory


def calc(a, b, op):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b if b else float("inf")
    raise ValueError(op)


_FAKE_INDEX = {
    "pi": "3.14159",
    "e": "2.71828",
    "answer": "42",
}


def lookup(query):
    return _FAKE_INDEX.get(query.strip().lower(), "no results")


TOOLS = {"calc": calc, "lookup": lookup}


class SimAgent:
    """Seeded toy agent. ``flake_p`` = probability of a flaky deviation."""

    def __init__(self, flake_p: float = 0.0, seed: int = 0):
        self.flake_p = flake_p
        self.rng = random.Random(seed)

    def run(self, task_id: str, question: str, expected: str) -> Trajectory:
        steps: list = []
        thought = f"Solving: {question}"
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", question)
        if not match:
            steps.append(Step(thought=thought, tool_name="lookup",
                              tool_args={"query": question},
                              tool_result=lookup(question),
                              is_final_answer=True))
            return Trajectory(task_id=task_id, expected_outcome=expected, steps=steps)

        a, op, b = float(match.group(1)), match.group(2), float(match.group(3))
        # Flaky detour: pointless lookup before computing (extra tool call,
        # outcome unchanged) — models agents that wander before converging.
        if self.rng.random() < self.flake_p:
            q = "pi"
            steps.append(Step(thought="Let me look something up first (detour)",
                              tool_name="lookup", tool_args={"query": q},
                              tool_result=lookup(q)))
        # Flaky args: sometimes the agent rounds operands (wrong answer).
        if self.rng.random() < self.flake_p:
            aa, bb = round(a), round(b)
            thought_calc = "Rounding for speed"
        else:
            aa, bb = a, b
            thought_calc = "Computing directly"
        try:
            result = calc(aa, bb, op)
            result_s = "%.6g" % result  # normalize float repr (7.7700..5 -> 7.77)
        except Exception as exc:  # pragma: no cover - defensive
            result_s = f"error: {exc}"
        steps.append(Step(thought=thought_calc, tool_name="calc",
                          tool_args={"a": aa, "b": bb, "op": op},
                          tool_result=result_s))
        steps.append(Step(thought="Done", tool_name="answer",
                          tool_args={"text": result_s}, tool_result=result_s,
                          is_final_answer=True))
        return Trajectory(task_id=task_id, expected_outcome=expected, steps=steps)
