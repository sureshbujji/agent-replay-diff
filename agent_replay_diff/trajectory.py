"""Trajectory model: one recorded agent run = ordered steps of
(thought, tool_name, tool_args, tool_result, final answer)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Step:
    thought: str
    tool_name: str
    tool_args: dict = field(default_factory=dict)
    tool_result: str = ""
    is_final_answer: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        return cls(
            thought=d.get("thought", ""),
            tool_name=d.get("tool_name", ""),
            tool_args=d.get("tool_args", {}),
            tool_result=d.get("tool_result", ""),
            is_final_answer=d.get("is_final_answer", False),
        )


@dataclass
class Trajectory:
    task_id: str
    expected_outcome: str = ""
    steps: list = field(default_factory=list)

    @property
    def tool_sequence(self) -> list:
        """Tool names in call order, excluding the final-answer step."""
        return [s.tool_name for s in self.steps if not s.is_final_answer]

    @property
    def final_answer(self) -> str:
        for s in reversed(self.steps):
            if s.is_final_answer:
                return s.tool_result
        return ""

    @property
    def outcome(self) -> str:
        """Outcome used for flake detection: PASS / FAIL vs expected."""
        if not self.expected_outcome:
            return self.final_answer
        return "PASS" if self.final_answer == self.expected_outcome else "FAIL"

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "expected_outcome": self.expected_outcome,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            task_id=d["task_id"],
            expected_outcome=d.get("expected_outcome", ""),
            steps=[Step.from_dict(s) for s in d.get("steps", [])],
        )


def save_trajectory(traj: Trajectory, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(traj.to_dict(), f, indent=2)


def load_trajectories(path: str) -> list:
    """Load one trajectory (dict) or many (JSONL / list) from *path*."""
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if path.endswith(".jsonl"):
        return [Trajectory.from_dict(json.loads(line)) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return [Trajectory.from_dict(d) for d in data]
    return [Trajectory.from_dict(data)]
