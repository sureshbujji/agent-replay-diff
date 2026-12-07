"""Replay: run the same agent task K times under different seeds and
quantify flakiness. Deterministic given the seed list."""

from __future__ import annotations

from dataclasses import dataclass, field

from .diff import diff_trajectories
from .metrics import outcome_flake_rate, tool_sequence_edit_distance, first_divergence_index
from .trajectory import Trajectory


@dataclass
class ReplayReport:
    task_id: str
    runs: int
    outcome_flake_rate: float
    mean_sequence_distance: float     # vs the baseline (first) trajectory
    mean_first_divergence: float | None
    flaky_step_counts: dict = field(default_factory=dict)  # step index -> #runs diverged there

    def to_text(self) -> str:
        fdiv = "n/a" if self.mean_first_divergence is None else f"{self.mean_first_divergence:.1f}"
        lines = [
            f"task: {self.task_id}  runs: {self.runs}",
            f"outcome_flake_rate:     {self.outcome_flake_rate:.3f}",
            f"mean_sequence_distance: {self.mean_sequence_distance:.3f}  (0 = identical tool sequences)",
            f"mean_first_divergence:  {fdiv}  (earliest step that differs from baseline)",
        ]
        if self.flaky_step_counts:
            hot = sorted(self.flaky_step_counts.items())
            lines.append("flaky steps: " + ", ".join(f"step {i}: {c}/{self.runs}" for i, c in hot))
        return "\n".join(lines)


def replay(agent_factory, task_id: str, question: str, expected: str,
           runs: int = 20, base_seed: int = 0) -> tuple:
    """Run *runs* trajectories, baseline = run 0. Returns (report, trajectories)."""
    trajs = [agent_factory(seed=base_seed + k).run(task_id, question, expected)
             for k in range(runs)]
    baseline = trajs[0]
    dists, fdivs, flaky_counts = [], [], {}
    for t in trajs[1:]:
        d = diff_trajectories(baseline, t)
        dists.append(d.normalized_distance)
        fd = first_divergence_index(baseline, t)
        if fd is not None:
            fdivs.append(fd)
            flaky_counts[fd] = flaky_counts.get(fd, 0) + 1
    report = ReplayReport(
        task_id=task_id,
        runs=runs,
        outcome_flake_rate=outcome_flake_rate(trajs),
        mean_sequence_distance=sum(dists) / len(dists) if dists else 0.0,
        mean_first_divergence=(sum(fdivs) / len(fdivs)) if fdivs else None,
        flaky_step_counts=flaky_counts,
    )
    return report, trajs
