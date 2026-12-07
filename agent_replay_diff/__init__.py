"""agent_replay_diff — replay agent trajectories, diff tool-call sequences,
and quantify run-to-run flakiness. Stdlib only."""

from .trajectory import Step, Trajectory, load_trajectories, save_trajectory
from .diff import diff_trajectories, SequenceDiff, step_diff_report
from .replay import replay, ReplayReport
from .metrics import outcome_flake_rate, tool_sequence_edit_distance, first_divergence_index

__all__ = [
    "Step",
    "Trajectory",
    "load_trajectories",
    "save_trajectory",
    "diff_trajectories",
    "SequenceDiff",
    "step_diff_report",
    "replay",
    "ReplayReport",
    "outcome_flake_rate",
    "tool_sequence_edit_distance",
    "first_divergence_index",
]
