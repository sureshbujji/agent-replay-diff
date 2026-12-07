"""Aggregate metrics over replayed trajectories."""

from __future__ import annotations

from collections import Counter

from .diff import diff_trajectories
from .trajectory import Trajectory


def outcome_flake_rate(trajs: list) -> float:
    """Fraction of runs whose outcome differs from the majority outcome."""
    if not trajs:
        return 0.0
    counts = Counter(t.outcome for t in trajs)
    majority = counts.most_common(1)[0][1]
    return 1.0 - majority / len(trajs)


def tool_sequence_edit_distance(a: Trajectory, b: Trajectory) -> float:
    """Normalized edit distance of tool-call sequences (0 = identical)."""
    return diff_trajectories(a, b).normalized_distance


def first_divergence_index(baseline: Trajectory, candidate: Trajectory) -> int | None:
    """Index of the first step where *candidate* differs from *baseline*."""
    return diff_trajectories(baseline, candidate).first_divergence
