"""Diff two trajectories step-by-step: align tool-call sequences, flag
divergent steps, and surface argument-level differences."""

from __future__ import annotations

from dataclasses import dataclass, field

from .trajectory import Trajectory


def _args_diff(a: dict, b: dict) -> dict:
    """Return {key: (value_in_a, value_in_b)} for differing entries."""
    diffs = {}
    for key in sorted(set(a) | set(b)):
        if a.get(key) != b.get(key):
            diffs[key] = (a.get(key), b.get(key))
    return diffs


def _lcs_ops(a: list, b: list) -> list:
    """Opcode list aligning a->b: (op, i, j) with op in match/div/del/ins."""
    n, m = len(a), len(b)
    # LCS dynamic programming on tool-name equality
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    ops, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            ops.append(("match", i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            ops.append(("del", i, None))
            i += 1
        else:
            ops.append(("ins", None, j))
            j += 1
    while i < n:
        ops.append(("del", i, None))
        i += 1
    while j < m:
        ops.append(("ins", None, j))
        j += 1
    # Pair adjacent del/ins as substitution ("div")
    merged = []
    k = 0
    while k < len(ops):
        op, i, j = ops[k]
        if op == "del" and k + 1 < len(ops) and ops[k + 1][0] == "ins":
            merged.append(("div", i, ops[k + 1][2]))
            k += 2
        else:
            merged.append(ops[k])
            k += 1
    return merged


@dataclass
class SequenceDiff:
    baseline_steps: int
    candidate_steps: int
    matches: int
    divergent: int           # substitutions
    insertions: int
    deletions: int
    arg_diffs: list = field(default_factory=list)  # [(step_index, key, val_a, val_b)]
    first_divergence: int | None = None

    @property
    def normalized_distance(self) -> float:
        denom = max(self.baseline_steps, self.candidate_steps, 1)
        return (self.divergent + self.insertions + self.deletions) / denom


def diff_trajectories(baseline: Trajectory, candidate: Trajectory) -> SequenceDiff:
    a_seq = baseline.tool_sequence
    b_seq = candidate.tool_sequence
    diff = SequenceDiff(baseline_steps=len(a_seq), candidate_steps=len(b_seq),
                        matches=0, divergent=0, insertions=0, deletions=0)
    for op, i, j in _lcs_ops(a_seq, b_seq):
        if op == "match":
            diff.matches += 1
            a_step = baseline.steps[i]
            b_step = candidate.steps[j]
            for key, (va, vb) in _args_diff(a_step.tool_args, b_step.tool_args).items():
                diff.arg_diffs.append((i, key, va, vb))
                if diff.first_divergence is None:
                    diff.first_divergence = i
        elif op == "div":
            diff.divergent += 1
            if diff.first_divergence is None:
                diff.first_divergence = i
        elif op == "del":
            diff.deletions += 1
            if diff.first_divergence is None:
                diff.first_divergence = i
        else:
            diff.insertions += 1
            if diff.first_divergence is None:
                diff.first_divergence = diff.baseline_steps
    return diff


def step_diff_report(baseline: Trajectory, candidate: Trajectory,
                     diff: SequenceDiff) -> str:
    lines = [
        f"baseline: {baseline.task_id} ({diff.baseline_steps} tool calls)",
        f"candidate: {candidate.task_id} ({diff.candidate_steps} tool calls)",
        f"matched={diff.matches} divergent={diff.divergent} "
        f"insertions={diff.insertions} deletions={diff.deletions} "
        f"normalized_distance={diff.normalized_distance:.2f}",
    ]
    for idx, key, va, vb in diff.arg_diffs:
        lines.append(f"  step {idx} arg '{key}': {va!r} -> {vb!r}")
    return "\n".join(lines)
