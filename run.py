"""End-to-end demo: record baselines, replay under two flakiness levels,
print reports, save trajectories + summary to results/."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_replay_diff import (  # noqa: E402
    diff_trajectories,
    first_divergence_index,
    replay,
    step_diff_report,
)
from agent_replay_diff.sim_agent import SimAgent  # noqa: E402
from agent_replay_diff.trajectory import save_trajectory  # noqa: E402

TASKS = [
    ("arith-1", "What is 3.7 * 2.1?", "7.77"),
    ("arith-2", "What is 100 / 4.0?", "25"),
    ("arith-3", "What is 12.5 + 8.75?", "21.25"),
]

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRAJ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trajectories")


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(TRAJ_DIR, exist_ok=True)
    summary = []
    for flake_p in (0.0, 0.4):
        print(f"=== flake_p = {flake_p} ===")
        for task_id, question, expected in TASKS:
            report, trajs = replay(
                lambda seed, fp=flake_p: SimAgent(flake_p=fp, seed=seed),
                task_id, question, expected, runs=25, base_seed=1000,
            )
            print(report.to_text())
            print()
            # Save one flaky run's diff against baseline when they differ
            for t in trajs[1:]:
                fd = first_divergence_index(trajs[0], t)
                if fd is not None:
                    d = diff_trajectories(trajs[0], t)
                    print(step_diff_report(trajs[0], t, d))
                    print()
                    break
            path = os.path.join(TRAJ_DIR, f"{task_id}_p{flake_p}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for t in trajs:
                    f.write(json.dumps(t.to_dict()) + "\n")
            summary.append({
                "task_id": task_id, "flake_p": flake_p,
                "runs": report.runs,
                "outcome_flake_rate": round(report.outcome_flake_rate, 3),
                "mean_sequence_distance": round(report.mean_sequence_distance, 3),
                "mean_first_divergence": report.mean_first_divergence,
            })
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {len(summary)} task reports to results/summary.json")


if __name__ == "__main__":
    main()
