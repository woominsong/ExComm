#!/usr/bin/env python3
# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

"""Score a run directory produced by run.py.

The score of a task is the majority vote over its agents' final answers (ties are scored by
the mean score of the tied answers). Every task of the benchmark is counted: tasks without a
complete result score 0. Also reports pass@1 (mean agent score) and pass@k (any agent correct).

Usage:
    python evaluate.py outputs/<run> [outputs/<run> ...]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks.scorers import score  # noqa: E402
from benchmarks.tasks import load_tasks  # noqa: E402
from excomm.results import extract_final_answer, is_complete, load_task_result, majority_vote_score  # noqa: E402


def score_task(result, benchmark):
    answers = [extract_final_answer(str(r["final_result"])) for r in result["agent_results"]]
    scorer = lambda a, g: score(benchmark, a, g)  # noqa: E731
    agent_scores = [scorer(a, result["ground_truth"]) for a in answers]
    majority, majority_answers = majority_vote_score(answers, result["ground_truth"], scorer)
    return {
        "task_id": result["task_id"],
        "ground_truth": result["ground_truth"],
        "answers": answers,
        "agent_scores": agent_scores,
        "majority_answers": majority_answers,
        "majority_score": majority,
        "pass@1": sum(agent_scores) / len(agent_scores),
        "pass@k": max(agent_scores),
    }


def evaluate_run(run_dir):
    run_dir = Path(run_dir)
    with open(run_dir / "run_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    benchmark = config["benchmark"]
    task_ids = config.get("task_ids")
    tasks = load_tasks(benchmark, config.get("level"))
    if task_ids:
        tasks = [t for t in tasks if t["task_id"] in set(task_ids)]
    if config.get("max_samples"):
        tasks = tasks[:config["max_samples"]]

    per_task, incomplete = [], []
    for task in tasks:
        result = load_task_result(run_dir / task["task_id"])
        if not is_complete(result):
            incomplete.append(task["task_id"])
            per_task.append({"task_id": task["task_id"], "ground_truth": task["answer"], "incomplete": True,
                             "majority_score": 0.0, "pass@1": 0.0, "pass@k": 0.0})
            continue
        per_task.append(score_task(result, benchmark))

    n = len(per_task)
    summary = {
        "run": run_dir.name,
        "benchmark": benchmark if benchmark != "gaia" else f"gaia_l{config['level']}",
        "method": config.get("method"),
        "num_tasks": n,
        "num_incomplete": len(incomplete),
        "accuracy": 100 * sum(t["majority_score"] for t in per_task) / n if n else 0.0,
        "pass@1": 100 * sum(t["pass@1"] for t in per_task) / n if n else 0.0,
        "pass@k": 100 * sum(t["pass@k"] for t in per_task) / n if n else 0.0,
        "incomplete_tasks": incomplete,
    }
    with open(run_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "tasks": per_task}, f, ensure_ascii=False, indent=2)

    print(f"{summary['run']}: {summary['benchmark']} | accuracy {summary['accuracy']:.1f} | "
          f"pass@1 {summary['pass@1']:.1f} | pass@k {summary['pass@k']:.1f} | "
          f"{n - len(incomplete)}/{n} tasks complete")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        evaluate_run(run_dir)


if __name__ == "__main__":
    main()
