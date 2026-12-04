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

"""Run a method on AIME 2024 / AIME 2025 / GAIA (validation).

Examples:
    python run.py --method excomm --benchmark aime2024
    python run.py --method independent --benchmark gaia --level 1
    python run.py --method excomm --benchmark gaia --level 2 --resume --output-dir outputs/<run>

Each task is solved in its own workspace (<output-dir>/<task_id>/) and its agents' answers are
saved to <output-dir>/<task_id>/result.json. Score a run with evaluate.py.
"""

import argparse
import datetime
import json
import multiprocessing
import os
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

METHODS = ("base", "independent", "self_refine", "tree_search", "excomm", "mad", "moa")
SINGLE_AGENT_METHODS = ("base", "self_refine")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--benchmark", required=True, choices=("aime2024", "aime2025", "gaia"))
    parser.add_argument("--level", type=int, choices=(1, 2, 3), help="GAIA level")
    parser.add_argument("--num-agents", type=int, default=None,
                        help="Number of agents N (default: 1 for base/self_refine, 4 otherwise)")
    parser.add_argument("--model", default=None, help="Model name served by the endpoint (overrides MODEL_NAME)")
    parser.add_argument("--no-plan-dependencies", action="store_true",
                        help="Plans are plain step lists without inter-step dependencies")

    ablation = parser.add_argument_group("ExComm ablations")
    ablation.add_argument("--no-diversify", action="store_true", help="Disable the Trajectory Diversification Module")
    ablation.add_argument("--hard-update", action="store_true",
                          help="Overwrite conflicting facts with the verified value (hard update)")
    ablation.add_argument("--no-verifier", action="store_true",
                          help="Share the conflicting values between agents without verification")

    parser.add_argument("--output-dir", default=None, help="Run directory (default: outputs/<benchmark>_<method>_<time>)")
    parser.add_argument("--resume", action="store_true",
                        help="Only run tasks of --output-dir without a complete result")
    parser.add_argument("--n-concurrent", type=int, default=4, help="Number of tasks solved in parallel")
    parser.add_argument("--task-ids", nargs="+", default=None, help="Only run these tasks")
    parser.add_argument("--max-samples", type=int, default=None, help="Only run the first N tasks")
    args = parser.parse_args()

    if args.benchmark == "gaia" and args.level is None:
        parser.error("--level is required for GAIA")
    if args.resume and not args.output_dir:
        parser.error("--resume requires --output-dir")
    if args.num_agents is None:
        args.num_agents = 1 if args.method in SINGLE_AGENT_METHODS else 4
    if args.method == "base" and args.num_agents != 1:
        parser.error("base uses a single agent; use --method independent for N>1")
    if args.method in ("independent", "tree_search", "excomm", "mad", "moa") and args.num_agents < 2:
        parser.error(f"{args.method} requires --num-agents >= 2")
    if (args.no_diversify or args.hard_update or args.no_verifier) and args.method != "excomm":
        parser.error("--no-diversify / --hard-update / --no-verifier apply to --method excomm only")
    return args


def configure_environment(args):
    """Environment read by the agents. It must be set before importing cosight."""
    from dotenv import load_dotenv
    load_dotenv(override=False)
    if args.model:
        os.environ["MODEL_NAME"] = args.model
    os.environ["BENCHMARK_NAME"] = args.benchmark
    if args.no_plan_dependencies:
        os.environ["NO_PLAN_DEPENDENCIES"] = "1"


def build_executor(args):
    from baselines.self_refine import SelfRefineExecutor
    from baselines.tree_search import TreeSearchExecutor
    from excomm.executor import Executor

    n = args.num_agents
    if args.method in ("base", "independent"):
        return Executor(num_agents=n, coordination="none")
    if args.method == "self_refine":
        return SelfRefineExecutor(num_agents=n)
    if args.method == "tree_search":
        return TreeSearchExecutor(num_agents=n)
    if args.method == "excomm":
        return Executor(num_agents=n, coordination="excomm", diversify=not args.no_diversify,
                        soft_update=not args.hard_update, verifier=not args.no_verifier)
    return Executor(num_agents=n, coordination=args.method)


def solve_task(task, args, output_dir):
    """Solve one task in <output_dir>/<task_id>/ and save its result.json."""
    from benchmarks.tasks import build_prompt
    from excomm.results import save_task_result

    task_dir = Path(output_dir) / task["task_id"]
    if task_dir.exists():
        shutil.rmtree(task_dir)  # restart incomplete tasks from scratch
    task_dir.mkdir(parents=True)
    os.environ["WORKSPACE_PATH"] = task_dir.as_posix()

    file_path = ""
    if task["file"]:
        file_path = (task_dir / Path(task["file"]).name).as_posix()
        shutil.copy(task["file"], file_path)
    prompt = build_prompt(args.benchmark, task["question"], file_path)

    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] start {task['task_id']}")
    results, error = None, None
    try:
        results, _ = build_executor(args)(prompt)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    save_task_result(task_dir, task, prompt, results, error)
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] end {task['task_id']}")
    return task["task_id"], error


def main():
    args = parse_args()
    configure_environment(args)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from benchmarks.tasks import load_tasks
    from evaluate import evaluate_run
    from excomm.results import is_complete, load_task_result

    tasks = load_tasks(args.benchmark, args.level)
    if args.task_ids:
        tasks = [t for t in tasks if t["task_id"] in set(args.task_ids)]
    if args.max_samples:
        tasks = tasks[:args.max_samples]

    benchmark = f"gaia_l{args.level}" if args.benchmark == "gaia" else args.benchmark
    output_dir = Path(args.output_dir or f"outputs/{benchmark}_{args.method}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {k: v for k, v in vars(args).items() if k not in ("resume", "output_dir", "n_concurrent")}
    run_config["model"] = os.environ.get("MODEL_NAME")
    config_path = output_dir / "run_config.json"
    if args.resume and config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            previous = json.load(f)
        for key in ("method", "benchmark", "level", "num_agents", "no_diversify", "hard_update", "no_verifier",
                    "no_plan_dependencies"):
            if previous.get(key) != run_config.get(key):
                sys.exit(f"--resume: '{key}' differs from the original run ({previous.get(key)} vs {run_config.get(key)})")
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)

    if args.resume:
        tasks = [t for t in tasks if not is_complete(load_task_result(output_dir / t["task_id"]))]
    print(f"Running {len(tasks)} tasks -> {output_dir}")

    if args.n_concurrent <= 1:
        for task in tasks:
            solve_task(task, args, output_dir)
    else:
        with ProcessPoolExecutor(max_workers=args.n_concurrent, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = {pool.submit(solve_task, task, args, output_dir): task["task_id"] for task in tasks}
            for future in as_completed(futures):
                try:
                    task_id, error = future.result()
                    print(f"Finished {task_id}" + (f" with error: {error}" if error else ""))
                except Exception as e:
                    print(f"Task {futures[future]} crashed: {e}")

    evaluate_run(output_dir)


if __name__ == "__main__":
    main()
