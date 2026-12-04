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

"""Run a method on AIME 2024 / AIME 2025 / GAIA with the LangGraph or smolagents backend.

Examples:
    python framework_ports/run.py --backend langgraph --method excomm --benchmark aime2024
    python framework_ports/run.py --backend smolagents --method tree_search --benchmark gaia --level 1
    python framework_ports/run.py --backend smolagents --method self_refine --num-agents 4 --benchmark aime2025

The output directory has the same layout as run.py (<output-dir>/run_config.json and
<output-dir>/<task_id>/result.json) and is scored with evaluate.py.
"""

import argparse
import asyncio
import datetime
import json
import os
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

METHODS = ("base", "independent", "self_refine", "tree_search", "excomm")
SINGLE_AGENT_METHODS = ("base", "self_refine")

# Per-benchmark budgets: rounds (one plan item per agent per round), tool-calling
# turns per plan item, and the smolagents per-agent action-step cap.
BUDGETS = {
    "aime": {"max_rounds": 10, "per_item_steps": 4, "agent_max_steps": 40},
    "gaia": {"max_rounds": 15, "per_item_steps": 20, "agent_max_steps": 300},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", required=True, choices=("langgraph", "smolagents"))
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--benchmark", required=True, choices=("aime2024", "aime2025", "gaia"))
    parser.add_argument("--level", type=int, choices=(1, 2, 3), help="GAIA level")
    parser.add_argument("--num-agents", type=int, default=None,
                        help="Number of agents N (default: 1 for base/self_refine, 4 otherwise)")
    parser.add_argument("--model", default=None, help="Model name served by the endpoint (overrides MODEL_NAME)")
    parser.add_argument("--output-dir", default=None,
                        help="Run directory (default: outputs/<benchmark>_<backend>_<method>_<time>)")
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
    if args.method in ("independent", "tree_search", "excomm") and args.num_agents < 2:
        parser.error(f"{args.method} requires --num-agents >= 2")
    return args


def configure_environment(args):
    """Must run before the backends and cosight modules are imported."""
    from dotenv import load_dotenv
    load_dotenv(override=False)
    if args.model:
        os.environ["MODEL_NAME"] = args.model
    os.environ["BENCHMARK_NAME"] = args.benchmark


def make_backend(args, task_dir: Path):
    budget = BUDGETS["gaia" if args.benchmark == "gaia" else "aime"]
    gaia_tools = args.benchmark == "gaia"
    if args.backend == "langgraph":
        from framework_ports.langgraph_backend import LangGraphExCommBackend

        return LangGraphExCommBackend(str(task_dir), per_item_step_budget=budget["per_item_steps"],
                                      gaia_tools=gaia_tools)
    from framework_ports.smolagents_backend import SmolagentsExCommBackend

    return SmolagentsExCommBackend(str(task_dir), planning_interval=budget["per_item_steps"],
                                   agent_max_steps=budget["agent_max_steps"], gaia_tools=gaia_tools)


async def solve_task(task, args, output_dir: Path):
    """Solve one task in <output_dir>/<task_id>/ and save its result.json."""
    from benchmarks.tasks import build_prompt
    from excomm.results import save_task_result
    from framework_ports.common.driver import DriverConfig, solve_problem

    task_dir = output_dir / task["task_id"]
    if task_dir.exists():
        shutil.rmtree(task_dir)  # restart incomplete tasks from scratch
    task_dir.mkdir(parents=True)

    # GAIA attachments are copied into the task workspace and into every agent's workspace.
    file_path = ""
    if task["file"]:
        file_name = Path(task["file"]).name
        file_path = (task_dir / file_name).as_posix()
        shutil.copy2(task["file"], file_path)
        for i in range(args.num_agents):
            agent_dir = task_dir / f"agent_{i}"
            agent_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, agent_dir / file_name)
    prompt = build_prompt(args.benchmark, task["question"], file_path)

    budget = BUDGETS["gaia" if args.benchmark == "gaia" else "aime"]
    config = DriverConfig(method=args.method, num_agents=args.num_agents, max_rounds=budget["max_rounds"])

    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] start {task['task_id']}")
    results, error = None, None
    try:
        outcome = await solve_problem(make_backend(args, task_dir), prompt, config)
        results = list(zip(outcome["agent_answers"], outcome["agent_analyses"]))
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    save_task_result(task_dir, task, prompt, results, error)
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] end {task['task_id']}")


async def run_all(tasks, args, output_dir: Path):
    # Agent steps run in the default thread pool, sized for all concurrent agents.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(
        max_workers=max(32, args.n_concurrent * args.num_agents + 16)))
    semaphore = asyncio.Semaphore(args.n_concurrent)

    async def run_one(task):
        async with semaphore:
            try:
                await solve_task(task, args, output_dir)
            except Exception as e:
                print(f"Task {task['task_id']} crashed: {e}")
                traceback.print_exc()

    await asyncio.gather(*[run_one(t) for t in tasks])


def main():
    args = parse_args()
    configure_environment(args)
    sys.path.insert(0, str(REPO_ROOT))

    from benchmarks.tasks import load_tasks
    from evaluate import evaluate_run
    from excomm.results import is_complete, load_task_result

    tasks = load_tasks(args.benchmark, args.level)
    if args.task_ids:
        tasks = [t for t in tasks if t["task_id"] in set(args.task_ids)]
    if args.max_samples:
        tasks = tasks[:args.max_samples]

    benchmark = f"gaia_l{args.level}" if args.benchmark == "gaia" else args.benchmark
    output_dir = Path(args.output_dir or
                      f"outputs/{benchmark}_{args.backend}_{args.method}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {k: v for k, v in vars(args).items() if k not in ("resume", "output_dir", "n_concurrent")}
    run_config["model"] = os.environ.get("MODEL_NAME")
    config_path = output_dir / "run_config.json"
    if args.resume and config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            previous = json.load(f)
        for key in ("backend", "method", "benchmark", "level", "num_agents"):
            if previous.get(key) != run_config.get(key):
                sys.exit(f"--resume: '{key}' differs from the original run ({previous.get(key)} vs {run_config.get(key)})")
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)

    if args.resume:
        tasks = [t for t in tasks if not is_complete(load_task_result(output_dir / t["task_id"]))]
    print(f"Running {len(tasks)} tasks -> {output_dir}")

    asyncio.run(run_all(tasks, args, output_dir))
    evaluate_run(output_dir)


if __name__ == "__main__":
    main()
