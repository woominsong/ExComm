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

"""Error type classification.

For each factual error found by analysis/error_recovery.py, an LLM critic reads the logs of the
other agents of the same task and classifies the error:
  1 Conflicting (correct):   another agent already established the correct fact.
  2 Conflicting (incorrect): another agent established a different, also incorrect fact.
  3 Shared ("Common"):       all other agents make the same error.
  4 Silent ("Neutral"):      no other agent discusses the fact.
  5 Not an error:            excluded from the rates.

Usage:
    python -m analysis.conflict_detectability <error_recovery>.json [...] \\
        --critic-model <model> --truncate-at-step --output <file>.json
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import add_critic_args, make_critic_client  # noqa: E402
from analysis.trajectories import detect_log_format, format_execution_for_critic_auto  # noqa: E402

PLANNER_LOG = "execution_log_planner.json"

_SYSTEM_PROMPT = (
    "You are an expert analyst evaluating multi-agent reasoning systems. "
    "Your task is to classify whether a specific factual error made by one "
    "agent is detectable via cross-agent conflict analysis."
)

_USER_PROMPT_TEMPLATE = """\
# Task
{question}

# Error Made by Agent {expert_i}
The following error was introduced at step {occurrence_step}:
  "{error_description}"

# Reasoning Logs of Other Agents
Below are the full reasoning logs of the other {n_others} agents working on the same task.

{other_agent_logs}

# Your Task
Classify the error above into exactly ONE of these four categories, based on the other agents' logs:

CATEGORY 1 (Conflicting — correct): At least one other agent has ALREADY ESTABLISHED (stated, computed, or confirmed) the CORRECT value/fact that directly contradicts agent {expert_i}'s error — based on steps it has already completed, not facts it merely plans or intends to find. A fact that another agent lists as "to derive", "to look up", or "to verify" does NOT count as established. Only use Category 1 if the correct fact is explicitly present in the other agent's completed reasoning.

CATEGORY 2 (Conflicting — incorrect): At least one other agent has already established a DIFFERENT value/fact on the same topic that conflicts with agent {expert_i}'s claim — but that other agent's value is also incorrect (i.e., neither agent holds the right answer). No agent has established the correct fact. This is still useful for error identification because the conflict signals that something is wrong, even if no agent has the right answer.

CATEGORY 3 (Shared): All other agents make the same (or an equivalent) error as agent {expert_i}. There is no conflicting claim of any kind from other agents, so cross-agent conflict analysis cannot detect this error.

CATEGORY 4 (Silent): No other agent explicitly discusses, confirms, or contradicts this specific fact in their completed reasoning. The error simply goes unmentioned.

CATEGORY 5 (Not an error): Upon careful reading of the error description and the agent's reasoning log, the described "error" does not appear to be a genuine factual mistake. Use this category if ANY of the following apply:
- The agent's action described was actually correct and the error description is mistaken.
- The "error" is a process failure (e.g., failing to complete a step, running out of time, being blocked) rather than a factual claim that could be detected by comparing facts across agents.
Category 5 entries are excluded from the final percentage computation.

Think step by step. Then output your classification in the following XML format:

<conflict_detectability_analysis>
<reasoning>Your step-by-step analysis here.</reasoning>
<category>1</category>
<correct_conflict_count>0</correct_conflict_count>
<incorrect_conflict_count>0</incorrect_conflict_count>
</conflict_detectability_analysis>

The <category> tag must contain exactly one integer: 1, 2, 3, 4, or 5.
The <correct_conflict_count> tag must contain the number of other agents that have ALREADY ESTABLISHED the CORRECT fact contradicting agent {expert_i}'s error (i.e., agents that would contribute to Category 1).
The <incorrect_conflict_count> tag must contain the number of other agents that have ALREADY ESTABLISHED a DIFFERENT but also INCORRECT conflicting fact (i.e., agents that would contribute to Category 2).
Both counts must be 0 for Category 3, 4, and 5.\
"""


def build_prompt(question, expert_i, occurrence_step, error_description, other_agent_logs):
    logs_block = "\n\n".join(
        f"--- Agent {idx} ---\n{log_text}"
        for idx, log_text in sorted(other_agent_logs.items())
    )
    user_prompt = _USER_PROMPT_TEMPLATE.format(
        question=question,
        expert_i=expert_i,
        occurrence_step=occurrence_step,
        error_description=error_description,
        n_others=len(other_agent_logs),
        other_agent_logs=logs_block,
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_response(response):
    """(category, correct_conflict_count, incorrect_conflict_count). category is None on failure."""
    block_m = re.search(
        r"<conflict_detectability_analysis>(.*?)</conflict_detectability_analysis>", response, re.DOTALL)
    if not block_m:
        return None, None, None
    block = block_m.group(1)
    cat_m = re.search(r"<category>\s*([12345])\s*</category>", block)
    if not cat_m:
        return None, None, None

    def parse_int_tag(tag):
        m = re.search(rf"<{tag}>\s*(\d+)\s*</{tag}>", block)
        return int(m.group(1)) if m else None

    return int(cat_m.group(1)), parse_int_tag("correct_conflict_count"), parse_int_tag("incorrect_conflict_count")


def classify_error(client, model, messages, max_retries=3, retry_delay=5.0):
    """(category, correct_count, incorrect_count, raw_response). Retries on API or parse failures."""
    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(model=model, messages=messages)
            raw = response.choices[0].message.content or ""
            category, correct_count, incorrect_count = parse_response(raw)
            if category is not None:
                return category, correct_count, incorrect_count, raw
            last_error = f"Parse failure on attempt {attempt}: no valid <category> tag found"
            tqdm.write(f"[Detectability] {last_error}")
        except Exception as exc:
            last_error = str(exc)
            tqdm.write(f"[Detectability] API error attempt {attempt}/{max_retries}: {exc}")
        if attempt < max_retries:
            time.sleep(retry_delay)
    return None, None, None, f"ERROR after {max_retries} retries: {last_error}"


def other_agent_logs(log, expert_i, occurrence_step, truncate_at_step):
    """Critic-format logs of the other agents, optionally cut after the error's occurrence step."""
    logs = {}
    for other_idx in range(len(log["steps"])):
        if other_idx == expert_i:
            continue
        if truncate_at_step:
            truncated_steps = list(log["steps"])
            truncated_steps[other_idx] = log["steps"][other_idx][: occurrence_step + 1]
            view = {**log, "steps": truncated_steps}
        else:
            view = log
        logs[other_idx] = format_execution_for_critic_auto(view, other_idx, include_communication=False)
    return logs


def classify_job(client, model, job, log, truncate_at_step):
    error = job["error"]
    logs = other_agent_logs(log, job["expert_i"], error["occurrence_step"], truncate_at_step)
    if all(not t.strip() for t in logs.values()):
        return {**error, "category": None,
                "raw_response": "SKIPPED: all other agents have empty trajectories"}
    messages = build_prompt(job["question"], job["expert_i"], error["occurrence_step"],
                            error["description"], logs)
    category, correct_count, incorrect_count, raw = classify_error(client, model, messages)
    return {**error, "category": category, "correct_conflict_count": correct_count,
            "incorrect_conflict_count": incorrect_count, "raw_response": raw}


def compute_stats(entries):
    """Category counts and rates. The rates exclude category 5 and unclassified errors."""
    classifiable = [e for e in entries if e is not None and e.get("category") is not None]
    counts = {c: sum(1 for e in classifiable if e["category"] == c) for c in (1, 2, 3, 4, 5)}
    valid = len(classifiable) - counts[5]
    stats = {
        "total_errors": len(entries),
        "total_classifiable": len(classifiable),
        **{f"category_{c}_count": counts[c] for c in (1, 2, 3, 4, 5)},
        "valid_errors": valid,
    }
    for c in (1, 2, 3, 4):
        stats[f"category_{c}_rate"] = round(counts[c] / valid, 4) if valid > 0 else 0.0
    return stats


def collect_jobs(paths):
    jobs, task_meta = [], {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            analysis = json.load(f)
        run_dir = analysis["run_dir"]
        cfg = analysis["run_config"]
        benchmark = f"gaia_l{cfg['level']}" if cfg["benchmark"] == "gaia" else cfg["benchmark"]
        for task in analysis.get("tasks", []):
            task_meta[(run_dir, task["task_id"])] = {
                "benchmark": benchmark,
                "question": task.get("question", ""),
                "reference_answer": task.get("reference_answer", ""),
            }
            for expert in task.get("experts", []):
                for error in expert.get("errors", []):
                    if error.get("occurrence_step") is None:
                        continue
                    if error.get("description", "").strip().lower() == "unknown error":
                        continue
                    jobs.append({"run_dir": run_dir, "task_id": task["task_id"], "benchmark": benchmark,
                                 "question": task.get("question", ""), "expert_i": expert["expert_idx"],
                                 "error": error})
    return jobs, task_meta


def load_logs(jobs):
    """{(run_dir, task_id): planner log} for the jobs' tasks. Only standard-format logs are loaded."""
    cache = {}
    for run_dir, task_id in sorted({(j["run_dir"], j["task_id"]) for j in jobs}):
        path = os.path.join(run_dir, task_id, PLANNER_LOG)
        log = None
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    log = json.load(f)
            except Exception as exc:
                print(f"[Detectability] Cannot load {path}: {exc}")
        if log is not None and detect_log_format(log) != "standard":
            print(f"[Detectability] Unexpected log format for {path}, skipping")
            log = None
        if log is None:
            print(f"[Detectability] No usable log for {task_id} in {run_dir}, skipping its errors")
        cache[(run_dir, task_id)] = log
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="+", help="Error analysis JSON files of analysis/error_recovery.py, "
                                                 "or a single directory holding them")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8, help="Parallel critic calls")
    parser.add_argument("--truncate-at-step", action="store_true",
                        help="Cut the other agents' logs after the error's occurrence step")
    add_critic_args(parser)
    args = parser.parse_args()
    if not args.critic_model:
        parser.error("--critic-model is required")

    if len(args.input) == 1 and os.path.isdir(args.input[0]):
        paths = sorted(glob.glob(os.path.join(args.input[0], "*.json")))
    else:
        paths = args.input

    jobs, task_meta = collect_jobs(paths)
    logs = load_logs(jobs)
    valid_jobs = [j for j in jobs if logs.get((j["run_dir"], j["task_id"])) is not None]
    print(f"[Detectability] {len(valid_jobs)} errors to classify ({len(jobs) - len(valid_jobs)} skipped)")

    client = make_critic_client(args.base_url, args.api_key)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(classify_job, client, args.critic_model, job,
                                   logs[(job["run_dir"], job["task_id"])], args.truncate_at_step): job
                   for job in valid_jobs}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Classifying", unit="err"):
            job = futures[future]
            try:
                results.append((job, future.result()))
            except Exception as exc:
                tqdm.write(f"[Detectability] Unexpected error for {job['task_id']} | expert_{job['expert_i']}: {exc}")

    tasks, benchmark_errors, all_errors = {}, {}, []
    for job, err in results:
        key = (job["run_dir"], job["task_id"])
        tasks.setdefault(key, {}).setdefault(job["expert_i"], []).append(err)
        benchmark_errors.setdefault(job["benchmark"], []).append(err)
        all_errors.append(err)

    tasks_output = []
    for key in sorted(tasks):
        meta = task_meta[key]
        experts_out = []
        for expert_i in sorted(tasks[key]):
            errors = sorted(tasks[key][expert_i], key=lambda e: e.get("occurrence_step", 0))
            experts_out.append({"expert_idx": expert_i, "errors": [
                {k: e.get(k) for k in ("description", "occurrence_step", "category", "correct_conflict_count",
                                       "incorrect_conflict_count", "raw_response")}
                for e in errors]})
        tasks_output.append({"task_id": key[1], **meta, "experts": experts_out})

    per_benchmark = {bm: compute_stats(errs) for bm, errs in benchmark_errors.items()}
    output = {
        "critic_model": args.critic_model,
        "truncate_at_step": args.truncate_at_step,
        "input_files": paths,
        "global_stats": compute_stats(all_errors),
        "per_benchmark": per_benchmark,
        "tasks": tasks_output,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    for bm, s in sorted(per_benchmark.items()):
        print(f"  {bm:<10} n={s['valid_errors']:>4} (+{s['category_5_count']} excl)  " + "  ".join(
            f"cat{c}={100 * s[f'category_{c}_rate']:5.1f}%" for c in (1, 2, 3, 4)))
    print(f"[Detectability] -> {args.output}")


if __name__ == "__main__":
    main()
