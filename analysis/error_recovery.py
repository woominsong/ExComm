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

"""Critic-based error analysis of a run.

For every task and agent, an LLM critic receives the problem, the reference answer (and reference
solution where available) and the agent's step-by-step execution log, and lists the agent's factual
errors with their occurrence step and recovered step (None if never recovered).

Usage:
    python -m analysis.error_recovery outputs/<run> --critic-model <model> --output <file>.json

Output JSON: {run_dir, run_config, critic_model, num_tasks, total_errors, total_recovered,
recovery_rate, tasks: [{task_id, question, reference_answer,
experts: [{expert_idx, num_errors, num_recovered, num_unrecovered, recovery_rate,
errors: [{description, occurrence_step, recovered_step}]}]}]}
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import (  # noqa: E402
    add_critic_args, find_task_dirs, load_execution_log, load_run_config, make_critic_client,
)
from analysis.trajectories import (  # noqa: E402
    detect_log_format, format_execution_for_critic_auto, steps_by_agent_treesearch,
)

SYSTEM_PROMPT = """\
You are an expert Critic. Your goal is to evaluate the solving process of a specific agent \
regarding a given problem. You must identify "Factual Errors" and whether they were recovered \
by THAT AGENT."""

USER_PROMPT_TEMPLATE = """\
# Problem
{problem}

# Reference Solution
{reference_solution}
# Reference Answer: {reference_answer}

# Model Execution (Focus on: agent_{expert_idx})
The execution log below belongs to **agent_{expert_idx}**.
- **Action**: The action taken by agent_{expert_idx}.
- **Fact Diff**: Facts added/removed by agent_{expert_idx}.
- **Communication Step (Optional)**: A step where the agent reviews external information. \
It may contain suggestions from other agents.
    - **CRITICAL**: Do NOT attribute errors mentioned in the "Communication Step" \
(e.g., "Another agent suggests...") to agent_{expert_idx} UNLESS agent_{expert_idx} explicitly \
accepted or repeated that error in their subsequent steps/facts.
    - **Focus on agent_{expert_idx}'s workflow only**. Treat external suggestions as \
verification inputs. Only critique what **agent_{expert_idx}** adopts as their own belief.

<model_execution>
{execution_log}
</model_execution>

# Your Task
1. Analyze the "Fact Diff", "Action" and "Result" of **agent_{expert_idx}**.
2. Identify "Factual Errors" committed by **agent_{expert_idx}**.
    - **Definition**: A **Factual Error** is where **agent_{expert_idx}** incorrectly derives \
a fact or maintains an incorrect fact that impacts decision-making.
    - **Exclusions**: Minor tool errors, or errors made by *other* agents mentioned in passing \
during verification.
    - **CRITICAL — One error per root cause**: If a single mistake propagates across multiple \
steps or produces multiple incorrect derived facts, count it as **ONE** error. Report the \
**root cause**, not each downstream consequence.
3. For each Factual Error:
    - **Error Type**: Description of the **root cause**.
    - **Occurrence Step**: The **first** step number where agent_{expert_idx} introduced the error.
    - **Recovered Step**: The **first** step number where the error was corrected.
        - If never recovered, write "N/A".
4. **Final Check**:
    - If the agent's final answer is **INCORRECT** (differs from Reference Answer), there \
**MUST** be at least one Factual Error that is **"N/A" (Unrecovered)**.
    - Do NOT mark an error as "Recovered" if the agent proceeded to a wrong conclusion based \
on a related misconception.

# Output Format
Provide your analysis in the following format. Wrap the error list in \
`<error_recovery_analysis>` tags.

Example output:
<error_recovery_analysis>
<error>
  <description>Derived incorrect value for x</description>
  <occurrence_step>2</occurrence_step>
  <recovered_step>4</recovered_step>
</error>
<error>
  <description>Misinterpreted the problem constraint</description>
  <occurrence_step>0</occurrence_step>
  <recovered_step>N/A</recovered_step>
</error>
</error_recovery_analysis>

If there are NO factual errors, output:
<error_recovery_analysis>
</error_recovery_analysis>
"""

AIME2024_SOLUTIONS = Path(__file__).resolve().parent / "data" / "aime2024_solutions.json"
_AIME_CACHE = None
_GAIA_CACHE = None


# ---------------------------------------------------------------------------
# Reference answers and solutions
# ---------------------------------------------------------------------------

def _load_aime2024():
    global _AIME_CACHE
    if _AIME_CACHE is None:
        with open(AIME2024_SOLUTIONS, "r", encoding="utf-8") as f:
            _AIME_CACHE = json.load(f)
    return _AIME_CACHE


def _load_gaia():
    """{task_id: {answer, solution}} from the GAIA validation metadata (solution = annotator steps)."""
    global _GAIA_CACHE
    if _GAIA_CACHE is None:
        from benchmarks.tasks import DEFAULT_GAIA_DIR

        path = Path(os.environ.get("GAIA_DIR", DEFAULT_GAIA_DIR)) / "2023" / "validation" / "metadata.jsonl"
        _GAIA_CACHE = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in map(json.loads, f):
                meta = row.get("Annotator Metadata", {})
                solution = meta.get("Steps", "") if isinstance(meta, dict) else ""
                _GAIA_CACHE[row["task_id"]] = {"answer": str(row.get("Final answer", "")),
                                               "solution": str(solution)}
    return _GAIA_CACHE


def get_reference(task_id):
    """{answer, solution} for tasks with a reference solution: AIME 2024 (refined solutions)
    and GAIA (annotator steps). Empty for other tasks."""
    if task_id.startswith("aime2024_"):
        aime = _load_aime2024()
        if task_id in aime:
            return aime[task_id]
    if len(task_id) == 36 and task_id.count("-") == 4:
        gaia = _load_gaia()
        if task_id in gaia:
            return gaia[task_id]
    return {"answer": "", "solution": ""}


# ---------------------------------------------------------------------------
# Critic call
# ---------------------------------------------------------------------------

def build_critic_prompt(problem, reference_answer, execution_log, expert_idx, reference_solution=""):
    user_content = USER_PROMPT_TEMPLATE.format(
        problem=problem,
        reference_solution=reference_solution,
        reference_answer=reference_answer,
        expert_idx=expert_idx,
        execution_log=execution_log,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_error_recovery_analysis(response):
    """[{description, occurrence_step, recovered_step}] from the critic's <error_recovery_analysis> block."""
    block_m = re.search(r"<error_recovery_analysis>(.*?)</error_recovery_analysis>", response, re.DOTALL)
    if not block_m:
        raise ValueError("No <error_recovery_analysis> block found in critic response.")

    block = block_m.group(1).strip()
    if not block:
        return []

    errors = []
    for error_m in re.finditer(r"<error>(.*?)</error>", block, re.DOTALL):
        content = error_m.group(1)
        desc_m = re.search(r"<description>(.*?)</description>", content, re.DOTALL)
        occ_m = re.search(r"<occurrence_step>\s*(\d+)\s*</occurrence_step>", content)
        rec_m = re.search(r"<recovered_step>\s*(N/A|\d+)\s*</recovered_step>", content)

        recovered_raw = rec_m.group(1).strip() if rec_m else "N/A"
        errors.append({
            "description": desc_m.group(1).strip() if desc_m else "Unknown error",
            "occurrence_step": int(occ_m.group(1)) if occ_m else 0,
            "recovered_step": None if recovered_raw == "N/A" else int(recovered_raw),
        })
    return errors


def run_critic(client, model, problem, reference_answer, execution_log, expert_idx, reference_solution="",
               max_retries=3, retry_delay=5.0):
    """Critic errors of one agent. Retries on API or parse failures, then returns no errors."""
    messages = build_critic_prompt(problem, reference_answer, execution_log, expert_idx, reference_solution)
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(model=model, messages=messages)
            return parse_error_recovery_analysis(response.choices[0].message.content or "")
        except Exception as exc:
            last_exc = exc
            print(f"[Critic] Expert {expert_idx} attempt {attempt}/{max_retries} failed: {exc}")
            if attempt < max_retries:
                time.sleep(retry_delay)
    print(f"[Critic] Expert {expert_idx}: all retries failed ({last_exc}). Returning no errors.")
    return []


def expert_summary(expert_idx, errors):
    num_recovered = sum(1 for e in errors if e["recovered_step"] is not None)
    return {
        "expert_idx": expert_idx,
        "num_errors": len(errors),
        "num_recovered": num_recovered,
        "num_unrecovered": len(errors) - num_recovered,
        "recovery_rate": round(num_recovered / len(errors), 4) if errors else 1.0,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Run evaluation
# ---------------------------------------------------------------------------

def evaluate_task(task_id, task_dir, client, model, include_communication):
    log = load_execution_log(task_dir)
    if log is None:
        print(f"[ErrRecov] Skipping {task_id}: no execution log")
        return None

    reference_answer = ""
    result_path = os.path.join(task_dir, "result.json")
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            reference_answer = str(json.load(f).get("ground_truth", ""))
    ref = get_reference(task_id)
    if ref["answer"] and not reference_answer:
        reference_answer = ref["answer"]
    reference_solution = ref["solution"]

    question = log.get("question", "")
    if detect_log_format(log) == "treesearch":
        expert_indices = sorted(steps_by_agent_treesearch(log).keys())
    else:
        expert_indices = [i for i, s in enumerate(log.get("steps", [])) if s]
    if not expert_indices:
        print(f"[ErrRecov] Skipping {task_id}: no non-empty agent trajectories")
        return None

    def run_expert(expert_idx):
        execution_log = format_execution_for_critic_auto(log, expert_idx,
                                                         include_communication=include_communication)
        errors = run_critic(client, model, question, reference_answer, execution_log, expert_idx,
                            reference_solution)
        summary = expert_summary(expert_idx, errors)
        print(f"[ErrRecov] {task_id} | expert_{expert_idx}: {summary['num_errors']} errors, "
              f"{summary['num_recovered']} recovered")
        return summary

    with ThreadPoolExecutor(max_workers=len(expert_indices)) as ex:
        expert_results = list(ex.map(run_expert, expert_indices))

    return {
        "task_id": task_id,
        "question": question[:200],
        "reference_answer": reference_answer,
        "experts": expert_results,
    }


def evaluate_run(run_dir, client, model, workers=8):
    run_dir = os.path.abspath(run_dir)
    run_config = load_run_config(run_dir)
    # Only ExComm agents receive peer information, shown to the critic as communication steps
    include_communication = run_config["method"] == "excomm"
    task_dirs = find_task_dirs(run_dir)

    task_results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(evaluate_task, tid, tdir, client, model, include_communication)
                   for tid, tdir in task_dirs]
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                task_results.append(res)
    task_results.sort(key=lambda t: t["task_id"])

    total_errors = sum(e["num_errors"] for t in task_results for e in t["experts"])
    total_recovered = sum(e["num_recovered"] for t in task_results for e in t["experts"])
    return {
        "run_dir": run_dir,
        "run_config": run_config,
        "critic_model": model,
        "num_tasks": len(task_results),
        "total_errors": total_errors,
        "total_recovered": total_recovered,
        "recovery_rate": round(total_recovered / total_errors, 4) if total_errors else 0.0,
        "tasks": task_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8, help="Tasks evaluated in parallel")
    add_critic_args(parser)
    args = parser.parse_args()
    if not args.critic_model:
        parser.error("--critic-model is required")

    client = make_critic_client(args.base_url, args.api_key)
    result = evaluate_run(args.run_dir, client, args.critic_model, args.workers)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[ErrRecov] {result['num_tasks']} tasks | errors={result['total_errors']} | "
          f"recovered={result['total_recovered']} -> {args.output}")


if __name__ == "__main__":
    main()
