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

"""Rewrite the AIME 2024 reference solutions into one clean solution per problem.

The raw HuggingFaceH4/aime_2024 solutions often contain several approaches or messy formatting.
This produced analysis/data/aime2024_solutions.json ({"aime2024_<i>": {answer, solution}}), the
reference solutions given to the error-recovery critic. The file is shipped, so rerunning is optional.

Usage:
    python -m analysis.refine_aime_solutions --critic-model <model> [--output <file>.json] [--force]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import add_critic_args, make_critic_client  # noqa: E402

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "aime2024_solutions.json"

REFINE_PROMPT = """\
You are given a raw reference solution for a math competition problem (AIME 2024).
The raw solution may contain multiple approaches, messy formatting, or incomplete steps.

Your task:
1. Pick the single clearest and most complete solution approach.
2. Rewrite it as a clean, step-by-step solution.
3. Keep all mathematical rigor but improve readability.
4. Use LaTeX for math expressions.
5. End with the final numerical answer.

# Problem
{problem}

# Raw Reference Solution
{raw_solution}

# Expected Answer
{answer}

Please output ONLY the refined solution, nothing else."""


def refine_solution(client, model, problem, raw_solution, answer, max_retries=3):
    prompt = REFINE_PROMPT.format(problem=problem, raw_solution=raw_solution, answer=answer)
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
            return response.choices[0].message.content or ""
        except Exception as e:
            print(f"  Attempt {attempt}/{max_retries} failed: {e}")
            if attempt < max_retries:
                time.sleep(3)
    return raw_solution


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--force", action="store_true", help="Re-refine problems already in --output")
    add_critic_args(parser)
    args = parser.parse_args()
    if not args.critic_model:
        parser.error("--critic-model is required")

    results = {}
    if os.path.exists(args.output) and not args.force:
        with open(args.output, "r", encoding="utf-8") as f:
            results = json.load(f)

    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    client = make_critic_client(args.base_url, args.api_key)

    for idx, row in enumerate(ds):
        task_id = f"aime2024_{idx + 1}"
        if task_id in results:
            continue
        print(f"[{idx + 1}/{len(ds)}] {task_id}")
        answer = str(row["answer"])
        results[task_id] = {
            "answer": answer,
            "solution": refine_solution(client, args.critic_model, row["problem"], row["solution"], answer),
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"{len(results)} solutions in {args.output}")


if __name__ == "__main__":
    main()
