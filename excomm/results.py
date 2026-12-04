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

"""Per-task result files and majority voting."""

import json
import os
import re
from collections import Counter

RESULT_FILE = "result.json"

# LLM call failures surface in the final result as "<error>. To read files, ..." (see BaseAgent.execute)
_FAILURE_MARKERS = ("To read files, use Python code parsing and regex matching.",)


def extract_final_answer(text):
    """Return the content of a ```final_answer block if present, else the text itself."""
    if not isinstance(text, str):
        return text
    match = re.search(r"```final_answer\n(.*?)(?:```|$)", text, re.DOTALL)
    return match.group(1).strip() if match else text


def is_failed_answer(final_result):
    if final_result is None or final_result == "Error":
        return True
    text = str(final_result)
    if any(marker in text for marker in _FAILURE_MARKERS) or "INVALID_ARGUMENT" in text:
        # Exceeding the context window is a genuine (wrong) outcome and counts as complete
        return not ("ContextWindowExceededError" in text or "maximum context length" in text)
    return False


def majority_vote_score(answers, ground_truth, scorer):
    """Exact-string majority vote over the agents' answers. Ties are scored by their mean score."""
    if not answers:
        return 0.0, []
    counts = Counter(answers)
    top = max(counts.values())
    ties = [a for a, c in counts.items() if c == top]
    return sum(scorer(a, ground_truth) for a in ties) / len(ties), ties


def save_task_result(task_dir, task, prompt, results, error=None):
    data = {
        "task_id": task["task_id"],
        "question": task["question"],
        "input": prompt,
        "ground_truth": task["answer"],
        "agent_results": [
            {"final_result": r[0], "analysis": r[1]} if r is not None else None for r in (results or [])
        ],
        "error": error,
    }
    with open(os.path.join(task_dir, RESULT_FILE), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_task_result(task_dir):
    path = os.path.join(task_dir, RESULT_FILE)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def is_complete(result):
    """A task is complete if every agent returned a final result without an infrastructure failure."""
    if not result or result.get("error") or not result.get("agent_results"):
        return False
    return all(r is not None and not is_failed_answer(r.get("final_result")) for r in result["agent_results"])
