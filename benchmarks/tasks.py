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

"""Deterministic task lists for AIME 2024, AIME 2025 and GAIA (validation).

Every task is a dict with: task_id, question (the raw problem text), answer (ground truth),
file (path of the GAIA attachment inside the dataset, or ""). ``build_prompt`` turns a task
into the prompt given to the agents.
"""

import json
import os
from pathlib import Path

BENCHMARKS = ("aime2024", "aime2025", "gaia")

AIME_PROMPT = """Please solve the following math problem. The answers are always integers from 000 to 999 inclusive.

Problem:
{question}"""

GAIA_PROMPT = """Please answer the question below. 

{file}

Here is the question:

{question}"""

GAIA_TASK_IDS = Path(__file__).parent / "gaia_task_ids.json"
DEFAULT_GAIA_DIR = Path(__file__).resolve().parent.parent / "data" / "GAIA"


def _load_hf(*args, **kwargs):
    from datasets import load_dataset
    return load_dataset(*args, **kwargs)


def load_aime2024():
    rows = _load_hf("HuggingFaceH4/aime_2024", split="train")
    return [
        {"task_id": f"aime2024_{i + 1}", "question": row.get("problem", row.get("question", "")),
         "answer": str(row["answer"]), "file": ""}
        for i, row in enumerate(rows)
    ]


def load_aime2025():
    tasks = []
    for part in ("I", "II"):
        rows = _load_hf("opencompass/AIME2025", f"AIME2025-{part}", split="test")
        tasks += [
            {"task_id": f"aime2025_{part}_{i + 1}", "question": row.get("problem", row.get("question", "")),
             "answer": str(row["answer"]), "file": ""}
            for i, row in enumerate(rows)
        ]
    return tasks


def load_gaia(level):
    """GAIA 2023 validation split, level level: the first 50 tasks in metadata order."""
    gaia_dir = Path(os.environ.get("GAIA_DIR", DEFAULT_GAIA_DIR))
    split_dir = gaia_dir / "2023" / "validation"
    with open(split_dir / "metadata.jsonl", "r", encoding="utf-8") as f:
        records = {r["task_id"]: r for r in map(json.loads, f)}
    with open(GAIA_TASK_IDS, "r", encoding="utf-8") as f:
        task_ids = json.load(f)[f"level{level}"]
    tasks = []
    for task_id in task_ids:
        record = records[task_id]
        tasks.append({
            "task_id": task_id,
            "question": record["Question"],
            "answer": record["Final answer"],
            "file": (split_dir / record["file_name"]).as_posix() if record["file_name"] else "",
        })
    return tasks


def build_prompt(benchmark, question, file_path=""):
    """Prompt given to the agents. file_path is the attachment's path inside the task workspace."""
    if benchmark == "gaia":
        return GAIA_PROMPT.format(file=file_path, question=question)
    return AIME_PROMPT.format(question=question)


def load_tasks(benchmark, level=None):
    if benchmark == "aime2024":
        return load_aime2024()
    if benchmark == "aime2025":
        return load_aime2025()
    if benchmark == "gaia":
        if level not in (1, 2, 3):
            raise ValueError("GAIA requires --level 1, 2 or 3")
        return load_gaia(level)
    raise ValueError(f"Unknown benchmark: {benchmark}")
