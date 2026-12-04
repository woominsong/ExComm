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

"""Run-directory helpers and the OpenAI-compatible client used by the LLM critics."""

import json
import os

# Execution logs written by excomm/executor.py, baselines/self_refine.py and baselines/tree_search.py
LOG_FILENAMES = (
    "execution_log_planner.json",
    "execution_log_self_reflection.json",
    "execution_log_tree_search.json",
)

BENCHMARKS = ("aime2024", "aime2025", "gaia_l1", "gaia_l2", "gaia_l3")
BENCHMARK_GROUPS = {"AIME": ("aime2024", "aime2025"), "GAIA": ("gaia_l1", "gaia_l2", "gaia_l3")}


def load_run_config(run_dir):
    with open(os.path.join(run_dir, "run_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def benchmark_label(run_config):
    """aime2024 / aime2025 / gaia_l1 / gaia_l2 / gaia_l3."""
    if run_config["benchmark"] == "gaia":
        return f"gaia_l{run_config['level']}"
    return run_config["benchmark"]


def method_label(run_config):
    """Method name plus any ExComm flags, e.g. 'excomm --no-diversify --hard-update'."""
    flags = [f"--{k.replace('_', '-')}" for k in ("no_diversify", "hard_update", "no_verifier") if run_config.get(k)]
    return " ".join([run_config["method"]] + flags)


def find_task_dirs(run_dir):
    """(task_id, task_dir) for every task directory of a run that holds an execution log."""
    entries = []
    for name in sorted(os.listdir(run_dir)):
        path = os.path.join(run_dir, name)
        if not os.path.isdir(path):
            continue
        if any(os.path.exists(os.path.join(path, f)) for f in LOG_FILENAMES):
            entries.append((name, path))
    return entries


def load_execution_log(task_dir):
    """Load the first execution log found in a task directory (None if missing or unreadable)."""
    for fname in LOG_FILENAMES:
        path = os.path.join(task_dir, fname)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Cannot load {path}: {e}")
                return None
    return None


def add_critic_args(parser):
    from dotenv import load_dotenv

    load_dotenv(override=False)
    parser.add_argument("--critic-model", default=os.environ.get("CRITIC_MODEL_NAME"),
                        help="Critic model name served by the endpoint (default: $CRITIC_MODEL_NAME)")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible endpoint (default: $CRITIC_API_BASE_URL, else $API_BASE_URL)")
    parser.add_argument("--api-key", default=None,
                        help="API key (default: $CRITIC_API_KEY, else $API_KEY)")


def make_critic_client(base_url=None, api_key=None):
    from openai import OpenAI

    base_url = base_url or os.environ.get("CRITIC_API_BASE_URL") or os.environ.get("API_BASE_URL")
    api_key = api_key or os.environ.get("CRITIC_API_KEY") or os.environ.get("API_KEY")
    return OpenAI(api_key=api_key, base_url=base_url)
