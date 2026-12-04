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

"""Per-benchmark tool restrictions and prompt variants.

The active benchmark is read from the BENCHMARK_NAME environment variable (default: gaia).
Benchmarks listed in benchmarks/benchmark_tools_config.yaml can disable tools and switch the
planner/actor prompts to their limited-tools variants (e.g. AIME: no web search or file access).
"""

import os
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "benchmark_tools_config.yaml"


@lru_cache(maxsize=None)
def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f) or {}


def _benchmark_entry() -> dict:
    return _load_config().get(os.environ.get("BENCHMARK_NAME", "gaia"), {})


def get_prompt_type() -> str:
    """Either "full" or "limited_tools"."""
    return _benchmark_entry().get("prompt_type", "full")


def get_disabled_tools() -> list:
    return list(_benchmark_entry().get("disabled_tools", []))
