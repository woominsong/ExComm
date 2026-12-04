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

"""Shared experiment loop for all methods and both backends.

One round executes one plan item for every active agent. After each round:
  - excomm:      belief-state consistency + trajectory diversification, then re-plan
  - self_refine: each agent reviews its own trajectory
  - tree_search: PRM scoring, cloning of the top branches, then re-plan
  - base / independent: nothing
ExComm also runs one coordination pass (without re-plan) right after
initialization. Afterwards every agent produces a final answer. With N > 1 the
returned answer is the majority vote.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from framework_ports.common import coordination
from framework_ports.common.backend import ExCommBackend
from framework_ports.common.state import SolverState

METHODS = ("base", "independent", "self_refine", "tree_search", "excomm")


@dataclass
class DriverConfig:
    method: str
    num_agents: int
    max_rounds: int


async def solve_problem(backend: ExCommBackend, problem: str, config: DriverConfig) -> dict[str, Any]:
    """Run one problem. Returns {"model_answer", "agent_answers", "agent_analyses", "rounds"}."""
    if config.method not in METHODS:
        raise ValueError(f"Unknown method {config.method!r}; choose from {METHODS}")

    states = await backend.initialize(problem, config.num_agents)
    if config.method == "excomm":
        states = await coordination.coordinate(problem, states, backend, replan_after=False)

    round_index = 0
    while not all(s.finished for s in states) and round_index < config.max_rounds:
        round_index += 1
        stepped_ids = {s.agent_id for s in states if not s.finished}
        states = await backend.advance_one_round(states)

        if config.method == "excomm" and any(not s.finished for s in states):
            states = await coordination.coordinate(problem, states, backend)
        elif config.method == "self_refine":
            states = await coordination.self_reflect_each(problem, states, backend, stepped_ids)
        elif config.method == "tree_search":
            states = await coordination.tree_search_round(problem, states, backend)

    states = list(await asyncio.gather(
        *[backend.finalize(s) if s.answer is None else _identity(s) for s in states]
    ))

    if config.num_agents > 1:
        answer = coordination.majority_vote_answer(states)
    else:
        answer = states[0].answer or ""

    return {
        "model_answer": answer,
        "agent_answers": [s.answer for s in states],
        "agent_analyses": [s.analysis for s in states],
        "rounds": round_index,
    }


async def _identity(state: SolverState) -> SolverState:
    return state
