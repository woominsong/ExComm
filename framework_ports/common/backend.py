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

"""Interface every framework backend implements for the shared driver."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from framework_ports.common.state import SolverState

TModel = TypeVar("TModel", bound=BaseModel)


class ExCommBackend(ABC):
    name: str = "abstract"

    @abstractmethod
    async def initialize(self, problem: str, num_agents: int) -> list[SolverState]:
        """Create N agents from the same prompt. Each builds its own B and P."""

    @abstractmethod
    async def advance_one_round(self, states: list[SolverState]) -> list[SolverState]:
        """Run one plan item for every active agent with the framework's own
        tool-calling loop, then update B. All agents finish before returning."""

    @abstractmethod
    async def apply_resolutions(
        self,
        states: list[SolverState],
        resolutions_by_agent: dict[int, list[str]],
    ) -> list[SolverState]:
        """Append notes to the named agents' B (soft update)."""

    @abstractmethod
    async def apply_directives(
        self,
        states: list[SolverState],
        directives_by_agent: dict[int, str],
    ) -> list[SolverState]:
        """Rewrite the remaining plan of each targeted agent per its directive."""

    @abstractmethod
    async def finalize(self, state: SolverState) -> SolverState:
        """Set the agent's final answer and analysis."""

    @abstractmethod
    async def run_single_agent(
        self,
        prompt: str,
        *,
        system_prompt: str,
        max_steps: int,
    ) -> tuple[str, list[str]]:
        """Run a standalone tool-calling agent (the verifier) on `prompt` and
        return (final_text, tool_observations)."""

    @abstractmethod
    async def structured_call(
        self,
        system: str,
        user: str,
        schema: Type[TModel],
    ) -> Optional[TModel]:
        """One structured-output LLM call. None if the reply cannot be parsed."""

    @abstractmethod
    async def clone_agent(
        self,
        states: list[SolverState],
        src_id: int,
        dst_id: int,
    ) -> list[SolverState]:
        """Overwrite agent dst_id with a copy of agent src_id (tree search)."""

    @abstractmethod
    async def replan(self, states: list[SolverState], agent_ids: list[int]) -> list[SolverState]:
        """Re-plan the remaining items of the given agents from their own B."""
