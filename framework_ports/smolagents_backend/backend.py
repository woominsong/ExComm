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

"""ExComm on smolagents.

- One `ToolCallingAgent` per solver. The initial plan P is the agent's native
  `PlanningStep` (planning_interval), produced by a one-step run on the problem.
  The belief document B lives in `agent.state["beliefs"]`.
- Each round runs `agent.run(<plan item instruction>, reset=True)` bounded by
  `per_item_budget` action steps, and the item ends with the agent's `final_answer`
  call. B is then rewritten from the item's log.
- Soft updates append to B, which is part of the next item instruction.
  Directives and re-plans rewrite the remaining plan with a structured call. The
  plan length is capped at MAX_PLAN_ITEMS.
- Structured output uses an OpenAI `json_schema` response format, and the verifier
  is a separate ToolCallingAgent.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from typing import Any, Optional, Type

from framework_ports.common import prompts
from framework_ports.common.backend import ExCommBackend, TModel
from framework_ports.common.code_tool import (
    EXECUTE_CODE_DESCRIPTION,
    agent_workspace,
    clone_workspace_files,
    make_execute_code,
)
from framework_ports.common.coordination import (
    FinalizeModel,
    PlanModel,
    best_effort_answer,
    parse_structured_text,
)
from framework_ports.common.model_config import (
    CLIENT_MAX_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    next_retry_delay,
    resolved_model_config,
)
from framework_ports.common.state import SolverState

DIRECTIVE_REWRITE_RETRIES = 3
# Maximum total plan length. This bounds the number of rounds.
MAX_PLAN_ITEMS = 8

# smolagents planning output has a facts survey followed by the plan. Only the
# plan section is parsed.
_PLAN_HEADING_RE = re.compile(r"^#{1,3}\s*\d*\.?\s*(?:updated\s+)?plan\b.*$",
                              re.MULTILINE | re.IGNORECASE)
_FACTS_HEADING_RE = re.compile(r"^#{1,3}\s*\d*\.?\s*(?:updated\s+)?facts\b.*$",
                               re.MULTILINE | re.IGNORECASE)
# Plan steps are bullets, numbers, or "### 2.1." style subheadings.
_ITEM_RE = re.compile(r"^\s*(?:#{2,4}\s*[\d.]+\.?|\d+[.)]|[-*])\s+(.+)$", re.MULTILINE)


def _parse_plan_items(plan_text: str) -> list[str]:
    """Plan items from a PlanningStep's text: the section after the last plan
    heading (up to a following facts heading), at most MAX_PLAN_ITEMS items."""
    if not plan_text or not plan_text.strip():
        return []
    headings = list(_PLAN_HEADING_RE.finditer(plan_text))
    if headings:
        section = plan_text[headings[-1].end():]
        facts_after = _FACTS_HEADING_RE.search(section)
        if facts_after:
            section = section[:facts_after.start()]
    else:
        facts = list(_FACTS_HEADING_RE.finditer(plan_text))
        section = plan_text[facts[-1].end():] if facts else plan_text
    items = [i.strip() for i in _ITEM_RE.findall(section) if i.strip()]
    if not items:
        stripped = section.strip() or plan_text.strip()
        return [stripped] if stripped else []
    return items[:MAX_PLAN_ITEMS]


def _format_plan_items(items: list[str]) -> str:
    return "\n".join(f"{i + 1}. {item}" for i, item in enumerate(items))


def _plan_text(plan: list[str], cursor: int) -> str:
    return "\n".join(
        f"{i + 1}. [{'done' if i < cursor else 'todo'}] {s}" for i, s in enumerate(plan))


class _RetryingModel:
    """Wraps a smolagents Model so every generate() follows the shared retry policy."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def generate(self, *args: Any, **kwargs: Any):
        attempt = 0
        while True:
            try:
                return self._inner.generate(*args, **kwargs)
            except Exception as e:
                delay = next_retry_delay(e, attempt)
                if delay is None:
                    raise
                print(f"[smolagents retry] {type(e).__name__}: {str(e)[:120]} — "
                      f"retrying in {delay:.1f}s (attempt {attempt + 1})", flush=True)
                time.sleep(delay)
                attempt += 1


class SmolagentsExCommBackend(ExCommBackend):
    name = "smolagents"

    def __init__(
        self,
        task_workspace: str,
        *,
        planning_interval: int,
        agent_max_steps: int,
        gaia_tools: bool = False,
    ) -> None:
        self.task_workspace = task_workspace
        self.planning_interval = planning_interval
        # Action steps allowed per plan item.
        self.per_item_budget = max(1, planning_interval)
        self.agent_max_steps = agent_max_steps
        self.gaia_tools = gaia_tools
        self._model = _RetryingModel(self._build_model())
        self._problem: str = ""
        self._agents: dict[int, Any] = {}
        self._last_planning_step: dict[int, Any] = {}
        self._single_agent_counter = 0

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    @staticmethod
    def _build_model():
        from smolagents import OpenAIServerModel

        cfg = resolved_model_config()
        return OpenAIServerModel(
            model_id=cfg["model"],
            api_base=cfg["base_url"],
            api_key=cfg["api_key"],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            client_kwargs={"timeout": REQUEST_TIMEOUT_SECONDS,
                           "max_retries": CLIENT_MAX_RETRIES},
        )

    def _generate(self, messages: list[dict], **kwargs) -> str:
        """One direct model call (blocking). Returns the text content."""
        message = self._model.generate(messages, **kwargs)
        content = message.content
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return content or ""

    async def structured_call(
        self,
        system: str,
        user: str,
        schema: Type[TModel],
    ) -> Optional[TModel]:
        """Call with a json_schema response format. If the endpoint rejects it,
        a plain call is made with the JSON schema appended. Replies go through the
        shared parser if they are not plain JSON."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
            },
        }

        def call() -> Optional[TModel]:
            try:
                text = self._generate(messages, response_format=response_format)
            except Exception:
                try:
                    text = self._generate(
                        messages
                        + [{"role": "user",
                            "content": "Answer ONLY with a JSON object matching this "
                                       f"schema:\n{schema.model_json_schema()}"}],
                    )
                except Exception:
                    return None
            try:
                return schema.model_validate(json.loads(text))
            except Exception:
                return parse_structured_text(text, schema)

        return await asyncio.to_thread(call)

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    def _make_tool(self, workspace: Optional[str]):
        from smolagents import Tool

        execute = make_execute_code(workspace)

        class ExecuteCodeTool(Tool):
            name = "execute_code"
            description = EXECUTE_CODE_DESCRIPTION
            inputs = {
                "code": {"type": "string", "description": "Python code to execute."}
            }
            output_type = "string"

            def forward(self, code: str) -> str:
                return execute(code)

        return ExecuteCodeTool()

    def _make_agent(self, workspace: Optional[str], *, planning: bool = True,
                    instructions: Optional[str] = None, max_steps: Optional[int] = None):
        from smolagents import ToolCallingAgent

        tools = [self._make_tool(workspace)]
        if self.gaia_tools:
            from framework_ports.common.gaia_tools import make_smolagents_tools

            tools += make_smolagents_tools(workspace)
        return ToolCallingAgent(
            tools=tools,
            model=self._model,
            planning_interval=self.planning_interval if planning else None,
            instructions=instructions if instructions is not None
            else prompts.solver_system_prompt(workspace),
            max_steps=max_steps if max_steps is not None else self.agent_max_steps,
            verbosity_level=-1,
        )

    def _sync_view(self, state: SolverState) -> SolverState:
        """Sync B from the agent. P is maintained on the SolverState."""
        agent = self._agents[state.agent_id]
        state.beliefs = agent.state.get("beliefs", state.beliefs)
        if not state.plan:
            plan_text = agent.state.get("_plan_text")
            if plan_text:
                state.plan = _parse_plan_items(plan_text)
        return state

    def _latest_planning_step(self, agent_id: int):
        from smolagents.memory import PlanningStep

        if agent_id in self._last_planning_step:
            return self._last_planning_step[agent_id]
        for step in reversed(self._agents[agent_id].memory.steps):
            if isinstance(step, PlanningStep):
                return step
        return None

    def _execute_one_item(self, state: SolverState) -> None:
        """Execute the agent's current plan item in a fresh context, then update B."""
        from smolagents.memory import ActionStep, FinalAnswerStep, PlanningStep

        agent = self._agents[state.agent_id]
        plan = list(state.plan)
        cursor = state.plan_cursor
        item = (plan[cursor] if cursor < len(plan)
                else "Produce and check the final answer.")

        round_log: list[str] = []
        final_text = ""
        try:
            stream = agent.run(
                prompts.execute_item_instruction(
                    self._problem, agent.state.get("beliefs", ""), _plan_text(plan, cursor), item,
                    step_index=cursor,
                    workspace_path=agent_workspace(self.task_workspace,
                                                   state.agent_id)),
                stream=True, reset=True, max_steps=self.per_item_budget,
            )
            previous_step = None
            for step in stream:
                if step is previous_step:
                    # smolagents yields the last ActionStep again at the step cap.
                    continue
                previous_step = step
                if isinstance(step, PlanningStep):
                    self._last_planning_step[state.agent_id] = step
                    fresh = _parse_plan_items(step.plan)
                    if fresh:
                        plan = (plan[:cursor] + fresh)[:MAX_PLAN_ITEMS]
                        agent.state["_plan_text"] = _format_plan_items(plan)
                elif isinstance(step, ActionStep):
                    state.step_count += 1
                    parts = []
                    if step.model_output:
                        parts.append(str(step.model_output))
                    if step.observations:
                        parts.append(str(step.observations))
                    if step.error is not None:
                        parts.append(f"[error] {step.error}")
                    if parts:
                        round_log.append("\n".join(parts))
                elif isinstance(step, FinalAnswerStep):
                    # The agent's final_answer ends this plan item.
                    final_text = str(step.output)
                    round_log.append(final_text)
        except Exception as e:
            round_log.append(f"[agent error] {e}")
            state.finished = True

        state.observations.append(
            final_text if final_text else "\n".join(round_log[-2:]))
        if not plan:
            plan = [item]
        cursor = min(cursor + 1, len(plan))
        state.plan = plan
        state.plan_cursor = cursor
        if cursor >= len(plan) or "FINAL ANSWER" in final_text:
            state.finished = True
        if state.step_count >= self.agent_max_steps:
            state.finished = True

        if round_log:
            try:
                updated = self._generate([
                    {"role": "system", "content": prompts.solver_system_prompt(
                        agent_workspace(self.task_workspace, state.agent_id))},
                    {"role": "user", "content": prompts.belief_update_prompt(
                        self._problem,
                        agent.state.get("beliefs", ""),
                        item,
                        "\n---\n".join(round_log),
                    )},
                ])
                if updated and updated.strip():
                    agent.state["beliefs"] = updated.strip()
            except Exception as e:
                state.observations.append(f"[belief update failed] {e}")
        self._sync_view(state)

    # ------------------------------------------------------------------
    # ExCommBackend interface
    # ------------------------------------------------------------------

    async def initialize(self, problem: str, num_agents: int) -> list[SolverState]:
        self._problem = problem
        states = [SolverState(agent_id=i) for i in range(num_agents)]

        def init_one(state: SolverState) -> None:
            from smolagents.memory import PlanningStep

            workspace = agent_workspace(self.task_workspace, state.agent_id)
            agent = self._make_agent(workspace)
            self._agents[state.agent_id] = agent
            try:
                beliefs = self._generate([
                    {"role": "system", "content": prompts.solver_system_prompt(workspace)},
                    {"role": "user", "content": prompts.initial_beliefs_prompt(problem)},
                ])
            except Exception:
                beliefs = f"## GIVEN OR VERIFIED FACTS\n- Problem: {problem}"
            agent.state["beliefs"] = beliefs.strip()
            # Initial plan: run the agent until its first PlanningStep, then stop.
            try:
                stream = agent.run(problem, stream=True, reset=True, max_steps=1)
                for step in stream:
                    if isinstance(step, PlanningStep):
                        self._last_planning_step[state.agent_id] = step
                        agent.state["_plan_text"] = _format_plan_items(
                            _parse_plan_items(step.plan))
                        # The step is appended to memory only after it is yielded.
                        if step not in agent.memory.steps:
                            agent.memory.steps.append(step)
                        break
                stream.close()
            except Exception as e:
                state.observations.append(f"[agent init error] {e}")
            # Later re-plans are explicit structured calls (see replan()).
            agent.planning_interval = None
            plan_text = agent.state.get("_plan_text") or ""
            state.plan = _parse_plan_items(plan_text)
            state.plan_cursor = 0
            self._sync_view(state)

        await asyncio.gather(*[asyncio.to_thread(init_one, s) for s in states])
        return states

    async def advance_one_round(self, states: list[SolverState]) -> list[SolverState]:
        active = [s for s in states if not s.finished]
        await asyncio.gather(*[asyncio.to_thread(self._execute_one_item, s) for s in active])
        return states

    async def apply_resolutions(
        self,
        states: list[SolverState],
        resolutions_by_agent: dict[int, list[str]],
    ) -> list[SolverState]:
        by_id = {s.agent_id: s for s in states}
        for agent_id, suggestions in resolutions_by_agent.items():
            state = by_id.get(agent_id)
            if state is None or agent_id not in self._agents:
                continue
            agent = self._agents[agent_id]
            for suggestion in suggestions:
                agent.state["beliefs"] = (
                    agent.state.get("beliefs", "").rstrip() + "\n- " + suggestion
                )
            self._sync_view(state)
        return states

    async def apply_directives(
        self,
        states: list[SolverState],
        directives_by_agent: dict[int, str],
    ) -> list[SolverState]:
        by_id = {s.agent_id: s for s in states}

        async def apply_one(agent_id: int, directive: str) -> None:
            state = by_id.get(agent_id)
            if state is None or state.finished or agent_id not in self._agents:
                return
            agent = self._agents[agent_id]
            plan_text = state.plan_text()
            beliefs = agent.state.get("beliefs", "")
            new_plan: Optional[PlanModel] = None
            for _ in range(DIRECTIVE_REWRITE_RETRIES):
                new_plan = await self.structured_call(
                    prompts.REPLAN_SYSTEM,
                    prompts.apply_directive_prompt(self._problem, plan_text, beliefs, directive),
                    PlanModel,
                )
                if new_plan is not None and new_plan.steps:
                    break
            if new_plan is not None and new_plan.steps:
                composed = (state.plan[:state.plan_cursor]
                            + list(new_plan.steps))[:MAX_PLAN_ITEMS]
                new_text = _format_plan_items(composed)
                planning_step = self._latest_planning_step(agent_id)
                if planning_step is not None:
                    planning_step.plan = new_text
                agent.state["_plan_text"] = new_text
                state.plan = composed
            self._sync_view(state)

        await asyncio.gather(*[apply_one(a, d) for a, d in directives_by_agent.items()])
        return states

    async def replan(self, states: list[SolverState], agent_ids: list[int]) -> list[SolverState]:
        by_id = {s.agent_id: s for s in states}

        async def replan_one(agent_id: int) -> None:
            state = by_id.get(agent_id)
            if state is None or state.finished or agent_id not in self._agents:
                return
            agent = self._agents[agent_id]
            beliefs = agent.state.get("beliefs", "")
            cursor = state.plan_cursor
            new_plan = await self.structured_call(
                prompts.REPLAN_SYSTEM,
                prompts.replan_prompt(self._problem, _plan_text(state.plan, cursor), beliefs),
                PlanModel,
            )
            if new_plan is not None and new_plan.steps:
                composed = (state.plan[:cursor] + list(new_plan.steps))[:MAX_PLAN_ITEMS]
                state.plan = composed
                agent.state["_plan_text"] = _format_plan_items(composed)
            self._sync_view(state)

        await asyncio.gather(*[replan_one(a) for a in agent_ids])
        return states

    async def finalize(self, state: SolverState) -> SolverState:
        if prompts.is_gaia():
            # Plain call. The answer is the last <final_answer> tag, the analysis the full reply.
            def call() -> str:
                return (self._generate([
                    {"role": "system", "content": prompts.FINALIZE_SYSTEM},
                    {"role": "user", "content": prompts.finalize_prompt(
                        self._problem, state.beliefs, state.plan_text(),
                        state.observations)},
                ]) or "").strip()

            try:
                raw = await asyncio.to_thread(call)
            except Exception:
                raw = ""
            if raw:
                state.answer = prompts.extract_pattern(raw, "final_answer")
                state.analysis = raw
            else:
                state.answer = best_effort_answer(state.observations)
                state.analysis = "(finalize call failed; best-effort answer used)"
            state.finished = True
            return state
        result = await self.structured_call(
            prompts.FINALIZE_SYSTEM,
            prompts.finalize_prompt(self._problem, state.beliefs, state.plan_text(),
                                    state.observations),
            FinalizeModel,
        )
        if result is not None:
            state.answer = result.answer
            state.analysis = result.analysis
        else:
            state.answer = best_effort_answer(state.observations)
            state.analysis = "(finalize call unparseable; best-effort answer used)"
        state.finished = True
        return state

    async def run_single_agent(
        self,
        prompt: str,
        *,
        system_prompt: str,
        max_steps: int,
    ) -> tuple[str, list[str]]:
        """Verifier: a ToolCallingAgent without planning, in its own workspace."""
        from smolagents.memory import ActionStep

        self._single_agent_counter += 1
        workspace = agent_workspace(self.task_workspace,
                                    1000 + self._single_agent_counter)

        def run() -> tuple[str, list[str]]:
            agent = self._make_agent(
                workspace, planning=False, instructions=system_prompt,
                max_steps=max_steps,
            )
            result = agent.run(prompt, reset=True, return_full_result=True)
            observations = [
                str(s.observations) for s in agent.memory.steps
                if isinstance(s, ActionStep) and s.observations
            ]
            return str(result.output), observations

        return await asyncio.to_thread(run)

    async def clone_agent(
        self,
        states: list[SolverState],
        src_id: int,
        dst_id: int,
    ) -> list[SolverState]:
        """Overwrite dst with a new agent carrying a copy of src's memory and
        state. On GAIA the workspace files are copied as well."""
        by_id = {s.agent_id: s for s in states}
        src_state = by_id[src_id]
        src_agent = self._agents[src_id]

        if prompts.is_gaia():
            clone_workspace_files(agent_workspace(self.task_workspace, src_id),
                                  agent_workspace(self.task_workspace, dst_id))

        workspace = agent_workspace(self.task_workspace, dst_id)
        dst_agent = self._make_agent(workspace)
        try:
            dst_agent.memory.steps = copy.deepcopy(src_agent.memory.steps)
        except Exception:
            dst_agent.memory.steps = list(src_agent.memory.steps)
        dst_agent.state = dict(src_agent.state)
        self._agents[dst_id] = dst_agent
        self._last_planning_step.pop(dst_id, None)

        cloned = SolverState(
            agent_id=dst_id,
            beliefs=src_state.beliefs,
            plan=list(src_state.plan),
            plan_cursor=src_state.plan_cursor,
            observations=list(src_state.observations),
            finished=False,
            step_count=src_state.step_count,
        )
        return [cloned if s.agent_id == dst_id else s for s in states]
