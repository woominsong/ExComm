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

"""ExComm on LangGraph.

- A StateGraph holds every agent's belief document B and plan P as per-agent
  state channels. A `Send` fan-out runs one `solver_step` branch per active
  agent, and each branch receives only its own agent's slice. The join of the
  branches is the round barrier.
- `solver_step` executes the agent's current plan item with a bounded
  tool-calling loop in a fresh message list (the item ends when the model
  replies without a tool call), then rewrites B from the item's log.
- Soft updates append to B. Directives and re-plans rewrite P with a structured
  planning call (plan[:cursor] + new remaining items).
- Structured output uses `with_structured_output`, and the verifier is a prebuilt
  `create_react_agent` with the code tool.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Optional, Type, TypedDict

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


def _merge_dict(left: Optional[dict], right: Optional[dict]) -> dict:
    """Reducer for the per-agent channels."""
    return {**(left or {}), **(right or {})}


class GraphState(TypedDict, total=False):
    problem: str
    beliefs: Annotated[dict[int, str], _merge_dict]
    plans: Annotated[dict[int, list[str]], _merge_dict]
    plan_cursors: Annotated[dict[int, int], _merge_dict]
    observations: Annotated[dict[int, list[str]], _merge_dict]
    finished: Annotated[dict[int, bool], _merge_dict]
    num_agents: int


class _AgentPayload(TypedDict):
    """Send payload: one agent's slice of the state."""
    agent_id: int
    problem: str
    beliefs: str
    plan: list[str]
    plan_cursor: int
    observations: list[str]


def _plan_text(plan: list[str], cursor: int) -> str:
    return "\n".join(
        f"{i + 1}. [{'done' if i < cursor else 'todo'}] {s}" for i, s in enumerate(plan))


class LangGraphExCommBackend(ExCommBackend):
    name = "langgraph"

    def __init__(
        self,
        task_workspace: str,
        *,
        per_item_step_budget: int,
        gaia_tools: bool = False,
    ) -> None:
        self.task_workspace = task_workspace
        self.per_item_step_budget = per_item_step_budget
        self.gaia_tools = gaia_tools
        self._chat = self._build_model()
        self._tool = self._build_tool_schema()
        bound = [self._tool]
        if gaia_tools:
            from framework_ports.common.gaia_tools import make_langchain_tool_schemas

            bound = [self._tool] + make_langchain_tool_schemas()
        # Bound tools only provide schemas. Calls are executed per agent.
        self._chat_tools = self._chat.bind_tools(bound)
        self._executors: dict[int, Any] = {}
        self._gaia_callables: dict[int, dict] = {}
        self._problem: str = ""
        self._state: GraphState = {}
        self._init_graph = self._compile_init_graph()
        self._round_graph = self._compile_round_graph()
        self._single_agent_counter = 0

    # ------------------------------------------------------------------
    # Model and tools
    # ------------------------------------------------------------------

    @staticmethod
    def _build_model():
        from langchain_openai import ChatOpenAI

        cfg = resolved_model_config()
        return ChatOpenAI(
            model=cfg["model"],
            base_url=cfg["base_url"],
            api_key=cfg["api_key"],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=CLIENT_MAX_RETRIES,
        )

    @staticmethod
    def _build_tool_schema():
        from langchain_core.tools import tool

        @tool
        def execute_code(code: str) -> str:
            """Execute a Python code snippet and return its output. Use
            print(...) to surface values. Runs in a fresh subprocess each call."""
            raise NotImplementedError  # schema only, executed per agent
        execute_code.description = EXECUTE_CODE_DESCRIPTION
        return execute_code

    def _executor_for(self, agent_id: int):
        if agent_id not in self._executors:
            self._executors[agent_id] = make_execute_code(
                agent_workspace(self.task_workspace, agent_id))
        return self._executors[agent_id]

    def _gaia_callables_for(self, agent_id: int) -> dict:
        if agent_id not in self._gaia_callables:
            from framework_ports.common.gaia_tools import build_gaia_tool_callables

            self._gaia_callables[agent_id] = build_gaia_tool_callables(
                agent_workspace(self.task_workspace, agent_id))
        return self._gaia_callables[agent_id]

    async def _dispatch_tool_call(self, agent_id: int, tool_call: dict, execute) -> str:
        """Execute a tool call in the agent's workspace. Errors are returned as text."""
        name = tool_call.get("name") or "execute_code"
        args = dict(tool_call.get("args") or {})
        if name == "execute_code":
            return await asyncio.to_thread(execute, args.get("code", ""))
        if not self.gaia_tools:
            return f"[tool error] unknown tool {name!r}"
        fn = self._gaia_callables_for(agent_id).get(name)
        if fn is None:
            return f"[tool error] unknown tool {name!r}"
        args = {k: v for k, v in args.items() if v is not None}
        try:
            result = await asyncio.to_thread(lambda: fn(**args))
        except Exception as e:
            return f"[tool error] {name}: {type(e).__name__}: {e}"
        if isinstance(result, str):
            return result
        if result is None:
            return ""
        try:
            return json.dumps(result, ensure_ascii=False, default=str)
        except Exception:
            return str(result)

    async def _ainvoke_retry(self, runnable: Any, payload: Any):
        attempt = 0
        while True:
            try:
                return await runnable.ainvoke(payload)
            except Exception as e:
                delay = next_retry_delay(e, attempt)
                if delay is None:
                    raise
                print(f"[langgraph retry] {type(e).__name__}: {str(e)[:120]} — "
                      f"retrying in {delay:.1f}s (attempt {attempt + 1})", flush=True)
                await asyncio.sleep(delay)
                attempt += 1

    @staticmethod
    def _text(message: Any) -> str:
        content = getattr(message, "content", None)
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content)

    async def structured_call(
        self,
        system: str,
        user: str,
        schema: Type[TModel],
    ) -> Optional[TModel]:
        """with_structured_output(include_raw=True). If parsing fails the raw text
        goes through the shared parser, and if the endpoint rejects structured
        output a plain call with the JSON schema appended is used."""
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        try:
            structured = self._chat.with_structured_output(schema, include_raw=True)
            result = await self._ainvoke_retry(structured, messages)
            raw = result.get("raw")
            parsed = result.get("parsed")
            if parsed is not None:
                return parsed
            if raw is not None:
                return parse_structured_text(self._text(raw), schema)
            return None
        except Exception:
            try:
                message = await self._ainvoke_retry(self._chat, messages + [HumanMessage(
                    content="Answer ONLY with a JSON object matching this schema:\n"
                            f"{schema.model_json_schema()}")])
                return parse_structured_text(self._text(message), schema)
            except Exception:
                return None

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------

    async def _init_agent_node(self, payload: _AgentPayload) -> dict:
        """Initial belief document, then an initial plan (structured call)."""
        from langchain_core.messages import HumanMessage, SystemMessage

        agent_id = payload["agent_id"]
        problem = payload["problem"]
        try:
            message = await self._ainvoke_retry(self._chat, [
                SystemMessage(content=prompts.solver_system_prompt(
                    agent_workspace(self.task_workspace, agent_id))),
                HumanMessage(content=prompts.initial_beliefs_prompt(problem)),
            ])
            beliefs = self._text(message).strip()
        except Exception:
            beliefs = ""
        if not beliefs:
            beliefs = f"## GIVEN OR VERIFIED FACTS\n- Problem: {problem}"

        plan_model = await self.structured_call(
            prompts.REPLAN_SYSTEM,
            prompts.initial_plan_prompt(problem, beliefs),
            PlanModel,
        )
        plan = list(plan_model.steps) if plan_model and plan_model.steps else [
            "Solve the problem and verify the result with Python."]
        return {
            "beliefs": {agent_id: beliefs},
            "plans": {agent_id: plan},
            "plan_cursors": {agent_id: 0},
            "observations": {agent_id: []},
            "finished": {agent_id: False},
        }

    async def _solver_step_node(self, payload: _AgentPayload) -> dict:
        """Execute one plan item for one agent, then update its belief document."""
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        agent_id = payload["agent_id"]
        problem = payload["problem"]
        beliefs = payload["beliefs"]
        plan = list(payload["plan"])
        cursor = payload["plan_cursor"]
        observations = list(payload["observations"])
        execute = self._executor_for(agent_id)

        item = plan[cursor] if cursor < len(plan) else "Produce and check the final answer."
        workspace = agent_workspace(self.task_workspace, agent_id)
        messages: list = [
            SystemMessage(content=prompts.solver_system_prompt(workspace)),
            HumanMessage(content=prompts.execute_item_instruction(
                problem, beliefs, _plan_text(plan, cursor), item,
                step_index=cursor, workspace_path=workspace)),
        ]
        item_log: list[str] = []
        final_text = ""
        try:
            for _turn in range(self.per_item_step_budget):
                ai = await self._ainvoke_retry(self._chat_tools, messages)
                messages.append(ai)
                tool_calls = getattr(ai, "tool_calls", None) or []
                if not tool_calls:
                    final_text = self._text(ai)
                    item_log.append(final_text)
                    break
                for tool_call in tool_calls:
                    result = await self._dispatch_tool_call(agent_id, tool_call, execute)
                    item_log.append(result)
                    messages.append(ToolMessage(content=result,
                                                tool_call_id=tool_call.get("id", "")))
            else:
                item_log.append("(per-item step budget exhausted)")
        except Exception as e:
            item_log.append(f"[agent error] {e}")

        observations.append(final_text if final_text else "\n".join(item_log[-2:]))
        cursor = min(cursor + 1, len(plan))
        finished = cursor >= len(plan) or "FINAL ANSWER" in final_text

        new_beliefs = beliefs
        try:
            message = await self._ainvoke_retry(self._chat, [
                SystemMessage(content=prompts.solver_system_prompt(workspace)),
                HumanMessage(content=prompts.belief_update_prompt(
                    problem, beliefs, item, "\n---\n".join(item_log))),
            ])
            content = self._text(message).strip()
            if content:
                new_beliefs = content
        except Exception as e:
            observations.append(f"[belief update failed] {e}")

        return {
            "beliefs": {agent_id: new_beliefs},
            "plans": {agent_id: plan},
            "plan_cursors": {agent_id: cursor},
            "observations": {agent_id: observations},
            "finished": {agent_id: finished},
        }

    def _payload(self, state: GraphState, agent_id: int) -> _AgentPayload:
        return _AgentPayload(
            agent_id=agent_id,
            problem=state["problem"],
            beliefs=state["beliefs"].get(agent_id, ""),
            plan=list(state["plans"].get(agent_id, [])),
            plan_cursor=state["plan_cursors"].get(agent_id, 0),
            observations=list(state["observations"].get(agent_id, [])),
        )

    def _compile_init_graph(self):
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send

        def fan_out_init(state: GraphState):
            return [
                Send("init_agent", _AgentPayload(
                    agent_id=i, problem=state["problem"], beliefs="", plan=[],
                    plan_cursor=0, observations=[]))
                for i in range(state["num_agents"])
            ]

        graph = StateGraph(GraphState)
        graph.add_node("init_agent", self._init_agent_node)
        graph.add_conditional_edges(START, fan_out_init, ["init_agent"])
        graph.add_edge("init_agent", END)
        return graph.compile()

    def _compile_round_graph(self):
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send

        def fan_out_solvers(state: GraphState):
            sends = [
                Send("solver_step", self._payload(state, agent_id))
                for agent_id, done in sorted(state["finished"].items())
                if not done
            ]
            return sends if sends else [END]

        graph = StateGraph(GraphState)
        graph.add_node("solver_step", self._solver_step_node)
        graph.add_conditional_edges(START, fan_out_solvers, ["solver_step", END])
        graph.add_edge("solver_step", END)
        return graph.compile()

    def _sync_views(self, states: list[SolverState]) -> list[SolverState]:
        for state in states:
            i = state.agent_id
            state.beliefs = self._state["beliefs"].get(i, state.beliefs)
            state.plan = list(self._state["plans"].get(i, state.plan))
            state.plan_cursor = self._state["plan_cursors"].get(i, state.plan_cursor)
            state.observations = list(self._state["observations"].get(i, state.observations))
            state.finished = self._state["finished"].get(i, state.finished)
        return states

    # ------------------------------------------------------------------
    # ExCommBackend interface
    # ------------------------------------------------------------------

    async def initialize(self, problem: str, num_agents: int) -> list[SolverState]:
        self._problem = problem
        initial: GraphState = {
            "problem": problem,
            "num_agents": num_agents,
            "beliefs": {},
            "plans": {},
            "plan_cursors": {},
            "observations": {},
            "finished": {},
        }
        self._state = await self._init_graph.ainvoke(initial)
        states = [SolverState(agent_id=i) for i in range(num_agents)]
        return self._sync_views(states)

    async def advance_one_round(self, states: list[SolverState]) -> list[SolverState]:
        if all(s.finished for s in states):
            return states
        self._state = await self._round_graph.ainvoke(self._state)
        return self._sync_views(states)

    async def apply_resolutions(
        self,
        states: list[SolverState],
        resolutions_by_agent: dict[int, list[str]],
    ) -> list[SolverState]:
        beliefs = dict(self._state["beliefs"])
        by_id = {s.agent_id: s for s in states}
        for agent_id, suggestions in resolutions_by_agent.items():
            if agent_id not in by_id or agent_id not in beliefs:
                continue
            doc = beliefs[agent_id].rstrip()
            for suggestion in suggestions:
                doc += "\n- " + suggestion
            beliefs[agent_id] = doc
        self._state["beliefs"] = beliefs
        return self._sync_views(states)

    async def apply_directives(
        self,
        states: list[SolverState],
        directives_by_agent: dict[int, str],
    ) -> list[SolverState]:
        by_id = {s.agent_id: s for s in states}

        async def apply_one(agent_id: int, directive: str) -> None:
            state = by_id.get(agent_id)
            if state is None or state.finished:
                return
            plan = list(self._state["plans"].get(agent_id, []))
            cursor = self._state["plan_cursors"].get(agent_id, 0)
            beliefs = self._state["beliefs"].get(agent_id, "")
            plan_text = _plan_text(plan, cursor)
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
                composed = plan[:cursor] + list(new_plan.steps)
                self._state["plans"] = {**self._state["plans"], agent_id: composed}

        await asyncio.gather(*[apply_one(a, d) for a, d in directives_by_agent.items()])
        return self._sync_views(states)

    async def replan(self, states: list[SolverState], agent_ids: list[int]) -> list[SolverState]:
        by_id = {s.agent_id: s for s in states}

        async def replan_one(agent_id: int) -> None:
            state = by_id.get(agent_id)
            if state is None or state.finished:
                return
            plan = list(self._state["plans"].get(agent_id, []))
            cursor = self._state["plan_cursors"].get(agent_id, 0)
            beliefs = self._state["beliefs"].get(agent_id, "")
            new_plan = await self.structured_call(
                prompts.REPLAN_SYSTEM,
                prompts.replan_prompt(self._problem, _plan_text(plan, cursor), beliefs),
                PlanModel,
            )
            if new_plan is not None and new_plan.steps:
                composed = plan[:cursor] + list(new_plan.steps)
                self._state["plans"] = {**self._state["plans"], agent_id: composed}

        await asyncio.gather(*[replan_one(a) for a in agent_ids])
        return self._sync_views(states)

    async def finalize(self, state: SolverState) -> SolverState:
        if prompts.is_gaia():
            # Plain call. The answer is the last <final_answer> tag, the analysis the full reply.
            from langchain_core.messages import HumanMessage, SystemMessage
            raw = ""
            try:
                message = await self._ainvoke_retry(self._chat, [
                    SystemMessage(content=prompts.FINALIZE_SYSTEM),
                    HumanMessage(content=prompts.finalize_prompt(
                        self._problem, state.beliefs, state.plan_text(),
                        state.observations)),
                ])
                raw = self._text(message).strip()
            except Exception:
                raw = ""
            if raw:
                state.answer = prompts.extract_pattern(raw, "final_answer")
                state.analysis = raw
            else:
                state.answer = best_effort_answer(state.observations)
                state.analysis = "(finalize call failed; best-effort answer used)"
            state.finished = True
            self._state["finished"] = {**self._state["finished"], state.agent_id: True}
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
        self._state["finished"] = {**self._state["finished"], state.agent_id: True}
        return state

    async def run_single_agent(
        self,
        prompt: str,
        *,
        system_prompt: str,
        max_steps: int,
    ) -> tuple[str, list[str]]:
        """Verifier: a prebuilt ReAct agent with the code tool, in its own workspace."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        from langchain_core.tools import tool as lc_tool
        from langgraph.errors import GraphRecursionError
        from langgraph.prebuilt import create_react_agent

        self._single_agent_counter += 1
        workspace = agent_workspace(self.task_workspace,
                                    1000 + self._single_agent_counter)
        execute = make_execute_code(workspace)

        @lc_tool
        def execute_code(code: str) -> str:
            """Execute a Python code snippet and return its output."""
            return execute(code)
        execute_code.description = EXECUTE_CODE_DESCRIPTION

        agent = create_react_agent(self._chat, [execute_code], prompt=system_prompt)
        # Each step is a model node plus a tool node, plus a final model node.
        recursion_limit = 2 * max_steps + 3
        # The prebuilt agent's model calls are not wrapped by _ainvoke_retry, so
        # transient errors rerun the whole agent under the same policy.
        messages: list = []
        attempt = 0
        while True:
            try:
                result = await agent.ainvoke(
                    {"messages": [HumanMessage(content=prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
                messages = result["messages"]
                break
            except GraphRecursionError:
                break
            except Exception as e:
                delay = next_retry_delay(e, attempt)
                if delay is None:
                    print(f"[run_single_agent] giving up: {e}")
                    break
                print(f"[run_single_agent retry] {type(e).__name__}: {str(e)[:120]} — "
                      f"retrying in {delay:.1f}s (attempt {attempt + 1})", flush=True)
                await asyncio.sleep(delay)
                attempt += 1
        final_text = ""
        observations: list[str] = []
        for message in messages:
            if isinstance(message, AIMessage):
                text = self._text(message).strip()
                if text:
                    final_text = text
            elif isinstance(message, ToolMessage):
                observations.append(self._text(message))
        return final_text, observations

    async def clone_agent(
        self,
        states: list[SolverState],
        src_id: int,
        dst_id: int,
    ) -> list[SolverState]:
        """Overwrite dst's channels with a copy of src's. On GAIA the workspace
        files are copied as well."""
        if prompts.is_gaia():
            clone_workspace_files(agent_workspace(self.task_workspace, src_id),
                                  agent_workspace(self.task_workspace, dst_id))
        for channel in ("beliefs", "plans", "plan_cursors", "observations", "finished"):
            values = dict(self._state[channel])
            source_value = values.get(src_id)
            values[dst_id] = list(source_value) if isinstance(source_value, list) else source_value
            self._state[channel] = values

        by_id = {s.agent_id: s for s in states}
        src_state = by_id[src_id]
        cloned = SolverState(
            agent_id=dst_id,
            beliefs=src_state.beliefs,
            plan=list(src_state.plan),
            plan_cursor=src_state.plan_cursor,
            observations=list(src_state.observations),
            finished=src_state.finished,
            step_count=src_state.step_count,
        )
        return [cloned if s.agent_id == dst_id else s for s in states]
