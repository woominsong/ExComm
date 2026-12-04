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

import re

from cosight.agent.base.base_agent import BaseAgent
from cosight.agent.planner.prompt.planner_prompt import (
    additive_update_facts_from_peer_disagreement_prompt,
    additive_update_facts_with_validation_prompt,
    limited_tools_additive_update_facts_from_peer_disagreement_prompt,
    limited_tools_additive_update_facts_with_validation_prompt,
    limited_tools_planner_init_facts_prompt,
    limited_tools_planner_system_prompt,
    limited_tools_update_facts_with_validation_prompt,
    mad_update_fact_sheet_prompt,
    moa_apply_plan_synthesis_prompt,
    planner_apply_diversification_instruction_prompt,
    planner_create_plan_prompt,
    planner_diversification_system_prompt,
    planner_finalize_plan_prompt,
    planner_init_facts_prompt,
    planner_re_plan_prompt,
    planner_system_prompt,
    update_facts_with_validation_prompt,
)
from cosight.benchmark_config import get_prompt_type
from cosight.entity.AgentInstance import AgentInstance
from cosight.llm.chat_llm import ChatLLM
from cosight.task.task_manager import TaskManager
from cosight.tool.plan_toolkit import PlanToolkit
from cosight.tool.terminate_toolkit import TerminateToolkit

_MAX_PLAN_UPDATE_ATTEMPTS = 3


class TaskPlannerAgent(BaseAgent):
    def __init__(self, agent_instance: AgentInstance, llm: ChatLLM, plan_id, workspace_path=None):
        self.plan = TaskManager.get_plan(plan_id)
        plan_toolkit = PlanToolkit(self.plan)
        terminate_toolkit = TerminateToolkit()
        all_functions = {"create_plan": plan_toolkit.create_plan, "update_plan": plan_toolkit.update_plan,
                         "terminate": terminate_toolkit.terminate}
        super().__init__(agent_instance, llm, all_functions)

    # ------------------------------------------------------------------
    # Single-agent planning loop
    # ------------------------------------------------------------------

    def create_fact(self, question):
        if get_prompt_type() == "limited_tools":
            self.history.append({"role": "system", "content": limited_tools_planner_system_prompt()})
            self.history.append({"role": "user", "content": limited_tools_planner_init_facts_prompt(question)})
        else:
            self.history.append({"role": "system", "content": planner_system_prompt()})
            self.history.append({"role": "user", "content": planner_init_facts_prompt(question)})
        result = self.llm.chat_to_llm(self.history)
        self.history.append({"role": "assistant", "content": result})
        self.plan.update_facts(result)
        return result

    def create_plan(self, question, output_format="", temperature=None, feedback=""):
        self.history.append(
            {"role": "user", "content": planner_create_plan_prompt(question, self.plan.facts, output_format, feedback=feedback)})
        return self.execute(self.history, max_iteration=1, temperature=temperature)

    def re_plan(self, question, output_format="", temperature=None, feedback=""):
        self.history.append(
            {"role": "user", "content": planner_re_plan_prompt(question, self.plan.format(), self.plan.facts, output_format, feedback=feedback)})
        return self.execute(self.history, max_iteration=1, temperature=temperature)

    def finalize_plan(self, question, output_format=""):
        """Produce the final answer. Returns (extracted_answer, raw_response)."""
        self.history.append(
            {"role": "user", "content": planner_finalize_plan_prompt(question, self.plan.format(), output_format)})
        raw_result = self.execute(self.history, max_iteration=1)
        result = self.extract_pattern(raw_result, "final_answer")
        print(f"raw_result is >>{raw_result}<<, result is {result}")
        self.plan.set_plan_result(result)
        return result, raw_result

    def extract_pattern(self, content: str, pattern="final_answer"):
        try:
            matches = re.findall(fr"<{pattern}>(.*?)</{pattern}>", content, re.DOTALL)
            return matches[-1].strip() if matches else content
        except Exception as e:
            print(f"Error extracting answer: {e}, current content: {content}")
            return content

    def reset_plan_history(self):
        """Keep only the system prompt and the fact-sheet creation exchange (first 3 messages)."""
        self.history = self.history[:3]

    # ------------------------------------------------------------------
    # Plan updates requested by inter-agent coordination
    # ------------------------------------------------------------------

    def _update_plan_in_fresh_context(self, prompt_builder, log_tag):
        """Ask the planner to call update_plan in a fresh context (dedicated system prompt + one user prompt).

        Retries up to 3 times, feeding back the error of the previous attempt.
        """
        feedback = ""
        for i in range(_MAX_PLAN_UPDATE_ATTEMPTS):
            print(f"[{log_tag}] Applying plan update (attempt {i + 1}/{_MAX_PLAN_UPDATE_ATTEMPTS})")
            messages = [
                {"role": "system", "content": planner_diversification_system_prompt()},
                {"role": "user", "content": prompt_builder(feedback)},
            ]
            try:
                result = self.execute(messages, max_iteration=1)
                if "Execution error" in str(result) or "Invalid update" in str(result):
                    raise ValueError(f"Tool execution failed: {result}")
                return result
            except Exception as e:
                print(f"[{log_tag}] Attempt {i + 1} failed: {e}")
                feedback = f"SYSTEM ERROR: The previous attempt failed with: {e}. Please follow the instructions and step preservation rules strictly."

        error_msg = f"Failed to apply plan update after {_MAX_PLAN_UPDATE_ATTEMPTS} attempts. Last error: {feedback}"
        print(f"[{log_tag}] {error_msg}")
        return error_msg

    def apply_diversification_instruction(self, question, instruction):
        """Modify the remaining plan according to a diversification directive."""
        return self._update_plan_in_fresh_context(
            lambda feedback: planner_apply_diversification_instruction_prompt(
                question, self.plan.format(), self.plan.facts, instruction, feedback=feedback),
            "Plan Diversifier",
        )

    def apply_moa_plan_synthesis(self, question, all_remaining_plans):
        """MoA: synthesize the remaining plan from all agents' remaining steps."""
        return self._update_plan_in_fresh_context(
            lambda feedback: moa_apply_plan_synthesis_prompt(
                question, self.plan.format(), self.plan.facts, all_remaining_plans, feedback=feedback),
            "MoA Plan Synthesis",
        )

    # ------------------------------------------------------------------
    # Fact-sheet updates requested by inter-agent coordination
    # ------------------------------------------------------------------

    def _update_facts(self, system_content, prompt):
        """Isolated LLM call (not appended to the planner history) that returns a new fact sheet."""
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ]
        result = self.llm.chat_to_llm(messages)
        if not result:
            raise ValueError("Empty fact sheet returned by the model")
        self.plan.update_facts(result)
        return result

    def update_fact_sheet_based_on_validated_facts(self, question, validated_facts, conflicts, soft_update=True):
        """Update the fact sheet with the verifier's resolutions.

        soft_update=True adds the verified value as a note next to the original belief.
        soft_update=False overwrites the conflicting facts.
        """
        if not isinstance(conflicts, list):
            conflicts = [conflicts]
        limited = get_prompt_type() == "limited_tools"
        if soft_update:
            builder = limited_tools_additive_update_facts_with_validation_prompt if limited else additive_update_facts_with_validation_prompt
        else:
            builder = limited_tools_update_facts_with_validation_prompt if limited else update_facts_with_validation_prompt
        return self._update_facts(
            "You are a helpful assistant. Update the fact sheet based on the provided verification results.",
            builder(question, self.plan.facts, validated_facts, conflicts),
        )

    def apply_peer_disagreement_notes(self, question, disagreement_text, conflicts):
        """Verifier-free variant: add notes on the values proposed by the other agents (nothing is verified)."""
        if not isinstance(conflicts, list):
            conflicts = [conflicts]
        builder = (limited_tools_additive_update_facts_from_peer_disagreement_prompt
                   if get_prompt_type() == "limited_tools"
                   else additive_update_facts_from_peer_disagreement_prompt)
        return self._update_facts(
            "You are a helpful assistant. Add disagreement notes to the fact sheet; verify nothing.",
            builder(question, self.plan.facts, disagreement_text, conflicts),
        )

    def update_fact_sheet_based_on_mad(self, question, debate_payload):
        """MAD: update the fact sheet given the other agents' fact sheets and plans."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Update the fact sheet based on other agents' discoveries."},
            {"role": "user", "content": mad_update_fact_sheet_prompt(question, self.plan.facts, debate_payload)},
        ]
        result = self.llm.chat_to_llm(messages)
        if not result:
            print("WARNING: Empty fact sheet from MAD update, keeping original")
            return self.plan.facts
        self.plan.update_facts(result)
        return result

    def update_fact_sheet_from_moa_consensus(self, consensus_facts):
        """MoA: replace the fact sheet with the synthesized consensus fact sheet."""
        self.plan.update_facts(consensus_facts)
        return consensus_facts
