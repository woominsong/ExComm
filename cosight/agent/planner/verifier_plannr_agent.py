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
from cosight.agent.planner.prompt.verifier_prompt import (
    verifier_finalize_plan_prompt,
    verifier_init_facts_prompt,
    verifier_planner_system_prompt,
)
from cosight.entity.AgentInstance import AgentInstance
from cosight.llm.chat_llm import ChatLLM
from cosight.task.task_manager import TaskManager
from cosight.tool.plan_toolkit import PlanToolkit
from cosight.tool.terminate_toolkit import TerminateToolkit


class VerifierPlannerAgent(BaseAgent):
    """Planner of the verifier agent, which resolves conflicts between the agents' fact sheets."""

    def __init__(self, agent_instance: AgentInstance, llm: ChatLLM, plan_id, workspace_path=None):
        self.plan = TaskManager.get_plan(plan_id)
        plan_toolkit = PlanToolkit(self.plan)
        terminate_toolkit = TerminateToolkit()
        all_functions = {"create_plan": plan_toolkit.create_plan, "update_plan": plan_toolkit.update_plan,
                         "terminate": terminate_toolkit.terminate}
        super().__init__(agent_instance, llm, all_functions)

    def create_fact(self, question, context_fact_sheets=None):
        """Create the verifier's fact sheet from the conflict description and the agents' fact sheets."""
        self.history.append({"role": "system", "content": verifier_planner_system_prompt()})
        self.history.append({"role": "user", "content": verifier_init_facts_prompt(question, context_fact_sheets or "No context provided.")})
        result = self.llm.chat_to_llm(self.history)
        self.history.append({"role": "assistant", "content": result})
        self.plan.update_facts(result)
        return result

    def finalize_plan(self, question, output_format=""):
        """Return (all <conflict_resolution> blocks, raw_response)."""
        self.history.append(
            {"role": "user", "content": verifier_finalize_plan_prompt(question, self.plan.format(), output_format)})
        raw_result = self.execute(self.history, max_iteration=1)
        resolution_blocks = re.findall(r'<conflict_resolution>.*?</conflict_resolution>', raw_result, re.DOTALL)
        result = "\n".join(resolution_blocks) if resolution_blocks else raw_result
        print(f"raw_result is >>{raw_result}<<, result is {result}")
        self.plan.set_plan_result(result)
        return result, raw_result
