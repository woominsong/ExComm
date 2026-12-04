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

import uuid

from cosight.agent.actor.instance.actor_agent_instance import create_actor_instance
from cosight.agent.actor.task_actor_agent import TaskActorAgent
from cosight.agent.planner.instance.planner_agent_instance import create_planner_instance
from cosight.agent.planner.task_plannr_agent import TaskPlannerAgent
from cosight.agent.planner.verifier_plannr_agent import VerifierPlannerAgent
from cosight.task.task_manager import TaskManager
from cosight.task.todolist import Plan

MAX_PLAN_STEPS = 50


class CoSight:
    """A single Co-Sight agent: fact sheet + plan (planner) and per-step execution (actors).

    The agent is driven in three phases so that an outer executor can interleave
    coordination between them:
      1. ``execute_1_plan``: create the initial fact sheet and plan.
      2. ``execute_2_loop``: execute all currently ready steps (or finalize if none remain).
      3. ``execute_3_loop_replan``: revise the plan given the step results.

    ``role="verifier"`` uses the verifier planner, which resolves conflicts between
    agents' fact sheets with a single-step plan.
    """

    def __init__(self, plan_llm, act_llm, tool_llm, vision_llm, workspace_path=None, role="planner"):
        self.plan_id = f"plan_{uuid.uuid4().hex}"
        self.plan = Plan()
        self.role = role
        TaskManager.set_plan(self.plan_id, self.plan)
        self.workspace_path = workspace_path

        if role == "verifier":
            self.task_planner_agent = VerifierPlannerAgent(
                create_planner_instance(f"verifier_{self.plan_id}"),
                plan_llm,
                self.plan_id,
                workspace_path=workspace_path
            )
        else:
            self.task_planner_agent = TaskPlannerAgent(
                create_planner_instance(f"planner_{self.plan_id}"),
                plan_llm,
                self.plan_id,
                workspace_path=workspace_path
            )
        self.act_llm = act_llm
        self.tool_llm = tool_llm
        self.vision_llm = vision_llm

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Re-register the plan with TaskManager in the worker process
        TaskManager.set_plan(self.plan_id, self.plan)

    def execute_1_plan(self, question, output_format="", context_fact_sheets=None):
        """Create the initial fact sheet and plan.

        Args:
            question: The task question.
            output_format: Optional output format constraints.
            context_fact_sheets: For verifier agents, the formatted fact sheets of the agents in conflict.

        Returns:
            Tuple of (initial_fact_sheet, created_plan).
        """
        self.finished = False
        self.finalized_results = ("Error", "Not finished")

        if self.role == "verifier" and context_fact_sheets:
            initial_fact_sheet = self.task_planner_agent.create_fact(question, context_fact_sheets)
        else:
            initial_fact_sheet = self.task_planner_agent.create_fact(question)

        # The verifier uses a fixed single-step plan
        if self.role == "verifier":
            self.plan.update(
                title="Conflict Resolution",
                steps=["Resolve the provided conflicts using available tools and information"],
                dependencies={}
            )
            return initial_fact_sheet, "Verification plan created"

        # Retry plan creation: up to 8 blocks (history reset between blocks) x 3 attempts (with feedback)
        created_plan = None
        for i_block in range(8):
            temp = None
            if i_block > 0:
                print(f"Plan creation block retry {i_block}: resetting planner history and using temperature 0.6")
                self.task_planner_agent.reset_plan_history()
                temp = 0.6

            feedback = ""
            for i_attempt in range(3):
                print(f"Plan creation: block {i_block}, attempt {i_attempt}")
                try:
                    created_plan = self.task_planner_agent.create_plan(
                        question, output_format, temperature=temp, feedback=feedback
                    )
                except Exception as e:
                    print(f"Plan creation exception: {e}")
                    created_plan = f"Execution error: {e}"

                if self.plan.get_ready_steps() and len(self.plan.steps) <= MAX_PLAN_STEPS:
                    return initial_fact_sheet, created_plan

                if len(self.plan.steps) > MAX_PLAN_STEPS:
                    feedback = (
                        f"SYSTEM ERROR: The previous plan had {len(self.plan.steps)} steps, which exceeds the limit of {MAX_PLAN_STEPS}. "
                        f"This usually means the 'steps' argument was incorrectly formatted. "
                        f"Please ensure 'steps' is a valid JSON list of strings, e.g., ['Step 1', 'Step 2']. "
                        f"Do NOT provide a single string or a list of dictionaries."
                    )
                elif "Execution error" in str(created_plan):
                    feedback = (
                        f"SYSTEM ERROR: The previous tool call failed with: {created_plan}. "
                        f"Please fix the tool call format. Ensure 'steps' is a list of plain strings and the arguments are in the correct JSON format."
                    )
                else:
                    feedback = (
                        f"SYSTEM ERROR: Plan creation failed. Result was: {created_plan}. "
                        f"Please use the create_plan tool with correct arguments."
                    )

        return initial_fact_sheet, created_plan

    def execute_2_loop(self, question, output_format=""):
        """Execute all ready steps, or finalize the answer when no steps remain."""
        if len(self.plan.steps) > MAX_PLAN_STEPS:
            print(f"Plan execution aborted: Too many steps ({len(self.plan.steps)}).")
            self.finished = True
            self.finalized_results = ("Error", "Plan execution aborted: Too many steps.")
            return "Plan execution aborted: Too many steps."

        ready_steps = self.plan.get_ready_steps()
        if not ready_steps:
            print("No more ready steps to execute")
            self.finished = True
            self.finalized_results = self.task_planner_agent.finalize_plan(question, output_format)
            return self.finalized_results

        print(f"Found {ready_steps} ready steps to execute")
        results = self.execute_steps(question, ready_steps)
        print(f"All steps completed with results: {results}")

    def execute_3_loop_replan(self, question, output_format="", default_feedback=""):
        """Revise the plan given the latest step results (history is kept across attempts)."""
        if self.role == "verifier":
            # The verifier's single-step plan is not revised
            return None

        re_plan_result = None
        feedback = default_feedback

        for i_attempt in range(3):
            print(f"Re-planning: attempt {i_attempt}")
            try:
                re_plan_result = self.task_planner_agent.re_plan(question, output_format, feedback=feedback)
            except Exception as e:
                print(f"Re-plan exception: {e}")
                re_plan_result = f"Execution error: {e}"

            if "Execution error" in str(re_plan_result) or "ValueError" in str(re_plan_result):
                error_feedback = (
                    f"SYSTEM ERROR: The previous tool call failed with: {re_plan_result}. "
                    f"Please fix the tool call format. Ensure 'steps' is a list of plain strings, "
                    f"NOT dictionaries like {{'title': '...', 'description': '...'}}."
                )
                feedback = (default_feedback + "\n" + error_feedback).strip() if default_feedback else error_feedback
                print(f"Re-plan failed, will retry with feedback: {feedback[:100]}...")
            else:
                break

        print(f"re-plan_result is {re_plan_result}")
        return re_plan_result

    def execute_steps(self, question, ready_steps):
        results = {}
        for step_index in ready_steps:
            print(f"Starting execution of step {step_index}")
            # Each step is executed by a fresh actor agent
            task_actor_agent = TaskActorAgent(create_actor_instance(f"actor_{self.plan_id}_{step_index}"), self.act_llm,
                                              self.vision_llm, self.tool_llm, self.plan_id, workspace_path=self.workspace_path)
            result = task_actor_agent.act(question=question, step_index=step_index)
            print(f"Completed execution of step {step_index} with result: {result}")
            results[step_index] = result
        return results
