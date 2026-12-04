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

"""Self-Refine baseline: each agent reviews its completed steps after every execution step.

When the review finds an error, a note is appended to the agent's fact sheet so that the
next re-planning step can fix it. With N>1 agents run independently (Independent + Self-Refine).
"""

import concurrent.futures
import json
import os
import re
import traceback
from pathlib import Path

import yaml

from cosight.cosight import CoSight
from cosight.llm.factory import llm_for_act, llm_for_plan, llm_for_tool, llm_for_vision
from excomm.executor import _MP_CONTEXT, copy_agent_files_to_task_workspace

MAX_ITERATIONS = 50

with open(Path(__file__).parent / "prompts" / "self_reflection.yaml", "r", encoding="utf-8") as _f:
    REVIEW_PROMPT = yaml.safe_load(_f)["self_reflection"]["comprehensive_review_prompt"]


def _completed_step_indices(agent):
    return {i for i, step in enumerate(agent.plan.steps) if agent.plan.step_statuses.get(step) == "completed"}


def perform_reflection(agent, question):
    """Review all completed steps. On error, append a reflection note to the fact sheet."""
    completed_steps_summary = []
    for i, step in enumerate(agent.plan.steps):
        if agent.plan.step_statuses.get(step) != "completed":
            continue
        summary = f"[Step {i}] {step}\n"
        tools = agent.plan.step_tools.get(step, [])
        if tools:
            summary += "  Tools Executed:\n"
            for t in tools:
                result_preview = t['result']
                if len(result_preview) > 500:
                    result_preview = result_preview[:500] + "... (truncated)"
                summary += f"    - {t['tool']}(args={t['args']}) -> {result_preview}\n"
        notes = agent.plan.step_notes.get(step, "")
        if notes:
            summary += f"  Final Notes: {notes}\n"
        completed_steps_summary.append(summary)

    prompt = REVIEW_PROMPT.format(
        task=question,
        facts=agent.plan.facts,
        plan=agent.plan.format(),
        completed_steps_summary="\n".join(completed_steps_summary)
    )
    messages = [
        {"role": "system", "content": "You are a rigid validation engine. You MUST output in the specified XML format."},
        {"role": "user", "content": prompt}
    ]
    try:
        response = agent.task_planner_agent.llm.chat_to_llm(messages)

        analysis_match = re.search(r'<analysis>(.*?)</analysis>', response, re.DOTALL)
        analysis = analysis_match.group(1).strip() if analysis_match else "No analysis provided."

        has_error = False
        first_error_step_index = -1
        explanation = ""
        result_match = re.search(r'<reflection_result>(.*?)</reflection_result>', response, re.DOTALL)
        if result_match:
            content = result_match.group(1)
            error_match = re.search(r'<has_error>\s*(true|false)\s*</has_error>', content, re.IGNORECASE)
            if error_match:
                has_error = error_match.group(1).lower() == 'true'
            idx_match = re.search(r'<first_error_step_index>\s*(-?\d+)\s*</first_error_step_index>', content)
            if idx_match:
                first_error_step_index = int(idx_match.group(1))
            expl_match = re.search(r'<explanation>(.*?)</explanation>', content, re.DOTALL)
            if expl_match:
                explanation = expl_match.group(1).strip()

        final_analysis = f"{analysis}\n\nExplanation: {explanation}" if explanation else analysis
        if has_error:
            error_fact = (
                f"\n[REFLECTION_LOG] CRITICAL ERROR DETECTED at Step {first_error_step_index}.\n"
                f"Analysis: {final_analysis}\n"
                f"Action Required: Re-plan to fix this error immediately."
            )
            agent.plan.update_facts(agent.plan.facts + error_fact)
        return {
            "has_error": has_error,
            "first_error_step_index": first_error_step_index,
            "analysis": final_analysis,
            "raw_response": response
        }
    except Exception as e:
        print(f"[Self-Refine] Reflection failed: {e}")
        return {"has_error": False, "analysis": f"Exception: {e}", "raw_response": str(e)}


def run_agent_to_completion(agent, question):
    """Plan, then alternate execution, re-planning and reflection until the agent finishes."""
    agent_log = {"steps": [], "reflections": []}
    if agent.workspace_path:
        os.environ['WORKSPACE_PATH'] = agent.workspace_path

    agent.execute_1_plan(question)
    agent_log["steps"].append({
        "step": 0,
        "expert_index": agent.index,
        "phase": "initial_plan",
        "facts": agent.plan.facts,
        "plan": agent.plan.format()
    })

    num_iterations = 0
    while not agent.finished and num_iterations < MAX_ITERATIONS:
        num_iterations += 1
        before_completed = _completed_step_indices(agent)
        try:
            agent.execute_2_loop(question)
        except Exception as e:
            print(f"[Agent {agent.index}] Execution failed: {e}")
            agent.finished = True
            agent.finalized_results = ("Error", str(e))
            break
        newly_completed = _completed_step_indices(agent) - before_completed

        if not agent.finished:
            try:
                agent.execute_3_loop_replan(question)
            except Exception as e:
                print(f"[Agent {agent.index}] Re-plan failed: {e}")

        agent_log["steps"].append({
            "step": num_iterations,
            "expert_index": agent.index,
            "phase": "execution",
            "facts": agent.plan.facts,
            "plan": agent.plan.format(),
            "newly_completed": list(newly_completed)
        })

        if not agent.finished and newly_completed:
            reflection_result = perform_reflection(agent, question)
            agent_log["reflections"].append({
                "iteration": num_iterations,
                "target_steps": list(newly_completed),
                **reflection_result
            })
    return agent, agent_log


class SelfRefineExecutor:
    """Runs num_agents independent Self-Refine agents."""

    def __init__(self, num_agents=1):
        self.num_agents = num_agents

    def __call__(self, question):
        log = {
            "question": question,
            "model_name": os.environ.get("MODEL_NAME", "unknown"),
            "steps": [[] for _ in range(self.num_agents)],
            "reflections": [[] for _ in range(self.num_agents)],
            "results": [],
        }
        task_workspace = os.getenv("WORKSPACE_PATH")

        agents = []
        for i in range(self.num_agents):
            if self.num_agents == 1:
                agent_workspace = task_workspace
            else:
                agent_workspace = os.path.join(task_workspace, f"agent_{i}")
                os.makedirs(agent_workspace, exist_ok=True)
            agent = CoSight(llm_for_plan, llm_for_act, llm_for_tool, llm_for_vision, workspace_path=agent_workspace)
            agent.index = i
            agents.append(agent)

        def adopt(original, outcome):
            try:
                updated, agent_log = outcome()
                agents[updated.index] = updated
                log["steps"][updated.index] = agent_log["steps"]
                log["reflections"][updated.index] = agent_log["reflections"]
            except Exception as e:
                print(f"[Self-Refine] Agent {original.index} failed: {e}")
                print(traceback.format_exc())
                original.finished = True
                original.finalized_results = ("Error", str(e))

        if self.num_agents == 1:
            adopt(agents[0], lambda: run_agent_to_completion(agents[0], question))
            os.environ["WORKSPACE_PATH"] = task_workspace
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.num_agents, mp_context=_MP_CONTEXT) as pool:
                futures = {pool.submit(run_agent_to_completion, agent, question): agent for agent in agents}
                for future in concurrent.futures.as_completed(futures):
                    adopt(futures[future], future.result)

        for agent in agents:
            log["results"].append({
                "final_result": agent.finalized_results[0],
                "analysis": agent.finalized_results[1]
            })
        copy_agent_files_to_task_workspace(agents, task_workspace)
        if task_workspace:
            with open(os.path.join(task_workspace, "execution_log_self_reflection.json"), "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=2)
        return [agent.finalized_results for agent in agents], log
