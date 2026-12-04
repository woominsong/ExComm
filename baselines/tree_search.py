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

"""Tree Search baseline (Best-of-N with branch cloning).

After every execution step, a process reward model (an LLM judge) scores every agent. The
lower-scoring half of the unfinished agents is overwritten by clones of the top half
(workspace files and planner state), and every unfinished agent then re-plans.
"""

import concurrent.futures
import copy
import json
import os
import re
import shutil
import traceback
from pathlib import Path

import yaml

from cosight.cosight import CoSight
from cosight.llm.factory import llm_for_act, llm_for_plan, llm_for_tool, llm_for_vision
from cosight.task.task_manager import TaskManager
from excomm.executor import EXECUTION_TIMEOUT, Executor, copy_agent_files_to_task_workspace

MAX_ITERATIONS = 30

with open(Path(__file__).parent / "prompts" / "prm.yaml", "r", encoding="utf-8") as _f:
    PRM_PROMPT = yaml.safe_load(_f)["prm"]["prompt"]


def clone_agent_state(src_agent, target_agent):
    """Overwrite target_agent with a copy of src_agent (workspace files and planner state).

    The target keeps its own index, plan id and workspace directory.
    """
    if os.path.exists(target_agent.workspace_path):
        shutil.rmtree(target_agent.workspace_path)
    shutil.copytree(src_agent.workspace_path, target_agent.workspace_path)

    target_agent.plan = copy.deepcopy(src_agent.plan)
    target_agent.finished = src_agent.finished
    target_agent.finalized_results = src_agent.finalized_results
    TaskManager.set_plan(target_agent.plan_id, target_agent.plan)

    planner = target_agent.task_planner_agent
    planner.history = copy.deepcopy(src_agent.task_planner_agent.history)
    planner.plan = target_agent.plan
    planner.plan_id = target_agent.plan_id
    update_plan = planner.functions.get("update_plan")
    if hasattr(update_plan, "__self__"):
        update_plan.__self__.plan = target_agent.plan


def prm_score(agent, question):
    """Score an agent's current state with the PRM prompt. Returns {"score": float, "analysis": str}."""
    last_step_idx = -1
    for i, step in enumerate(agent.plan.steps):
        if agent.plan.step_statuses.get(step) == "completed":
            last_step_idx = i
    plan_str = agent.plan.format()
    messages = [{"role": "user", "content": PRM_PROMPT.format(
        task=question,
        step_index=last_step_idx,
        action_output=plan_str,
        facts=agent.plan.facts,
        plan=plan_str
    )}]
    try:
        response = copy.copy(llm_for_plan).chat_to_llm(messages)
        analysis_match = re.search(r'<analysis>(.*?)</analysis>', response, re.DOTALL)
        score_match = re.search(r'<score>\s*(\d+(\.\d+)?)\s*</score>', response)
        return {
            "score": float(score_match.group(1)) if score_match else 0,
            "analysis": analysis_match.group(1).strip() if analysis_match else "No analysis provided.",
        }
    except Exception as e:
        print(f"[PRM] Evaluation failed for agent {agent.index}: {e}")
        print(traceback.format_exc())
        return {"score": 0, "analysis": f"Eval failed: {str(e)[:100]}"}


class TreeSearchExecutor(Executor):
    """Runs num_agents agents with PRM-guided selection and cloning (top 50% survive)."""

    def __init__(self, num_agents=4):
        super().__init__(num_agents=num_agents, coordination="none")
        self.top_k = max(1, num_agents // 2)

    def __call__(self, question):
        log = {
            "question": question,
            "model_name": os.environ.get("MODEL_NAME", "unknown"),
            "steps": [],
            "prm_evaluations": [],
            "cloning_history": [],
            "results": [],
        }
        self._timeout_retries = {i: 0 for i in range(self.num_agents)}
        task_workspace = os.getenv("WORKSPACE_PATH")

        agents = []
        for i in range(self.num_agents):
            agent_workspace = os.path.join(task_workspace, f"agent_{i}")
            os.makedirs(agent_workspace, exist_ok=True)
            agent = CoSight(llm_for_plan, llm_for_act, llm_for_tool, llm_for_vision, workspace_path=agent_workspace)
            agent.index = i
            agent.finished = False
            agent.finalized_results = ("Error", "Not finished")
            agents.append(agent)

        self._run_phase(agents, list(range(self.num_agents)), "execute_1_plan", EXECUTION_TIMEOUT, question)

        num_iterations = 0
        while any(not a.finished for a in agents) and num_iterations < MAX_ITERATIONS:
            num_iterations += 1

            # Expansion: execute the ready steps of every unfinished agent
            self._run_phase(agents, [a.index for a in agents if not a.finished], "execute_2_loop",
                            EXECUTION_TIMEOUT, question)
            for agent in agents:
                log["steps"].append({
                    "iteration": num_iterations,
                    "agent_index": agent.index,
                    "facts": agent.plan.facts,
                    "plan": agent.plan.format(),
                    "status": "finished" if agent.finished else "active"
                })

            # Evaluation
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(agents)) as pool:
                futures = {pool.submit(prm_score, agent, question): agent.index for agent in agents}
                scores = {futures[f]: f.result() for f in concurrent.futures.as_completed(futures)}
            log["prm_evaluations"].append({"iteration": num_iterations, "scores": scores})

            # Selection and cloning among unfinished agents
            candidates = [i for i in range(len(agents)) if not agents[i].finished]
            if not candidates:
                break
            ranked = sorted(candidates, key=lambda i: scores.get(i, {"score": 0})["score"], reverse=True)
            top, low = ranked[:self.top_k], ranked[self.top_k:]
            cloning_ops = []
            for k, target_idx in enumerate(low):
                source_idx = top[k % len(top)]
                clone_agent_state(agents[source_idx], agents[target_idx])
                cloning_ops.append({"source": source_idx, "target": target_idx})
            log["cloning_history"].append({"iteration": num_iterations, "ops": cloning_ops})

            # Re-plan every unfinished branch (in-process, one thread per agent)
            to_replan = [i for i in range(len(agents)) if not agents[i].finished]
            if to_replan:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_replan)) as pool:
                    futures = {pool.submit(agents[i].execute_3_loop_replan, question): i for i in to_replan}
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            future.result()
                        except Exception as e:
                            print(f"[TreeSearch] Agent {futures[future]} re-plan failed: {e}")
            cloned = {op["target"]: op["source"] for op in cloning_ops}
            for i in to_replan:
                entry = {
                    "iteration": num_iterations,
                    "agent_index": i,
                    "facts": agents[i].plan.facts,
                    "plan": agents[i].plan.format(),
                    "status": "re-planned",
                    "is_cloned": i in cloned,
                }
                if i in cloned:
                    entry["source_agent"] = cloned[i]
                log["steps"].append(entry)
            self._save_tree_log(log)

        for agent in agents:
            log["results"].append({
                "final_result": agent.finalized_results[0],
                "analysis": agent.finalized_results[1]
            })
        copy_agent_files_to_task_workspace(agents, task_workspace)
        self._save_tree_log(log)
        return [agent.finalized_results for agent in agents], log

    @staticmethod
    def _save_tree_log(log):
        task_workspace = os.getenv("WORKSPACE_PATH")
        if task_workspace:
            with open(os.path.join(task_workspace, "execution_log_tree_search.json"), "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=2)
