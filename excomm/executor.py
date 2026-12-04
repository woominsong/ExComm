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

"""Multi-agent executor: runs N Co-Sight agents on one task with optional coordination.

Coordination modes:
  - "none":   agents run independently (Base with N=1, Independent Scaling with N>1).
  - "excomm": ExComm. Online Belief Consistency Module (conflict detection + verifier +
              fact-sheet updates) and Trajectory Diversification Module (batched plan analysis
              + plan modification), run after every execution step.
  - "mad":    Multi-Agent Debate baseline (agents read each other's fact sheets and plans).
  - "moa":    Mixture-of-Agents baseline (centralized fact synthesis, history selection,
              and plan synthesis).

Each agent works in its own workspace (``<task_workspace>/agent_<i>``) and runs in a separate
process for every phase. Coordination runs in the parent process between phases.
"""

import concurrent.futures
import copy
import multiprocessing
import os
import re
import shutil
import signal
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

from cosight.agent.planner.prompt.planner_prompt import (
    moa_select_history_prompt,
    moa_synthesize_fact_sheet_prompt,
    planner_batched_diversify_plan_prompt,
)
from cosight.agent.planner.prompt.verifier_prompt import verifier_task_description
from cosight.cosight import CoSight
from cosight.llm.factory import llm_for_act, llm_for_plan, llm_for_tool, llm_for_vision
from cosight.task.task_manager import TaskManager
from excomm.consistency import Conflict, detect_fact_conflicts, parse_conflict_resolutions

MAX_STEPS = 30
EXECUTION_TIMEOUT = 21600  # seconds per agent per execution phase
REPLAN_TIMEOUT = 3600      # seconds per agent per re-planning phase
MAX_TIMEOUT_RETRIES = 3

COORDINATION_MODES = ("none", "excomm", "mad", "moa")

_MP_CONTEXT = multiprocessing.get_context("fork")


def _join_lingering_threads(timeout=5):
    """Join leftover daemon threads (e.g. finished stream readers) before forking worker processes."""
    main = threading.main_thread()
    for t in threading.enumerate():
        if t is not main and t.is_alive() and t.daemon:
            t.join(timeout=timeout)


def copy_agent_files_to_task_workspace(agents, task_workspace):
    """Copy files created by the agents (e.g. downloads) into the task workspace (first agent wins)."""
    if not task_workspace:
        return
    for agent in agents:
        if not agent.workspace_path or agent.workspace_path == task_workspace:
            continue
        try:
            items = os.listdir(agent.workspace_path)
        except Exception as e:
            print(f"[File Copy] Error listing {agent.workspace_path}: {e}")
            continue
        for item in items:
            if item in ("console.log", "logs") or item.startswith("agent_"):
                continue
            src_path = os.path.join(agent.workspace_path, item)
            dst_path = os.path.join(task_workspace, item)
            if os.path.exists(dst_path):
                continue
            try:
                if os.path.isfile(src_path):
                    shutil.copy2(src_path, dst_path)
                elif os.path.isdir(src_path):
                    shutil.copytree(src_path, dst_path)
            except Exception as e:
                print(f"[File Copy] Failed to copy {item}: {e}")


def _sync_agent_workspaces(agents):
    """Make every agent's workspace contain the union of all agents' files (used by MoA)."""
    all_files = {}
    for agent in agents:
        if not agent.workspace_path:
            continue
        try:
            for item in os.listdir(agent.workspace_path):
                if item in ("console.log", "logs") or item.startswith("agent_"):
                    continue
                all_files.setdefault(item, (os.path.join(agent.workspace_path, item), agent.index))
        except Exception as e:
            print(f"[MoA File Sync] Error listing {agent.workspace_path}: {e}")

    for agent in agents:
        if not agent.workspace_path:
            continue
        for item, (src, src_idx) in all_files.items():
            dst = os.path.join(agent.workspace_path, item)
            if src_idx == agent.index or os.path.exists(dst):
                continue
            try:
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
                elif os.path.isdir(src):
                    shutil.copytree(src, dst)
            except Exception as e:
                print(f"[MoA File Sync] Failed to copy {item} to agent_{agent.index}: {e}")


def run_in_agent_workspace(agent, func, *args, timeout=None, **kwargs):
    """Run ``func`` with WORKSPACE_PATH set to the agent's workspace. Returns (agent, result).

    When called from a main thread (i.e. inside a worker process), ``timeout`` is enforced with
    SIGALRM and raises TimeoutError.
    """
    old_workspace_path = os.environ.get("WORKSPACE_PATH")
    if agent.workspace_path:
        os.environ["WORKSPACE_PATH"] = agent.workspace_path

    use_alarm = bool(timeout) and threading.current_thread() is threading.main_thread()
    try:
        if use_alarm:
            def handler(signum, frame):
                raise TimeoutError(f"Execution timed out after {timeout} seconds")
            signal.signal(signal.SIGALRM, handler)
            signal.alarm(timeout)
        try:
            result = func(*args, **kwargs)
        finally:
            if use_alarm:
                signal.alarm(0)
        return agent, result
    finally:
        if agent.workspace_path:
            if old_workspace_path is not None:
                os.environ["WORKSPACE_PATH"] = old_workspace_path
            else:
                os.environ.pop("WORKSPACE_PATH", None)


def _rebind_plan(agent, plan):
    """Point an agent (and its planner's plan tools) to a new Plan object."""
    agent.plan = plan
    agent.task_planner_agent.plan = plan
    update_plan = agent.task_planner_agent.functions.get("update_plan")
    if hasattr(update_plan, "__self__"):
        update_plan.__self__.plan = plan
    TaskManager.set_plan(agent.plan_id, plan)


def _mad_update_for_agent(agent, question, debate_payload, plan_instruction):
    """MAD round for one agent: fact-sheet update, then plan update."""
    updated_facts = agent.task_planner_agent.update_fact_sheet_based_on_mad(question, debate_payload)
    plan_update_result = agent.task_planner_agent.apply_diversification_instruction(question, plan_instruction)
    return updated_facts, plan_update_result


def _moa_plan_synthesis_for_agent(agent, question, all_remaining_plans):
    return agent.task_planner_agent.apply_moa_plan_synthesis(question, all_remaining_plans)


class Executor:
    """Runs ``num_agents`` Co-Sight agents on a task.

    Args:
        num_agents: Number of agents (N).
        coordination: One of COORDINATION_MODES.
        diversify: ExComm only. Enable the Trajectory Diversification Module.
        soft_update: ExComm only. Add verified values as notes next to the original belief
            (soft update). If False, the conflicting facts are overwritten (hard update).
        verifier: ExComm only. Resolve detected conflicts with the verifier agent. If False,
            conflicting agents receive (unverified) notes on the other agents' differing values,
            and already-reported conflicts are not reported again.
        role: "planner" for task-solving agents, "verifier" for the verifier agent.
    """

    def __init__(self, num_agents=4, coordination="excomm", diversify=True, soft_update=True,
                 verifier=True, role="planner"):
        if coordination not in COORDINATION_MODES:
            raise ValueError(f"Unknown coordination mode: {coordination}")
        self.num_agents = num_agents
        self.coordination = coordination if num_agents >= 2 else "none"
        self.diversify = diversify
        self.soft_update = soft_update
        self.verifier = verifier
        self.role = role
        self._resolved_conflicts = []
        self._timeout_retries = {}

        # Dedicated LLM clients for coordination calls (each copy has its own connection pool)
        self._llm_for_fact_check = copy.copy(llm_for_plan)
        self._llm_for_diversify = copy.copy(llm_for_plan)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def __call__(self, question, context_fact_sheets=None):
        """Solve ``question``. Returns (results, log), where results[i] = (final_answer, raw_response)."""
        log = {
            "question": question,
            "model_name": os.environ.get("MODEL_NAME", "unknown"),
            "steps": [[] for _ in range(self.num_agents)],
            "results": [None for _ in range(self.num_agents)],
            "conflict_reports": [],
            "verifier_log": [],
            "diversifier_log": [],
            "debate_log": [],
            "moa_log": [],
        }
        self._resolved_conflicts = []
        self._timeout_retries = {i: 0 for i in range(self.num_agents)}

        agents = self._create_agents()

        # Step 0: fact sheets and initial plans
        if self.role == "verifier":
            self._run_phase(agents, list(range(self.num_agents)), "execute_1_plan", EXECUTION_TIMEOUT,
                            question, "", context_fact_sheets)
        else:
            self._run_phase(agents, list(range(self.num_agents)), "execute_1_plan", EXECUTION_TIMEOUT, question)
        for i, agent in enumerate(agents):
            log["steps"][i].append({
                "step": 0,
                "facts": agent.plan.facts,
                "plan": agent.plan.format(),
                "updated_facts": "",
                "updated_plan": ""
            })

        if self.coordination == "excomm":
            self.detect_and_resolve_conflicts(agents, question, log, step_num=0)
            if self.diversify:
                self.diversify_plans(agents, question, log, step_num=0)
        elif self.coordination == "mad":
            self.run_mad_debate(agents, [a.index for a in agents if not a.finished], question, log, step_num=0)
        elif self.coordination == "moa":
            self.run_moa_round(agents, [a.index for a in agents if not a.finished], question, log, step_num=0)

        num_steps = 0
        while not all(agent.finished for agent in agents) and num_steps < MAX_STEPS:
            num_steps += 1
            self._save_log(log)

            # Execute the ready steps of every unfinished agent (or finalize agents with no steps left)
            pending = [a.index for a in agents if not a.finished]
            self._run_phase(agents, pending, "execute_2_loop", EXECUTION_TIMEOUT, question)

            if self.coordination == "none":
                self.re_plan_agents(agents, [i for i in pending if not agents[i].finished], question)

            for agent in agents:
                if agent.finished:
                    log["results"][agent.index] = {
                        "final_result": agent.finalized_results[0],
                        "analysis": agent.finalized_results[1]
                    }
                else:
                    log["steps"][agent.index].append({
                        "step": num_steps,
                        "expert_index": agent.index,
                        "facts": agent.plan.facts,
                        "plan": agent.plan.format(),
                        "updated_facts": "",
                        "updated_plan": ""
                    })

            active = [a.index for a in agents if not a.finished]
            if self.coordination == "none" or not active:
                continue

            if self.coordination == "excomm":
                self._excomm_round(agents, active, question, log, num_steps)
            elif self.coordination == "mad":
                self.run_mad_debate(agents, active, question, log, step_num=num_steps)
            elif self.coordination == "moa":
                self.run_moa_round(agents, active, question, log, step_num=num_steps)
            self.re_plan_agents(agents, [a.index for a in agents if not a.finished], question)

        for agent in agents:
            log["results"][agent.index] = {
                "final_result": agent.finalized_results[0],
                "analysis": agent.finalized_results[1]
            }
        copy_agent_files_to_task_workspace(agents, os.getenv("WORKSPACE_PATH"))
        self._save_log(log)
        return [agent.finalized_results for agent in agents], log

    def _create_agents(self):
        task_workspace = os.getenv("WORKSPACE_PATH")
        agents = []
        for i in range(self.num_agents):
            agent_workspace = None
            if task_workspace:
                if self.num_agents == 1:
                    agent_workspace = task_workspace
                else:
                    agent_workspace = os.path.join(task_workspace, f"agent_{i}")
                    os.makedirs(agent_workspace, exist_ok=True)
                    # Give each agent a copy of the task files (e.g. GAIA attachments)
                    for item in os.listdir(task_workspace):
                        src = os.path.join(task_workspace, item)
                        dst = os.path.join(agent_workspace, item)
                        try:
                            if os.path.isfile(src):
                                shutil.copy2(src, dst)
                            elif os.path.isdir(src) and not item.startswith("agent_"):
                                shutil.copytree(src, dst, dirs_exist_ok=True)
                        except Exception as e:
                            print(f"Failed to copy {item} to {agent_workspace}: {e}")
            agent = CoSight(llm_for_plan, llm_for_act, llm_for_tool, llm_for_vision,
                            workspace_path=agent_workspace, role=self.role)
            agent.index = i
            agent.finished = False
            agent.finalized_results = ("Error", "Not finished")
            agents.append(agent)
        return agents

    def _save_log(self, log):
        task_workspace = os.getenv("WORKSPACE_PATH")
        if not task_workspace:
            return
        import json
        try:
            with open(os.path.join(task_workspace, f"execution_log_{self.role}.json"), "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save execution log: {e}")

    # ------------------------------------------------------------------
    # Running agent phases (one process per agent)
    # ------------------------------------------------------------------

    def _on_timeout(self, agent):
        self._timeout_retries[agent.index] += 1
        if self._timeout_retries[agent.index] >= MAX_TIMEOUT_RETRIES:
            print(f"Agent {agent.index} failed after {MAX_TIMEOUT_RETRIES} timeouts.")
            agent.finished = True
            agent.finalized_results = ("Error", "Execution timed out after multiple retries")
        else:
            print(f"Agent {agent.index} timed out (attempt {self._timeout_retries[agent.index]}/{MAX_TIMEOUT_RETRIES}).")

    def _run_phase(self, agents, indices, method_name, timeout, *args):
        """Run ``agent.<method_name>(*args)`` for the given agents and store the updated agents in place.

        A single agent runs in-process. Several agents run in parallel worker processes.
        """
        if not indices:
            return
        if len(indices) == 1:
            agent = agents[indices[0]]
            try:
                updated, _ = run_in_agent_workspace(agent, getattr(agent, method_name), *args, timeout=timeout)
                agents[agent.index] = updated
                self._timeout_retries[agent.index] = 0
            except TimeoutError:
                self._on_timeout(agent)
            except Exception as e:
                print(f"Agent {agent.index} failed: {e}")
                print(traceback.format_exc())
                agent.finished = True
                agent.finalized_results = ("Error", str(e))
            return

        _join_lingering_threads()
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(indices), mp_context=_MP_CONTEXT) as pool:
            future_to_agent = {
                pool.submit(run_in_agent_workspace, agents[i], getattr(agents[i], method_name), *args, timeout=timeout): agents[i]
                for i in indices
            }
            for future in concurrent.futures.as_completed(future_to_agent):
                agent = future_to_agent[future]
                try:
                    updated, _ = future.result()
                    agents[agent.index] = updated
                    self._timeout_retries[agent.index] = 0
                except TimeoutError:
                    self._on_timeout(agent)
                except Exception as e:
                    print(f"Agent {agent.index} failed: {e}")
                    print(traceback.format_exc())
                    agent.finished = True
                    agent.finalized_results = ("Error", str(e))

    def re_plan_agents(self, agents, indices, question):
        self._run_phase(agents, indices, "execute_3_loop_replan", REPLAN_TIMEOUT, question)

    def _run_update_in_workers(self, agents, indices, func, args_by_index, tag):
        """Run ``func(agent, *args_by_index[i])`` in worker processes and adopt the updated agent state."""
        results = {}
        _join_lingering_threads()
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(indices), mp_context=_MP_CONTEXT) as pool:
            future_to_index = {
                pool.submit(run_in_agent_workspace, agents[i], func, agents[i], *args_by_index[i],
                            timeout=EXECUTION_TIMEOUT): i
                for i in indices
            }
            for future in concurrent.futures.as_completed(future_to_index):
                i = future_to_index[future]
                try:
                    updated, result = future.result()
                    agents[i].plan = updated.plan
                    agents[i].task_planner_agent = updated.task_planner_agent
                    results[i] = result
                except Exception as e:
                    print(f"[{tag}] Agent {i} failed: {e}")
                    print(traceback.format_exc())
        return results

    # ------------------------------------------------------------------
    # ExComm
    # ------------------------------------------------------------------

    def _excomm_round(self, agents, active, question, log, step_num):
        """Belief consistency and trajectory diversification, run concurrently."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            fc_future = pool.submit(self.detect_and_resolve_conflicts, agents, question, log,
                                    step_num=step_num, defer_updates=True)
            div_future = (pool.submit(self.diversify_plans, agents, question, log,
                                      step_num=step_num, active_indices=active, parallel=True)
                          if self.diversify else None)
            fact_sheet_updates = fc_future.result()
            if div_future:
                div_future.result()

        for agent_idx, updated_facts in fact_sheet_updates.items():
            agents[agent_idx].task_planner_agent.plan.facts = updated_facts
            if log["steps"][agent_idx]:
                log["steps"][agent_idx][-1]["updated_facts"] = updated_facts

        for agent in agents:
            steps_log = log["steps"][agent.index]
            if steps_log and steps_log[-1].get("plan") != agent.plan.format():
                steps_log[-1]["updated_plan"] = agent.plan.format()

    def detect_and_resolve_conflicts(self, agents, question, log, step_num=0, defer_updates=False):
        """Detect conflicts between the agents' fact sheets and update the involved agents' fact sheets.

        With ``defer_updates=True`` the new fact sheets are returned as {agent_index: facts}
        and are not applied in place.
        """
        all_facts = [agent.plan.facts for agent in agents]
        conflict_report = detect_fact_conflicts(
            all_facts, self._llm_for_fact_check,
            resolved_conflicts=None if self.verifier else self._resolved_conflicts,
        )
        log["conflict_reports"].append({"step": step_num, "report": asdict(conflict_report)})

        if not conflict_report.has_conflicts:
            print(f"[Consistency] Step {step_num}: No conflicts detected")
            return {}

        print(f"[Consistency] Step {step_num}: Detected {len(conflict_report.conflicts)} conflicts")
        if self.verifier:
            updates_by_agent = self._verify_conflicts(agents, question, conflict_report, all_facts, log, step_num)
        else:
            updates_by_agent = self._peer_notes_from_conflicts(agents, conflict_report, log, step_num)

        fact_sheet_updates = {}
        with ThreadPoolExecutor(max_workers=max(1, len(agents))) as pool:
            futures = {}
            for agent_idx, (text, conflicts) in updates_by_agent.items():
                planner = agents[agent_idx].task_planner_agent
                if self.verifier:
                    future = pool.submit(planner.update_fact_sheet_based_on_validated_facts,
                                         question, text, conflicts, soft_update=self.soft_update)
                else:
                    future = pool.submit(planner.apply_peer_disagreement_notes, question, text, conflicts)
                futures[future] = agent_idx
            for future in as_completed(futures):
                agent_idx = futures[future]
                try:
                    updated_fact_sheet = future.result()
                except Exception as e:
                    print(f"[Consistency] Error updating the fact sheet of agent {agent_idx}: {e}")
                    continue
                if defer_updates:
                    fact_sheet_updates[agent_idx] = updated_fact_sheet
                else:
                    agents[agent_idx].task_planner_agent.plan.facts = updated_fact_sheet
                    if log["steps"][agent_idx]:
                        log["steps"][agent_idx][-1]["updated_facts"] = updated_fact_sheet
        return fact_sheet_updates

    def _verify_conflicts(self, agents, question, conflict_report, all_facts, log, step_num):
        """Run the verifier agent. Returns {agent_index: (validated_facts_text, conflicts)}."""
        # The verifier can access every file the agents have downloaded
        copy_agent_files_to_task_workspace(agents, os.getenv("WORKSPACE_PATH"))

        verifier = Executor(num_agents=1, coordination="none", role="verifier")
        verification_task = verifier_task_description(question, conflict_report.conflicts)
        context_fact_sheets = "\n\n".join(
            f'<agent_fact_sheet expert_index="{i}">\n{facts}\n</agent_fact_sheet>'
            for i, facts in enumerate(all_facts)
        )
        results, verifier_log = verifier(verification_task, context_fact_sheets=context_fact_sheets)
        verifier_result, verifier_raw_result = results[0]
        log["verifier_log"].append({"step": step_num, "log": verifier_log})

        if verifier_result is None or (isinstance(verifier_result, str) and verifier_result.startswith("Error")):
            print(f"[Consistency] Verifier returned an error: {verifier_result}. Skipping fact-sheet updates.")
            log["verifier_log"][-1]["skipped_updates"] = True
            return {}

        resolutions = parse_conflict_resolutions(verifier_raw_result)
        log["verifier_log"][-1]["resolutions"] = resolutions
        print(f"[Consistency] Parsed {len(resolutions)} conflict resolutions.")

        # Only the agents involved in a conflict receive its resolution
        updates_by_agent = {}
        for resolution in resolutions:
            conflict = Conflict(
                agents=resolution['conflict_agents'],
                description=resolution['description'],
                values=resolution['values'],
                severity="high",
            )
            line = (f"- For conflict regarding '{conflict.description}', the verified fact is: "
                    f"{resolution['correct_value']} (Reason: {resolution['source']})\n")
            for agent_idx in resolution['conflict_agents']:
                if 0 <= agent_idx < len(agents):
                    text, conflicts = updates_by_agent.get(agent_idx, ("", []))
                    updates_by_agent[agent_idx] = (text + line, conflicts + [conflict])
        return updates_by_agent

    def _peer_notes_from_conflicts(self, agents, conflict_report, log, step_num):
        """Verifier-free variant. Returns {agent_index: (disagreement_text, conflicts)}."""
        updates_by_agent = {}
        for conflict in conflict_report.conflicts:
            for agent_idx in conflict.agents:
                if not (0 <= agent_idx < len(agents)):
                    continue
                other_values = list(dict.fromkeys(v for k, v in conflict.values.items() if k != agent_idx))
                if other_values:
                    alts = ", ".join(f"'{v}'" for v in other_values)
                    line = (f"- For '{conflict.description}', other agents propose differing "
                            f"value(s): {alts}. None is confirmed correct.\n")
                else:
                    # Single-agent error finding without a peer alternative
                    line = (f"- A potential error was flagged in your facts: "
                            f"'{conflict.description}'. This is unverified — double-check it.\n")
                text, conflicts = updates_by_agent.get(agent_idx, ("", []))
                updates_by_agent[agent_idx] = (text + line, conflicts + [conflict])
            self._resolved_conflicts.append(conflict)

        log["verifier_log"].append({
            "step": step_num,
            "no_verifier": True,
            "soft_updates": {idx: text for idx, (text, _) in updates_by_agent.items()},
        })
        return updates_by_agent

    def diversify_plans(self, agents, question, log, step_num=0, active_indices=None, parallel=False):
        """Batched plan analysis followed by plan modifications for the targeted agents."""
        if active_indices is None:
            active_indices = list(range(len(agents)))

        all_plans = [(agent.index, agent.plan.format(), not agent.finished) for agent in agents]
        analysis_result = self._llm_for_diversify.chat_to_llm([
            {"role": "system", "content": "You are a plan diversification analyst. Analyze multiple expert plans and identify opportunities for orthogonal diversification."},
            {"role": "user", "content": planner_batched_diversify_plan_prompt(question, all_plans)}
        ])
        directives = parse_diversification_directives(analysis_result)
        log["diversifier_log"].append({
            "step": step_num,
            "analysis_result": analysis_result,
            "directives": directives
        })
        directives = [d for d in directives
                      if d["target_agent_index"] in active_indices and 0 <= d["target_agent_index"] < len(agents)]
        if not directives:
            print(f"[Diversification] Step {step_num}: No plan modifications.")
            return

        def apply(directive):
            target_idx = directive["target_agent_index"]
            instruction = directive["modification_instruction"]
            result = agents[target_idx].task_planner_agent.apply_diversification_instruction(question, instruction)
            log["diversifier_log"].append({
                "step": step_num,
                "expert_index": target_idx,
                "instruction": instruction,
                "agent_response": result
            })

        if parallel:
            with ThreadPoolExecutor(max_workers=len(directives)) as pool:
                for future in as_completed([pool.submit(apply, d) for d in directives]):
                    try:
                        future.result()
                    except Exception as e:
                        print(f"[Diversification] Step {step_num}: Error applying a directive: {e}")
        else:
            for directive in directives:
                apply(directive)
                target_idx = directive["target_agent_index"]
                steps_log = log["steps"][target_idx]
                if steps_log and steps_log[-1]["plan"] != agents[target_idx].plan.format():
                    steps_log[-1]["updated_plan"] = agents[target_idx].plan.format()

    # ------------------------------------------------------------------
    # MAD baseline
    # ------------------------------------------------------------------

    def run_mad_debate(self, agents, active, question, log, step_num):
        """Every active agent reads the other agents' fact sheets and plans and updates its own."""
        if len(active) < 2:
            return
        snapshots = {i: (agents[i].plan.facts, agents[i].plan.format()) for i in active}
        payloads = {}
        for i in active:
            others = [snapshots[j] for j in active if j != i]
            debate_payload = (
                "These are the current facts and plans discovered by other agents:\n\n"
                + "\n\n".join(
                    f"Agent response {k}: ```Fact Sheet:\n{o_facts}\n\nPlan:\n{o_plan}```"
                    for k, (o_facts, o_plan) in enumerate(others, 1)
                )
            )
            plan_instruction = (
                "These are the current plans of other agents "
                "(their approaches might be all wrong — use critical thinking):\n\n"
                + "\n\n".join(f"Agent plan {k}: ```{o_plan}```" for k, (o_facts, o_plan) in enumerate(others, 1))
                + "\n\nUsing their progress as additional advice with critical thinking, "
                "update your own plan to best solve the task. "
                "Notice that their approaches might be all wrong. "
                "Keep your current approach if it is already optimal."
            )
            payloads[i] = (question, debate_payload, plan_instruction)

        results = self._run_update_in_workers(agents, active, _mad_update_for_agent, payloads, "MAD")
        for i, (updated_facts, plan_update_result) in results.items():
            steps_log = log["steps"][i]
            if steps_log and not steps_log[-1].get("updated_facts"):
                steps_log[-1]["updated_facts"] = updated_facts
            if steps_log and steps_log[-1].get("plan") != agents[i].plan.format():
                steps_log[-1]["updated_plan"] = agents[i].plan.format()
            log["debate_log"].append({
                "step": step_num,
                "expert_index": i,
                "debate_payload_length": len(payloads[i][1]),
                "updated_facts_length": len(updated_facts) if updated_facts else 0,
                "plan_update_result": str(plan_update_result)[:200],
            })

    # ------------------------------------------------------------------
    # MoA baseline
    # ------------------------------------------------------------------

    def run_moa_round(self, agents, active, question, log, step_num):
        """Centralized synthesis: consensus fact sheet, best execution history, synthesized plans."""
        if len(active) < 2:
            return
        active_agents = [agents[i] for i in active]

        # 1. Consensus fact sheet, broadcast to every active agent
        all_facts = [(a.index, a.plan.facts) for a in active_agents]
        consensus_facts = copy.copy(self._llm_for_fact_check).chat_to_llm([
            {"role": "system", "content": "You are a helpful assistant. Synthesize fact sheets from multiple agents."},
            {"role": "user", "content": moa_synthesize_fact_sheet_prompt(question, all_facts)},
        ])
        if not consensus_facts or len(consensus_facts.strip()) < 10:
            consensus_facts = "\n\n---\n\n".join(f for _, f in all_facts if f)
        for a in active_agents:
            a.task_planner_agent.update_fact_sheet_from_moa_consensus(consensus_facts)

        # 2. Select the best execution history
        labels = [chr(ord('A') + k) for k in range(len(active_agents))]
        label_to_agent = {f"Agent {label}": a for label, a in zip(labels, active_agents)}
        agent_histories = [(f"Agent {label}", a.plan.format()) for label, a in zip(labels, active_agents)]
        selection_response = copy.copy(self._llm_for_diversify).chat_to_llm([
            {"role": "system", "content": "You are a helpful assistant. Select the best execution path."},
            {"role": "user", "content": moa_select_history_prompt(question, consensus_facts, agent_histories)},
        ])
        selected = parse_moa_history_selection(selection_response, label_to_agent)
        if selected is None:
            selected = max(active_agents, key=lambda a: a.plan.get_progress()['completed'])

        # 3. Every agent continues from the selected history and synthesizes its remaining plan
        remaining_plans_parts = []
        for label, a in zip(labels, active_agents):
            remaining = [s for s in a.plan.steps if a.plan.step_statuses.get(s) == "not_started"]
            if remaining:
                steps_str = "\n".join(f"  {k + 1}. {s}" for k, s in enumerate(remaining))
                remaining_plans_parts.append(f'<agent_remaining_plan agent="{label}">\n{steps_str}\n</agent_remaining_plan>')
        all_remaining_plans = "\n\n".join(remaining_plans_parts)

        source_plan = copy.deepcopy(selected.plan)
        for a in active_agents:
            _rebind_plan(a, copy.deepcopy(source_plan))
        self._run_update_in_workers(agents, active, _moa_plan_synthesis_for_agent,
                                    {i: (question, all_remaining_plans) for i in active}, "MoA")

        # 4. Share downloaded files between all agents
        _sync_agent_workspaces(active_agents)

        log["moa_log"].append({
            "step": step_num,
            "num_agents": len(active_agents),
            "consensus_facts_length": len(consensus_facts) if consensus_facts else 0,
            "selected_agent_index": selected.index,
            "remaining_plans_payload_length": len(all_remaining_plans),
            "selection_response": str(selection_response)[:300],
        })


def parse_diversification_directives(llm_response):
    """Parse <directive> blocks into [{"target_agent_index": int, "modification_instruction": str}]."""
    directives = []
    match = re.search(r'<diversification_directives>(.*?)</diversification_directives>', llm_response or "", re.DOTALL)
    if not match:
        return directives
    for content in re.findall(r'<directive>(.*?)</directive>', match.group(1), re.DOTALL):
        idx_match = re.search(r'<target_agent_index>(\d+)</target_agent_index>', content)
        instr_match = re.search(r'<modification_instruction>(.*?)</modification_instruction>', content, re.DOTALL)
        if idx_match and instr_match:
            directives.append({
                "target_agent_index": int(idx_match.group(1)),
                "modification_instruction": instr_match.group(1).strip()
            })
    return directives


def parse_moa_history_selection(response, label_to_agent):
    """Parse ``<selected_agent>Agent X</selected_agent>`` (falls back to the first "Agent X" mention)."""
    if not response:
        return None
    xml_match = re.search(r'<selected_agent>\s*(Agent\s*[A-Z])\s*</selected_agent>', response, re.IGNORECASE)
    if xml_match:
        label = f"Agent {xml_match.group(1).strip()[-1].upper()}"
        if label in label_to_agent:
            return label_to_agent[label]
    agent_match = re.search(r'Agent\s+([A-Z])', response)
    if agent_match:
        label = f"Agent {agent_match.group(1).upper()}"
        if label in label_to_agent:
            return label_to_agent[label]
    return None
