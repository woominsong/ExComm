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

"""Parsing of execution logs into agent trajectories (diversity) and critic inputs (error analysis).

Three log formats are supported:

  "standard"    excomm/executor.py (base, independent, excomm, mad, moa).
                log["steps"][agent] = [{step, facts, plan, updated_facts, updated_plan}, ...]
  "reflection"  baselines/self_refine.py. Same per-agent steps (without updated_facts) plus
                log["reflections"][agent] = [{iteration, target_steps, has_error, analysis, ...}, ...]
  "treesearch"  baselines/tree_search.py. log["steps"] is a flat list of
                {iteration, agent_index, facts, plan, status[, is_cloned, source_agent]}.
"""

import difflib
import re


def strip_facts_tags(text):
    """Remove <facts> wrapper tags from fact text."""
    return re.sub(r"</?facts>", "", text).strip()


def extract_completed_steps(plan_text):
    """(step_num, description, notes) for every completed plan step. notes defaults to the description."""
    results = []
    pattern = re.compile(
        r"Step(\d+)\s*:\[✓\]\s*(.+?)(?:\n[ \t]+Notes:\s*(.+?))?(?=\nStep\d|\Z)",
        re.DOTALL,
    )
    for m in pattern.finditer(plan_text):
        step_num = int(m.group(1))
        description = m.group(2).strip()
        notes = m.group(3).strip() if m.group(3) else description
        results.append((step_num, description, notes))
    return results


def newly_completed_notes(prev_plan, curr_plan):
    """Notes of the steps newly marked complete between two plan snapshots."""
    prev_done = {n for n, _, _ in extract_completed_steps(prev_plan)}
    new_notes = [
        notes
        for step_num, _, notes in extract_completed_steps(curr_plan)
        if step_num not in prev_done
    ]
    return "; ".join(new_notes) if new_notes else "Continued execution"


# ---------------------------------------------------------------------------
# Trajectory texts (diversity)
# ---------------------------------------------------------------------------

def extract_trajectory_text(steps):
    """Trajectory text of one agent: the final plan from Step0 onwards, without inline LaTeX,
    prefixed by a common header. Falls back to the GIVEN OR VERIFIED FACTS section if the plan is empty."""
    if not steps:
        return ""

    plan = steps[-1].get("plan", "")
    if plan.strip():
        m = re.search(r"Step\d.+", plan, re.DOTALL)
        text = m.group(0) if m else plan
        text = re.sub(r"\$[^$]+\$", "", text)
        return "Progress: completed\nSteps:\n" + text

    facts = strip_facts_tags(steps[-1].get("facts", ""))
    m = re.search(r"###\s*GIVEN OR VERIFIED FACTS\n(.*?)(?=###|\Z)", facts, re.DOTALL)
    if m:
        return m.group(1).strip()
    return facts[:500]


def steps_by_agent_treesearch(log):
    """Per-agent step lists from the flat tree-search log.

    A cloned/re-planned agent has two entries per iteration (execution, then re-plan). The last one
    is kept, since it is the state the agent continues from. Cloned steps carry "cloned_from".
    """
    by_iter_agent = {}
    for entry in log.get("steps", []):
        key = (entry.get("iteration", 0), entry.get("agent_index", 0))
        by_iter_agent[key] = entry

    by_agent = {}
    for (iteration, agent_idx), entry in by_iter_agent.items():
        by_agent.setdefault(agent_idx, []).append(entry)

    result = {}
    for idx, entries in by_agent.items():
        entries.sort(key=lambda e: e.get("iteration", 0))
        normalized = []
        for i, e in enumerate(entries):
            step = {
                "step": e.get("iteration", i),
                "facts": e.get("facts", ""),
                "plan": e.get("plan", ""),
                "updated_facts": "",
                "updated_plan": "",
            }
            if e.get("is_cloned"):
                step["cloned_from"] = e.get("source_agent")
            normalized.append(step)
        result[idx] = normalized
    return result


def detect_log_format(log):
    """'standard', 'treesearch' or 'reflection'."""
    steps = log.get("steps", [])
    if steps and isinstance(steps[0], dict) and "agent_index" in steps[0]:
        return "treesearch"
    if "reflections" in log:
        return "reflection"
    return "standard"


def get_per_agent_steps(log):
    """Non-empty step lists, one per agent."""
    if detect_log_format(log) == "treesearch":
        by_agent = steps_by_agent_treesearch(log)
        return [by_agent[idx] for idx in sorted(by_agent)]
    return [steps for steps in log.get("steps", []) if steps]


def load_trajectories(log):
    """One trajectory text per agent."""
    return [extract_trajectory_text(steps) for steps in get_per_agent_steps(log)]


def load_per_step_plans(log):
    """result[step_idx] = [plan of agent 0, plan of agent 1, ...].

    Agents that finished early repeat their final plan for the remaining steps.
    """
    all_agent_steps = get_per_agent_steps(log)
    if len(all_agent_steps) < 2:
        return []

    max_steps = max(len(steps) for steps in all_agent_steps)
    if max_steps == 0:
        return []

    result = []
    for step_idx in range(max_steps):
        step_texts = []
        for agent_steps in all_agent_steps:
            step = agent_steps[min(step_idx, len(agent_steps) - 1)]
            step_texts.append(step.get("plan", ""))
        result.append(step_texts)
    return result


# ---------------------------------------------------------------------------
# Critic input (error analysis)
# ---------------------------------------------------------------------------

def compute_fact_diff(old_facts, new_facts):
    """+/- line diff between two fact strings."""
    old_lines = strip_facts_tags(old_facts).splitlines()
    new_lines = strip_facts_tags(new_facts).splitlines()
    diff = difflib.unified_diff(old_lines, new_lines, lineterm="", n=0)
    return "\n".join(line for line in diff if not line.startswith(("---", "+++", "@@")))


def _build_conflict_lookup(conflict_reports):
    """{step_num: [conflict, ...]} for the steps with detected conflicts."""
    lookup = {}
    for cr in conflict_reports:
        report = cr.get("report", {})
        if not report.get("has_conflicts"):
            continue
        lookup[cr.get("step", 0)] = report.get("conflicts", [])
    return lookup


def _format_conflicts_for_agent(conflicts, agent_idx):
    """Conflicts relevant to one agent, formatted as a fact diff of its communication step."""
    lines = []
    agent_key = str(agent_idx)
    for conflict in conflicts:
        agents = [str(a) for a in conflict.get("agents", [])]
        desc = conflict.get("description", "")
        values = conflict.get("values", {})

        if agent_key not in agents and not values:
            continue

        if agent_key in values:
            own_val = values[agent_key]
            other_vals = [f"agent_{k}: {v}" for k, v in values.items() if k != agent_key]
            if other_vals:
                lines.append(
                    f"+    *   (Note: Conflict detected — {desc} "
                    f"Your position: {own_val}. "
                    f"Other agents: {'; '.join(other_vals)})"
                )
            else:
                lines.append(
                    f"+    *   (Note: Internal inconsistency detected — {desc} "
                    f"Your position: {own_val})"
                )
        else:
            other_vals = [f"agent_{k}: {v}" for k, v in values.items()]
            lines.append(
                f"+    *   (Note: Other agents have a conflict — {desc} "
                f"Positions: {'; '.join(other_vals)})"
            )
    return "\n".join(lines)


def _step_action_and_diff(steps, i):
    step = steps[i]
    curr_facts = strip_facts_tags(step.get("facts", ""))
    if i == 0:
        action = "Initialize approach and set up initial facts for the problem."
        fact_diff = "\n".join(f"+{line}" for line in curr_facts.splitlines() if line.strip())
    else:
        action = newly_completed_notes(steps[i - 1].get("plan", ""), step.get("plan", ""))
        prev_facts_raw = steps[i - 1].get("updated_facts") or steps[i - 1].get("facts", "")
        fact_diff = compute_fact_diff(prev_facts_raw, curr_facts)
    return curr_facts, action, fact_diff


def format_execution_for_critic(steps, agent_idx, conflict_reports=None, include_communication=True):
    """One agent's steps as the <step_N> / <communication_step_N> blocks of the critic prompt.

    The communication step shows the facts changed by ExComm's soft update (updated_facts), or
    else the conflicts reported for that step.
    """
    if not steps:
        return ""

    conflict_lookup = _build_conflict_lookup(conflict_reports or [])
    parts = []

    for i, step in enumerate(steps):
        step_num = step.get("step", i)
        curr_facts, action, fact_diff = _step_action_and_diff(steps, i)

        if "cloned_from" in step:
            src = step["cloned_from"]
            parts.append(
                f"<cloning_step_{step_num}>\n"
                f"Action: This agent was pruned and re-initialized by cloning from agent_{src}. "
                f"The facts and plan below reflect agent_{src}'s state after re-planning. "
                f"Do NOT attribute the inherited state as errors introduced by this agent.\n"
                f"</cloning_step_{step_num}>"
            )

        parts.append(
            f"<step_{step_num}>\n"
            f"Action: {action}\n"
            f"Fact Diff:\n{fact_diff}\n"
            f"</step_{step_num}>"
        )

        if include_communication:
            comm_content = ""
            updated_facts = step.get("updated_facts", "")
            if updated_facts:
                comm_diff = compute_fact_diff(curr_facts, updated_facts)
                if comm_diff.strip():
                    comm_content = comm_diff
            if not comm_content and step_num in conflict_lookup:
                comm_content = _format_conflicts_for_agent(conflict_lookup[step_num], agent_idx)

            if comm_content.strip():
                parts.append(
                    f"<communication_step_{step_num}>\n"
                    f"Action: Review and update facts based on verification\n"
                    f"Fact Diff:\n{comm_content}\n"
                    f"</communication_step_{step_num}>"
                )

    return "\n\n".join(parts)


def _format_with_reflections(steps, reflections):
    """Like format_execution_for_critic(), with a <reflection_step_N> block after each reflected step."""
    refl_by_iter = {r["iteration"]: r for r in (reflections or [])}
    if not steps:
        return ""

    parts = []
    for i, step in enumerate(steps):
        step_num = step.get("step", i)
        curr_facts, action, fact_diff = _step_action_and_diff(steps, i)

        parts.append(
            f"<step_{step_num}>\n"
            f"Action: {action}\n"
            f"Fact Diff:\n{fact_diff}\n"
            f"</step_{step_num}>"
        )

        updated_facts = step.get("updated_facts", "")
        if updated_facts:
            comm_diff = compute_fact_diff(curr_facts, updated_facts)
            if comm_diff.strip():
                parts.append(
                    f"<communication_step_{step_num}>\n"
                    f"Action: Review and update facts based on verification\n"
                    f"Fact Diff:\n{comm_diff}\n"
                    f"</communication_step_{step_num}>"
                )

        refl = refl_by_iter.get(step_num)
        if refl:
            has_error = refl.get("has_error", False)
            error_step = refl.get("first_error_step_index", -1)
            analysis = refl.get("analysis", "")
            status = (
                f"ERROR DETECTED at step {error_step}. {analysis}"
                if has_error
                else f"No errors found. {analysis}"
            )
            parts.append(
                f"<reflection_step_{step_num}>\n"
                f"Action: Self-reflection on completed steps {refl.get('target_steps', [])}\n"
                f"Result: {status}\n"
                f"</reflection_step_{step_num}>"
            )

    return "\n\n".join(parts)


def format_execution_for_critic_auto(log, agent_idx, include_communication=True):
    """Critic input for one agent of any log format.

    include_communication=False drops the <communication_step_N> blocks (used for runs without
    inter-agent communication and for the detectability classifier).
    """
    fmt = detect_log_format(log)
    conflict_reports = log.get("conflict_reports", []) if include_communication else []

    if fmt == "treesearch":
        steps = steps_by_agent_treesearch(log).get(agent_idx, [])
        return format_execution_for_critic(steps, agent_idx, conflict_reports,
                                           include_communication=include_communication)

    if fmt == "reflection":
        steps_all = log.get("steps", [])
        refls_all = log.get("reflections", [])
        steps = steps_all[agent_idx] if agent_idx < len(steps_all) else []
        refls = refls_all[agent_idx] if agent_idx < len(refls_all) else []
        return _format_with_reflections(steps, refls)

    steps_all = log.get("steps", [])
    steps = steps_all[agent_idx] if agent_idx < len(steps_all) else []
    return format_execution_for_critic(steps, agent_idx, conflict_reports,
                                       include_communication=include_communication)
