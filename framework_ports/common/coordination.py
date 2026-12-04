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

"""Framework-independent method logic: the two ExComm modules (belief-state
consistency, trajectory diversification), majority voting, and the per-round
steps of the self-refine and tree-search baselines.

Everything operates on SolverState views and the backend's structured-output
and verifier-agent channels.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from framework_ports.common import prompts
from framework_ports.common.backend import ExCommBackend
from framework_ports.common.state import SolverState

VERIFIER_SYSTEM_PROMPT = "You are a precise verification agent."
VERIFIER_MAX_STEPS = 8


# ---------------------------------------------------------------------------
# Structured-output schemas (shared by both backends)
# ---------------------------------------------------------------------------

class PlanModel(BaseModel):
    """A plan: an ordered to-do list of concrete steps."""
    steps: list[str] = Field(description="Ordered list of concrete plan steps.")


class AgentValue(BaseModel):
    agent_index: int = Field(description="Index of the agent holding this value.")
    value: str = Field(description="The value this agent states for the conflicting fact.")


def _normalize_values(value):
    """Accept the mapping form {"0": "40", "1": "39"} for per-agent values."""
    if isinstance(value, dict):
        normalized = []
        for key, val in value.items():
            try:
                normalized.append({"agent_index": int(str(key).strip().lstrip("agent_")),
                                   "value": str(val)})
            except (TypeError, ValueError):
                continue
        return normalized
    if value is None:
        return []
    return value


class ConflictModel(BaseModel):
    agents: list[int] = Field(description="Indices of the agents involved in the conflict.")
    description: str = Field(description="Brief description of the conflicting fact.")
    values: list[AgentValue] = Field(default_factory=list,
                                     description="Each involved agent's stated value.")
    severity: str = Field(default="high", description='"high" or "low".')

    _coerce_values = field_validator("values", mode="before")(_normalize_values)


class ConflictReportModel(BaseModel):
    analysis: str = Field(default="", description="Brief reasoning about potential conflicts.")
    conflicts: list[ConflictModel] = Field(default_factory=list,
                                           description="All true conflicts found; empty if none.")


class ResolutionModel(BaseModel):
    agents: list[int] = Field(description="Indices of the agents involved in the conflict.")
    description: str = Field(description="What fact was conflicting.")
    values: list[AgentValue] = Field(default_factory=list)
    correct_value: str = Field(description="The verified correct value.")
    reason: str = Field(default="", description="Brief justification / how it was verified.")

    _coerce_values = field_validator("values", mode="before")(_normalize_values)


class ResolutionListModel(BaseModel):
    resolutions: list[ResolutionModel] = Field(default_factory=list)


class DirectiveModel(BaseModel):
    target_agent_index: int = Field(description="Index of the agent whose plan must shift.")
    modification_instruction: str = Field(
        description="Specific instruction for how to orthogonally shift the plan.")


class DirectiveListModel(BaseModel):
    analysis: str = Field(default="", description="Brief comparison of the plans.")
    directives: list[DirectiveModel] = Field(
        default_factory=list,
        description="At most one directive per agent; empty if no diversification is needed.")


class PRMScoreModel(BaseModel):
    analysis: str = Field(default="", description="Brief evaluation of the branch's progress.")
    score: float = Field(description="Score between 0 and 10.")


class ReflectionModel(BaseModel):
    has_error: bool = Field(description="Whether an unresolved error was found.")
    first_error_step_index: int = Field(
        default=-1, description="0-based plan index of the first (root-cause) error, or -1.")
    explanation: str = Field(default="", description="What the error is and what to fix.")


class FinalizeModel(BaseModel):
    answer: str = Field(description="The final answer, as concisely as possible.")
    analysis: str = Field(description="2-4 sentence rationale and confidence assessment.")


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_structured_text(text: str, schema: type[BaseModel]) -> Optional[BaseModel]:
    """Parse a JSON object embedded in free text and validate it against `schema`.

    Candidates: ```json fenced blocks (last first), then top-level {...} spans
    (largest first). Returns None if none validates."""
    if not text:
        return None
    fenced: list[str] = [
        m.group(1)
        for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    ]
    outer: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                outer.append(text[start:i + 1])
                start = -1
    candidates = list(reversed(fenced)) + sorted(outer, key=len, reverse=True)
    for candidate in candidates:
        try:
            return schema.model_validate(json.loads(candidate))
        except Exception:
            continue
    return None


def parse_resolutions_xml(text: str) -> Optional[ResolutionListModel]:
    """Parse verifier output written as <conflict_resolution> XML blocks."""
    matches = re.findall(r"<conflict_resolution>(.*?)</conflict_resolution>", text, re.DOTALL)
    if not matches:
        return None
    resolutions = []
    for block in matches:
        agents_m = re.search(r"<conflict_agents>\s*([\d,\s]+)\s*</conflict_agents>", block)
        agents = [int(a.strip()) for a in agents_m.group(1).split(",")] if agents_m else []
        desc_m = re.search(r"<description>\s*(.*?)\s*</description>", block, re.DOTALL)
        value_m = re.search(r"<correct_value>\s*(.*?)\s*</correct_value>", block, re.DOTALL)
        source_m = re.search(r"<source>\s*(.*?)\s*</source>", block, re.DOTALL)
        values = [AgentValue(agent_index=int(i), value=v.strip())
                  for i, v in re.findall(r"<agent_(\d+)>\s*(.*?)\s*</agent_\d+>", block, re.DOTALL)]
        if agents and value_m:
            resolutions.append(ResolutionModel(
                agents=agents,
                description=desc_m.group(1).strip() if desc_m else "",
                values=values,
                correct_value=value_m.group(1).strip(),
                reason=source_m.group(1).strip() if source_m else "",
            ))
    return ResolutionListModel(resolutions=resolutions) if resolutions else None


def best_effort_answer(observations: list[str]) -> str:
    """Fallback answer when the finalize call fails: a native final answer from
    the observations if any, else the last observation that is not a bracketed
    error marker."""
    for observation in reversed(observations):
        if observation.startswith("[native final answer]"):
            return observation[len("[native final answer]"):].strip()
    for observation in reversed(observations):
        if observation.strip() and not observation.lstrip().startswith("["):
            return observation.strip()
    return ""


# ---------------------------------------------------------------------------
# Belief-state consistency module
# ---------------------------------------------------------------------------

async def consistency_module(
    problem: str,
    states: list[SolverState],
    backend: ExCommBackend,
) -> dict[int, list[str]]:
    """Detect conflicting verified facts across the agents' belief documents
    (and single-agent intrinsic errors), resolve them with a verifier agent, and
    return soft-update notes keyed by the agents involved in each conflict.

    All detected conflicts are passed to the verifier. A note whose exact text
    is already in the target agent's belief document is not added again."""
    belief_docs = [s.beliefs for s in states]

    report = await backend.structured_call(
        prompts.CONFLICT_DETECTION_SYSTEM,
        prompts.conflict_detection_prompt(belief_docs),
        ConflictReportModel,
    )
    if report is None:
        return {}
    conflicts = [c for c in report.conflicts if c.agents]
    if not conflicts:
        return {}

    conflicts_text = prompts.format_conflicts_for_verifier(conflicts)
    fact_sheets_text = prompts.format_fact_sheets_for_verifier(belief_docs)
    try:
        final_text, observations = await backend.run_single_agent(
            prompts.verifier_prompt(problem, conflicts_text, fact_sheets_text),
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            max_steps=VERIFIER_MAX_STEPS,
        )
    except Exception as e:
        print(f"[consistency] verifier run failed: {e}")
        return {}

    parsed = parse_structured_text(final_text, ResolutionListModel)
    if parsed is None:
        parsed = parse_resolutions_xml(final_text)
    if parsed is None or not parsed.resolutions:
        # Extract the resolutions from the verifier transcript with one structured call.
        transcript = "\n---\n".join(
            part for part in ([final_text] + list(observations)) if part)
        if transcript.strip():
            parsed = await backend.structured_call(
                "You extract structured conclusions from a verification transcript.",
                prompts.resolution_extraction_prompt(conflicts_text, transcript),
                ResolutionListModel,
            )
    if parsed is None or not parsed.resolutions:
        print(f"[consistency] unparseable verifier output (treated as no-op): "
              f"{final_text[:500]!r}")
        return {}

    states_by_id = {s.agent_id: s for s in states}
    suggestions: dict[int, list[str]] = {}
    for resolution in parsed.resolutions:
        text = prompts.resolution_suggestion(
            resolution.description, resolution.correct_value, resolution.reason)
        for agent_id in resolution.agents:
            state = states_by_id.get(agent_id)
            if state is None:
                continue
            if text in state.beliefs or text in suggestions.get(agent_id, []):
                continue
            suggestions.setdefault(agent_id, []).append(text)
    return suggestions


# ---------------------------------------------------------------------------
# Trajectory diversification module
# ---------------------------------------------------------------------------

async def diversification_module(
    problem: str,
    states: list[SolverState],
    backend: ExCommBackend,
) -> dict[int, str]:
    """Batched analysis of all agents' plans (never their belief documents).
    Returns at most one directive per unfinished agent."""
    all_plans = [(s.agent_id, s.plan_text(), not s.finished) for s in states]
    result = await backend.structured_call(
        prompts.DIVERSIFY_SYSTEM,
        prompts.diversify_prompt(problem, all_plans),
        DirectiveListModel,
    )
    if result is None:
        return {}

    eligible = {s.agent_id for s in states if not s.finished}
    directives: dict[int, str] = {}
    for directive in result.directives:
        idx = directive.target_agent_index
        if idx in eligible and idx not in directives and directive.modification_instruction.strip():
            directives[idx] = directive.modification_instruction.strip()
    return directives


async def coordinate(
    problem: str,
    states: list[SolverState],
    backend: ExCommBackend,
    replan_after: bool = True,
) -> list[SolverState]:
    """One ExComm coordination pass. Both modules run concurrently on the same
    snapshot. Then the soft updates and plan directives are applied, followed by
    one re-plan of every active agent."""
    resolutions, directives = await asyncio.gather(
        consistency_module(problem, states, backend),
        diversification_module(problem, states, backend),
    )
    if resolutions:
        states = await backend.apply_resolutions(states, resolutions)
    if directives:
        states = await backend.apply_directives(states, directives)

    active_ids = [s.agent_id for s in states if not s.finished]
    if replan_after and active_ids:
        states = await backend.replan(states, active_ids)
    return states


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def majority_vote_answer(states: list[SolverState]) -> str:
    """Most common finalized answer. Bracketed error markers are ignored unless
    nothing else is available."""
    candidates = [s.answer.strip() for s in states if s.answer and s.answer.strip()]
    substantive = [a for a in candidates if not a.startswith("[")]
    pool = substantive if substantive else candidates
    if pool:
        return Counter(pool).most_common(1)[0][0]
    return ""


# ---------------------------------------------------------------------------
# Self-refine
# ---------------------------------------------------------------------------

async def self_reflect_each(
    problem: str,
    states: list[SolverState],
    backend: ExCommBackend,
    stepped_agent_ids: set[int],
) -> list[SolverState]:
    """Each agent that executed a step this round and is not finished reviews
    its own trajectory. If an error is found, a self-correction note is appended
    to its own belief document."""
    notes: dict[int, list[str]] = {}
    for state in states:
        if state.finished or state.agent_id not in stepped_agent_ids:
            continue
        completed_summary = None
        if prompts.is_gaia():
            completed = []
            for i in range(min(state.plan_cursor, len(state.plan))):
                summary = f"[Step {i}] {state.plan[i]}"
                if i < len(state.observations):
                    summary += f"\n  Final Notes: {state.observations[i]}"
                completed.append(summary)
            completed_summary = "\n".join(completed)
        result = await backend.structured_call(
            prompts.REFLECTION_SYSTEM,
            prompts.reflection_prompt(problem, state.beliefs, state.plan_text(),
                                      state.observations,
                                      completed_steps_summary=completed_summary),
            ReflectionModel,
        )
        if result is None:
            continue
        if result.has_error and result.explanation.strip():
            notes[state.agent_id] = [prompts.self_correction_note(
                result.explanation.strip(),
                first_error_step_index=result.first_error_step_index)]
    if notes:
        states = await backend.apply_resolutions(states, notes)
    return states


# ---------------------------------------------------------------------------
# Tree search
# ---------------------------------------------------------------------------

async def prm_score_branch(
    problem: str,
    state: SolverState,
    backend: ExCommBackend,
) -> float:
    """PRM score of a branch in [0, 10]. 0 if the reply cannot be parsed."""
    progress = state.observations[-1] if state.observations else "(no observations yet)"
    result = await backend.structured_call(
        prompts.PRM_SYSTEM,
        prompts.prm_prompt(problem, state.plan_text(), state.beliefs, progress),
        PRMScoreModel,
    )
    if result is None:
        return 0.0
    return max(0.0, min(10.0, result.score))


async def tree_search_round(
    problem: str,
    states: list[SolverState],
    backend: ExCommBackend,
) -> list[SolverState]:
    """PRM-score every unfinished branch, keep the top k = num_agents // 2,
    overwrite each eliminated branch with a clone of a survivor, then re-plan
    every unfinished branch. Finished branches take no part in the selection."""
    pool = [s for s in states if not s.finished]
    if len(pool) <= 1:
        return states

    scores = await asyncio.gather(
        *[prm_score_branch(problem, s, backend) for s in pool]
    )
    scored = sorted(zip(pool, scores), key=lambda pair: pair[1], reverse=True)

    k = max(1, len(states) // 2)
    k = min(k, len(pool))
    survivors = [s for s, _ in scored[:k]]
    eliminated = [s for s, _ in scored[k:]]

    for i, victim in enumerate(eliminated):
        source = survivors[i % len(survivors)]
        states = await backend.clone_agent(states, source.agent_id, victim.agent_id)

    unfinished_ids = [s.agent_id for s in states if not s.finished]
    if unfinished_ids:
        states = await backend.replan(states, unfinished_ids)
    return states
