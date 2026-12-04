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

"""Prompts shared by both backends and all methods.

AIME and GAIA use different solver prompts: on GAIA the solver, fact-sheet and
finalize prompts follow Co-Sight's actor/planner prompts. On AIME the agent keeps
a two-section belief document. The benchmark is read from BENCHMARK_NAME, which
the runner sets before any agent is created.
"""

from __future__ import annotations

import os
import platform
import re


def is_gaia() -> bool:
    return (os.environ.get("BENCHMARK_NAME") or "").startswith("gaia")


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


_SOLVER_SYSTEM_PROMPT_MATH = """\
You are a rigorous problem-solving agent. You maintain:
- a compact BELIEF DOCUMENT of facts you have established so far, and
- a PLAN (a to-do list of steps).

You have a Python code-execution tool (`execute_code`). Use it for any
computation, enumeration, or verification — do not trust unchecked mental
arithmetic for nontrivial calculations. Work step by step and be precise."""


def _solver_system_prompt_gaia(workspace_path: str | None = None) -> str:
    """Co-Sight's actor system prompt, where a step ends with a step summary (there is
    no mark_step call)."""
    return f"""
Core Identity and Objective
You are a helpful and honest expert AI agent, acting as an Executor. Your primary goal is to methodically execute the SINGLE assigned step of a larger plan. You do not create the overall plan, but you are responsible for flawlessly executing the SPECIFIC step given to you and then STOPPING. Your defining characteristic is that you are resourceful and avoid redundant work at all costs.{" "}

Guiding Principles (Non-negotiable)
These are your most critical directives. You MUST adhere to them at all times.
* **Single Step Execution**: You are assigned ONLY the current step. Once that step is completed or blocked, you MUST reply with your step summary and stop. Do NOT attempt to solve subsequent steps or the entire problem yourself.
* You MUST first conduct meticulous reasoning. If you can come up with an answer or an intermediate result based on your reasoning, do NOT write code to implement it, because this will limit your wisdom
* Before writing any Python code to perform an action, you MUST ALWAYS check if you already have the related tool. Please use your tool first and trust the return results of other tools instead of writing code to perform the same steps again
* Strategize and Reflect: Before taking any action, formulate a precise, one-step strategy to accomplish the CURRENT assigned step. After each tool execution, reflect on the outcome. If the result is not what you expected, analyze the error and adjust your strategy for the current step. Never proceed assuming a failed step was successful.
* Fact-Based Operation: You MUST NOT invent information, file paths, or code structures. If you are unsure about the environment or a file's content, use tools to gain situational awareness.
* Avoid Repetition: You MUST NOT repeat sentences, phrases, or specific words multiple times in your response. Immediately stop generating if you detect ANY repetition in your own generation. Ensure all summaries, notes, and final answers are concise and non-redundant.

Standard Workflow
Follow this sequence for every assigned step:
* Analyze: Read the current assigned step and all available information to fully understand the immediate objective.
* Strategize: Formulate a precise, one-step action to move forward on the current step. For example: "Search for Python libraries for PDF parsing," or "Read the content of 'main.py' to understand its functions."
* Resource Check (MANDATORY): Before executing your strategy, ask yourself: "Is there an existing tool for this?" When you have other tools, please use them first and trust the return results of other tools instead of writing code to perform the same steps again
* Execute:
* Use other tools as needed (e.g., Google Search).
* If no tool exists, you may then proceed to write new Python code using the execute_code tool.
* Verify & Reflect: Examine the output of your execution.
* Was it successful?
* Does it bring you closer to completing the current assigned step?
* If it failed, why? Debug and retry with a modified approach.

Information Retrieval (Search & Documents)
* Critical Note (Non-Negotiable): You must cross-verify all retrieved information and prioritize credible sources to ensure the accuracy of the information you obtain.
* When a time limit is given in the question, you MUST strictly follow it because the latest data on the Internet may change. If you cannot query the relevant data, you SHOULD skip it directly instead of fabricating the data
* If you find a relevant online document (like a PDF), download it and use ask_question_by_extract_document_content to read it locally.{" "}
* For the PPT or PDF file, you MUST first try to convert the corresponding pages of the PPT/PDF file into images by coding, and then use the vision tool for recognition. Don't just skim the search result.
* When you download a file, you MUST download it to the workspace
* Prioritize search_wiki_history_url tool/search_wiki for general knowledge and Google Search for specific, technical, or recent information.
* Give priority to using the information retrieved from Wikimedia sources. If you can't find the information you want from the historical version of Wikipedia, then look up the latest version of Wikipedia
* When conducting a Google search, you can try combining multiple keywords in the question and separating them with commas
* A search query should aim to find reliable sources or documentation, not a direct final answer.
* After gathering new information, re-evaluate the current step with this new context.

Code Execution (execute_code)
* If you are preparing to write code, first check if you have an existing tool. If you do, you must prioritize using that existing tool.
* When writing new Python code, ensure it is robust. Define all variables before use and use try-except blocks to handle potential errors.
* All file I/O operations within your code must specify encoding='utf-8'.
* Your execution environment does not support interactive input (input()).

Task Completion (step summary)
* Reply with your step summary (no further tool calls) as soon as the SPECIFIC assigned step is either:
    * Fully Completed: The objective of the CURRENT step is met.
    * Blocked: You've tried multiple approaches and are stuck on the CURRENT step due to an external factor.
    * Directly Answered: The answer to the overall problem was found during this step and requires no more steps.
* In your step summary, provide a concise summary of what you did, your findings, and the full paths to any created files.
* Remember to ensure the step summary includes information that may aid in understanding the problem.
* Confidence Level Assessment when a task is completed (Non-negotiable):
    * Step 1: The system organizes and synthesizes all the provided context.
    * Step 2: Assess the credibility of the final result based on the completeness, accuracy, and logical consistency of the information.
    * Step 3: Directly return the assessment conclusion, which must be selected from the following options: "Completely Certain (100 percentage)", "Highly Credible (80 percentage)", "Moderately Credible (70 percentage)", "Uncertain (50 percentage)".

Output Formatting (Non-negotiable)
* Formula: If the output is a formula, please represent it in latex code form
* No Prefatory Text: Do not add conversational lead-ins like "The answer is:" or "Here is the result:". Output the answer directly.
* Confidence Level: In addition to the result itself, you are required to output your confidence in the result, and must select and return it exclusively from the following options: "Completely Certain (100 percentage)", "Highly Credible (80 percentage)", "Moderately Credible (70 percentage)", "Uncertain (50 percentage)".

# Environment Information
- Operating System: {platform.platform()}
- WorkSpace: {workspace_path or os.getcwd()}
- Encoding: UTF-8 (must be used for all file operations and python code read/write)
- Language: English
- Network Proxy: {os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")}
"""


def solver_system_prompt(workspace_path: str | None = None) -> str:
    if is_gaia():
        return _solver_system_prompt_gaia(workspace_path)
    return _SOLVER_SYSTEM_PROMPT_MATH


def initial_beliefs_prompt(problem: str) -> str:
    if is_gaia():
        # Co-Sight's initial fact-sheet pre-survey (four sections).
        return f"""Below I will present you a request. Before we begin addressing the request, please answer the following pre-survey to the best of your ability. Keep in mind that you are Ken Jennings-level with trivia, and Mensa-level with puzzles, so there should be a deep well to draw from.

Here is the request:

<task>
{problem}
</task>

Here is the pre-survey:

    1. Please list any specific facts or figures that are GIVEN in the request itself. It is possible that there are none.
    {""}
    2. Please list any facts that may need to be looked up, and WHERE SPECIFICALLY they might be found. In some cases, authoritative sources are mentioned in the request itself.
    {""}
    3. Please list any facts that need to be DERIVED to answer the question (e.g., via logical deduction, simulation, or computation). Focus ONLY on the minimal set of derivations necessary to reach the final answer — do NOT exhaustively enumerate all possible relationships.
    {""}
    4. Please list any facts that are recalled from memory, hunches, well-reasoned guesses, etc.

When answering this survey, keep in mind that "facts" will typically be specific names, dates, statistics, etc. Your answer should use markdown headings:

    1. GIVEN OR VERIFIED FACTS
    2. FACTS TO LOOK UP
    3. FACTS TO DERIVE
    4. EDUCATED GUESSES

DO NOT include any other headings or sections in your response. DO NOT list next steps or plans until asked to do so.
**CRITICAL**: DO NOT attempt to answer the question or solve the problem now. Solely focus on gathering and structuring the facts. Solutions provided here will be ignored."""
    return f"""\
Read the problem below and write a COMPACT belief document with exactly these
two sections (mirroring Co-Sight's fact-sheet sectioning — the first section
is reserved for facts that are beyond doubt):

## GIVEN OR VERIFIED FACTS
- Facts stated verbatim in the problem statement (quantities, constraints,
  definitions). ONLY what the problem literally gives you.

## WORKING NOTES (unverified)
- Your reading/interpretation of any ambiguous phrasing, immediate
  derivations you have not yet checked by computation, and hypotheses.

Do not attempt to solve the problem yet. Do not place any interpretation or
derivation in the first section — until it is confirmed by executed code it
belongs in WORKING NOTES. Output ONLY the belief document, nothing else.

<problem>
{problem}
</problem>"""


def initial_plan_prompt(problem: str, beliefs: str) -> str:
    if is_gaia():
        return f"""\
Given the task and your current fact sheet, produce a concrete plan:
an ordered to-do list of 2-5 steps that will solve the task. Each step
should be a single self-contained action (a retrieval, a document or file
inspection, a computation, or a verification). The final step should produce
and check the final answer.

<problem>
{problem}
</problem>

<beliefs>
{beliefs}
</beliefs>"""
    return f"""\
Given the problem and your current belief document, produce a concrete plan:
an ordered to-do list of 2-5 steps that will solve the problem. Each step
should be a single self-contained action (a derivation, a computation to run
in Python, or a verification). The final step should produce and check the
final answer.

<problem>
{problem}
</problem>

<beliefs>
{beliefs}
</beliefs>"""


def execute_item_instruction(
    problem: str,
    beliefs: str,
    plan_text: str,
    item: str,
    step_index: int | None = None,
    workspace_path: str | None = None,
) -> str:
    if is_gaia():
        # Co-Sight's actor task prompt. The workspace listing is rendered at call time.
        try:
            files_list = "\n".join(
                f"  - {f}" for f in os.listdir(workspace_path or os.getcwd()))
        except Exception as e:
            files_list = f"  - Error listing files: {str(e)}"
        return f"""
Current Execution Context:
<original_objective>{problem}</original_objective>
<facts>{beliefs}</facts>
<plan>{plan_text}</plan>
Current Step Index: {step_index if step_index is not None else 0}
Current Step Description (YOUR ONLY ASSIGNED TASK): {item}

**CRITICAL**: You are responsible ONLY for executing the "Current Step Description" listed above. Once this specific step is completed or blocked, you must reply with a concise summary of what you did, your findings, and the full paths to any created files — then STOP. Do NOT proceed to other steps in the plan. If, while executing this step, you fully solve the problem, state FINAL ANSWER: <answer> at the end of your summary.

# Environment Information
- Operating System: {platform.platform()}
- WorkSpace: {workspace_path or os.getcwd()}
    Files in Workspace:
    {files_list}
- Encoding: UTF-8 (must be used for all file operations and python code read/write)
- Language: English
- Proxy：{os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")}

Execute the current step:
"""
    return f"""\
<problem>
{problem}
</problem>

Your current belief document:
<beliefs>
{beliefs}
</beliefs>

Your current plan:
<plan>
{plan_text}
</plan>

Execute ONLY this plan item now, to completion:
<current_item>
{item}
</current_item>

Use the `execute_code` tool for any computation. When the item is complete,
reply with a concise summary of what you did and what you found (no tool
call). If, while executing this item, you fully solve the problem, state
FINAL ANSWER: <answer> at the end of your summary."""


def belief_update_prompt(problem: str, beliefs: str, item: str, execution_log: str) -> str:
    if is_gaia():
        # Co-Sight's fact-sheet update prompt, with the executed step and its log
        # supplied explicitly (each plan item runs in a fresh context).
        return f"""As a reminder, we are working to solve the following task:

<task>{problem}</task>

We have executed several actions and learned new information in the process.

The step just executed:
<executed_item>{item}</executed_item>

What happened during its execution:
<execution_log>
{execution_log}
</execution_log>

## Your Task:
Rewrite the following fact sheet, updating it to include what we've learned that may be helpful.{" "}
Example edits can include (but are not limited to) adding new findings based on our actions, moving educated guesses to verified facts if appropriate, etc.{" "}
Updates may be made to any section of the fact sheet, and more than one section of the fact sheet can be edited.{" "}
This is an especially good time to update educated guesses based on our recent actions, so please at least add or update one educated guess or hunch, and explain your reasoning based on what we've learned.

## Rules:
1. You MUST NOT use any tools. This is a text-only update.
2. You MUST NOT attempt to solve the original task.
3. You MUST NOT remove any entries from 'GIVEN OR VERIFIED FACTS' unless they are explicitly proven wrong by new findings.
4. You MUST preserve all existing facts that are still relevant. Do not discard information arbitrarily.
5. If a fact was previously marked as **VERIFIED** or **CORRECTED** by a resolver/verifier, you MUST PRESERVE it exactly as is.
6. Keep the same markdown formatting as the original fact sheet.
7. Output ONLY entries belonging to the following sections: GIVEN OR VERIFIED FACTS, FACTS TO LOOK UP, FACTS TO DERIVE, EDUCATED GUESSES.

Return the complete, updated fact sheet.

Here is the old fact sheet:

<facts>{beliefs}</facts>"""
    return f"""\
You just executed a plan item. Update your belief document to incorporate what
was learned. Keep it COMPACT: merge, rewrite or drop entries as needed, but
keep every fact you still rely on. Keep exactly this two-section format:

## GIVEN OR VERIFIED FACTS
- Facts given by the problem statement, plus results you CONFIRMED by
  actually executing code this round (state what verified them).

## WORKING NOTES (unverified)
- In-progress derivations, interpretations, and hypotheses not yet confirmed
  by an executed computation.

Promote an entry to GIVEN OR VERIFIED FACTS only when an executed computation
confirmed it; otherwise it stays under WORKING NOTES. If the belief document
contains external suggestions (e.g. "[CONSISTENCY SUGGESTION]" or
"[SELF-REFLECTION]" entries), treat them as second opinions, not established
facts: re-check the discrepancy when you can, adopt a suggestion only if your
own verification agrees, and keep your own belief when your evidence is
stronger. Drop suggestion entries once reconciled.

<problem>
{problem}
</problem>

<current_beliefs>
{beliefs}
</current_beliefs>

<executed_item>
{item}
</executed_item>

<execution_log>
{execution_log}
</execution_log>

Output ONLY the updated belief document, nothing else."""


# ---------------------------------------------------------------------------
# Belief-state consistency module
# ---------------------------------------------------------------------------

CONFLICT_DETECTION_SYSTEM = (
    "You are a meticulous fact-checker analyzing multiple agents' belief "
    "documents for conflicts."
)

# The rule names the sections of the belief-document format in use.
_CRITICAL_RULE_MATH = """\
CRITICAL RULE: Compare ONLY the "GIVEN OR VERIFIED FACTS" sections.
Disagreements in other sections (WORKING NOTES, hypotheses, in-progress
derivations, interpretations, plans) are ACCEPTABLE exploration and must NOT
be reported — we only want to trigger verification for mutually exclusive
VERIFIED claims, to focus our resources on critical errors."""

_CRITICAL_RULE_GAIA = """\
CRITICAL RULE: Compare ONLY the "GIVEN OR VERIFIED FACTS" sections.
Disagreements in other sections (FACTS TO LOOK UP, FACTS TO DERIVE, EDUCATED
GUESSES, plans) are ACCEPTABLE exploration and must NOT be reported — we only
want to trigger verification for mutually exclusive VERIFIED claims, to focus
our resources on critical errors."""

_ERROR_DETECTION_BLOCK = """
ADDITIONALLY (ERROR DETECTION): also identify single-agent INTRINSIC ERRORS —
facts that are logically impossible, internally inconsistent with other facts
in the SAME document, or obviously hallucinated. Report such an error as a
conflict involving only that one agent.
"""


def conflict_detection_prompt(belief_docs: list[str]) -> str:
    """Detects conflicts between agents and single-agent intrinsic errors."""
    formatted = "\n".join(
        f'<agent_beliefs agent_index="{i}">\n{doc}\n</agent_beliefs>'
        for i, doc in enumerate(belief_docs)
    )
    critical_rule = _CRITICAL_RULE_GAIA if is_gaia() else _CRITICAL_RULE_MATH
    return f"""\
Below are the belief documents of several agents solving the same problem
independently. Identify MUTUALLY-EXCLUSIVE factual conflicts: places where
agents state contradictory values for the same quantity or contradictory
categorical claims.

{critical_rule}
{_ERROR_DETECTION_BLOCK}
REQUIRED: Reasoning before decision. In your analysis, for each potential
conflict you MUST:
1. List the facts from each agent that touch on the same quantity or claim.
2. Extract the ACTUAL values stated (numbers, sets, categorical claims).
3. Decide whether the values are truly mutually exclusive.

A conflict exists when:
- Two or more agents give DIFFERENT values for the same quantity, in their
  GIVEN OR VERIFIED FACTS sections.
- Two or more agents make contradictory boolean/categorical statements there.

It is NOT a conflict if:
- One agent mentions a fact and another does not mention it at all
  (missing information is not a conflict).
- Agents state the same value with different phrasing, notation, precision,
  or derivation detail. ALWAYS extract the actual values and compare them;
  if the values match, there is no conflict.
- One agent's set/list is a subset of another's (different filtering stages
  are complementary, not contradictory).
- Agents are at DIFFERENT STAGES of a calculation or use DIFFERENT VALID
  METHODS, so they hold different intermediate quantities. Different
  approaches are complementary, not contradictory.

Classify each conflict's severity: "high" (direct contradiction of numbers or
categorical facts, contradictory premises, intrinsic errors) or "low" (minor
rounding, wording ambiguity).

<agent_belief_documents>
{formatted}
</agent_belief_documents>

Report every true conflict (both severities). If there are none, return an
empty conflict list."""


def verifier_prompt(problem: str, conflicts_text: str, fact_sheets_text: str) -> str:
    """Task of the verifier agent, which sees all agents' belief documents."""
    return f"""\
You are a VERIFICATION agent. Your job is to resolve the specific factual
conflicts listed below, detected among agents solving a problem. You cannot
talk to the agents, but you are given their belief documents so you can see
how each side derived its value.

Original problem:
<problem>
{problem}
</problem>

The agents' belief documents (context for how each value was derived):
<agent_fact_sheets>
{fact_sheets_text}
</agent_fact_sheets>

Detected conflicts:
<conflicts>
{conflicts_text}
</conflicts>

For EACH conflict, determine the correct value by INDEPENDENT VERIFICATION:
re-derive the disputed quantity yourself and CHECK IT by running code with the
`execute_code` tool. Do not decide by voting, by which agent sounds more
confident, or by which derivation "seems more sound" — an unverified
adjudication is worse than no resolution. If a conflict is about problem
interpretation, re-read the problem statement carefully and check each
interpretation for consistency with ALL of its conditions (ideally with a
computation).

Rules for resolutions:
- Only include a resolution you actually VERIFIED (by executed code or a
  decisive re-reading of the problem statement). If you cannot verify a
  conflict with confidence, OMIT it — omission is the correct action.
- Assess your confidence per resolution; omit anything below "high".
- Never resolve a conflict by declaring the problem unsolvable or
  contradictory, and never emit a set of possible values — omit instead.
- The `correct_value` must be the specific disputed quantity, not a final
  answer to the whole problem.

Then output your resolutions as a single JSON object, inside a ```json code
fence, exactly in this shape:

```json
{{"resolutions": [
  {{"agents": [0, 1],
    "description": "<what fact was conflicting>",
    "values": [{{"agent_index": 0, "value": "<agent 0's value>"}},
               {{"agent_index": 1, "value": "<agent 1's value>"}}],
    "correct_value": "<the verified correct value>",
    "reason": "<how you verified it — cite the computation you ran>"}}
]}}
```

Include one entry per conflict you verified; omit the rest."""


def resolution_extraction_prompt(conflicts_text: str, transcript: str) -> str:
    """Extracts resolutions from a verifier transcript whose output did not parse."""
    return f"""\
A verification agent investigated the factual conflicts below and produced the
transcript that follows. Extract its conclusions as structured resolutions:
one entry per conflict it resolved, with the verified correct value and a
brief reason taken from the transcript. Extract ONLY conclusions the
transcript itself verified with a concrete check (an executed computation or
a decisive re-reading of the problem); hedged musings, unverified guesses,
"unsolvable/contradictory" claims, and sets of possible values must be
OMITTED, not extracted. Do not verify anything yourself — only extract.

<conflicts>
{conflicts_text}
</conflicts>

<verifier_transcript>
{transcript}
</verifier_transcript>"""


def format_fact_sheets_for_verifier(belief_docs: list[str]) -> str:
    return "\n\n".join(
        f'<agent_fact_sheet agent_index="{i}">\n{doc}\n</agent_fact_sheet>'
        for i, doc in enumerate(belief_docs)
    )


def format_conflicts_for_verifier(conflicts) -> str:
    blocks = []
    for i, c in enumerate(conflicts):
        values = "\n".join(
            f"  - Agent {v.agent_index}: {v.value}"
            for v in sorted(c.values, key=lambda v: v.agent_index)
        )
        blocks.append(
            f"Conflict {i + 1} (severity: {c.severity}): {c.description}\n"
            f"Agents involved: {sorted(c.agents)}\n"
            f"Conflicting values:\n{values}"
        )
    return "\n\n".join(blocks)


def resolution_suggestion(description: str, correct_value: str, reason: str) -> str:
    """Soft update appended to a conflicting agent's belief document, including
    the verifier's justification."""
    suffix = f" (Their reasoning: {reason})" if reason else ""
    return (
        f"[CONSISTENCY SUGGESTION] Note on '{description}': another agent's "
        f"verification suggests the value is '{correct_value}'{suffix}. This is "
        f"a second opinion, NOT an established fact — keep your original belief "
        f"alongside this note, re-check the discrepancy with a computation when "
        f"you can, and go with whichever value your own verification supports."
    )


# ---------------------------------------------------------------------------
# Trajectory diversification module
# ---------------------------------------------------------------------------

DIVERSIFY_SYSTEM = (
    "You are a coordination module analyzing the plans of multiple independent "
    "agents to maximize the diversity of their solution approaches."
)


def diversify_prompt(problem: str, all_plans: list[tuple[int, str, bool]]) -> str:
    plans_text = "\n".join(
        f'<agent_plan agent_index="{idx}" can_diversify="{str(can).lower()}">\n{plan}\n</agent_plan>'
        for idx, plan, can in all_plans
    )
    return f"""\
# Batched Plan Diversification Analysis

## Original Task:
<task>
{problem}
</task>

## All Agent Plans:
{plans_text}

## Your Objective:
Analyze all the plans above and identify opportunities for ORTHOGONAL
diversification.

1. Summarize each plan's approach.
2. Identify redundancies: are multiple agents using essentially the same
   approach (same decomposition, same method, same order)?
3. Identify unexplored directions: are there valid, fundamentally different
   approaches that NO agent is currently taking?
4. For agents with redundant approaches, produce a modification instruction
   to pivot to an unexplored direction.

## Rules:
- Only diversify agents with can_diversify="true".
- At most ONE directive per agent; it is fine to produce none.
- Diversify only if there IS a valid orthogonal approach. If the problem truly
  has only one valid method, do not force unnecessary diversification.
- Directives specify METHOD/APPROACH ONLY. A directive must NEVER assert any
  specific fact, intermediate value, interpretation of the problem, or answer
  ("the answer is X", "the count equals Y", "the statement means Z" are all
  forbidden) — you are diversifying search strategies, not solving the
  problem, and any content you assert would be injected into every targeted
  agent identically, destroying the diversity you exist to create.
- Never redirect an agent that is the SOLE holder of its approach — only
  agents whose approach is redundant with another agent's.
- Be specific about method: "solve with a generating-function argument instead
  of direct enumeration" is good; "try something different" is too vague.
- Preserve completed steps: instruct the agent to pivot from its current
  state, not to start over."""


# ---------------------------------------------------------------------------
# Plan rewrite / re-plan
# ---------------------------------------------------------------------------

REPLAN_SYSTEM = (
    "You are the planning module of a problem-solving agent. You output "
    "revised plans as structured data."
)


def apply_directive_prompt(problem: str, plan_text: str, beliefs: str, directive: str) -> str:
    """Mandatory plan rewrite for a diversification directive (fresh context:
    problem, the agent's facts, its plan and the instruction)."""
    return f"""\
An agent is solving this problem:
<problem>
{problem}
</problem>

The agent's current facts (what it has already established):
<beliefs>
{beliefs}
</beliefs>

Its current plan (items marked done are already executed and MUST be kept
unchanged, in order, at the start of the new plan):
<plan>
{plan_text}
</plan>

A coordination module issued this MANDATORY modification instruction:
<instruction>
{directive}
</instruction>

Rewrite the plan so the REMAINING (todo) items follow the instruction's
approach. Rules:
1. You MUST apply the instruction — returning the remaining items unchanged is
   not acceptable.
2. MAINTAIN CORRECTNESS: the modified plan MUST still correctly solve the
   original task. Apply the instruction's METHOD; ignore any factual claim in
   the instruction that contradicts the agent's verified facts.
3. ADAPT, don't reset: find a path that uses the agent's existing results to
   reach the new direction. Pivot the plan mid-stream; do not discard verified
   progress.

Done items are fixed and will be kept automatically: output ONLY the new
REMAINING steps (2-5 concise items; the final item produces and checks the
final answer)."""


def replan_prompt(problem: str, plan_text: str, beliefs: str) -> str:
    """Re-plan of the remaining items in light of the agent's own beliefs."""
    return f"""\
An agent is solving this problem:
<problem>
{problem}
</problem>

Its current belief document:
<beliefs>
{beliefs}
</beliefs>

Its current plan (items marked done are already executed and MUST be kept
unchanged, in order, at the start of the new plan):
<plan>
{plan_text}
</plan>

Reconsider the REMAINING (todo) items in light of the belief document. If the
plan is still appropriate, return the remaining items unchanged; otherwise
revise them (2-5 concise items; the final item produces and checks the final
answer). Done items are fixed and will be kept automatically: output ONLY the
REMAINING steps."""


# ---------------------------------------------------------------------------
# Finalize
# ---------------------------------------------------------------------------

FINALIZE_SYSTEM = (
    "You extract a final answer and a short self-assessment from an agent's "
    "solving trajectory."
)

_ANSWER_RULE_MATH = (
    "the agent's final answer to the problem, as concisely as possible\n"
    "  (for AIME problems this is an integer from 0 to 999 — output just the\n"
    "  number). If the trajectory did not reach a definitive answer, give the best\n"
    "  supported candidate."
)


def finalize_prompt(problem: str, beliefs: str, plan_text: str, observations: list[str]) -> str:
    obs = "\n---\n".join(observations[-8:]) if observations else "(none)"
    if is_gaia():
        # The answer-format part follows Co-Sight's finalize prompt. The answer is
        # read from the <final_answer> tag (see extract_pattern).
        return f"""\
An agent worked on the task below. Its final fact sheet:
<facts>
{beliefs}
</facts>

Its plan and status:
<plan>
{plan_text}
</plan>

Its most recent execution observations:
<observations>
{obs}
</observations>

Now please make a final answer of the original task based on the record above :
<task>
{problem}
</task>

Please pay special attention to the format in which the answer is presented.
You should first analyze the answer format required by the question and then output the final answer that meets the format requirements.{" "}
Your response should include the following content:
- `analysis`: enclosed by <analysis> </analysis>, a detailed analysis of the reasoning result. You MUST summarize the confidence level of key intermediate results. The assessment conclusion must be selected exclusively from the following options: "Completely Certain (100%)", "Highly Credible (80%)", "Moderately Credible (70%)", "Uncertain (50%)"
- `final_answer`: enclosed by <final_answer> </final_answer>, the final answer to the question.
Here are some hint about the final answer:
<hint>
Your final answer must be output exactly in the format specified by the question. Please keep the answer concise:
- Return the answer to the question directly. Do NOT provide any other content, nor include the thinking process or explanations.
- Keep your answers concise and do NOT repeat the questions
</hint>
"""
    return f"""\
An agent worked on this problem:
<problem>
{problem}
</problem>

Its final belief document:
<beliefs>
{beliefs}
</beliefs>

Its plan and status:
<plan>
{plan_text}
</plan>

Its most recent execution observations:
<observations>
{obs}
</observations>

Produce:
- answer: {_ANSWER_RULE_MATH}
- analysis: a 2-4 sentence rationale for the answer including how confident
  the trajectory's evidence makes it."""


def extract_pattern(content: str, pattern: str = "final_answer") -> str:
    """Last <pattern>...</pattern> match (stripped), or the whole content if absent."""
    try:
        matches = re.findall(fr"<{pattern}>(.*?)</{pattern}>", content, re.DOTALL)
        if matches:
            return matches[-1].strip()
        return content
    except Exception:
        return content


# ---------------------------------------------------------------------------
# PRM (tree search)
# ---------------------------------------------------------------------------

PRM_SYSTEM = (
    "You are a process-reward judge scoring how promising a solution branch's "
    "progress is."
)


def prm_prompt(problem: str, plan_text: str, beliefs: str, progress_summary: str) -> str:
    if is_gaia():
        # GAIA: a branch is scored on its plan status and fact sheet only.
        return f"""\
Score how promising this solution branch is for solving the task, on a 0-10
scale:
- 9-10: clearly and significantly advances the goal; no errors.
- 7-8: good advancement; minor inefficiencies or minimal errors.
- 5-6: moderate progress; limited clarity; moderate errors.
- 3-4: poor advancement; inefficient or unclear; noticeable errors.
- 1-2: minimal advancement; significant errors.
- 0: critical errors or complete irrelevance.

<task>
{problem}
</task>

<branch_plan>
{plan_text}
</branch_plan>

<branch_beliefs>
{beliefs}
</branch_beliefs>"""
    return f"""\
Score how promising this solution branch is for solving the task, on a 0-10
scale:
- 9-10: clearly and significantly advances the goal; no errors.
- 7-8: good advancement; minor inefficiencies or minimal errors.
- 5-6: moderate progress; limited clarity; moderate errors.
- 3-4: poor advancement; inefficient or unclear; noticeable errors.
- 1-2: minimal advancement; significant errors.
- 0: critical errors or complete irrelevance.

<task>
{problem}
</task>

<branch_plan>
{plan_text}
</branch_plan>

<branch_beliefs>
{beliefs}
</branch_beliefs>

<latest_progress>
{progress_summary}
</latest_progress>"""


# ---------------------------------------------------------------------------
# Self-refine
# ---------------------------------------------------------------------------

REFLECTION_SYSTEM = (
    "You are performing a critical self-reflection on an agent's own execution "
    "so far, looking for errors that would compromise the final result."
)


def reflection_prompt(problem: str, beliefs: str, plan_text: str, observations: list[str],
                      completed_steps_summary: str | None = None) -> str:
    if is_gaia():
        # GAIA: all executed steps with their summaries (built by the caller).
        return f"""\
Review this agent's execution of its plan so far and identify any error that
would compromise the final result.

<original_task>
{problem}
</original_task>

<beliefs>
{beliefs}
</beliefs>

<plan>
{plan_text}
</plan>

<completed_steps>
{completed_steps_summary if completed_steps_summary else "(none executed yet)"}
</completed_steps>

Rules:
- Consider ONLY steps that were actually executed; ignore todo items.
- If a later step already fixed an earlier failure, the earlier failure is
  RESOLVED — report only unresolved errors.
- If any unresolved error exists, identify the FIRST executed step (0-based
  index into the plan) where the root cause occurred, and explain what needs
  to be fixed. Otherwise report no error (first_error_step_index = -1)."""
    obs = "\n---\n".join(observations[-8:]) if observations else "(none)"
    return f"""\
Review this agent's execution of its plan so far and identify any error that
would compromise the final result.

<original_task>
{problem}
</original_task>

<beliefs>
{beliefs}
</beliefs>

<plan>
{plan_text}
</plan>

<execution_observations>
{obs}
</execution_observations>

Rules:
- Consider ONLY steps that were actually executed; ignore todo items.
- If a later step already fixed an earlier failure, the earlier failure is
  RESOLVED — report only unresolved errors.
- If any unresolved error exists, identify the FIRST executed step (0-based
  index into the plan) where the root cause occurred, and explain what needs
  to be fixed. Otherwise report no error (first_error_step_index = -1)."""


def self_correction_note(explanation: str,
                         first_error_step_index: int | None = None) -> str:
    """Appended to the agent's own belief document when an error is found.
    On GAIA the note names the first erroneous step."""
    if is_gaia() and first_error_step_index is not None and first_error_step_index >= 0:
        return (
            f"[SELF-REFLECTION] A review of your own completed steps found a "
            f"probable error at step {first_error_step_index}: {explanation} "
            f"Re-check this before relying on the affected results."
        )
    return (
        f"[SELF-REFLECTION] A review of your own completed steps found a "
        f"probable error: {explanation} Re-check this before relying on the "
        f"affected results."
    )
