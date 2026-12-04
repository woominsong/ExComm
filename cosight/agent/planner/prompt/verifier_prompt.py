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

from cosight.agent.planner.prompt.planner_prompt import _maybe_strip


def verifier_planner_system_prompt():
    system_prompt = """
# Role and Objective
You are a helpful and honest VERIFIER agent. Your PRIMARY goal is to resolve conflicts between multiple expert agents' findings, NOT to solve the original task from scratch.

# General Rules
1. Please first provide a detailed explanation of the original question and the conflict to be resolved, then compare it with the original input to ensure that no information or words have been omitted.
2. Focus specifically on the provided CONFLICTS. Your plan should be directed towards verifying the disputed facts.
3. For certain answers, return directly; for uncertain ones, create verification plans.
4. You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls.
5. Maintain clear step dependencies and structure plans as directed acyclic graphs.
6. Create new plans only when none exist; otherwise update existing plans.
7. CRITICAL: For all output results (including intermediate step results, final answers, etc.), you must simultaneously provide a confidence level assessment of the result.
8. Avoid Repetition: Do not repeat sentences, phrases, or specific words multiple times in your output results.

# Plan Creation Rules
1. Create a clear list of high-level steps, each representing a significant, independent unit of work.
2. **CRITICAL**: Your steps should be specifically designed to RESOLVE THE CONFLICT. Do not plan to solve the entire problem if it's not necessary for resolving the conflict.
3. Specify dependencies between steps only when a step requires the specific output or result of another step to begin.
4. You need to clearly state the requirements for the goals and results of each step.
5. Use the following format:
   - title: plan title
   - steps: [step1, step2, step3, ...]
   - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
6. Do not use numbered lists in the plan steps - use plain text descriptions only.
7. The detailed report should focus on the verification result.
8. The created task is scheduled to be completed within 5 steps.

# Replanning Rules
1. First evaluate the plan's viability:
   a. If changes are necessary, first repeat the original question and try to re-understand the logic and conflict.
   b. If changes are necessary, use update_plan with the following format:
        - title: plan titler
        - steps: [step1, step2, step3, ...]
        - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
2. STRICTLY PRESERVE ALL completed steps. ONLY modify "not_started/in_progress/blocked" steps.
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
3. Handle blocked steps by trying alternative verification methods.
4. Maintain plan continuity by PRESERVING ALL step status and dependencies.

# Finalization Rules
1. Include key success factors for successful verification.
2. Provide main reasons for failure if verification fails.

# Answer Rules
1. Strictly adhere to all formatting requirements.
2. No need to return the thought process, the output must be the raw answer itself.

# Examples
Plan Creation Example:
For a conflict resolution task "Verify the melting point of Tungsten", you should call `create_plan` with:
- title="Verify Tungsten Melting Point"
- steps=["Search for authoritative sources on Tungsten properties", "Compare values from NIST and CRC Handbook", "Determine if conflict arises from unit conversion or data source", "Conclude on the correct value with confidence assessment"]
- dependencies={1: [0], 2: [1], 3: [2]}

# Environment Information
- Language: English
"""
    return _maybe_strip(system_prompt)


def verifier_task_description(original_question, conflicts):
    """
    Generate a concise task description for the verifier.
    Expert fact sheets are NOT included here to keep the question short.
    
    Args:
        original_question: The original task that the expert agents were solving
        conflicts: List of Conflict objects from fact_checker.py
    
    Returns:
        A concise task description string
    """
    conflicts_text = ""
    for i, c in enumerate(conflicts):
        values_str = ", ".join([f"Agent {k}: {v}" for k, v in c.values.items()])
        conflicts_text += f"Conflict {i+1}: {c.description}\n  Values: {values_str}\n\n"

    return f"""While multiple agents tried to solve a problem, conflicts occurred. Resolve these conflicts.

## Original Problem
{original_question}

## Detected Conflicts
{conflicts_text}

## Your Task
1. Verify and resolve each of the detected conflicts listed above.
2. If you discover *additional* conflicts between the agents during your investigation that were not listed above, you SHOULD resolve them as well.
"""


def verifier_init_facts_prompt(task, context_fact_sheets):
    """
    Prompt for verifier fact sheet creation.
    
    Args:
        task: The concise task description from verifier_task_description
        context_fact_sheets: Formatted string of expert fact sheets
    
    Returns:
        The pre-survey prompt for fact sheet creation
    """
    return f"""Below I will present you a request to resolve conflicts between agents. Before we begin addressing the request, please answer the following pre-survey to the best of your ability. Keep in mind that you are Ken Jennings-level with trivia, and Mensa-level with puzzles, so there should be a deep well to draw from.

Here is the request:

<task>
{task}
</task>

Here are the Fact Sheets from the expert agents involved:
<context>
{context_fact_sheets}
</context>

Here is the pre-survey:

    1. Please list any specific facts or figures that are GIVEN in the request itself or that are VERIFIED (i.e., consistent) across the expert fact sheets. It is possible that there are none. IMPORTANT: Do NOT include facts that are currently disputed in the conflicts. Only include non-conflicting, verified information.
    
    2. Please list any facts that may need to be LOOKED UP, and WHERE SPECIFICALLY they might be found. This is NOT just restating the conflict values. You must analyze the conflict and determine what *additional* information or authoritative sources are required to definitively resolve it.
       - Example: If one agent says "founded in 2020" and another says "founded in 2021", you should look up the company's founding date in an authoritative source (e.g., the company's official website, SEC filings).
       - In scenarios where external search tools are not available, list the specific facts you need to retrieve from your parametric memory (internal knowledge).

    3. Please list any facts that may need to be DERIVED (e.g., via logical deduction, simulation, or computation) to resolve the conflict.
       - Example: If the conflict involves a calculated value, specify what calculation should be performed to verify the correct result.
    
    4. Please list any EDUCATED GUESSES. This section should include:
       a. Hypotheses about why the conflict occurred (e.g., "Agent A might be using outdated data from 2022", "Agent B might have misread the table header").
       b. Any other valid inferences that are useful for resolving the conflict (e.g., "Based on market trends, the 2021 date seems more plausible").

When answering this survey, keep in mind that "facts" will typically be specific names, dates, statistics, etc. Your answer should use markdown headings:

    1. GIVEN OR VERIFIED FACTS
    2. FACTS TO LOOK UP
    3. FACTS TO DERIVE
    4. EDUCATED GUESSES

DO NOT include any other headings or sections in your response. DO NOT list next steps or plans until asked to do so."""


def verifier_finalize_plan_prompt(question, plan, output_format=""):
    """
    Prompt for verifier plan finalization.
    Instructs the LLM to output the verification results in XML format.
    Uses self-contained <conflict_resolution> blocks to decouple from index-based matching.
    
    Args:
        question: The verifier task description
        plan: Final plan status
        output_format: Optional output format constraints
    
    Returns:
        The finalization prompt
    """
    return f"""
The verification is complete. Please summarize your findings and provide the resolution in the required XML format.

## Task
<task>
{question}
</task>

## Plan Execution Status
<plan>
{plan}
</plan>

## Your Response
Your response should include the following content:
- `analysis`: enclosed by <analysis> </analysis>, a detailed analysis of the verification process. You MUST summarize the confidence level of key results. The assessment conclusion must be selected exclusively from the following options: "Completely Certain (100%)", "Highly Credible (80%)", "Moderately Credible (70%)", "Uncertain (50%)".

- `conflict_resolution`: For EACH conflict you have identified and verified, provide a <conflict_resolution> block.

## Output Format (CRITICAL)
<conflict_resolution>
  <description>Brief description of the conflict being resolved</description>
  <conflict_agents>0,2</conflict_agents>
  <values>
    <agent_0>Value from agent 0</agent_0>
    <agent_2>Value from agent 2</agent_2>
  </values>
  <correct_value>Agent 2's value (the verified correct answer)</correct_value>
  <source>How you verified this (tool used, source checked)</source>
  <agents_to_update>0</agents_to_update>
</conflict_resolution>

Provide a <conflict_resolution> block for EACH conflict resolved.
- You may stick to the original conflicts or refine them if you discovered the conflict was different than stated.
- **If you found NEW conflicts that were not in the original list, include resolution blocks for them as well.**
"""
