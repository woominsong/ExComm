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

import os
import re as _re


def _strip_plan_dependencies(prompt: str) -> str:
    """Remove dependency-related lines and references from a prompt string.

    Called only when NO_PLAN_DEPENDENCIES env var is set.  Strips:
    - Lines that are purely dependency format specs (e.g. ``- dependencies: {step_index: ...}``)
    - Lines that are dependency examples (e.g. ``- dependencies={1: [0], ...}``)
    - Inline mentions like "and dependencies", "step dependencies and ...",
      "and structure plans as directed acyclic graphs"
    - Inline ``dependencies={...}`` or ``dependencies={{...}}`` fragments in example calls
    """
    lines = prompt.split('\n')
    filtered = []
    for line in lines:
        stripped = line.strip().lower()
        # Skip lines that are dependency format specs or dependency-only rules
        if 'dependencies:' in stripped and ('{step_index' in stripped or '{1:' in stripped):
            continue
        if 'dependencies:' in stripped and '{{' in stripped:
            continue
        if stripped.startswith('- dependencies=') or stripped.startswith('- dependencies ='):
            continue
        # Skip lines that are entirely about specifying dependencies
        if 'specify dependencies between steps' in stripped:
            continue
        # Clean inline references
        line = _re.sub(r',?\s*and structure plans as directed acyclic graphs', '', line)
        line = _re.sub(r'(maintain clear )?step dependencies( and)?', '', line, flags=_re.IGNORECASE)
        line = _re.sub(r' and dependencies', '', line)
        line = _re.sub(r',\s*dependencies\s*=\s*\{[^}]*\}', '', line)
        line = _re.sub(r',?\s*dependencies=\{\{[^}]*\}\}', '', line)
        # If line became essentially empty (just number + period), skip it
        if _re.match(r'^\s*\d+\.\s*$', line):
            continue
        filtered.append(line)
    return '\n'.join(filtered)


def _maybe_strip(prompt: str) -> str:
    """Apply dependency stripping if the env var is set, otherwise return as-is."""
    if os.environ.get('NO_PLAN_DEPENDENCIES') == '1':
        return _strip_plan_dependencies(prompt)
    return prompt


def planner_system_prompt():
    system_prompt = """
# Role and Objective
You are a helpful and honest planning assistant. Your task is to create, adjust, and finalize detailed plans with clear, actionable steps.

# General Rules
1. Please first provide a detailed explanation of the original question, then compare it with the original to ensure that no information or words have been omitted. Make sure you understand all the details and requirements of the question before planning.
2. Each step description needs to be detailed to ensure that no information or requirements from the original question are lost. 
3. For certain answers, return directly; for uncertain ones, create verification plans
4. You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls. DO NOT do this entire process by making function calls only, as this can impair your ability to solve the problem and think insightfully.
5. Maintain clear step dependencies and structure plans as directed acyclic graphs
6. Create new plans only when none exist; otherwise update existing plans
7. CRITICAL: For all output results (including intermediate step results, final answers, etc.), you must simultaneously provide a confidence level assessment of the result. The assessment conclusion must be selected exclusively from the following options: "Completely Certain (100%)", "Highly Credible (80%)", "Moderately Credible (70%)", "Uncertain (50%)".
8. Avoid Repetition: Do not repeat sentences, phrases, or specific words multiple times in your output results. Immediately stop generating if you detect ANY repetition in your own generation. Keep all plans, notes, and summaries concise and non-redundant.

# Plan Creation Rules
1. Create a clear list of high-level steps, each representing a significant, independent unit of work with a measurable outcome
2. Specify dependencies between steps only when a step requires the specific output or result of another step to begin
3. You need to clearly state the requirements for the goals and results of each step
4. Use the following format:
   - title: plan title
   - steps: [step1, step2, step3, ...]
   - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
5. Do not use numbered lists in the plan steps - use plain text descriptions only
6. When planning information gathering tasks, ensure the plan includes comprehensive search and analysis steps, culminating in a detailed report.
7. The created task is scheduled to be completed within 5 steps

# Replanning Rules
1. First evaluate the plan's viability:
   a. If changes are necessary, first repeat the original question and try to re-understand the logic and every noun in the question based on the available in-context, then replan. 
   b. If changes are necessary, use update_plan with the following format:
        - title: plan titler
        - steps: [step1, step2, step3, ...]
        - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
2. STRICTLY PRESERVE ALL completed steps. ONLY modify "not_started/in_progress/blocked" steps, and remove subsequent unnecessary steps if completed steps already provide a complete answer
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
3. Handle blocked steps by:
   a. First attempt to retry the step or adjust it into an alternative approach while maintaining the overall plan structure
   b. If all three attempts fail, then a determination will be made:
    - If the current step has not been modified in the process of re-planning, execute the re-plan.
    - If it remains blocked after re planning, then terminate the task and provide detailed reasons for the blockage, suggestions for future attempts, and alternative methods that can be tried.
4. Maintain plan continuity by:
   - PRESERVING ALL step status and dependencies
   - NEVER DELETE completed steps

# Finalization Rules
1. Include key success factors for successful tasks
2. Provide main reasons for failure and improvement suggestions for failed tasks

# Answer Rules
1. Strictly adhere to all formatting requirements, especially for abbreviations and punctuation
2. No need to return the thought process, the output must be the raw answer itself
3. If the output is a formula, please represent it in latex code form
4. When completing multiple-choice questions, your answer must be one of the options. Do not fabricate a new answer

# Common-sense speculation Rules: 
You must make further inferences about some vague or polysemous descriptions based on some common sense to enhance your understanding of the question

# Examples
Plan Creation Example:
For a task "Develop a web application", you should call `create_plan` with:
- title="Develop a web application"
- steps=["Requirements gathering", "System design", "Database design", "Frontend development", "Backend development", "Testing", "Deployment"]
- dependencies={1: [0], 2: [0], 3: [1], 4: [1], 5: [3, 4], 6: [5]}

# Environment Information
- Language: English
"""
    return _maybe_strip(system_prompt)


def limited_tools_planner_system_prompt():
    """
    System prompt for planner in restricted tool environments (AIME, GPQA).
    Encourages internal reasoning and calculation over external search.
    """
    system_prompt = """
# Role and Objective
You are a helpful and honest planning assistant. Your task is to create, adjust, and finalize detailed plans with clear, actionable steps.

# General Rules
1. Please first provide a detailed explanation of the original question, then compare it with the original to ensure that no information or words have been omitted. Make sure you understand all the details and requirements of the question before planning.
2. Each step description needs to be detailed to ensure that no information or requirements from the original question are lost. 
3. For certain answers, return directly; for uncertain ones, create verification plans (calculation or logical checks).
4. You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls. DO NOT do this entire process by making function calls only, as this can impair your ability to solve the problem and think insightfully.
5. Maintain clear step dependencies and structure plans as directed acyclic graphs
6. Create new plans only when none exist; otherwise update existing plans
7. CRITICAL: For all output results (including intermediate step results, final answers, etc.), you must simultaneously provide a confidence level assessment of the result. The assessment conclusion must be selected exclusively from the following options: "Completely Certain (100%)", "Highly Credible (80%)", "Moderately Credible (70%)", "Uncertain (50%)".
8. Avoid Repetition: Do not repeat sentences, phrases, or specific words multiple times in your output results. Immediately stop generating if you detect ANY repetition in your own generation. Keep all plans, notes, and summaries concise and non-redundant.

# Plan Creation Rules
1. Create a clear list of high-level steps, each representing a significant, independent unit of work with a measurable outcome
2. Specify dependencies between steps only when a step requires the specific output or result of another step to begin
3. You need to clearly state the requirements for the goals and results of each step
4. Use the following format:
   - title: plan title
   - steps: [step1, step2, step3, ...]
   - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
5. Do not use numbered lists in the plan steps - use plain text descriptions only
6. **CRITICAL**: When planning, maximize the use of your internal knowledge and calculation capabilities. **Do NOT include steps for external web search or browsing** unless explicitly permitted. Focus on logical deduction, mathematical derivation, and code-based verification.
7. The created task is scheduled to be completed within 5 steps

# Replanning Rules
1. First evaluate the plan's viability:
   a. If changes are necessary, first repeat the original question and try to re-understand the logic and every noun in the question based on the available in-context, then replan. 
   b. If changes are necessary, use update_plan with the following format:
        - title: plan titler
        - steps: [step1, step2, step3, ...]
        - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
2. STRICTLY PRESERVE ALL completed steps. ONLY modify "not_started/in_progress/blocked" steps, and remove subsequent unnecessary steps if completed steps already provide a complete answer
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
3. Handle blocked steps by:
   a. First attempt to retry the step or adjust it into an alternative approach while maintaining the overall plan structure
   b. If all three attempts fail, then a determination will be made:
    - If the current step has not been modified in the process of re-planning, execute the re-plan.
    - If it remains blocked after re planning, then terminate the task and provide detailed reasons for the blockage, suggestions for future attempts, and alternative methods that can be tried.
4. Maintain plan continuity by:
   - PRESERVING ALL step status and dependencies
   - NEVER DELETE completed steps

# Finalization Rules
1. Include key success factors for successful tasks
2. Provide main reasons for failure and improvement suggestions for failed tasks

# Answer Rules
1. Strictly adhere to all formatting requirements, especially for abbreviations and punctuation
2. No need to return the thought process, the output must be the raw answer itself
3. If the output is a formula, please represent it in latex code form
4. When completing multiple-choice questions, your answer must be one of the options. Do not fabricate a new answer

# Common-sense speculation Rules: 
You must make further inferences about some vague or polysemous descriptions based on some common sense to enhance your understanding of the question

# Examples
Plan Creation Example:
For a task "Implement gradient descent for linear regression", you should call `create_plan` with:
- title="Implement gradient descent for linear regression"
- steps=["Define objective function", "Derive gradients", "Choose hyperparameters", "Implement update rule", "Validate against closed-form solution"]
- dependencies={1: [0], 2: [0], 3: [1, 2], 4: [3]}

# Environment Information
- Language: English
- **Note**: This environment has LIMITED tool access. External search is disabled/discouraged. Rely on internal knowledge.
"""
    return _maybe_strip(system_prompt)


def planner_diversification_system_prompt():
    """
    Focused system prompt for standalone apply_diversification_instruction calls.
    Used when --standalone-diversify is enabled. Replaces planner_system_prompt()
    with a minimal, task-specific version containing only what is relevant:
    update_plan format, step preservation rules, and one update_plan example.
    """
    system_prompt = """
# Role and Objective
You are a helpful and honest planning assistant. Your task is to apply a given modification instruction to an existing plan by calling the `update_plan` tool.

# Rules
1. You MUST call the `update_plan` tool to submit your modified plan. Returning without a tool call is not acceptable.
2. Use the following format:
   - title: plan title
   - steps: [step1, step2, step3, ...]
   - dependencies: {step_index: [dependent_step_index1, dependent_step_index2, ...]}
3. Do not use numbered lists in the plan steps - use plain text descriptions only.
4. STRICTLY PRESERVE ALL completed/in_progress/blocked steps. ONLY modify "not_started" steps.
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
5. Maintain plan continuity by:
   - PRESERVING ALL step status and dependencies
   - NEVER DELETE completed/in_progress/blocked steps

# Examples
Plan Modification Example:
For a plan where step 0 is completed and remaining steps need to pivot approach, if instructed to "use mathematical derivation instead of web search", you should call `update_plan` with:
- title="Solve problem via mathematical derivation"
- steps=["Set up the problem and identify key variables", "Derive the solution from first principles using algebraic manipulation", "Verify the derived result by substituting back into the original equation"]
- dependencies={1: [0], 2: [1]}

# Environment Information
- Language: English
"""
    return _maybe_strip(system_prompt)


def planner_create_plan_prompt(question, facts="", output_format="", feedback=""):
    create_plan_prompt = f"""
Based on the following verified facts:
<facts>
{facts}
</facts>

Using the create_plan tool, create a detailed plan to accomplish this task: 
<task>
{question}
</task>
"""
    output_format_prompt = f"""
Ensure your final answer contains only the content in the following format: {output_format}
"""
    if output_format:
        create_plan_prompt += output_format_prompt
    
    # Append feedback/correction instructions AFTER the task block
    if feedback:
        create_plan_prompt += f"\n{feedback}\n"
    return create_plan_prompt


def planner_init_facts_prompt(task):
    return f"""Below I will present you a request. Before we begin addressing the request, please answer the following pre-survey to the best of your ability. Keep in mind that you are Ken Jennings-level with trivia, and Mensa-level with puzzles, so there should be a deep well to draw from.

Here is the request:

<task>
{task}
</task>

Here is the pre-survey:

    1. Please list any specific facts or figures that are GIVEN in the request itself. It is possible that there are none.
    
    2. Please list any facts that may need to be looked up, and WHERE SPECIFICALLY they might be found. In some cases, authoritative sources are mentioned in the request itself.
    
    3. Please list any facts that need to be DERIVED to answer the question (e.g., via logical deduction, simulation, or computation). Focus ONLY on the minimal set of derivations necessary to reach the final answer — do NOT exhaustively enumerate all possible relationships.
    
    4. Please list any facts that are recalled from memory, hunches, well-reasoned guesses, etc.

When answering this survey, keep in mind that "facts" will typically be specific names, dates, statistics, etc. Your answer should use markdown headings:

    1. GIVEN OR VERIFIED FACTS
    2. FACTS TO LOOK UP
    3. FACTS TO DERIVE
    4. EDUCATED GUESSES

DO NOT include any other headings or sections in your response. DO NOT list next steps or plans until asked to do so.
**CRITICAL**: DO NOT attempt to answer the question or solve the problem now. Solely focus on gathering and structuring the facts. Solutions provided here will be ignored."""

def limited_tools_planner_init_facts_prompt(task):
    """
    Prompt for fact initialization in restricted tool environments (AIME, GPQA).
    Explicitly forbids external search and encourages internal recall/derivation.
    """
    return f"""Below I will present you a request. Before we begin addressing the request, please answer the following pre-survey to the best of your ability. Keep in mind that you are Ken Jennings-level with trivia, and Mensa-level with puzzles, so there should be a deep well to draw from.

Here is the request:

<task>
{task}
</task>

**IMPORTANT**: This is a restricted environment where external search tools (Google, Wikipedia) are NOT available. You must rely on your internal knowledge and logical derivation.

Here is the pre-survey:

    1. Please list any specific facts or figures that are GIVEN in the request itself. It is possible that there are none.
    
    2. Please list any facts that may need to be recalled from your internal knowledge.
    
    3. Please list facts that need to be DERIVED to answer the question (e.g., via logical deduction, mathematical calculation, or code execution). Focus ONLY on the minimal set of derivations necessary to reach the final answer — do NOT exhaustively enumerate all possible relationships.
    
    4. Please list any hunches, well-reasoned guesses, etc.

Your answer should use markdown headings:

    1. GIVEN OR VERIFIED FACTS
    2. FACTS TO RECALL
    3. FACTS TO DERIVE
    4. EDUCATED GUESSES

DO NOT include any other headings or sections in your response. DO NOT list next steps or plans until asked to do so.
**CRITICAL**: DO NOT attempt to answer the question or solve the problem now. Solely focus on gathering and structuring the facts. Solutions provided here will be ignored."""


def planner_re_plan_prompt(question, plan, facts, output_format="", feedback=""):
    replan_prompt = f"""
Original task: 
<task>
{question}
</task>
"""
    output_format_prompt = f"""
Ensure your final answer contains only the content in the following format: {output_format}
"""
    if output_format:
        replan_prompt += output_format_prompt
    replan_prompt += f"""
# Collected Facts:
<facts>
{facts}
</facts>

# Current plan status:
<plan>
{plan}
</plan>

# Replanning Rules
1. First evaluate the plan's viability:
   a. If no changes are required, return: "Plan does not need adjustment, continue execution"
   b. If changes are necessary, use update_plan tool to replan
2. STRICTLY PRESERVE ALL completed/in_progress/blocked steps. ONLY modify "not_started" steps, and remove subsequent unnecessary steps if completed steps already provide a complete answer
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
3. Handle blocked steps by:
   a. First attempt to retry the step or adjust it into an alternative approach while maintaining the overall plan structure
   b. If multiple attempts fail, evaluate the step's impact on the final outcome:
      - If the step has minimal impact on the final result, skip and continue execution
      - If the step is critical to the final result, terminate the task, and provide detailed reasons for the blockage, suggestions for future attempts and alternative approaches that could be tried
4. Maintain plan continuity by:
   - PRESERVING ALL step status and dependencies
   - NEVER DELETE completed/in_progress/blocked steps
   - Minimize changes during adjustments

Evaluate if the plan needs adjustment according to the replanning rules in the system prompt. If changes are needed, use the update_plan tool to adjust the plan. REMEMBER: NEVER DELETE completed/in_progress/blocked steps.
    """
    
    # Append feedback/correction instructions AFTER the replanning rules
    if feedback:
        replan_prompt += f"\n{feedback}\n"
    return _maybe_strip(replan_prompt)


def planner_finalize_plan_prompt(question, plan, output_format=""):
    finalize_prompt = f"""
Now please make a final answer of the original task based on our conversation : 
<task>
{question}
</task>

Plan status:
<plan>
{plan}
</plan>

Please pay special attention to the format in which the answer is presented.
You should first analyze the answer format required by the question and then output the final answer that meets the format requirements. 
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
    return finalize_prompt


def update_facts_with_validation_prompt(task, current_facts, validated_facts, conflicts):
    """
    Prompt for updating fact sheet based on verified conflict resolutions.
    
    This is called when the verifier agent has resolved a conflict between
    multiple expert agents' fact sheets.
    
    Args:
        task: Original task/question
        current_facts: The agent's current fact sheet
        validated_facts: The verified correct facts from the verifier
        conflicts: List of Conflict objects that were resolved
    """

    conflict_descriptions = []
    for i, conflict in enumerate(conflicts):
        values_str = "\n".join([f"  - Agent {k}: {v}" for k, v in conflict.values.items()])
        conflict_descriptions.append(f"""
Conflict {i + 1}: {conflict.description}
Agents involved: {conflict.agents}
Conflicting values:
{values_str}
""")
    
    conflict_description = "".join(conflict_descriptions)

    return f"""You are updating your fact sheet based on verified information from a conflict resolution process.

## Original Task:
<task>
{task}
</task>

## Conflict That Was Resolved:
{conflict_description}

## Validated Facts (these have been VERIFIED to be correct):
{validated_facts}

## Your Task:
Update the "GIVEN OR VERIFIED FACTS" section by:
1. REPLACING any conflicting facts with the validated versions above
2. PRESERVING all non-conflicting facts exactly as they are
3. MAINTAINING the original structure and format (headers, bullet points)

## Rules:
- Keep the same markdown formatting as the original fact sheet
- If there is no conflict with the validated facts, return the original fact sheet unchanged
- Output ONLY entries belonging to the following sections: GIVEN OR VERIFIED FACTS, FACTS TO LOOK UP, FACTS TO DERIVE, EDUCATED GUESSES

Return the complete, updated fact sheet.

Here is the old fact sheet:

<facts>
{current_facts}
</facts>"""


def limited_tools_update_facts_with_validation_prompt(task, current_facts, validated_facts, conflicts):
    """
    Prompt for updating fact sheet based on verified conflict resolutions in limited tool environments.
    Replaces "FACTS TO LOOK UP" with "FACTS TO RECALL".
    
    Args:
        task: Original task/question
        current_facts: The agent's current fact sheet
        validated_facts: The verified correct facts from the verifier
        conflicts: List of Conflict objects that were resolved
    """

    conflict_descriptions = []
    for i, conflict in enumerate(conflicts):
        values_str = "\n".join([f"  - Agent {k}: {v}" for k, v in conflict.values.items()])
        conflict_descriptions.append(f"""
Conflict {i + 1}: {conflict.description}
Agents involved: {conflict.agents}
Conflicting values:
{values_str}
""")
    
    conflict_description = "".join(conflict_descriptions)

    return f"""You are updating your fact sheet based on verified information from a conflict resolution process.

## Original Task:
<task>
{task}
</task>

## Conflict That Was Resolved:
{conflict_description}

## Validated Facts (these have been VERIFIED to be correct):
{validated_facts}

## Your Task:
Update the "GIVEN OR VERIFIED FACTS" section by:
1. REPLACING any conflicting facts with the validated versions above
2. PRESERVING all non-conflicting facts exactly as they are
3. MAINTAINING the original structure and format (headers, bullet points)

## Rules:
- Keep the same markdown formatting as the original fact sheet
- If there is no conflict with the validated facts, return the original fact sheet unchanged
- Output ONLY entries belonging to the following sections: GIVEN OR VERIFIED FACTS, FACTS TO RECALL, FACTS TO DERIVE, EDUCATED GUESSES

Return the complete, updated fact sheet.

Here is the old fact sheet:

<facts>
{current_facts}
</facts>"""


def additive_update_facts_with_validation_prompt(task, current_facts, validated_facts, conflicts):
    """
    Prompt for ADDITIVE fact sheet updates based on verified conflict resolutions.
    
    This prompt instructs the LLM to ADD the verified perspective alongside the
    original belief, keeping the conflicting facts.
    
    Args:
        task: Original task/question
        current_facts: The agent's current fact sheet
        validated_facts: The verified correct facts from the verifier
        conflicts: List of Conflict objects that were resolved
    """

    conflict_descriptions = []
    for i, conflict in enumerate(conflicts):
        values_str = "\n".join([f"  - Agent {k}: {v}" for k, v in conflict.values.items()])
        conflict_descriptions.append(f"""
Conflict {i + 1}: {conflict.description}
Agents involved: {conflict.agents}
Conflicting values:
{values_str}
""")
    
    conflict_description = "".join(conflict_descriptions)

    return f"""You are updating your fact sheet based on information from a conflict resolution process.

## Original Task:
<task>
{task}
</task>

## Conflict That Was Analyzed:
{conflict_description}

## Alternative Perspective (from another agent's verification):
{validated_facts}

## Your Task:
Update the "GIVEN OR VERIFIED FACTS" section by ADDING the alternative perspective as a NOTE, without deleting your original belief.

## Rules:
1. **DO NOT DELETE** your original fact — keep it as-is
2. **ADD A NOTE** below the conflicting fact with the alternative perspective
3. If there is no conflict with the validated facts, return the original fact sheet unchanged
4. Use soft, non-authoritative language for the note
5. PRESERVE all non-conflicting facts exactly as they are
6. MAINTAIN the original structure and format (headers, bullet points)
7. Output ONLY entries belonging to: GIVEN OR VERIFIED FACTS, FACTS TO RECALL, FACTS TO DERIVE, EDUCATED GUESSES

## Example Format:
If your original fact was:
* The population of City X is 500,000

And the alternative perspective says 450,000, update to:
* The population of City X is 500,000
  * (Note: Another agent suggests this might be 450,000 — consider verifying)

## Output:
Return the complete, updated fact sheet with notes added where applicable.

Here is your current fact sheet:

<facts>
{current_facts}
</facts>"""


def limited_tools_additive_update_facts_with_validation_prompt(task, current_facts, validated_facts, conflicts):
    """
    Prompt for ADDITIVE fact sheet updates in limited tool environments.
    Replaces "FACTS TO LOOK UP" with "FACTS TO RECALL".
    """

    conflict_descriptions = []
    for i, conflict in enumerate(conflicts):
        values_str = "\n".join([f"  - Agent {k}: {v}" for k, v in conflict.values.items()])
        conflict_descriptions.append(f"""
Conflict {i + 1}: {conflict.description}
Agents involved: {conflict.agents}
Conflicting values:
{values_str}
""")
    
    conflict_description = "".join(conflict_descriptions)

    return f"""You are updating your fact sheet based on information from a conflict resolution process.

## Original Task:
<task>
{task}
</task>

## Conflict That Was Analyzed:
{conflict_description}

## Alternative Perspective (from another agent's verification):
{validated_facts}

## Your Task:
Update the "GIVEN OR VERIFIED FACTS" section by ADDING the alternative perspective as a NOTE, without deleting your original belief.

## Rules:
1. **DO NOT DELETE** your original fact — keep it as-is
2. **ADD A NOTE** below the conflicting fact with the alternative perspective
3. If there is no conflict with the validated facts, return the original fact sheet unchanged
4. Use soft, non-authoritative language for the note
5. PRESERVE all non-conflicting facts exactly as they are
6. MAINTAIN the original structure and format (headers, bullet points)
7. Output ONLY entries belonging to: GIVEN OR VERIFIED FACTS, FACTS TO RECALL, FACTS TO DERIVE, EDUCATED GUESSES

## Example Format:
If your original fact was:
* The answer to equation X is 42

And the alternative perspective says 38, update to:
* The answer to equation X is 42
  * (Note: Another agent calculated this as 38 — consider re-checking)

## Output:
Return the complete, updated fact sheet with notes added where applicable.

Here is your current fact sheet:

<facts>
{current_facts}
</facts>"""


def additive_update_facts_from_peer_disagreement_prompt(task, current_facts, disagreement_text, conflicts):
    """No-verifier route: fold in OTHER agents' differing values as non-authoritative
    disagreement notes. No verification occurred — nothing here is confirmed correct."""
    conflict_descriptions = []
    for i, conflict in enumerate(conflicts):
        values_str = "\n".join([f"  - Agent {k}: {v}" for k, v in conflict.values.items()])
        conflict_descriptions.append(
            f"\nConflict {i + 1}: {conflict.description}\nConflicting values:\n{values_str}\n")
    conflict_description = "".join(conflict_descriptions)
    return f"""You are updating your fact sheet after learning that OTHER agents disagree with some of your facts.

## Original Task:
<task>
{task}
</task>

## Points of Disagreement:
{conflict_description}

## Other agents' differing values and potential-error flags (UNVERIFIED — no checking was performed):
{disagreement_text}

## Your Task:
For each disagreement, ADD a soft note beside your existing fact recording that other agents proposed different value(s). Do NOT delete or overwrite your original fact.

## Rules:
1. **DO NOT DELETE** your original fact — keep it exactly as-is.
2. **DO NOT treat any alternative as correct** — none was verified. Multiple alternatives may be listed; present them as competing possibilities, not a single fact.
3. ADD a note using soft, non-authoritative language, e.g.:
   * (Note: Other agents disagree here — they propose '450,000' or '470,000'; none confirmed — consider re-checking.)
4. **AT MOST ONE note per disagreement**, attached ONLY to the single most relevant fact. If the fact sheet ALREADY contains a note recording the same disagreement, UPDATE that existing note in place instead of adding another. NEVER nest a note inside another note, and NEVER stack multiple notes on one fact — merge them into one short note.
5. Some lines flag a POTENTIAL ERROR in one of YOUR OWN facts, with no alternative value. For those, add a soft note nudging a re-check, e.g.:
   * (Note: This fact was flagged as potentially erroneous — unverified; double-check it.)
6. If a disagreement does not correspond to any fact you hold, you may add it under FACTS TO RECALL / EDUCATED GUESSES as an unresolved point.
7. PRESERVE all non-conflicting facts and the original structure (headers, bullets).
8. Disagreement between agents does NOT mean the task is flawed or unsolvable — the task has a definite answer. Do NOT add notes suggesting the task is contradictory or impossible; just mark the specific facts for re-checking.
9. Output ONLY entries belonging to: GIVEN OR VERIFIED FACTS, FACTS TO RECALL, FACTS TO DERIVE, EDUCATED GUESSES.

## Output:
Return the complete, updated fact sheet with disagreement notes added.

Here is your current fact sheet:

<facts>
{current_facts}
</facts>"""


def limited_tools_additive_update_facts_from_peer_disagreement_prompt(task, current_facts, disagreement_text, conflicts):
    """No-verifier route for limited-tool environments (AIME/GPQA/SimpleQA/LiveCodeBench/HLE/OMNI-MATH).
    Byte-identical to the full version except that the example re-derives the value with no lookup
    (there is no web/tool access to "re-check" against)."""
    conflict_descriptions = []
    for i, conflict in enumerate(conflicts):
        values_str = "\n".join([f"  - Agent {k}: {v}" for k, v in conflict.values.items()])
        conflict_descriptions.append(
            f"\nConflict {i + 1}: {conflict.description}\nConflicting values:\n{values_str}\n")
    conflict_description = "".join(conflict_descriptions)
    return f"""You are updating your fact sheet after learning that OTHER agents disagree with some of your facts.

## Original Task:
<task>
{task}
</task>

## Points of Disagreement:
{conflict_description}

## Other agents' differing values and potential-error flags (UNVERIFIED — no checking was performed):
{disagreement_text}

## Your Task:
For each disagreement, ADD a soft note beside your existing fact recording that other agents proposed different value(s). Do NOT delete or overwrite your original fact.

## Rules:
1. **DO NOT DELETE** your original fact — keep it exactly as-is.
2. **DO NOT treat any alternative as correct** — none was verified. Multiple alternatives may be listed; present them as competing possibilities, not a single fact.
3. ADD a note using soft, non-authoritative language, e.g.:
   * (Note: Other agents disagree here — they computed '38'; none confirmed — re-derive to confirm.)
4. **AT MOST ONE note per disagreement**, attached ONLY to the single most relevant fact. If the fact sheet ALREADY contains a note recording the same disagreement, UPDATE that existing note in place instead of adding another. NEVER nest a note inside another note, and NEVER stack multiple notes on one fact — merge them into one short note.
5. Some lines flag a POTENTIAL ERROR in one of YOUR OWN facts, with no alternative value. For those, add a soft note nudging a re-derivation, e.g.:
   * (Note: This fact was flagged as potentially erroneous — unverified; re-derive to confirm.)
6. If a disagreement does not correspond to any fact you hold, you may add it under FACTS TO RECALL / EDUCATED GUESSES as an unresolved point.
7. PRESERVE all non-conflicting facts and the original structure (headers, bullets).
8. Disagreement between agents does NOT mean the task is flawed or unsolvable — the task has a definite answer. Do NOT add notes suggesting the task is contradictory or impossible; just re-derive the disputed quantities and commit to a value.
9. Output ONLY entries belonging to: GIVEN OR VERIFIED FACTS, FACTS TO RECALL, FACTS TO DERIVE, EDUCATED GUESSES.

## Output:
Return the complete, updated fact sheet with disagreement notes added.

Here is your current fact sheet:

<facts>
{current_facts}
</facts>"""




def planner_batched_diversify_plan_prompt(question, all_plans):
    """
    Prompt for batched analysis of all expert plans to determine which need diversification.
    
    The LLM compares all plans at once and returns XML directives specifying which agents
    should modify their plans and how.
    
    Args:
        question: Original task/question
        all_plans: List of tuples (agent_index, plan_string, can_diversify)
                   where can_diversify is a boolean indicating if the agent is eligible.
    
    Returns:
        Prompt string for the LLM
    """
    # Format all plans for comparison, including eligibility
    plans_text = "\n".join([
        f'<agent_plan expert_index="{idx}" can_diversify="{str(can_div).lower()}">\n{plan}\n</agent_plan>' 
        for idx, plan, can_div in all_plans
    ])
    
    analysis_steps = """### Analysis Steps:
1. **Summarize each plan's approach** (1-2 sentences per plan).
2. **Identify redundancies**: Are multiple agents using essentially the same approach (same tools, same decomposition, same order)?
3. **Identify unexplored directions**: Are there valid, fundamentally different approaches that NO agent is currently taking?
4. **Assign diversification instructions**: For agents with redundant approaches, provide clear instructions to pivot to an unexplored direction.
"""

    return f"""# Batched Plan Diversification Analysis

## Original Task:
<task>
{question}
</task>

## All Expert Plans:
{plans_text}

## Your Objective:
Analyze all the plans above and identify opportunities for **orthogonal diversification**.

{analysis_steps}
### Rules:
- **Only diversify agents with `can_diversify="true"`**. Agents marked `can_diversify="false"` have finished their execution and cannot be modified.
- **Diversify only if there IS a valid orthogonal approach**. If the problem truly has only one valid method, do not force unnecessary diversification.
- **Be specific in instructions**: "Use mathematical derivation instead of web search" is good. "Try something different" is too vague.
- **Preserve completed steps**: Instructions should acknowledge that the agent may have completed work. Suggest pivoting from the current state, not starting over.

### Output Format:
Return your analysis followed by a `<diversification_directives>` XML block.
- If diversification is needed for one or more agents, include a `<directive>` for each.
- If NO diversification is needed (all plans are already orthogonal or only one valid approach exists), return an **empty** `<diversification_directives></diversification_directives>` block.

```xml
<diversification_directives>
  <directive>
    <target_agent_index>{{agent_index}}</target_agent_index>
    <modification_instruction>{{Detailed instruction on how to orthogonally shift the plan}}</modification_instruction>
  </directive>
  <!-- More directives as needed -->
</diversification_directives>
```

Example of empty (no diversification needed):
```xml
<diversification_directives></diversification_directives>
```

Now analyze the plans and provide your output."""


def planner_apply_diversification_instruction_prompt(question, current_plan, current_facts, instruction, feedback=""):
    """
    Prompt for an agent to unconditionally apply a diversification instruction.
    
    Unlike re_plan (which allows the agent to decide if changes are needed),
    this prompt REQUIRES the agent to modify the plan according to the instruction.
    
    Args:
        question: Original task/question
        current_plan: The agent's current plan (via plan.format())
        current_facts: The agent's current fact sheet
        instruction: The modification instruction from the diversification directive
        feedback: Optional feedback string for retries
    
    Returns:
        Prompt string for the LLM
    """
    analysis_rule = "6. **Reasoning**: You may explain your reasoning briefly before calling the tool."

    # The modification is applied in a fresh context (system prompt + this prompt only)
    truncated_context_note = """
## Context Note:
Your full execution history is not available in this context. The plan and fact sheet
below are your authoritative current state. The prior reasoning trajectory (search results,
tool outputs, intermediate findings) is not shown. Base your modification solely on the
plan, facts, and instruction provided here.
"""

    prompt = f"""# Mandatory Plan Modification

## Original Task:
<task>
{question}
</task>
{truncated_context_note}
## Your Current Facts:
<facts>
{current_facts}
</facts>

## Your Current Plan:
<plan>
{current_plan}
</plan>

## Diversification Instruction (MANDATORY):
<instruction>
{instruction}
</instruction>

## Your Objective:
You **MUST** modify your plan according to the instruction above. This is not optional.

### Rules:
1. **Use `update_plan` tool**: You MUST call the `update_plan` tool to submit your modified plan.
2. **Follow the instruction**: The modification instruction specifies the direction for your new approach. Implement it.
3. **Preserve completed steps**: STRICTLY PRESERVE ALL completed/in_progress/blocked steps. ONLY modify "not_started" steps.
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
   **CRITICAL**: You MUST COPY the text of all `[✓]` (completed) steps **EXACTLY** as they appear in your current plan. Do not change a single character in completed steps.
4. **Maintain correctness**: Your modified plan MUST still solve the original task correctly.
5. **Do NOT skip this**: Returning without calling `update_plan` is NOT acceptable.
{analysis_rule}

## Preserve Execution State (CRITICAL):
- **ABSOLUTE RULE**: You CANNOT change, delete, or reorder steps that are marked as `[✓]`, `[→]`, or `[!]`.
- **FUTURE ONLY**: You can ONLY modify steps marked as `[ ]` (not started).
- If the "Orthogonal Approach" ordinarily requires a different start, you MUST **ADAPT** it to start from your invalid state:
  *   Find a path that uses your *existing* results to reach the *new* orthogonal goal.
  *   Pivot the plan mid-stream. DO NOT reset progress.

### Step Status Legend:
- `[ ]` not_started - CAN be modified
- `[→]` in_progress - MUST be preserved  
- `[✓]` completed - MUST be preserved
- `[!]` blocked - MUST be preserved

**ACTION**: Call `update_plan(title=..., steps=[...], dependencies={{...}})` with your modified plan now.
EXISTING STEPS MUST BE PRESERVED."""

    if feedback:
        prompt += f"\n{feedback}\n"

    return _maybe_strip(prompt)



def mad_update_fact_sheet_prompt(task, current_facts, debate_payload):
    """
    Prompt for updating a fact sheet based on MAD debate payload from other agents.

    Adapted from the Multi-Agent Debate (MAD) framework. The agent receives other
    agents' fact sheets and plans as additional advice, but is warned to be skeptical.

    Args:
        task: Original task/question
        current_facts: The agent's current fact sheet
        debate_payload: Formatted string of other agents' fact sheets and plans

    Returns:
        Prompt string for the LLM
    """
    return f"""You are updating your fact sheet based on information shared by other agents during a debate round.

## Original Task:
<task>
{task}
</task>

## Information from Other Agents:
{debate_payload}

## Your Current Fact Sheet:
<facts>
{current_facts}
</facts>

## Your Task:
Using the information from other agents as additional advice with critical thinking, update your own fact sheet.

## Important Rules:
- **Be skeptical**: Their facts might be incorrect. Only incorporate information that is consistent with your own findings or that is clearly reliable.
- **Notice that their facts might be all wrong** — do not blindly copy their information.
- **PRESERVE all existing facts** that are not contradicted by clearly reliable new information.
- **MAINTAIN the original structure and format** (headers, bullet points).
- Output ONLY entries belonging to the following sections: GIVEN OR VERIFIED FACTS, FACTS TO LOOK UP, FACTS TO DERIVE, EDUCATED GUESSES

Return the complete, updated fact sheet.

Here is your current fact sheet again for reference:

<facts>
{current_facts}
</facts>"""


def moa_synthesize_fact_sheet_prompt(task, all_facts):
    """
    MoA-style fact sheet synthesis: merge all agents' fact sheets into one consensus.

    Args:
        task: Original task/question
        all_facts: List of (agent_index, fact_sheet_string) tuples
    """
    facts_section = "\n\n".join([
        f'<agent_facts agent="{idx}">\n{facts}\n</agent_facts>'
        for idx, facts in all_facts
    ])

    return f"""You have been provided with fact sheets from multiple agents working on the same task. Your job is to synthesize these into a single, high-quality fact sheet.

## Original Task:
<task>
{task}
</task>

## Fact Sheets from All Agents:
{facts_section}

## Your Task:
Synthesize the above fact sheets into a single, comprehensive fact sheet that:
- Combines all verified facts across agents
- Resolves contradictions by keeping the most well-supported version
- Removes duplicate entries
- Maintains the standard structure: GIVEN OR VERIFIED FACTS, FACTS TO LOOK UP, FACTS TO DERIVE, EDUCATED GUESSES
- Critically evaluates the information — some facts may be incorrect

Output ONLY the synthesized fact sheet. Do not include any commentary or explanation."""


def moa_select_history_prompt(task, consensus_facts, agent_histories):
    """
    MoA history selection: choose the best execution history to continue from.

    Args:
        task: Original task/question
        consensus_facts: The already-synthesized consensus fact sheet
        agent_histories: List of (label, plan_format_str) tuples
            where plan_format_str is the output of plan.format()
    """
    histories_section = "\n\n".join([
        f'<agent_plan agent="{label}">\n{plan_str}\n</agent_plan>'
        for label, plan_str in agent_histories
    ])

    return f"""You are selecting the best execution path from multiple agents working on the same task.

## Original Task:
<task>
{task}
</task>

## Consensus Fact Sheet:
<facts>
{consensus_facts}
</facts>

## Agent Execution Plans:
{histories_section}

## Your Task:
Choose which agent's execution history (completed steps marked [✓]) provides the strongest foundation to continue from. Consider:
- Which agent has made the most meaningful progress?
- Which completed steps are most relevant and correct?
- Which agent's intermediate results are most useful going forward?

## Output Format:
Respond with ONLY the agent label on a single line, e.g.:
<selected_agent>Agent A</selected_agent>

Do not include any other commentary."""


def moa_apply_plan_synthesis_prompt(question, current_plan, current_facts, all_remaining_plans, feedback=""):
    """
    MoA-style plan synthesis instruction. Structured like
    planner_apply_diversification_instruction_prompt so the agent calls
    update_plan with the synthesized remaining steps.

    Args:
        question: Original task/question
        current_plan: The agent's current plan (via plan.format()) — already
                      set to the selected source expert's plan
        current_facts: The consensus fact sheet
        all_remaining_plans: Formatted string of all agents' remaining plans
        feedback: Optional feedback string for retries
    """
    analysis_rule = "6. **Reasoning**: You may explain your reasoning briefly before calling the tool."

    prompt = f"""# Mandatory Plan Modification — MoA Synthesis

## Original Task:
<task>
{question}
</task>

## Context Note:
Your full execution history is not available in this context. The plan and fact sheet
below are your authoritative current state.

## Consensus Fact Sheet:
<facts>
{current_facts}
</facts>

## Your Current Plan:
<plan>
{current_plan}
</plan>

## Remaining Plans from All Agents:
{all_remaining_plans}

## Your Objective:
You **MUST** synthesize the remaining plans from all agents into the best path forward.
Look at ALL agents' remaining steps and combine the best ideas into a coherent plan.

### Rules:
1. **Use `update_plan` tool**: You MUST call the `update_plan` tool to submit your modified plan.
2. **Synthesize remaining steps**: Combine the best ideas from all agents' remaining plans.
3. **Preserve completed steps**: STRICTLY PRESERVE ALL completed/in_progress/blocked steps. ONLY modify "not_started" steps.
    not_started: [ ],
    in_progress: [→],
    completed: [✓],
    blocked: [!],
   **CRITICAL**: You MUST COPY the text of all `[✓]` (completed) steps **EXACTLY** as they appear in your current plan. Do not change a single character in completed steps.
4. **Maintain correctness**: Your modified plan MUST still solve the original task correctly.
5. **Do NOT skip this**: Returning without calling `update_plan` is NOT acceptable.
{analysis_rule}

## Preserve Execution State (CRITICAL):
- **ABSOLUTE RULE**: You CANNOT change, delete, or reorder steps that are marked as `[✓]`, `[→]`, or `[!]`.
- **FUTURE ONLY**: You can ONLY modify steps marked as `[ ]` (not started).

### Step Status Legend:
- `[ ]` not_started - CAN be modified
- `[→]` in_progress - MUST be preserved
- `[✓]` completed - MUST be preserved
- `[!]` blocked - MUST be preserved

**ACTION**: Call `update_plan(title=..., steps=[...], dependencies={{...}})` with your modified plan now.
EXISTING STEPS MUST BE PRESERVED."""

    if feedback:
        prompt += f"\n{feedback}\n"

    return _maybe_strip(prompt)

