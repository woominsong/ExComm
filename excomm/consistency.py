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

"""Online Belief Consistency Module: conflict detection across the agents' fact sheets.

Conflicts (and single-agent intrinsic errors) are detected in the "GIVEN OR VERIFIED FACTS"
sections and later resolved by the verifier agent (see excomm/executor.py).
"""

import functools
import re
import time
from dataclasses import dataclass, field
from typing import List, Dict

from cosight.llm.chat_llm import ChatLLM


def with_retry(max_retries=3, retry_temp=0.6, fallback=None):
    """Retry an LLM-backed function (at temperature `retry_temp` after the first attempt).

    A `None` result counts as a failure. Returns `fallback` if all attempts fail.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(1, max_retries + 1):
                try:
                    if attempt > 1 and retry_temp is not None:
                        kwargs['temperature'] = retry_temp
                    result = func(*args, **kwargs)
                    if result is not None:
                        return result
                except Exception as e:
                    last_exception = e
                    print(f"[Coordination] Attempt {attempt}/{max_retries} failed for {func.__name__}: {e}")
                    if attempt < max_retries:
                        time.sleep(1.0)
            print(f"[Coordination] All {max_retries} attempts failed for {func.__name__}. Using fallback.")
            if last_exception:
                print(f"[Coordination] Last error: {last_exception}")
            return fallback() if callable(fallback) else fallback
        return wrapper
    return decorator

@dataclass
class Conflict:
    """Represents a conflict between agents' fact sheets."""
    agents: List[int]  # Indices of agents involved in conflict
    description: str   # Description of what fact is conflicting
    values: Dict[int, str]  # agent_index -> conflicting value
    severity: str = "high" # Severity of the conflict (high/low)


@dataclass
class ConflictReport:
    """Report of all conflicts detected across agents."""
    has_conflicts: bool
    conflicts: List[Conflict] = field(default_factory=list)
    analysis: str = ""  # LLM's reasoning about potential conflicts


def format_fact_sheets(fact_sheets: List[str]) -> str:
    """Format multiple fact sheets for LLM prompt."""
    formatted = []
    for i, facts in enumerate(fact_sheets):
        formatted.append(f'<agent_fact_sheet expert_index="{i}">\n{facts}\n</agent_fact_sheet>')
    return "\n".join(formatted)


def _format_resolved_conflicts(resolved_conflicts) -> str:
    if not resolved_conflicts:
        return ""
    lines = [
        "\n## PREVIOUSLY RESOLVED CONFLICTS",
        "The following conflicts have already been detected and resolved in previous steps.",
        "Do NOT report these again, even if the disagreement still appears in the fact sheets",
        "(the agents have already been notified via soft updates).\n",
    ]
    for i, c in enumerate(resolved_conflicts):
        lines.append(f"{i+1}. Agents {c.agents}: {c.description}")
        if c.values:
            for agent_idx, val in c.values.items():
                lines.append(f"   - Agent {agent_idx}: {val}")
    lines.append("")
    return "\n".join(lines)


def detect_conflicts_prompt(fact_sheets: List[str], resolved_conflicts=None) -> str:
    """
    Generate prompt for detecting conflicts in fact sheets.
    
    Args:
        fact_sheets: List of fact sheet strings
        resolved_conflicts: Conflicts already handled in earlier steps (not to be reported again)
    """
    error_detection_instruction = """
## ADDITIONALLY (ERROR DETECTION):
Also identify single-agent INTRINSIC ERRORS in the "GIVEN OR VERIFIED FACTS" section. 
If an agent states a fact that is:
- Logically impossible (e.g. "Probability is 1.5")
- Internally inconsistent with other facts in the SAME sheet
- Obviously hallucinated (e.g. citing a non-existent file)
Report this as a "Conflict" (even if it involves only 1 agent) so it can be verified.
"""

    reasoning_section = """## REQUIRED: Reasoning Before Decision
Before outputting the XML result, you MUST provide an analysis of potential conflicts. For each pair or group of facts that might seem to conflict, reason about whether it is a TRUE CONTRADICTION or just a difference in phrasing, detail level, or notation.

Think step-by-step:
1. List facts from each agent that touch on the same topic
2. For each group of conflicting facts, extract the actual values
3. Determine if the values are truly contradictory or just expressed differently
"""
    analysis_output_section = """<analysis>
Your step-by-step reasoning about potential conflicts. For each candidate conflict, explain why it IS or IS NOT a true contradiction, and justify its severity.
</analysis>
"""
    analysis_no_conflict_section = """<analysis>
Your reasoning about why there are no conflicts.
</analysis>
"""

    return f"""You are analyzing fact sheets from multiple expert agents to detect conflicts.

## Fact Sheet Format Notes:
- Look for sections titled "GIVEN OR VERIFIED FACTS" (headers may use '#', '##', or '###')
- Facts are listed as bullet points (* or -)
- Ignore introductory text like "Here is the updated fact sheet:"

## CRITICAL RULE:
Focus ONLY on the "GIVEN OR VERIFIED FACTS" section. 
Conflicts in other sections (FACTS TO LOOK UP, FACTS TO DERIVE, EDUCATED GUESSES) are ACCEPTABLE and should NOT be reported.

## Agent Fact Sheets:
{format_fact_sheets(fact_sheets)}

## Your Task:
Identify any conflicts where agents have EXPLICITLY CONTRADICTORY information in their "GIVEN OR VERIFIED FACTS" sections.
{error_detection_instruction}

A conflict exists when:
- Two or more agents have different numerical values for the same quantity (e.g. Agent A says "5 meters", Agent B says "10 meters", Agent C says "15 meters")
- Two or more agents have contradictory boolean/categorical statements (e.g. Agent A says "started in 2020", Agent B says "started in 2021")
- Two or more agents cite different sources that disagree on a verifiable fact

It is NOT a conflict if:
- One agent includes a fact and another agent does not mention it at all. (MISSING INFORMATION IS NOT A CONFLICT)
- One agent provides more detail than another, but the core facts do not contradict.
- Agents describe the SAME VALUE at different stages of a calculation or derivation (e.g., Agent A lists all divisors, Agent B lists only the filtered subset — if the subset is contained in the full set, this is complementary, NOT contradictory).
- Agents use different phrasing or notation for the same underlying fact (e.g., "21 and 49" vs "{{21, 49}}").
- Agents state the SAME VALUES but with different explanations or derivation steps. For example:
  * "Since X/2 = 5, X is 10" and "X is 10" are NOT conflicting — they express the same result with different detail.
  * Always EXTRACT THE ACTUAL VALUES and compare them. If the values match, there is NO conflict regardless of how the explanation differs.

We only want to trigger verification for mutually exclusive claims, as we want to focus our resources on critical errors.
If Agent A says "X is 5" and Agent B says nothing about X, this is NOT a conflict.
If Agent A says "X cannot be found" and Agent B says "X is 5", this IS a conflict.
If Agent A says "X is 5" and Agent B says "X is 10", this IS a conflict.
If Agent A lists {{1, 7, 21, 49}} and Agent B lists {{21, 49}} (a subset), this is NOT a conflict — it may indicate different stages of filtering.
If Agent A says "Y = 100/5 = 20" and Agent B says "Y is 20", this is NOT a conflict — the values are identical.
{_format_resolved_conflicts(resolved_conflicts)}
{reasoning_section}
## Severity Classification:
For each conflict, classify its severity as "high" or "low".

**LOW SEVERITY** (Do not trigger verification unless critical):
- Minor rounding differences (e.g. 3.14 vs 3.14159)
- Ambiguities in wording that don't change the fundamental meaning
- Conflicts in speculation or unverified sections (though you shouldn't be reporting these anyway)

**HIGH SEVERITY** (Must trigger verification):
- Direct contradiction of numbers or categorical facts (e.g. "X is 5" vs "X is 10")
- Contradictory constraints or premises
- Intrinsic errors (logic failures) detected in the error detection phase

## Output Format (use exactly this XML structure):

{analysis_output_section}
<has_conflicts>true</has_conflicts>
<conflicts>
  <conflict>
    <agents>0,1,2</agents>
    <description>Brief description of the conflicting fact</description>
    <values>
      <agent_0>Value from agent 0</agent_0>
      <agent_1>Value from agent 1</agent_1>
      <agent_2>Value from agent 2</agent_2>
    </values>
    <severity>high|low</severity>
  </conflict>
</conflicts>

If no conflicts exist, output:
{analysis_no_conflict_section}
<has_conflicts>false</has_conflicts>
<conflicts></conflicts>
"""


def parse_conflict_report(llm_output: str) -> ConflictReport:
    """
    Parse LLM output into a ConflictReport.
    
    Handles XML-style output from detect_conflicts_prompt.
    Raises ValueError if output format is invalid (missing has_conflicts or analysis tag).
    """
    # Check for required <analysis> tag
    analysis_match = re.search(r'<analysis>(.*?)</analysis>', llm_output, re.DOTALL)
    if analysis_match:
        analysis = analysis_match.group(1).strip()
    else:
        # Fallback: use the entire output as analysis if no specific tag is found
        analysis = llm_output.strip()
    
    # Check for has_conflicts
    has_conflicts_match = re.search(r'<has_conflicts>\s*(true|false)\s*</has_conflicts>', llm_output, re.IGNORECASE)
    
    if not has_conflicts_match:
        # Invalid format - raise invalid to trigger retry
        raise ValueError("Missing <has_conflicts> tag in LLM output")
        
    has_conflicts = has_conflicts_match.group(1).lower() == 'true'
    
    if not has_conflicts:
        return ConflictReport(has_conflicts=False, analysis=analysis)

    
    # Parse individual conflicts
    conflicts = []
    conflict_pattern = r'<conflict>(.*?)</conflict>'
    conflict_matches = re.findall(conflict_pattern, llm_output, re.DOTALL)
    
    for conflict_xml in conflict_matches:
        # Parse agents
        agents_match = re.search(r'<agents>\s*([\d,\s]+)\s*</agents>', conflict_xml)
        agents = []
        if agents_match:
            agents = [int(a.strip()) for a in agents_match.group(1).split(',')]
        
        # Parse description
        desc_match = re.search(r'<description>\s*(.*?)\s*</description>', conflict_xml, re.DOTALL)
        description = desc_match.group(1).strip() if desc_match else ""
        
        # Parse values
        values = {}
        value_pattern = r'<agent_(\d+)>\s*(.*?)\s*</agent_\d+>'
        value_matches = re.findall(value_pattern, conflict_xml, re.DOTALL)
        for agent_idx, value in value_matches:
            values[int(agent_idx)] = value.strip()

        # Parse severity
        severity_match = re.search(r'<severity>\s*(high|low)\s*</severity>', conflict_xml, re.IGNORECASE)
        severity = severity_match.group(1).lower() if severity_match else "high"
        
        if agents and description:
            conflicts.append(Conflict(
                agents=agents,
                description=description,
                values=values,
                severity=severity
            ))
    
    return ConflictReport(has_conflicts=len(conflicts) > 0, conflicts=conflicts, analysis=analysis)


@with_retry(max_retries=3, retry_temp=0.6, fallback=ConflictReport(has_conflicts=False))
def detect_fact_conflicts(expert_facts: List[str], llm: ChatLLM, temperature: float = None, resolved_conflicts=None) -> ConflictReport:
    """
    Detect conflicts in fact sheets from multiple experts.
    
    Args:
        expert_facts: List of fact sheet strings from each expert
        llm: ChatLLM instance for conflict detection
        temperature: Optional temperature override
        resolved_conflicts: Conflicts already handled in earlier steps (not to be reported again)
        
    Returns:
        ConflictReport with detected conflicts
    """
    prompt = detect_conflicts_prompt(expert_facts, resolved_conflicts=resolved_conflicts)
    messages = [
        {"role": "system", "content": "You are a meticulous fact-checker analyzing expert agent outputs for conflicts."},
        {"role": "user", "content": prompt}
    ]
    
    kwargs = {}
    if temperature is not None:
        kwargs['temperature'] = temperature
    response = llm.chat_to_llm(messages, **kwargs)
    return parse_conflict_report(response)


def parse_conflict_resolutions(llm_output: str) -> List[Dict]:
    """
    Parse conflict resolution results from verifier agent using the new self-contained format.
    
    The new format uses <conflict_resolution> blocks that include all conflict details,
    eliminating the need for index-based matching with the original conflict report.
    
    Args:
        llm_output: Raw XML output from LLM containing <conflict_resolution> blocks
    
    Returns:
        List of resolution dicts, each containing:
            - description: str
            - conflict_agents: List[int]
            - values: Dict[int, str]
            - correct_value: str
            - source: str
            - agents_to_update: List[int]
    """
    results = []
    resolution_pattern = r'<conflict_resolution>(.*?)</conflict_resolution>'
    matches = re.findall(resolution_pattern, llm_output, re.DOTALL)
    
    for resolution_xml in matches:
        # Parse description
        desc_match = re.search(r'<description>\s*(.*?)\s*</description>', resolution_xml, re.DOTALL)
        description = desc_match.group(1).strip() if desc_match else ""
        
        # Parse conflict_agents
        agents_match = re.search(r'<conflict_agents>\s*([\d,\s]+)\s*</conflict_agents>', resolution_xml)
        conflict_agents = []
        if agents_match:
            conflict_agents = [int(a.strip()) for a in agents_match.group(1).split(',')]
        
        # Parse values (nested agent tags)
        values = {}
        value_pattern = r'<agent_(\d+)>\s*(.*?)\s*</agent_\d+>'
        value_matches = re.findall(value_pattern, resolution_xml, re.DOTALL)
        for agent_idx, value in value_matches:
            values[int(agent_idx)] = value.strip()
        
        # Parse correct value
        value_match = re.search(r'<correct_value>\s*(.*?)\s*</correct_value>', resolution_xml, re.DOTALL)
        correct_value = value_match.group(1).strip() if value_match else ""
        
        # Parse source
        source_match = re.search(r'<source>\s*(.*?)\s*</source>', resolution_xml, re.DOTALL)
        source = source_match.group(1).strip() if source_match else ""
        
        # Parse agents to update
        update_agents_match = re.search(r'<agents_to_update>\s*([\d,\s]+)\s*</agents_to_update>', resolution_xml)
        agents_to_update = []
        if update_agents_match:
            agents_to_update = [int(a.strip()) for a in update_agents_match.group(1).split(',')]
        
        results.append({
            'description': description,
            'conflict_agents': conflict_agents,
            'values': values,
            'correct_value': correct_value,
            'source': source,
            'agents_to_update': agents_to_update
        })
    
    return results
