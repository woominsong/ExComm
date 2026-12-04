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

import json
import os
import platform
import re
from datetime import datetime
from pathlib import PureWindowsPath, PurePosixPath
from typing import List, Optional, Dict, Tuple


class Plan:
    """Represents a single plan with steps, statuses, and execution details as a DAG."""

    def __init__(self, title: str = "", steps: List[str] = None, dependencies: Dict[int, List[int]] = None):
        self.title = title
        self.steps = steps if steps else []
        # Use step content as keys to store status, notes, and detailed information
        self.step_statuses = {step: "not_started" for step in self.steps}
        self.step_notes = {step: "" for step in self.steps}
        self.step_details = {step: "" for step in self.steps}
        self.step_files = {step: "" for step in self.steps}
        # Tool calls executed for each step
        self.step_tools = {step: [] for step in self.steps}  # Record the tools used for each step
        self.facts = ""
        # Use adjacency list to represent dependencies
        if dependencies and self._is_valid_dependencies(dependencies, len(self.steps)):
            self.dependencies = {int(k): [int(i) for i in v if i is not None] for k, v in dependencies.items()}
        else:
            self.dependencies = {i: [i - 1] for i in range(1, len(self.steps))} if len(self.steps) > 1 else {}
        self.result = ""

    def set_plan_result(self, plan_result):
        self.result = plan_result

    def get_plan_result(self):
        return self.result

    def update_facts(self, new_fact):
        print(f"facts of plan:{new_fact}")
        self.facts = new_fact

    def get_ready_steps(self) -> List[int]:
        """Get all steps that have completed all their prerequisites

        Returns:
            List[int]: List of steps that can be executed immediately (returns all steps that meet the conditions)
        """
        print(f"get_ready_steps dependencies: {self.dependencies}")
        ready_steps = []
        for step_index in range(len(self.steps)):
            # Get all dependencies for this step
            dependencies = self.dependencies.get(step_index, [])

            # Check if all dependencies are completed
            if all(self.step_statuses.get(self.steps[dep]) != "not_started" for dep in dependencies):
                # Check if the step itself has not started
                if self.step_statuses.get(self.steps[step_index]) == "not_started":
                    ready_steps.append(step_index)

        return ready_steps

    def normalize_steps(self, steps: List[str]) -> List[str]:
        """Normalize steps by removing status markers, notes, and whitespace."""
        markers = [
            "[ ]",
            "[→]",
            "[✓]",
            "[!]",
            "[✗]"
        ]
        raw_markers = ["→", "✓", "!", "✗"]
        normalized_steps = []
        for step in steps:
            for marker in markers:
                step = step.replace(marker, "")
            for marker in raw_markers:
                step = step.replace(marker, "")
            normalized_steps.append(step.split("Notes:")[0].strip())
        return normalized_steps

    def update(self, title: Optional[str] = None, steps: Optional[List[str]] = None,
               dependencies: Optional[Dict[int, List[int]]] = None) -> None:
        """Update the plan with new title, steps, or dependencies while preserving completed steps."""
        if title:
            self.title = title

        if steps:
            # Type validation for steps
            if isinstance(steps, str):
                try:
                    parsed_steps = json.loads(steps)
                    if isinstance(parsed_steps, list):
                        steps = parsed_steps
                    else:
                        print(f"Plan Warning: steps is a string and not a JSON list: {steps}")
                        raise ValueError(f"Steps must be a list, got {type(steps)}")
                except json.JSONDecodeError:
                    print(f"Plan Warning: steps is a string and could not be parsed as JSON: {steps}")
                    raise ValueError(f"Steps must be a list, got {type(steps)}")
            
            if not isinstance(steps, list):
                raise ValueError(f"Steps must be a list, got {type(steps)}")

            # Identify frozen steps (those that should not be modified)
            frozen_steps = []
            for i_step, step in enumerate(self.steps):
                status = self.step_statuses.get(step, "not_started")
                if status != "not_started":
                    frozen_steps.append((i_step, step))
            
            # Validation: Ensure new steps start with all frozen steps in order
            if len(steps) < len(frozen_steps):
                 raise ValueError(
                    f"Invalid update: Cannot delete executed steps. "
                    f"Expected to find the first {len(frozen_steps)} steps unchanged, but got only {len(steps)} steps."
                )

            steps = self.normalize_steps(steps)

            for i_step, frozen_step in frozen_steps:
                s1 = steps[i_step].strip()
                s2 = frozen_step.strip()

                if s1 != s2:
                    raise ValueError(
                        f"Invalid update: Cannot modify steps that are 'completed', 'in_progress', or 'blocked'. "
                        f"Step {i_step} must be '{frozen_step}' (status: {self.step_statuses.get(frozen_step)}), "
                        f"but got '{steps[i_step]}'."
                    )
                else:
                    steps[i_step] = frozen_step

            # Preserve all existing steps and their statuses
            new_steps = []
            new_statuses = {}
            new_notes = {}
            new_details = {}
            new_tools = {}

            # First, process all steps in the input order
            for step in steps:
                if not isinstance(step, str):
                    print(f"Plan Warning: step {step} is not a string, converting to string")
                    step = str(step)
                # If step exists in current steps and is started, preserve it
                if step in self.steps and self.step_statuses.get(step) != "not_started":
                    new_steps.append(step)
                    new_statuses[step] = self.step_statuses.get(step)
                    new_notes[step] = self.step_notes.get(step)
                    new_details[step] = self.step_details.get(step)
                    new_tools[step] = self.step_tools.get(step, [])
                # If step exists in current steps and is not started, preserve as not_started
                elif step in self.steps:
                    new_steps.append(step)
                    new_statuses[step] = "not_started"
                    new_notes[step] = self.step_notes.get(step)
                    new_details[step] = self.step_details.get(step)
                    new_tools[step] = []
                # If step is new, add as not_started
                else:
                    new_steps.append(step)
                    new_statuses[step] = "not_started"
                    new_notes[step] = ""
                    new_details[step] = ""
                    new_tools[step] = []

            self.steps = new_steps
            self.step_statuses = new_statuses
            self.step_notes = new_notes
            self.step_details = new_details
            self.step_tools = new_tools
        print(f"before update dependencies: {self.dependencies}")
        if dependencies and self._is_valid_dependencies(dependencies, len(self.steps)):
            self.dependencies.clear()
            dependencies = {int(k): [int(i) for i in v if i is not None] for k, v in dependencies.items()}
            self.dependencies.update(dependencies)
        else:
            self.dependencies = {i: [i - 1] for i in range(1, len(self.steps))} if self.steps and len(self.steps) > 1 else {}
        print(f"after update dependencies: {self.dependencies}")

    def mark_step(self, step_index: int, step_status: Optional[str] = None, step_notes: Optional[str] = None) -> None:
        """Mark a single step with specific statuses, notes, and details.

        Args:
            step_index (int): Index of the step to update
            step_status (Optional[str]): New status for the step
            step_notes (Optional[str]): Notes for the step
        """
        # Validate step index
        if step_index < 0 or step_index >= len(self.steps):
            raise ValueError(f"Invalid step_index: {step_index}. Valid indices range from 0 to {len(self.steps) - 1}.")
        print(f"step_index: {step_index}, step_status is {step_status},step_notes is {step_notes}")
        step = self.steps[step_index]

        # Update step status
        if step_status is not None:
            self.step_statuses[step] = step_status

        # Update step notes
        if step_notes is not None:
            step_notes, file_path_info = process_text_with_workspace(step_notes)
            self.step_notes[step] = step_notes
            self.step_files[step] = file_path_info

    def add_dependency(self, step_index: int, depends_on_index: int) -> None:
        """Add a dependency between two steps.

        Args:
            step_index (int): Index of the step that depends on another
            depends_on_index (int): Index of the step it depends on
        """
        # Validate indices
        if step_index < 0 or step_index >= len(self.steps):
            raise ValueError(f"Invalid step_index: {step_index}")
        if depends_on_index < 0 or depends_on_index >= len(self.steps):
            raise ValueError(f"Invalid depends_on_index: {depends_on_index}")

        if step_index not in self.dependencies:
            self.dependencies[step_index] = []
        if depends_on_index not in self.dependencies[step_index]:
            self.dependencies[step_index].append(depends_on_index)

    def get_progress(self) -> Dict[str, int]:
        """Get progress statistics of the plan."""
        return {
            "total": len(self.steps),
            "completed": sum(1 for status in self.step_statuses.values() if status == "completed"),
            "in_progress": sum(1 for status in self.step_statuses.values() if status == "in_progress"),
            "blocked": sum(1 for status in self.step_statuses.values() if status == "blocked"),
            "not_started": sum(1 for status in self.step_statuses.values() if status == "not_started")
        }

    def record_tool_execution(self, step_index: int, tool_name: str, tool_args: Dict, result: str):
        """Record tool execution results and update step progress
        
        Args:
            step_index (int): Step index
            tool_name (str): Tool name
            tool_args (Dict): Tool input parameters
            result (str): Tool execution result
        """
        if step_index < 0 or step_index >= len(self.steps):
            raise ValueError(f"Invalid step_index: {step_index}")

        step = self.steps[step_index]

        # Create a unique identifier: tool name + JSON string of input parameters
        tool_id = f"{tool_name}:{json.dumps(tool_args, sort_keys=True)}"

        # Append new record directly
        self.step_tools[step].append({
            "tool_id": tool_id,  # Unique identifier
            "tool": tool_name,
            "args": tool_args,  # Record tool input parameters
            "result": result,
            "timestamp": datetime.now().isoformat()
        })

    def get_step_execution_history(self, step_index: int) -> List[Dict]:
        """Get the execution history of a step
        
        Args:
            step_index (int): Step index
            
        Returns:
            List[Dict]: Tool execution history
        """
        if step_index < 0 or step_index >= len(self.steps):
            raise ValueError(f"Invalid step_index: {step_index}")

        return self.step_tools[self.steps[step_index]]

    def format(self, with_detail: bool = False) -> str:
        """Format the plan for display."""
        output = f"Plan: {self.title}\n"
        output += "=" * len(output) + "\n\n"

        progress = self.get_progress()
        output += f"Progress: {progress['completed']}/{progress['total']} steps completed "
        if progress['total'] > 0:
            percentage = (progress['completed'] / progress['total']) * 100
            output += f"({percentage:.1f}%)\n"
        else:
            output += "(0%)\n"

        output += f"Status: {progress['completed']} completed, {progress['in_progress']} in progress, "
        output += f"{progress['blocked']} blocked, {progress['not_started']} not started\n\n"
        output += "Steps:\n"

        for i, step in enumerate(self.steps):
            status_symbol = {
                "not_started": "[ ]",
                "in_progress": "[→]",
                "completed": "[✓]",
                "blocked": "[!]",
            }.get(self.step_statuses.get(step), "[ ]")

            if os.environ.get('NO_PLAN_DEPENDENCIES') == '1':
                dep_str = ""
            else:
                deps = self.dependencies.get(i, [])
                dep_str = f" (depends on: {', '.join(map(str, deps))})" if deps else ""
            output += f"Step{i} :{status_symbol} {step}{dep_str}\n"
            if with_detail and self.step_tools.get(step):
                output += "   Tool Execution History:\n"
                for tool_exec in self.step_tools[step]:
                    output += f"     -Tool: {tool_exec['tool']} (args: {tool_exec['args']}) ({tool_exec['timestamp']}): {tool_exec['result'][:100]}\n"

            if self.step_notes.get(step):
                output += f"   Notes: {self.step_notes.get(step)}\nDetails: {self.step_details.get(step)}\n" if with_detail else f"   Notes: {self.step_notes.get(step)}\n"

        return output

    def has_blocked_steps(self) -> bool:
        """Check if there are any blocked steps in the plan.
        
        Returns:
            bool: True if any step is blocked, False otherwise
        """
        return any(status == "blocked" for status in self.step_statuses.values())

    def _is_valid_dependencies(self, dependencies: Dict[int, List[int]], num_steps: int) -> bool:
        """Check if the provided dependencies are valid.
        
        Properties checked:
        1. All indices must be within [0, num_steps-1].
        2. If step i depends on step j, then i must be larger than j.
        
        Returns:
            bool: True if dependencies are valid, False otherwise.
        """
        try:
            for step_idx, prereqs in dependencies.items():
                step_idx = int(step_idx)
                if step_idx < 0 or step_idx >= num_steps:
                    print(f"Plan Validation Error: Step index {step_idx} out of bounds.")
                    return False
                
                for prereq_idx in prereqs:
                    if prereq_idx is None:
                        continue
                    prereq_idx = int(prereq_idx)
                    if prereq_idx < 0 or prereq_idx >= num_steps:
                        print(f"Plan Validation Error: Prerequisite index {prereq_idx} for step {step_idx} out of bounds.")
                        return False
                    if prereq_idx >= step_idx:
                        print(f"Plan Validation Error: Step {step_idx} depends on step {prereq_idx} (not a previous step).")
                        return False
            return True
        except (ValueError, TypeError) as e:
            print(f"Plan Validation Error: Invalid dependency format: {e}")
            return False


def get_last_folder_name() -> str:
    workspace_path = os.environ.get('WORKSPACE_PATH')
    if not workspace_path:
        raise ValueError("Environment variable 'WORKSPACE_PATH' is not set.")

    current_os = platform.system()
    if current_os == 'Windows':
        path_obj = PureWindowsPath(workspace_path)
    else:
        path_obj = PurePosixPath(workspace_path)

    return path_obj.name


def extract_and_replace_paths(text: str, folder_name: str) -> Tuple[str, List[Dict[str, str]]]:
    # Supported file extensions
    valid_extensions = r"(txt|md|pdf|docx|xlsx|csv|json|xml|html|png|jpg|jpeg|svg|py)"

    # Absolute file paths (POSIX or Windows style)
    path_file_pattern = rf'([a-zA-Z]:\\[^\s《》]+?\.{valid_extensions}|/[^\s《》]+?\.{valid_extensions})'

    # File names wrapped in 《》
    quoted_file_pattern = rf'《([^《》\s]+?\.{valid_extensions})》'

    result_list: List[Dict[str, str]] = []

    def replace_path_file(match):
        full_path = match.group(1)
        filename = os.path.basename(full_path.replace("\\", "/"))  # Convert backslashes to forward slashes before extracting
        new_path = f"{folder_name}/{filename}"
        result_list.append({
            "name": filename,
            "path": new_path
        })
        return new_path

    def replace_quoted_file(match):
        filename = match.group(1)
        new_path = f"{folder_name}/{filename}"
        result_list.append({
            "name": filename,
            "path": new_path
        })
        return new_path

    new_text = re.sub(path_file_pattern, replace_path_file, text)
    new_text = re.sub(quoted_file_pattern, replace_quoted_file, new_text)

    return new_text, result_list


def process_text_with_workspace(text: str) -> Tuple[str, List[Dict[str, str]]]:
    folder_name = get_last_folder_name()
    return extract_and_replace_paths(text, folder_name)

