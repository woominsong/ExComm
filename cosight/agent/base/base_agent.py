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
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from json import JSONDecodeError
from typing import List, Dict, Any

from cosight.entity.AgentInstance import AgentInstance
from cosight.agent.base.skill_to_tool import convert_skill_to_tool
from cosight.llm.chat_llm import ChatLLM
from cosight.task.todolist import Plan


class BaseAgent:
    def __init__(self, agent_instance: AgentInstance, llm: ChatLLM, functions: {}):
        self.agent_instance = agent_instance
        self.llm = llm
        self.tools = [convert_skill_to_tool(skill.model_dump(), 'en') for skill in self.agent_instance.template.skills]
        self.functions = functions
        # Filter out tools that are not allowed (not in functions map)
        self.tools = [t for t in self.tools if t['function']['name'] in self.functions]
        self.history = []

    def execute(self, messages: List[Dict[str, Any]], step_index=None, plan: Plan = None, max_iteration=10, temperature=None):
        for i in range(max_iteration):
            print(f"Starting execution of step {step_index}")
            try:
                response = self.llm.create_with_tools(messages, self.tools, temperature=temperature)

            except Exception as e:
                print(f"iter {i} execute error: {e}")
                messages[-1]["content"] = f"{e}. To read files, use Python code parsing and regex matching."
                continue
            print(f"index: {i}, response:{response}")

            # Process initial response
            result = self._process_response(response, messages, step_index, plan)
            if result:
                return result

            print(f"iter {i} for {self.agent_instance.instance_name}")

        if max_iteration > 1:
            print("Max iteration encounterd. Handling max iterations.")
            return self._handle_max_iteration(messages, step_index)
        return messages[-1].get("content")

    def _process_response(self, response, messages, step_index, plan: Plan = None, ):
        if not response.tool_calls:
            messages.append({"role": "assistant", "content": response.content})
            return response.content

        json_validation_error = None
        invalid_tool_calls = {}
        if response.tool_calls:
            for tool_call in response.tool_calls:
                json_arguments = tool_call.function.arguments
                try:
                    json.loads(json_arguments)
                except Exception as e:
                    print(f"Warning: Invalid JSON in tool call {tool_call.function.name}. Replacing with {{}} to preserve history validity. Error: {e}")
                    error_msg = f"Error: Invalid JSON in tool call {tool_call.function.name}. Arguments: {json_arguments}. Error: {e}"
                    invalid_tool_calls[tool_call.id] = error_msg
                    
                    tool_call.function.arguments = "{}"
                    if json_validation_error is None:
                        json_validation_error = error_msg

        messages.append({
            "role": "assistant",
            "content": response.content,
            "tool_calls": response.tool_calls
        })

        if json_validation_error:
            # Add error messages for all tool calls to allow the LLM to recover
            for tool_call in response.tool_calls:
                if tool_call.id in invalid_tool_calls:
                    content = invalid_tool_calls[tool_call.id]
                else:
                    content = "Tool execution cancelled due to invalid JSON in sibling tool call."
                
                messages.append({
                    "role": "tool",
                    "name": tool_call.function.name,
                    "tool_call_id": tool_call.id,
                    "content": content
                })
            raise ValueError(json_validation_error)

        results = self._execute_tool_calls(response.tool_calls, step_index, plan)
        messages.extend(results)

        # Check for termination conditions
        for result in results:
            if result["name"] in ["terminate", "mark_step"]:
                return result["content"]
        return None

    def _execute_tool_calls(self, tool_calls, step_index, plan: Plan = None, ):
        if hasattr(sys.stdout, "local") and hasattr(sys.stdout.local, "log_file"):
            current_log_path = sys.stdout.local.log_file.name
        else:
            current_log_path = None

        def _run_tool_with_logging(func, log_path, *args, **kwargs):
            if log_path:
                if hasattr(sys.stdout, 'set_log_path'):
                    sys.stdout.set_log_path(log_path)
                if hasattr(sys.stderr, 'set_log_path'):
                    sys.stderr.set_log_path(log_path)
            return func(*args, **kwargs)

        tool_timeout = int(os.getenv("TOOL_EXECUTION_TIMEOUT", "600"))

        results = []
        executor = ThreadPoolExecutor()
        futures = []
        future_to_tool_call = {}

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = tool_call.function.arguments

            f = executor.submit(
                _run_tool_with_logging,
                self._execute_tool_call,
                current_log_path,
                function_name=function_name,
                function_args=function_args,
                tool_call_id=tool_call.id,
                step_index=step_index,
                plan=plan
            )
            futures.append(f)
            future_to_tool_call[f] = tool_call

        for future in futures:
            tc = future_to_tool_call[future]
            try:
                result = future.result(timeout=tool_timeout)
                result_for_append = {
                    "role": result["role"],
                    "name": result["name"],
                    "content": result["content"],
                    "tool_call_id": result["tool_call_id"]
                }
                results.append(result_for_append)

                try:
                    if step_index is not None and plan:
                        json_function_args = result.get('function_args')
                        json_str = json_function_args if json_function_args else '{}'
                        args_dict = json.loads(json_str)
                        plan.record_tool_execution(
                            step_index=step_index,
                            tool_name=result['name'],
                            tool_args=args_dict,
                            result=result['content']
                        )
                except JSONDecodeError as e:
                    print(f"Error recording tool execution: {e}, function_args={json_function_args}  {traceback.format_exc()}")
                except Exception as e:
                    print(f"Error recording tool execution: {e},{traceback.format_exc()}")

            except TimeoutError:
                print(f"[Tool Timeout] Tool '{tc.function.name}' timed out after {tool_timeout}s (tool_call_id={tc.id})")
                results.append({
                    "role": "tool",
                    "name": tc.function.name,
                    "tool_call_id": tc.id,
                    "content": f"Error: Tool execution timed out after {tool_timeout} seconds. Try a different approach or simplify the request."
                })
            except Exception as e:
                results.append({
                    "role": "tool",
                    "name": tc.function.name,
                    "tool_call_id": tc.id,
                    "content": f"Execution error: {str(e)}"
                })

        executor.shutdown(wait=False, cancel_futures=True)
        return results

    def _handle_max_iteration(self, messages, step_index):
        messages.append({"role": "user", "content": "Summarize the above conversation, use mark_step to mark the step"})
        mark_step_tools = [tool for tool in self.tools if tool['function']['name'] == 'mark_step']
        response = self.llm.create_with_tools(messages, mark_step_tools)
        print(f"max_iteration response:{response}")

        result = self._process_response(response, messages, step_index)
        if result:
            return result

        return messages[-1].get("content")

    def _execute_tool_call(self, function_name="", function_args="", tool_call_id="", step_index=None, plan: Plan = None):
        if function_name not in self.functions:
            return {
                "role": "tool",
                "name": function_name,
                "tool_call_id": tool_call_id,
                "content": f"Function {function_name} not found in available functions"
            }
        try:
            # Clean and validate JSON
            cleaned_args = function_args.replace('\\\'', '\'')
            args_dict = json.loads(cleaned_args or "{}")

            # Add step_index to args_dict if provided and not already present
            if step_index is not None and 'step_index' not in args_dict and function_name in ['mark_step']:
                args_dict['step_index'] = step_index

            result = self.functions[function_name](**args_dict)

            return {
                "role": "tool",
                "name": function_name,
                "content": str(result),
                "tool_call_id": tool_call_id,
                "function_args": function_args
            }
        except Exception as e:
            return {
                "role": "tool",
                "name": function_name,
                "tool_call_id": tool_call_id,
                "content": f"Execution error: {str(e)}"
            }
