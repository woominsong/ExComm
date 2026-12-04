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

import traceback
from functools import partial

from cosight.agent.actor.prompt.actor_prompt import (
    actor_execute_task_prompt,
    actor_system_prompt,
    limited_tools_actor_system_prompt,
    update_facts_prompt,
)
from cosight.agent.base.base_agent import BaseAgent
from cosight.benchmark_config import get_disabled_tools, get_prompt_type
from cosight.entity.AgentInstance import AgentInstance
from cosight.llm.chat_llm import ChatLLM
from cosight.task.task_manager import TaskManager
from cosight.tool.act_toolkit import ActToolkit
from cosight.tool.arxiv_toolkit import ArxivToolkit
from cosight.tool.audio_toolkit import AudioTool
from cosight.tool.code_toolkit import CodeToolkit
from cosight.tool.document_processing_toolkit import DocumentProcessingToolkit
from cosight.tool.file_download_toolkit import download_file
from cosight.tool.file_toolkit import FileToolkit
from cosight.tool.image_analysis_toolkit import VisionTool
from cosight.tool.scrape_website_toolkit import fetch_website_content
from cosight.tool.search_toolkit import SearchToolkit
from cosight.tool.video_analysis_toolkit import VideoTool


class TaskActorAgent(BaseAgent):
    """Executes one plan step with tools, then updates the fact sheet."""

    def __init__(self, agent_instance: AgentInstance, llm: ChatLLM, vision_llm: ChatLLM, tool_llm: ChatLLM,
                 plan_id, workspace_path=None):
        self.plan = TaskManager.get_plan(plan_id)
        act_toolkit = ActToolkit(self.plan)
        file_toolkit = FileToolkit(workspace_path=workspace_path)

        vision_toolkit_config = {
            "base_url": vision_llm.base_url,
            "model": vision_llm.model,
            "temperature": vision_llm.temperature,
            "api_key": vision_llm.api_key,
        }
        tool_toolkit_config = {
            "base_url": tool_llm.base_url,
            "model": tool_llm.model,
            "temperature": tool_llm.temperature,
            "api_key": tool_llm.api_key,
        }

        image_toolkit = VisionTool(vision_toolkit_config, workspace_path=workspace_path)
        audio_toolkit = AudioTool(vision_toolkit_config, workspace_path=workspace_path)
        video_toolkit = VideoTool(vision_toolkit_config, workspace_path=workspace_path)
        doc_toolkit = DocumentProcessingToolkit(tool_toolkit_config, cache_dir=workspace_path)
        search_toolkit = SearchToolkit(tool_toolkit_config)
        arxiv_toolkit = ArxivToolkit(workspace_path=workspace_path)
        code_toolkit = CodeToolkit(workspace_path=workspace_path)
        all_functions = {
            "search_wiki_history_url": search_toolkit.search_wiki_history_url,
            "search_wiki": search_toolkit.search_wiki,
            "search_google": search_toolkit.search_google,
            "mark_step": act_toolkit.mark_step,
            "file_saver": file_toolkit.write_to_file,
            "file_read": file_toolkit.file_read,
            "execute_code": code_toolkit.execute_code,
            "file_str_replace": file_toolkit.file_str_replace,
            "file_find_in_content": file_toolkit.file_find_in_content,
            "audio_recognition": audio_toolkit.speech_to_text,
            "ask_question_about_image": image_toolkit.ask_question_about_image,
            "ask_question_about_video": video_toolkit.ask_question_about_video,
            "fetch_website_content": fetch_website_content,
            "ask_question_by_extract_document_content": doc_toolkit.ask_question_about_document,
            "search_papers": arxiv_toolkit.search_papers,
            "download_arxiv_papers": arxiv_toolkit.download_papers,
            "download_file": partial(download_file, workspace_path=workspace_path),
        }
        # Benchmark-specific tool restrictions (e.g. no web access for AIME)
        disabled_tools = set(get_disabled_tools())
        all_functions = {name: func for name, func in all_functions.items() if name not in disabled_tools}
        super().__init__(agent_instance, llm, all_functions)

        if get_prompt_type() == "limited_tools":
            self.history.append({"role": "system", "content": limited_tools_actor_system_prompt()})
        else:
            self.history.append({"role": "system", "content": actor_system_prompt()})

    def act(self, question, step_index):
        self.plan.mark_step(step_index, step_status="in_progress")
        self.history.append(
            {"role": "user", "content": actor_execute_task_prompt(question, step_index, self.plan)})
        try:
            result = self.execute(self.history, step_index=step_index, plan=self.plan)
            if self.plan.step_statuses.get(self.plan.steps[step_index], "") == "in_progress":
                print("[WARNING] mark_step was not called while actor agent finished. Manually marking the step.")
                self.plan.mark_step(step_index, step_status="completed", step_notes=str(result))
            self.update_fact(question)
            return result
        except Exception as e:
            self.plan.mark_step(step_index, step_status="blocked", step_notes=str(e))
            print(traceback.format_exc())
            return str(e)

    def update_fact(self, question):
        self.history.append({"role": "user", "content": update_facts_prompt(question, self.plan.facts)})
        result = self.llm.chat_to_llm(self.history)
        self.history.append({"role": "assistant", "content": result})
        if not result:
            raise ValueError("Empty fact sheet returned by the model")
        self.plan.update_facts(result)
        return result
