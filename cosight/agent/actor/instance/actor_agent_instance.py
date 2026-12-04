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

from cosight.entity.AgentInstance import AgentInstance
from cosight.entity.AgentTemplate import AgentTemplate
from cosight.agent.actor.instance.actor_agent_skill import (
    ask_question_about_image_skill,
    ask_question_about_video_skill,
    ask_question_by_extract_document_content_skill,
    audio_recognition_skill,
    execute_code_skill,
    fetch_website_content_skill,
    file_download_skill,
    file_find_in_content_skill,
    file_read_skill,
    file_saver_skill,
    file_str_replace_skill,
    mark_step_skill,
    search_google_skill,
    search_wiki_history_url_skill,
    search_wiki_skill,
)
from cosight.agent.actor.instance.paper_releated_skill import download_arxiv_papers_skill, search_arxiv_papers_skill


def create_actor_instance(agent_instance_name):
    agent_params = {
        'instance_id': f"actor_{agent_instance_name}",
        'instance_name': f"Actor {agent_instance_name}",
        "template_name": "actor_agent_template",
        'template_version': 'v1',
        'display_name_zh': 'Task Execution Expert',
        'display_name_en': 'Task Execution Expert',
        'description_zh': 'Specialized assistant for task execution and operations',
        'description_en': 'Specialized assistant for task execution and operations',
        "service_name": 'execution_service',
        "service_version": 'v1',
        "template": create_actor_template("actor_agent_template")
    }
    return AgentInstance(**agent_params)


def create_actor_template(template_name):
    template_content = {
        'template_name': template_name,
        'template_version': 'v1',
        "agent_type": "actor_agent",
        'display_name_zh': 'Task Execution Expert',
        'display_name_en': 'Task Execution Expert',
        'description_zh': 'Responsible for task execution',
        'description_en': 'Responsible for task execution',
        "profile": [],
        'service_name': 'execution_service',
        'service_version': 'v1',
        'default_replay_zh': 'Task Execution Expert',
        'default_replay_en': 'Task Execution Expert',
        "icon": "",
        'skills': [
            search_wiki_history_url_skill(),
            search_wiki_skill(),
            search_google_skill(),
            execute_code_skill(),
            mark_step_skill(),
            file_saver_skill(),
            file_read_skill(),
            file_str_replace_skill(),
            file_find_in_content_skill(),
            ask_question_about_video_skill(),
            ask_question_about_image_skill(),
            ask_question_by_extract_document_content_skill(),
            fetch_website_content_skill(),
            search_arxiv_papers_skill(),
            download_arxiv_papers_skill(),
            audio_recognition_skill(),
            file_download_skill(),
        ],
        "organizations": [],
        'knowledge': [],
        'max_iteration': 20,
        'business_type': {}
    }
    return AgentTemplate(**template_content)
