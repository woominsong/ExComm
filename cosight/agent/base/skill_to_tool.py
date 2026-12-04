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


def convert_skill_to_tool(skill, lang='en') -> dict:
    """Convert skill to tool format for llm.create_with_tools

    Args:
        skill: The skill dictionary returned by skill functions
        lang: Language code ('en' or 'zh')

    Returns:
        dict: Tool format for llm.create_with_tools
    """
    return {
        "type": "function",
        "function": {
            "name": skill['skill_name'],
            "description": skill[f'description_{lang}'],
            "parameters": skill['function'].get("parameters")
        }
    }
