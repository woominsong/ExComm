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

import httpx
from openai import OpenAI

from cosight.config import get_model_config, get_vision_model_config
from cosight.llm.chat_llm import ChatLLM


def set_model(model_config: dict) -> ChatLLM:
    http_client_kwargs = {
        "limits": httpx.Limits(
            max_connections=10,
            max_keepalive_connections=4,
            keepalive_expiry=30,
        ),
    }
    client = OpenAI(
        base_url=model_config["base_url"],
        api_key=model_config["api_key"],
        http_client=httpx.Client(**http_client_kwargs),
    )
    kwargs = {
        "model": model_config["model"],
        "base_url": model_config["base_url"],
        "api_key": model_config["api_key"],
        "client": client,
        "http_client_kwargs": http_client_kwargs,
    }
    if model_config.get("max_tokens") is not None:
        kwargs["max_tokens"] = model_config["max_tokens"]
    if model_config.get("temperature") is not None:
        kwargs["temperature"] = model_config["temperature"]
    return ChatLLM(**kwargs)


llm_for_plan = set_model(get_model_config())
llm_for_act = set_model(get_model_config())
llm_for_tool = set_model(get_model_config())
llm_for_vision = set_model(get_vision_model_config())
