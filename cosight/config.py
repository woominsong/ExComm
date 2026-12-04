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
from typing import Optional

from dotenv import load_dotenv

# Load .env into the environment (explicitly exported variables take precedence)
load_dotenv(override=False)


def _int(value: Optional[str]) -> Optional[int]:
    return int(value) if value and value.strip() else None


def _float(value: Optional[str]) -> Optional[float]:
    return float(value) if value and value.strip() else None


def get_model_config() -> dict:
    """Configuration of the main model (planner, actor, and tool calls)."""
    return {
        "api_key": os.environ.get("API_KEY"),
        "base_url": os.environ.get("API_BASE_URL"),
        "model": os.environ.get("MODEL_NAME"),
        "max_tokens": _int(os.environ.get("MAX_TOKENS")),
        "temperature": _float(os.environ.get("TEMPERATURE")),
    }


def get_vision_model_config() -> dict:
    """Configuration of the vision model. Falls back to the main model if not fully specified."""
    api_key = os.environ.get("VISION_API_KEY")
    base_url = os.environ.get("VISION_API_BASE_URL")
    model = os.environ.get("VISION_MODEL_NAME")
    if not (api_key and base_url and model):
        return get_model_config()
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "max_tokens": _int(os.environ.get("VISION_MAX_TOKENS")),
        "temperature": _float(os.environ.get("VISION_TEMPERATURE")),
    }
