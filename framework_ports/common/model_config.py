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

"""Model settings and retry policy shared by both backends.

Model, endpoint and decoding come from cosight.config (API_KEY, API_BASE_URL,
MODEL_NAME, TEMPERATURE, MAX_TOKENS). Temperature defaults to 0.0 and
max_tokens to 65536 when unset. Frequency/presence penalties are not sent.
"""

from __future__ import annotations

import random
from typing import Any

REQUEST_TIMEOUT_SECONDS = 180
# The client's own retries are limited. next_retry_delay below is the main policy.
CLIENT_MAX_RETRIES = 1

MAX_RETRYABLE_ATTEMPTS = 11
MAX_OTHER_ATTEMPTS = 3
OTHER_ERROR_SLEEP_SECONDS = 3.0

_NON_RETRYABLE_MARKERS = (
    "contextwindowexceeded", "context_length_exceeded", "input token count",
)
_RETRYABLE_MARKERS = (
    "429", "500", "502", "503", "ratelimit", "resource exhausted",
    "too many requests", "budget", "quota", "overloaded",
    "no deployments available", "connection failed",
    "all connection attempts failed", "timed out",
    "401", "auth_error", "authentication error",
)


def classify_error(error: BaseException) -> str:
    """"fatal" (context window exceeded), "retryable" (rate limit, connection,
    server, quota or auth errors) or "other"."""
    err = (str(error) + str(type(error))).lower()
    if any(marker in err for marker in _NON_RETRYABLE_MARKERS):
        return "fatal"
    try:
        import httpx
        import openai

        if isinstance(error, (openai.RateLimitError, openai.APIConnectionError,
                              openai.InternalServerError, httpx.HTTPError)):
            return "retryable"
    except ImportError:
        pass
    if any(marker in err for marker in _RETRYABLE_MARKERS):
        return "retryable"
    return "other"


def retry_backoff_seconds(attempt: int) -> float:
    """Exponential backoff with jitter."""
    return min(5 * (2 ** attempt), 120) + random.uniform(0, 5)


def next_retry_delay(error: BaseException, attempt: int) -> "float | None":
    """Seconds to wait before retrying after `error` on attempt `attempt`
    (0-based), or None if the error must be raised."""
    kind = classify_error(error)
    if kind == "fatal":
        return None
    if kind == "retryable":
        if attempt >= MAX_RETRYABLE_ATTEMPTS - 1:
            return None
        return retry_backoff_seconds(attempt)
    if attempt >= MAX_OTHER_ATTEMPTS - 1:
        return None
    return OTHER_ERROR_SLEEP_SECONDS


def resolved_model_config() -> dict[str, Any]:
    from cosight.config import get_model_config

    cfg = get_model_config()
    return {
        "model": cfg["model"],
        "api_key": cfg["api_key"],
        "base_url": cfg["base_url"],
        "temperature": cfg["temperature"] if cfg["temperature"] is not None else 0.0,
        "max_tokens": cfg["max_tokens"] or 65536,
    }
