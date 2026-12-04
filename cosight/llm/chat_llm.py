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
import queue
import random
import threading
import time
from typing import Any, Dict, List

import httpx
import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

# Per-call timeout in seconds (streaming: max gap between chunks, non-streaming: whole request)
_LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", 0)) or None

_RETRYABLE_MARKERS = [
    "429", "500", "502", "503", "ratelimit", "resource exhausted", "too many requests",
    "401", "auth_error", "authentication error", "all connection attempts failed",
    "model identifier is invalid",
]
_CONTEXT_EXCEEDED_MARKERS = ["contextwindowexceeded", "context_length_exceeded", "input token count"]
_MAX_RETRYABLE_ATTEMPTS = 10
_MAX_OTHER_ATTEMPTS = 3
_MAX_REPETITION_RETRIES = 3
_REPETITION_RETRY_TEMPERATURE = 0.6


def _use_streaming() -> bool:
    return os.environ.get("LLM_STREAM", "true").strip().lower() == "true"


class ChatLLM:
    """OpenAI-compatible chat client with tool calling, repetition guarding and retries."""

    def __init__(self, base_url: str, api_key: str, model: str, client: OpenAI, max_tokens: int = 16384,
                 temperature: float = 0.6, tools: List[Any] = None, http_client_kwargs: Dict[str, Any] = None):
        self.tools = tools or []
        self._client = client
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.http_client_kwargs = http_client_kwargs or {}
        self._pid = os.getpid()
        # Running estimate of typical completion length (tokens).
        # Mid-stream repetition checks only fire once the response exceeds this by 1.5x.
        self._completion_token_ema = 1500
        self._ema_alpha = 0.1

    @property
    def client(self):
        if os.getpid() != self._pid:
            # The client was inherited from a parent process: re-create the connection pool
            self._pid = os.getpid()
            self._recreate_client()
        return self._client

    @client.setter
    def client(self, value):
        self._client = value

    def __copy__(self):
        """Shallow copy with an independent HTTP client (httpx clients are not thread-safe)."""
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone._pid = os.getpid()
        clone._recreate_client()
        return clone

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_client", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._pid = os.getpid()
        self._recreate_client()

    def _recreate_client(self):
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            http_client=httpx.Client(**self.http_client_kwargs)
        )

    @staticmethod
    def has_obvious_repetition(content: str) -> bool:
        """
        Detects obvious 'infinite' repetition loops in the generated content.
        Heuristics:
        1. A block of 20+ characters repeated 3+ times consecutively at the tail.
        2. A block of 200+ characters repeated 2+ times consecutively at the tail.

        Uses direct string comparison on the tail of the content.  For non-
        repeating text every comparison fails on the first character → O(1)
        amortised per period, O(max_period) total ≈ microseconds.
        """
        if not content:
            return False
        window_size = 6000
        tail = content[-window_size:] if len(content) > window_size else content
        n = len(tail)
        # Heuristic 1: any period 20..2000 repeated 3x at the tail
        max_p3 = min(n // 3, 2000)
        for p in range(20, max_p3 + 1):
            if (tail[-p:] == tail[-2 * p:-p]
                    and tail[-2 * p:-p] == tail[-3 * p:-2 * p]):
                return True
        # Heuristic 2: any period 200..3000 repeated 2x at the tail
        max_p2 = min(n // 2, 3000)
        for p in range(200, max_p2 + 1):
            if tail[-p:] == tail[-2 * p:-p]:
                return True
        return False

    @staticmethod
    def strip_repetition(content: str) -> str:
        """
        Identifies the repetitive pattern and truncates the content to keep only the first instance.
        Uses tail-match to find the smallest repeating period, then walks
        backwards to locate where the loop started and truncates after one copy.
        """
        if not content:
            return content
        n = len(content)
        found_period = None
        # Find smallest period with 3x repetition (20+ chars)
        max_p3 = min(n // 3, 2000)
        for p in range(20, max_p3 + 1):
            if (content[-p:] == content[-2 * p:-p]
                    and content[-2 * p:-p] == content[-3 * p:-2 * p]):
                found_period = p
                break
        # Find smallest period with 2x repetition (200+ chars)
        if found_period is None:
            max_p2 = min(n // 2, 3000)
            for p in range(200, max_p2 + 1):
                if content[-p:] == content[-2 * p:-p]:
                    found_period = p
                    break
        if found_period is None:
            return content
        # Walk backwards to find where the repeating block first started
        block = content[-found_period:]
        pos = n - found_period
        while pos >= found_period and content[pos - found_period:pos] == block:
            pos -= found_period
        return content[:pos + found_period]  # keep one instance

    @staticmethod
    def clean_none_values(data):
        """
        Recursively traverse the data structure and replace all None values with ""
        Static method, no need to instantiate the class to call
        """
        if isinstance(data, dict):
            return {k: ChatLLM.clean_none_values(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [ChatLLM.clean_none_values(item) for item in data]
        elif data is None:
            return ""
        else:
            return data

    @staticmethod
    def _finalize_json(s: str) -> str:
        """
        Robustly finalizes a partial JSON string by closing open strings and containers.
        Uses a stack-based state machine to track nesting.
        """
        stack = []
        is_escaped = False
        in_string = False
        
        for char in s:
            if is_escaped:
                is_escaped = False
                continue
            
            if char == '\\':
                is_escaped = True
                continue
            
            if char == '"':
                in_string = not in_string
                continue
            
            if in_string:
                continue
                
            if char == '{':
                stack.append('}')
            elif char == '[':
                stack.append(']')
            elif char == '}' or char == ']':
                # Attempt to match usage to stack
                if stack and stack[-1] == char:
                    stack.pop()
                    
        if in_string:
            # Check for trailing backslash which would escape the closing quote
            if s.endswith('\\') and not s.endswith('\\\\'):
                 # Heuristic: if it ends with exactly one backslash (or odd), we need to neutralize it?
                 # Actually, simpler: count trailing backslashes.
                 # If odd, append another backslash so the quote we add next isn't escaped.
                 bs_count = 0
                 for i in range(len(s) - 1, -1, -1):
                     if s[i] == '\\':
                         bs_count += 1
                     else:
                         break
                 if bs_count % 2 != 0:
                     s += '\\'
            s += '"'
        
        # Handle trailing structural characters that expect value
        s_stripped = s.strip()
        if s_stripped.endswith(':'):
             s += 'null'
        elif s_stripped.endswith(','):
             s = s_stripped.rstrip(',')
            
        # Close open containers in reverse order
        while stack:
            s += stack.pop()
            
        return s

    @staticmethod
    def _timed_iterator(iterator, timeout=300):
        q = queue.Queue()
        
        def producer():
            try:
                for item in iterator:
                    q.put(item)
                q.put(None) # Sentinel
            except Exception as e:
                q.put(e)
                
        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        
        while True:
            try:
                item = q.get(timeout=timeout)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
            except queue.Empty:
                raise TimeoutError(f"Stream iterator timed out after {timeout} seconds")

    def _update_completion_ema(self, completion_tokens):
        if completion_tokens and completion_tokens > 0:
            self._completion_token_ema = (
                self._ema_alpha * completion_tokens + (1 - self._ema_alpha) * self._completion_token_ema
            )

    @staticmethod
    def _repair_tool_args(args: str) -> str:
        """Strip a repetition loop from tool-call arguments and repair the resulting JSON."""
        cleaned = ChatLLM.strip_repetition(args)
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            repaired = ChatLLM._finalize_json(cleaned)
            try:
                json.loads(repaired)
                return repaired
            except json.JSONDecodeError:
                print("Warning: Could not repair tool-call JSON. Falling back to empty arguments.")
                return "{}"

    def _call(self, messages, tools=None, tool_choice=None, temperature=None):
        """Returns (repetition_detected, content, tool_calls)."""
        if _use_streaming():
            return self._stream_and_check(messages, tools, tool_choice, temperature)
        return self._nonstream_and_check(messages, tools, tool_choice, temperature)

    def _stream_and_check(self, messages, tools=None, tool_choice=None, temperature=None):
        """Stream the response and abort early if the model falls into a repetition loop."""
        full_content = ""
        fragments = []
        chunk_counter = 0
        tool_calls_aggregator = {}
        last_usage = None

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )

        for chunk in self._timed_iterator(stream, timeout=_LLM_TIMEOUT or 300):
            chunk_counter += 1
            if getattr(chunk, "usage", None):
                last_usage = chunk.usage
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            if delta.content:
                fragments.append(delta.content)
            r_content = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if r_content:
                fragments.append(r_content)

            check_now = chunk_counter % 400 == 0 and chunk_counter > self._completion_token_ema * 1.5

            if (delta.content or r_content) and check_now:
                full_content += "".join(fragments)
                fragments = []
                if self.has_obvious_repetition(full_content):
                    print("Repetition detected during streaming content, aborting...")
                    return True, self.strip_repetition(full_content), None

            if delta.tool_calls:
                for tc_chunk in delta.tool_calls:
                    idx = tc_chunk.index
                    args_piece = tc_chunk.function.arguments if (tc_chunk.function and tc_chunk.function.arguments) else ""
                    if idx not in tool_calls_aggregator:
                        tool_calls_aggregator[idx] = {
                            "id": tc_chunk.id,
                            "type": tc_chunk.type,
                            "function_name": tc_chunk.function.name if tc_chunk.function else "",
                            "function_args": [args_piece] if args_piece else []
                        }
                    elif args_piece:
                        tool_calls_aggregator[idx]["function_args"].append(args_piece)

                    if check_now and tool_calls_aggregator[idx]["function_args"]:
                        current_args = "".join(tool_calls_aggregator[idx]["function_args"])
                        if self.has_obvious_repetition(current_args):
                            print(f"Repetition detected during streaming tool args (index {idx}), aborting...")
                            tool_calls_aggregator[idx]["function_args"] = [self._repair_tool_args(current_args)]
                            for i in tool_calls_aggregator:
                                tool_calls_aggregator[i]["function_args"] = "".join(tool_calls_aggregator[i]["function_args"])
                            return True, full_content, self._reconstruct_tool_calls(tool_calls_aggregator)

        full_content += "".join(fragments)
        for i in tool_calls_aggregator:
            tool_calls_aggregator[i]["function_args"] = "".join(tool_calls_aggregator[i]["function_args"])

        if last_usage:
            self._update_completion_ema(last_usage.completion_tokens)
        return False, full_content, self._reconstruct_tool_calls(tool_calls_aggregator)

    def _nonstream_and_check(self, messages, tools=None, tool_choice=None, temperature=None):
        """Non-streaming variant: generate the full response, then strip repetition loops post hoc."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=self.max_tokens,
            stream=False,
            timeout=_LLM_TIMEOUT or 600,
        )

        msg = response.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        full_content = (reasoning or "") + (msg.content or "")
        tool_calls = msg.tool_calls

        if full_content and self.has_obvious_repetition(full_content):
            print("Repetition detected in response content, stripping...")
            return True, self.strip_repetition(full_content), None

        if tool_calls:
            rewritten = []
            any_repetition = False
            for tc in tool_calls:
                args = tc.function.arguments if (tc.function and tc.function.arguments) else ""
                if args and self.has_obvious_repetition(args):
                    any_repetition = True
                    print("Repetition detected in tool args, stripping...")
                    rewritten.append(ChatCompletionMessageToolCall(
                        id=tc.id or "",
                        type="function",
                        function=Function(name=tc.function.name, arguments=self._repair_tool_args(args)),
                    ))
                else:
                    rewritten.append(tc)
            if any_repetition:
                return True, full_content, rewritten

        if response.usage:
            self._update_completion_ema(response.usage.completion_tokens)
        return False, full_content, tool_calls

    def _reconstruct_tool_calls(self, aggregator):
        tool_calls = []
        for idx in sorted(aggregator.keys()):
            data = aggregator[idx]
            if data["function_name"] or data["function_args"]:
                tool_calls.append(ChatCompletionMessageToolCall(
                    id=data["id"] or "",
                    type="function",
                    function=Function(
                        name=data["function_name"],
                        arguments=data["function_args"]
                    )
                ))
        return tool_calls if tool_calls else None

    def _call_with_retry(self, messages, tools=None, tool_choice=None, temperature=None):
        """Call the model, retrying on transient errors and on repetition loops.

        On a repetition loop the call is retried (up to 3 times) at temperature 0.6.
        Afterwards the de-duplicated content is used.
        """
        attempt = 0
        current_temperature = temperature if temperature is not None else self.temperature
        while True:
            try:
                repetition, content, tool_calls = self._call(
                    messages, tools=tools, tool_choice=tool_choice, temperature=current_temperature
                )
                if repetition:
                    if attempt < _MAX_REPETITION_RETRIES:
                        print(f"Repetition detected in attempt {attempt + 1}, retrying with temperature {_REPETITION_RETRY_TEMPERATURE}...")
                        current_temperature = _REPETITION_RETRY_TEMPERATURE
                        attempt += 1
                        continue
                    print("Repetition retries exhausted. Using de-duplicated content.")
                return content, tool_calls

            except Exception as e:
                err_str = str(e).lower() + str(type(e)).lower()
                if any(x in err_str for x in _CONTEXT_EXCEEDED_MARKERS):
                    print(f"Context window exceeded, not retrying: {e}")
                    raise
                is_retryable = isinstance(e, (openai.RateLimitError, openai.APIConnectionError,
                                              openai.InternalServerError, httpx.HTTPError))
                is_retryable = is_retryable or any(x in err_str for x in _RETRYABLE_MARKERS)

                if is_retryable:
                    if attempt >= _MAX_RETRYABLE_ATTEMPTS:
                        print(f"API error: {e}. Giving up after {attempt + 1} attempts.")
                        raise
                    backoff = min(5 * (2 ** attempt), 120) + random.uniform(0, 5)
                    print(f"API error: {e}. Retrying after {backoff:.1f}s (attempt {attempt + 1})")
                    time.sleep(backoff)
                else:
                    print(f"LLM call error: {e} on attempt {attempt + 1}")
                    if attempt >= _MAX_OTHER_ATTEMPTS:
                        raise
                    time.sleep(3)
                attempt += 1

    def create_with_tools(self, messages: List[Dict[str, Any]], tools: List[Dict], temperature=None):
        """Chat completion with tool calling. Returns a ChatCompletionMessage."""
        messages = ChatLLM.clean_none_values(messages)
        content, tool_calls = self._call_with_retry(messages, tools=tools, tool_choice="auto", temperature=temperature)
        msg = ChatCompletionMessage(content=content, tool_calls=tool_calls, role="assistant")
        if msg.content and '</think>' in msg.content:
            msg.content = msg.content.split('</think>')[-1].strip('\n')
        return msg

    def chat_to_llm(self, messages: List[Dict[str, Any]], temperature=None):
        """Plain chat completion. Returns the response text."""
        messages = ChatLLM.clean_none_values(messages)
        content, _ = self._call_with_retry(messages, temperature=temperature)
        if content and '</think>' in content:
            response_part = content.split('</think>')[-1].strip('\n')
            if response_part:
                content = response_part
            else:
                content = content.replace("</think>", "").replace("<think>", "")
        return content
