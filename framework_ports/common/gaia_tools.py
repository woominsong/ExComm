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

"""GAIA tools: Co-Sight's tool implementations and tool schemas, wrapped as
LangChain tools (LangGraph) and smolagents Tools.

Callables come from cosight.tool.*, constructed as in Co-Sight's actor, and their
schemas come from the actor's skill definitions. GAIA agents get these 15 tools in
addition to execute_code (Co-Sight's mark_step is not used: each plan item ends
with a step summary).
"""

from __future__ import annotations

import copy
import functools
import inspect
import json
import os
import queue
import re
import shutil
import threading
from functools import partial
from typing import Any, Callable, Optional

GAIA_TOOL_NAMES: tuple[str, ...] = (
    "search_wiki_history_url",
    "search_wiki",
    "search_google",
    "file_saver",
    "file_read",
    "file_str_replace",
    "file_find_in_content",
    "audio_recognition",
    "ask_question_about_image",
    "ask_question_about_video",
    "fetch_website_content",
    "ask_question_by_extract_document_content",
    "search_papers",
    "download_arxiv_papers",
    "download_file",
)

TOOL_CALL_TIMEOUT_SECONDS = 300


# ---------------------------------------------------------------------------
# Callables
# ---------------------------------------------------------------------------

def _with_timeout(name: str, fn: Callable) -> Callable:
    """Run a tool call in a daemon thread. A call that does not return within
    TOOL_CALL_TIMEOUT_SECONDS is abandoned and reported to the agent as an error."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        out: queue.Queue = queue.Queue(maxsize=1)

        def target():
            try:
                out.put(("ok", fn(*args, **kwargs)))
            except Exception as e:
                out.put(("err", e))

        t = threading.Thread(target=target, daemon=True)
        t.start()
        try:
            kind, value = out.get(timeout=TOOL_CALL_TIMEOUT_SECONDS)
        except queue.Empty:
            return (f"Error: tool '{name}' timed out after "
                    f"{TOOL_CALL_TIMEOUT_SECONDS}s and was abandoned. Try a "
                    f"different approach (another source, tool, or query).")
        if kind == "err":
            raise value
        return value

    return wrapped


def build_gaia_tool_callables(workspace_path: str) -> dict[str, Callable]:
    """{tool_name: callable} with every toolkit bound to `workspace_path`.
    Tool-side LLM calls use the same model configuration as the agents."""
    from cosight.tool.arxiv_toolkit import ArxivToolkit
    from cosight.tool.audio_toolkit import AudioTool
    from cosight.tool.document_processing_toolkit import DocumentProcessingToolkit
    from cosight.tool.file_download_toolkit import download_file
    from cosight.tool.file_toolkit import FileToolkit
    from cosight.tool.image_analysis_toolkit import VisionTool
    from cosight.tool.scrape_website_toolkit import fetch_website_content
    from cosight.tool.search_toolkit import SearchToolkit
    from cosight.tool.video_analysis_toolkit import VideoTool

    from framework_ports.common.model_config import resolved_model_config

    cfg = resolved_model_config()
    llm_cfg = {
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "temperature": cfg["temperature"],
        "api_key": cfg["api_key"],
    }

    def fetch_into_workspace(website_url):
        """fetch_website_content, with a saved full-content file moved into this
        agent's workspace (and the path in the message updated)."""
        result = fetch_website_content(website_url)
        try:
            match = re.search(r"Full content saved to (\S+)", str(result))
            if match:
                src = match.group(1)
                if os.path.isfile(src) and os.path.dirname(
                        os.path.abspath(src)) != os.path.abspath(workspace_path):
                    dst = os.path.join(workspace_path, os.path.basename(src))
                    shutil.move(src, dst)
                    result = str(result).replace(src, dst)
        except Exception:
            pass
        return result

    file_toolkit = FileToolkit(workspace_path=workspace_path)
    image_toolkit = VisionTool(llm_cfg, workspace_path=workspace_path)
    audio_toolkit = AudioTool(llm_cfg, workspace_path=workspace_path)
    video_toolkit = VideoTool(llm_cfg, workspace_path=workspace_path)
    doc_toolkit = DocumentProcessingToolkit(llm_cfg, cache_dir=workspace_path)
    search_toolkit = SearchToolkit(llm_cfg)
    arxiv_toolkit = ArxivToolkit(workspace_path=workspace_path)

    callables = {
        "search_wiki_history_url": search_toolkit.search_wiki_history_url,
        "search_wiki": search_toolkit.search_wiki,
        "search_google": search_toolkit.search_google,
        "file_saver": file_toolkit.write_to_file,
        "file_read": file_toolkit.file_read,
        "file_str_replace": file_toolkit.file_str_replace,
        "file_find_in_content": file_toolkit.file_find_in_content,
        "audio_recognition": audio_toolkit.speech_to_text,
        "ask_question_about_image": image_toolkit.ask_question_about_image,
        "ask_question_about_video": video_toolkit.ask_question_about_video,
        "fetch_website_content": fetch_into_workspace,
        "ask_question_by_extract_document_content": doc_toolkit.ask_question_about_document,
        "search_papers": arxiv_toolkit.search_papers,
        "download_arxiv_papers": arxiv_toolkit.download_papers,
        "download_file": partial(download_file, workspace_path=workspace_path),
    }
    return {name: _with_timeout(name, fn) for name, fn in callables.items()}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

def _localize(parameters: dict, lang: str = "en") -> dict:
    """Use the English description of every property and drop per-language keys."""
    params = copy.deepcopy(parameters or {"type": "object", "properties": {}})
    for prop in (params.get("properties") or {}).values():
        if lang in prop:
            prop["description"] = prop[lang]
        for key in ("zh", "en", "description_zh", "description_en"):
            if key in prop:
                if key == f"description_{lang}":
                    prop.setdefault("description", prop[key])
                del prop[key]
    return params


def gaia_tool_specs(lang: str = "en") -> dict[str, dict]:
    """{tool_name: {"description", "parameters"}} from the actor's skill
    definitions, indexed by skill name."""
    import cosight.agent.actor.instance.actor_agent_skill as skills_mod
    import cosight.agent.actor.instance.paper_releated_skill as paper_skills_mod

    specs: dict[str, dict] = {}
    for module in (skills_mod, paper_skills_mod):
        for attr in dir(module):
            if not attr.endswith("_skill"):
                continue
            fn = getattr(module, attr)
            if not callable(fn):
                continue
            try:
                if inspect.signature(fn).parameters:
                    continue
                skill = fn()
            except Exception:
                continue
            if not isinstance(skill, dict) or "skill_name" not in skill:
                continue
            name = skill["skill_name"]
            if name not in GAIA_TOOL_NAMES or name in specs:
                continue
            func = skill.get("function")
            parameters = getattr(func, "parameters", None)
            if parameters is None and isinstance(func, dict):
                parameters = func.get("parameters")
            specs[name] = {
                "description": (skill.get(f"description_{lang}")
                                or skill.get("description_en") or ""),
                "parameters": _localize(parameters or {}, lang),
            }
    missing = [n for n in GAIA_TOOL_NAMES if n not in specs]
    if missing:
        raise RuntimeError(f"No skill schema found for: {missing}")
    return specs


# ---------------------------------------------------------------------------
# Framework-native wrappers
# ---------------------------------------------------------------------------

_JSON_TO_PY = {"string": str, "integer": int, "number": float,
               "boolean": bool, "object": dict, "array": list}
_JSON_TO_SMOL = {"string": "string", "integer": "integer", "number": "number",
                 "boolean": "boolean", "object": "object", "array": "array",
                 "null": "null"}


def _stringify(result: Any) -> str:
    if isinstance(result, str):
        return result
    if result is None:
        return ""
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception:
        return str(result)


def make_langchain_tool_schemas() -> list:
    """The GAIA tools as LangChain StructuredTools. Only their schemas are bound
    to the model. The LangGraph backend executes calls itself, per agent."""
    from langchain_core.tools import StructuredTool
    from pydantic import Field, create_model

    specs = gaia_tool_specs()
    tools = []
    for name in GAIA_TOOL_NAMES:
        spec = specs[name]
        params = spec["parameters"]
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        fields: dict[str, tuple] = {}
        for arg, meta in props.items():
            py = _JSON_TO_PY.get(meta.get("type", "string"), str)
            if meta.get("type") == "array":
                # Keep the element type: array schemas without "items" are rejected
                # by some endpoints.
                item_type = ((meta.get("items") or {}).get("type")) or "string"
                py = list[_JSON_TO_PY.get(item_type, str)]  # type: ignore[valid-type]
            desc = meta.get("description", "")
            if arg in required:
                fields[arg] = (py, Field(..., description=desc))
            else:
                fields[arg] = (Optional[py], Field(default=None, description=desc))
        if not fields:
            raise RuntimeError(f"Tool {name} has no parameters")
        args_schema = create_model(f"{name}_Args", **fields)

        def _run(**kwargs):
            raise NotImplementedError

        tools.append(StructuredTool.from_function(
            func=_run, name=name, description=spec["description"],
            args_schema=args_schema,
        ))
    return tools


def make_smolagents_tools(workspace_path: str) -> list:
    """The GAIA tools as smolagents Tools bound to `workspace_path`."""
    from smolagents import Tool

    callables = build_gaia_tool_callables(workspace_path)
    specs = gaia_tool_specs()
    tools = []
    for name in GAIA_TOOL_NAMES:
        spec = specs[name]
        params = spec["parameters"]
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        inputs: dict[str, dict] = {}
        for arg, meta in props.items():
            entry = {
                "type": _JSON_TO_SMOL.get(meta.get("type", "string"), "string"),
                "description": meta.get("description", "") or arg,
            }
            if meta.get("type") == "array":
                entry["items"] = dict(meta.get("items") or {"type": "string"})
            if arg not in required:
                entry["nullable"] = True
            inputs[arg] = entry

        # smolagents requires forward()'s parameter names to match `inputs`, so
        # forward is generated with an explicit signature (optional args last).
        ordered = [a for a in props if a in required] + [a for a in props if a not in required]
        sig = ", ".join(a if a in required else f"{a}=None" for a in ordered)
        forward_src = (
            f"def forward(self, {sig}):\n"
            f"    _kw = {{{', '.join(f'{a!r}: {a}' for a in ordered)}}}\n"
            f"    return _stringify(_fn(**{{k: v for k, v in _kw.items() if v is not None}}))\n"
        ) if ordered else (
            "def forward(self):\n    return _stringify(_fn())\n"
        )
        ns: dict[str, Any] = {"_fn": callables[name], "_stringify": _stringify}
        exec(forward_src, ns)

        tool_cls = type(
            f"CoSight_{name}",
            (Tool,),
            {
                "name": name,
                "description": spec["description"] or name,
                "inputs": inputs,
                "output_type": "string",
                "forward": ns["forward"],
            },
        )
        tools.append(tool_cls())
    return tools
