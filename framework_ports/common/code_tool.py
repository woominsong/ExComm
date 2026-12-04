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

"""Code-execution tool (Co-Sight's subprocess sandbox) and per-agent workspaces."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable, Optional

EXECUTE_CODE_DESCRIPTION = (
    "Execute a Python code snippet and return its output. Use print(...) to "
    "surface any values you need to see. The snippet runs in a fresh "
    "subprocess each call (no state is carried over between calls)."
)


def agent_workspace(task_workspace: Optional[str], agent_id: int) -> Optional[str]:
    """<task_workspace>/agent_<i>/ (created if missing)."""
    if task_workspace is None:
        return None
    path = Path(task_workspace) / f"agent_{agent_id}"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def clone_workspace_files(src: Optional[str], dst: Optional[str]) -> None:
    """Replace the dst workspace with a copy of src (without logs/)."""
    if not src or not dst or src == dst or not os.path.isdir(src):
        return
    try:
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        dst_logs = os.path.join(dst, "logs")
        if os.path.exists(dst_logs):
            shutil.rmtree(dst_logs)
    except Exception as e:
        print(f"[clone_workspace_files] copy failed: {e}")


def make_execute_code(workspace_path: Optional[str] = None) -> Callable[[str], str]:
    """`execute_code(code) -> str` running in the given workspace."""
    from cosight.tool.code_toolkit import CodeToolkit

    toolkit = CodeToolkit(verbose=False, workspace_path=workspace_path)

    def execute_code(code: str) -> str:
        try:
            return toolkit.execute_code(code)
        except Exception as e:
            return f"Code execution failed: {e}"

    execute_code.__doc__ = EXECUTE_CODE_DESCRIPTION
    return execute_code
