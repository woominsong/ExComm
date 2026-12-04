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

"""Framework-independent view of one agent's state: belief document B, plan P
and trajectory. Each backend keeps its native per-agent objects as the source
of truth and syncs them to this view between rounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SolverState:
    agent_id: int
    beliefs: str = ""                          # B: compact belief document
    plan: list[str] = field(default_factory=list)  # P: executed + remaining plan items
    plan_cursor: int = 0                       # index of the first item not yet executed
    observations: list[str] = field(default_factory=list)  # one summary per executed item
    finished: bool = False
    answer: Optional[str] = None               # set by finalize
    analysis: Optional[str] = None             # set by finalize
    step_count: int = 0                        # native action steps taken (smolagents)

    def plan_text(self) -> str:
        """Plan items with their status (never includes B)."""
        lines = []
        for i, step in enumerate(self.plan):
            status = "done" if i < self.plan_cursor else "todo"
            lines.append(f"{i + 1}. [{status}] {step}")
        return "\n".join(lines) if lines else "(empty plan)"
