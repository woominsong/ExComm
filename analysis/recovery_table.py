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

"""Error recovery rates, averaged over critic models.

Takes the analysis/error_recovery.py outputs of every (run, critic) pair. The recovery rate of a run
under one critic is the number of recovered errors divided by the number of errors, over all tasks
and agents. Rates are averaged over critics per benchmark, and Avg is the mean over the benchmarks of a
row. Rows are (backbone model, method with its ExComm flags, N), with one run per row, benchmark and critic.

Usage:
    python -m analysis.recovery_table results/error_recovery/*.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import BENCHMARKS, benchmark_label, method_label  # noqa: E402


def compute_ratio(result):
    """Recovered / total errors of one critic output (None if there are no errors)."""
    errors = [err for task in result.get("tasks", []) for expert in task.get("experts", [])
              for err in expert.get("errors", [])]
    if not errors:
        return None
    return sum(1 for err in errors if err.get("recovered_step") is not None) / len(errors)


def recovery_table(paths):
    """{(model, method, N): {benchmark: {critic: rate}}}."""
    table = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)
        cfg = result["run_config"]
        ratio = compute_ratio(result)
        if ratio is None:
            continue
        row = (cfg.get("model"), method_label(cfg), cfg.get("num_agents"))
        cell = table.setdefault(row, {}).setdefault(benchmark_label(cfg), {})
        if result["critic_model"] in cell:
            raise ValueError(f"Two runs for {row} / {benchmark_label(cfg)} / critic {result['critic_model']}: "
                             f"pass one run per benchmark and critic")
        cell[result["critic_model"]] = ratio
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("error_recovery_files", nargs="+", help="analysis/error_recovery.py outputs")
    parser.add_argument("--per-critic", action="store_true", help="Also print the rate of every critic")
    args = parser.parse_args()

    table = recovery_table(args.error_recovery_files)
    benchmarks = [b for b in BENCHMARKS if any(b in cells for cells in table.values())]
    print(f"{'Model':<28}{'Method':<40}{'N':>3}" + "".join(f"{b:>10}" for b in benchmarks) + f"{'Avg':>8}")
    for (model, method, n), cells in sorted(table.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        means = {b: 100 * sum(c.values()) / len(c) for b, c in cells.items()}
        avg = sum(means.values()) / len(means)
        print(f"{str(model):<28}{method:<40}{str(n):>3}"
              + "".join(f"{means[b]:>10.1f}" if b in means else f"{'-':>10}" for b in benchmarks)
              + f"{avg:>8.1f}")
        if args.per_critic:
            for critic in sorted({c for cell in cells.values() for c in cell}):
                print(f"{'':<28}{'  critic ' + critic:<40}{'':>3}"
                      + "".join(f"{100 * cells[b][critic]:>10.1f}" if critic in cells.get(b, {}) else f"{'-':>10}"
                                for b in benchmarks))


if __name__ == "__main__":
    main()
