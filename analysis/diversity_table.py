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

"""Diversity per method and benchmark, averaged over runs (seeds).

Takes the analysis/diversity.py outputs of one metric. The score of every run is rounded to two
decimals. Per benchmark, scores are averaged over runs, and Avg is the mean over benchmarks. For
the AIME and GAIA columns, the runs of the benchmarks of a group are paired by seed (the --seed
given to analysis/diversity.py, and runs without a seed are ordered by run directory name): the group
score is the mean over seeds of the per-seed mean over benchmarks, and the error is its standard
error over seeds.

Usage:
    python -m analysis.diversity_table results/diversity_self_bleu/*.json
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import BENCHMARK_GROUPS, BENCHMARKS, method_label  # noqa: E402


def load_scores(paths, level):
    """{method: {benchmark: [score of each run, ordered by seed, then run directory]}}."""
    runs = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)
        score = result[level]["diversity"]
        if score is None:
            continue
        method = method_label(result["run_config"])
        runs.setdefault(method, {}).setdefault(result["benchmark"], []).append(
            ((result.get("seed") is None, result.get("seed") or 0, result["run_dir"]), round(score, 2)))
    return {m: {b: [s for _, s in sorted(v)] for b, v in bms.items()} for m, bms in runs.items()}


def group_score(scores, benchmarks):
    """(mean, standard error over seeds) of a benchmark group. SE is None without >= 2 paired seeds."""
    if not all(b in scores for b in benchmarks):
        return None, None
    num_seeds = {len(scores[b]) for b in benchmarks}
    if len(num_seeds) != 1:
        return statistics.mean(statistics.mean(scores[b]) for b in benchmarks), None
    k = num_seeds.pop()
    per_seed = [statistics.mean(scores[b][i] for b in benchmarks) for i in range(k)]
    se = statistics.stdev(per_seed) / math.sqrt(k) if k >= 2 else None
    return statistics.mean(per_seed), se


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("diversity_files", nargs="+", help="analysis/diversity.py outputs of one metric")
    args = parser.parse_args()

    for level in ("trajectory", "step"):
        scores = load_scores(args.diversity_files, level)
        benchmarks = [b for b in BENCHMARKS if any(b in s for s in scores.values())]
        print(f"\n{level.capitalize()}-level diversity")
        print(f"{'Method':<40}" + "".join(f"{b:>10}" for b in benchmarks) + f"{'Avg':>8}"
              + "".join(f"{g:>16}" for g in BENCHMARK_GROUPS))
        for method in sorted(scores):
            s = scores[method]
            means = {b: statistics.mean(s[b]) for b in benchmarks if b in s}
            line = f"{method:<40}" + "".join(f"{means[b]:>10.1f}" if b in means else f"{'-':>10}" for b in benchmarks)
            line += f"{statistics.mean(means.values()):>8.1f}"
            for group in BENCHMARK_GROUPS.values():
                mean, se = group_score(s, group)
                cell = "-" if mean is None else f"{mean:.1f}" + ("" if se is None else f"±{se:.2f}")
                line += f"{cell:>16}"
            print(line + f"   ({max(len(v) for v in s.values())} run(s) per benchmark)")


if __name__ == "__main__":
    main()
