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

"""Error types, averaged over critic models.

Takes one analysis/conflict_detectability.py output per critic. For each critic, the category rates
of every benchmark (category 5 excluded) are averaged over the benchmarks of a group (AIME, GAIA),
and the group rates are then averaged over critics. Conflicting = categories 1 + 2, Common = 3,
Neutral = 4.

Usage:
    python -m analysis.detectability_table <critic_1>.json <critic_2>.json <critic_3>.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import BENCHMARK_GROUPS, BENCHMARKS  # noqa: E402

ROWS = (("Common", (3,)), ("Neutral", (4,)), ("Conflicting (Detectable)", (1, 2)))


def benchmark_rates(per_benchmark):
    """{benchmark: {category: rate in %}} from per-benchmark category counts."""
    rates = {}
    for bm, s in per_benchmark.items():
        if s["valid_errors"] > 0:
            rates[bm] = {c: 100 * s[f"category_{c}_count"] / s["valid_errors"] for c in (1, 2, 3, 4)}
    return rates


def mean(values):
    return sum(values) / len(values) if values else None


def detectability_table(paths):
    """{column: {row: mean over critics}} for the benchmark groups and the individual benchmarks."""
    per_critic = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            per_critic.append(benchmark_rates(json.load(f)["per_benchmark"]))

    columns = {g: bms for g, bms in BENCHMARK_GROUPS.items()}
    columns.update({bm: (bm,) for bm in BENCHMARKS})
    table = {}
    for col, bms in columns.items():
        values = {}
        for row, cats in ROWS:
            critic_values = [mean([sum(rates[bm][c] for c in cats) for bm in bms if bm in rates])
                             for rates in per_critic]
            values[row] = mean([v for v in critic_values if v is not None])
        table[col] = values
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("detectability_files", nargs="+", help="One analysis/conflict_detectability.py output per critic")
    args = parser.parse_args()

    table = detectability_table(args.detectability_files)
    cols = [c for c in list(BENCHMARK_GROUPS) + list(BENCHMARKS) if table[c][ROWS[0][0]] is not None]
    print(f"Error types, averaged over {len(args.detectability_files)} critic(s)")
    print(f"{'Error Type':<26}" + "".join(f"{c:>10}" for c in cols))
    for row, _ in ROWS:
        print(f"{row:<26}" + "".join(f"{table[c][row]:>9.1f}%" for c in cols))


if __name__ == "__main__":
    main()
