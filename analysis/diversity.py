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

"""Trajectory diversity of the agents of a run.

The text of an agent is its plan document (subgoals with execution notes, see
analysis/trajectories.py). Two granularities:
  trajectory  the final plan of each agent, compared across agents once per task.
  step        the plans of the agents after the same step, compared at every step and averaged
              over steps (agents that finished early keep their final plan).
Two metrics:
  self_bleu   100 - Self-BLEU-4: every text is scored by BLEU-4 (NLTK word tokens, lowercased,
              smoothing method1) against the other agents' texts, and the scores are averaged.
  embedding   100 x mean pairwise cosine distance of sentence embeddings (texts longer than 300
              tokens are split into chunks of 300 tokens with an overlap of 50, and their chunk
              embeddings are mean-pooled).
Scores are averaged over tasks (Self-BLEU task scores are rounded to 4 decimals first).

Usage:
    python -m analysis.diversity outputs/<run> [...] --seed 1 --output-dir results/diversity_self_bleu
    python -m analysis.diversity outputs/<run> [...] --seed 1 --metric embedding \\
        --embedding-model all-mpnet-base-v2 --output-dir results/diversity_mpnet
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.common import benchmark_label, find_task_dirs, load_execution_log, load_run_config  # noqa: E402
from analysis.trajectories import load_per_step_plans, load_trajectories  # noqa: E402

BLEU_N = 4


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_self_bleu(sentences, n=BLEU_N):
    """Mean BLEU-n of every sentence against the others (0-1, lower = more diverse)."""
    from nltk.tokenize import word_tokenize
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    if len(sentences) < 2:
        return 0.0
    tokenized = [word_tokenize(s.lower()) for s in sentences]
    smoothing = SmoothingFunction().method1
    weights = tuple(1 / n for _ in range(n))
    scores = []
    for i, hyp in enumerate(tokenized):
        refs = [t for j, t in enumerate(tokenized) if j != i]
        scores.append(sentence_bleu(refs, hyp, weights=weights, smoothing_function=smoothing))
    return sum(scores) / len(scores)


def self_bleu_diversity(sentences, n=BLEU_N):
    """100 - Self-BLEU-n (higher = more diverse)."""
    if len(sentences) < 2:
        return 100.0
    return 100.0 - compute_self_bleu(sentences, n=n) * 100.0


def _chunk_text(text, tokenizer, max_tokens=300, overlap=50):
    """Overlapping chunks of at most max_tokens tokens."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [text]
    stride = max_tokens - overlap
    chunks = []
    for start in range(0, len(token_ids), stride):
        chunk_ids = token_ids[start:start + max_tokens]
        if len(chunk_ids) < 10:  # skip tiny trailing chunks
            break
        chunks.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
    return chunks if chunks else [text]


def encode_texts(texts, model, max_tokens=300, overlap=50, batch_size=32):
    """(N, D) L2-normalized embeddings. The chunk embeddings of a text are mean-pooled."""
    import numpy as np

    all_chunks, ranges = [], []
    for text in texts:
        chunks = _chunk_text(text, model.tokenizer, max_tokens, overlap)
        start = len(all_chunks)
        all_chunks.extend(chunks)
        ranges.append((start, len(all_chunks)))

    chunk_embeddings = model.encode(all_chunks, batch_size=batch_size, show_progress_bar=False,
                                    normalize_embeddings=False)
    result = np.zeros((len(texts), chunk_embeddings.shape[1]), dtype=np.float32)
    for i, (start, end) in enumerate(ranges):
        result[i] = chunk_embeddings[start:end].mean(axis=0)
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return result / norms


def mean_pairwise_cosine_distance(embeddings):
    """Mean pairwise cosine distance of L2-normalized embeddings (0-1)."""
    import numpy as np

    n = embeddings.shape[0]
    if n < 2:
        return 0.0
    sims = (embeddings @ embeddings.T)[np.triu_indices(n, k=1)]
    return float(1.0 - sims.mean())


def load_embedding_model(name):
    from sentence_transformers import SentenceTransformer

    try:
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    return SentenceTransformer(name, device=device)


# ---------------------------------------------------------------------------
# Per-task scores
# ---------------------------------------------------------------------------

def _self_bleu_task(args):
    task_id, task_dir, step_level = args
    log = load_execution_log(task_dir)
    if log is None:
        return None
    if step_level:
        step_scores = []
        for step_texts in load_per_step_plans(log):
            texts = [t for t in step_texts if t.strip()]
            if len(texts) >= 2:
                step_scores.append(self_bleu_diversity(texts))
        if not step_scores:
            return None
        return {"task_id": task_id, "score": round(sum(step_scores) / len(step_scores), 4),
                "num_steps": len(step_scores)}
    texts = [t for t in load_trajectories(log) if t.strip()]
    if len(texts) < 2:
        return None
    return {"task_id": task_id, "score": round(self_bleu_diversity(texts), 4), "num_agents": len(texts)}


def self_bleu_scores(task_dirs, step_level, workers=0):
    args = [(tid, tdir, step_level) for tid, tdir in task_dirs]
    if workers == 1:
        results = [_self_bleu_task(a) for a in args]
    else:
        n = workers if workers > 0 else min(os.cpu_count() or 4, max(1, len(args)))
        with ProcessPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(_self_bleu_task, args))
    return [r for r in results if r is not None]


def embedding_scores(task_dirs, step_level, model):
    if not step_level:
        # All final plans of the run are encoded in one call
        task_texts = []
        for task_id, task_dir in task_dirs:
            log = load_execution_log(task_dir)
            if log is None:
                continue
            texts = [t for t in load_trajectories(log) if t.strip()]
            if len(texts) >= 2:
                task_texts.append((task_id, texts))
        if not task_texts:
            return []
        flat = [t for _, texts in task_texts for t in texts]
        embeddings = encode_texts(flat, model)
        results, start = [], 0
        for task_id, texts in task_texts:
            dist = mean_pairwise_cosine_distance(embeddings[start:start + len(texts)])
            start += len(texts)
            results.append({"task_id": task_id, "score": dist * 100.0, "num_agents": len(texts)})
        return results

    results = []
    for task_id, task_dir in task_dirs:
        log = load_execution_log(task_dir)
        if log is None:
            continue
        per_step = load_per_step_plans(log)
        if not per_step:
            continue
        flat, ranges = [], []
        for step_texts in per_step:
            texts = [t for t in step_texts if t.strip()]
            ranges.append((len(flat), len(flat) + len(texts)))
            flat.extend(texts)
        if not flat:
            continue
        embeddings = encode_texts(flat, model)
        step_scores = [mean_pairwise_cosine_distance(embeddings[s:e]) * 100.0 for s, e in ranges if e - s >= 2]
        if step_scores:
            results.append({"task_id": task_id, "score": sum(step_scores) / len(step_scores),
                            "num_steps": len(step_scores)})
    return results


def evaluate_run(run_dir, metric="self_bleu", model=None, workers=0):
    run_dir = os.path.abspath(run_dir)
    run_config = load_run_config(run_dir)
    task_dirs = find_task_dirs(run_dir)
    result = {"run_dir": run_dir, "run_config": run_config, "benchmark": benchmark_label(run_config),
              "metric": metric}
    for level, step_level in (("trajectory", False), ("step", True)):
        if metric == "self_bleu":
            tasks = self_bleu_scores(task_dirs, step_level, workers)
        else:
            tasks = embedding_scores(task_dirs, step_level, model)
        scores = [t["score"] for t in tasks]
        result[level] = {
            "diversity": round(sum(scores) / len(scores), 4) if scores else None,
            "num_tasks": len(tasks),
            "tasks": [{**t, "score": round(t["score"], 4)} for t in tasks],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--output-dir", required=True, help="One <run name>.json per run is written here")
    parser.add_argument("--metric", choices=("self_bleu", "embedding"), default="self_bleu")
    parser.add_argument("--embedding-model", default="all-mpnet-base-v2",
                        help="sentence-transformers model for --metric embedding")
    parser.add_argument("--workers", type=int, default=0, help="Processes for Self-BLEU (0 = all CPUs)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed index of these runs. analysis/diversity_table.py pairs runs across benchmarks by seed")
    args = parser.parse_args()

    model = load_embedding_model(args.embedding_model) if args.metric == "embedding" else None
    os.makedirs(args.output_dir, exist_ok=True)
    for run_dir in args.run_dirs:
        result = evaluate_run(run_dir, args.metric, model, args.workers)
        result["seed"] = args.seed
        if args.metric == "embedding":
            result["embedding_model"] = args.embedding_model
        out = os.path.join(args.output_dir, f"{Path(run_dir).resolve().name}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"{Path(run_dir).name}: trajectory {result['trajectory']['diversity']} | "
              f"step {result['step']['diversity']} -> {out}")


if __name__ == "__main__":
    main()
