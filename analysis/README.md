# Analysis

Scripts for the critic-based error analyses and the trajectory diversity analyses. They read run
directories produced by `run.py` and are run from the repository root as
`python -m analysis.<script>`.

Extra dependencies:

```bash
pip install nltk tqdm sentence-transformers
python -c "import nltk; nltk.download('punkt_tab')"
```

`nltk` is needed for Self-BLEU, `sentence-transformers` (with `torch`) for the embedding
diversity (a GPU is used if available), `tqdm` for the error type classifier.

## LLM critics

The error analyses use LLM critics behind an OpenAI-compatible endpoint, configured by
`CRITIC_API_BASE_URL` / `CRITIC_API_KEY` (falling back to `API_BASE_URL` / `API_KEY`, also read from
`.env`) or `--base-url` / `--api-key`. The critic model is set with `--critic-model`. The table
scripts average over all critic models whose outputs they are given.

`analysis.error_recovery` gives the critic the reference answer (`ground_truth` of `result.json`)
and, when available, a reference solution: the refined AIME 2024 solutions in
`data/aime2024_solutions.json` (produced by `analysis.refine_aime_solutions`) or the annotator steps
of GAIA (read from the GAIA metadata under `$GAIA_DIR`, as in `benchmarks/tasks.py`).

In the commands below, `RUNS_<method>` stands for run directories of a method and `CRITICS` for a
list of critic model names.

## Error types

Critic errors of Independent runs (N=4) are classified by whether the other agents hold a
conflicting belief at the step of the error. The results are averaged over the critics.

```bash
for c in $CRITICS; do
  for r in $RUNS_independent; do
    python -m analysis.error_recovery $r --critic-model $c --output results/error_recovery/$c/$(basename $r).json
  done
  python -m analysis.conflict_detectability \
      $(for r in $RUNS_independent; do echo results/error_recovery/$c/$(basename $r).json; done) \
      --critic-model $c --truncate-at-step --output results/detectability/$c.json
done
python -m analysis.detectability_table results/detectability/*.json
```

## Error recovery rates

Runs of `independent`, `self_refine --num-agents 4` (Independent + SR), `tree_search` and `excomm`
each analyzed by every critic:

```bash
for c in $CRITICS; do
  for r in $RUNS_self_refine $RUNS_tree_search $RUNS_excomm; do
    python -m analysis.error_recovery $r --critic-model $c --output results/error_recovery/$c/$(basename $r).json
  done
done
python -m analysis.recovery_table results/error_recovery/*/*.json
```

The Independent outputs are the ones of the error type analysis. The recovery rate is the fraction
of critic-identified errors with a recovered step. Rows are grouped by backbone model.
`--per-critic` prints the rate of every critic.

## Self-BLEU diversity

Diversity among the agents of a run is 100 - Self-BLEU-4 of their plan documents, at trajectory
and step level. `--seed` labels repeated runs of the same configuration:

```bash
for k in 1 2 3; do
  python -m analysis.diversity $RUNS_mad_seed$k $RUNS_moa_seed$k $RUNS_excomm_seed$k --seed $k \
      --output-dir results/diversity_self_bleu
done
python -m analysis.diversity_table results/diversity_self_bleu/*.json
```

## Embedding diversity

Mean pairwise cosine distance of the agents' plan embeddings (x100), with standard errors over
repeated runs:

```bash
for m in all-mpnet-base-v2 BAAI/bge-large-en-v1.5; do
  for k in 1 2 3; do
    python -m analysis.diversity $RUNS_mad_seed$k $RUNS_moa_seed$k $RUNS_excomm_seed$k --seed $k \
        --metric embedding --embedding-model $m --output-dir results/diversity_$(basename $m)
  done
  python -m analysis.diversity_table results/diversity_$(basename $m)/*.json
done
```
