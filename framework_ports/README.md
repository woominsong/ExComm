# Framework ports (LangGraph and smolagents)

ExComm and the baselines re-implemented on [LangGraph](https://github.com/langchain-ai/langgraph)
and [smolagents](https://github.com/huggingface/smolagents). Both backends share the
same driver, prompts and coordination modules in `common/`, and differ only in how an agent is
executed.

## Setup

The frameworks need their own virtual environment, separate from the main repository's:

```bash
python3.11 -m venv .venv-fp
.venv-fp/bin/pip install -r framework_ports/requirements.txt
```

Model and endpoint are read from `.env` as in the main repository (`API_BASE_URL` must include
the `/v1` suffix). GAIA uses the Co-Sight tools of the main repository with the same
search keys. Generated code is executed with the `python` found on `PATH`.

## Running

Run from the repository root:

```bash
.venv-fp/bin/python framework_ports/run.py --backend <langgraph|smolagents> --method <method> --benchmark <bench>
```

with `<bench>` one of `aime2024`, `aime2025`, `gaia --level {1,2,3}`, and

| `--method` | Method | Default N |
|---|---|---|
| `base` | Base agent | 1 |
| `self_refine` | Sequential revision (SR), Independent + SR with `--num-agents 4` | 1 |
| `independent` | Independent scaling | 4 |
| `tree_search` | Tree search (PRM-guided selection and branch cloning) | 4 |
| `excomm` | ExComm | 4 |

Output directories have the layout of the main `run.py` and are scored with `evaluate.py`.
`--resume --output-dir <run>` re-runs tasks without a complete result. Other options:
`--model`, `--n-concurrent` (default 4), `--max-samples`, `--task-ids`.
