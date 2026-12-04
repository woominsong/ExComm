<h1 align="center">ExComm: Exploration-Stage Communication for<br>Error-Resilient Agentic Test-Time Scaling</h1>

<p align="center">
  <a href="https://neurips.cc/Conferences/2026"><img src="https://img.shields.io/badge/NeurIPS_2026-Oral-4b44ce.svg" alt="NeurIPS 2026 Oral"></a>
  <a href="https://arxiv.org/abs/2605.22102"><img src="https://img.shields.io/badge/arXiv-2605.22102-b31b1b.svg" alt="arXiv"></a>
  <a href="https://woominsong.github.io/excomm/"><img src="https://img.shields.io/badge/Project-Page-2ea44f.svg" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-blue.svg" alt="Apache 2.0 License"></a>
</p>

<p align="center">
  <a href="https://woominsong.github.io/">Woomin Song</a><sup>1</sup> ·
  <a href="https://beomjun02.github.io/">Beomjun Kim</a><sup>1</sup> ·
  <a href="https://choidae1.github.io/">Daewon Choi</a><sup>1</sup> ·
  <a href="https://www.linkedin.com/in/sai-murali/">Sai Muralidhar Jayanthi</a><sup>2</sup> ·
  <a href="https://www.linkedin.com/in/saket-dingliwal/">Saket Dingliwal</a><sup>3†</sup> ·
  <a href="https://alinlab.kaist.ac.kr/shin.html">Jinwoo Shin</a><sup>1</sup> ·
  <a href="https://www.isi.edu/people-galstyan/">Aram Galstyan</a><sup>2</sup><br>
  <sup>1</sup>KAIST &nbsp;&nbsp; <sup>2</sup>Amazon AGI &nbsp;&nbsp; <sup>3</sup>Together AI &nbsp;&nbsp; <sup>†</sup>Work done at Amazon
</p>

<p align="center">
  <b>NeurIPS 2026 · Oral Presentation</b><br>
  <a href="https://arxiv.org/pdf/2605.22102">Paper</a> ·
  <a href="https://woominsong.github.io/excomm/">Project Page</a> ·
  <a href="https://woominsong.github.io/assets/publications/2026_ExComm/ExComm_slides_NeurIPS2026.pdf">Slides</a> ·
  <a href="https://woominsong.github.io/assets/publications/2026_ExComm/ExComm_poster_NeurIPS2026.pdf">Poster</a>
</p>

<p align="center">
  <img src="assets/overview.png" width="92%" alt="Overview of ExComm: the agents' beliefs and plans are gathered at each exploration step, processed by the Online Belief Consistency Module and the Trajectory Diversification Module, and per-agent updates are sent back to the agents.">
</p>

This repository contains the code for the NeurIPS 2026 paper **ExComm: Exploration-Stage
Communication for Error-Resilient Agentic Test-Time Scaling**.

In parallel agentic test-time scaling, N agents solve a task independently and their answers are
aggregated. ExComm lets the agents communicate *during* exploration, so that an intermediate error
of one agent can be caught while it is still being explored. After every execution step, ExComm

- **keeps beliefs consistent** (Online Belief Consistency Module): conflicts between the agents'
  fact sheets are detected, a verifier agent resolves them with tools, and the verified values are
  sent only to the agents involved, as soft updates that are added next to the original beliefs.
- **diversifies trajectories** (Trajectory Diversification Module): the agents' remaining plans are
  analyzed jointly, and redundant plans are redirected toward different strategies.

The final answer is the majority vote over the agents' answers.

The agent framework is based on [Co-Sight](https://github.com/ZTE-AICloud/Co-Sight).
`framework_ports/` contains ExComm and the baselines on LangGraph and smolagents.

## Setup

```bash
pip install -r requirements.txt      # Python 3.11
cp .env_template .env                # then fill in the endpoint and API keys
```

The tools also use `ffmpeg` and `unzip` from the system.

**Model endpoint.** Agents call an OpenAI-compatible chat-completions endpoint configured by
`API_BASE_URL`, `API_KEY` and `MODEL_NAME` in `.env`. Use a [LiteLLM](https://docs.litellm.ai/)
proxy to serve hosted models, e.g.

```yaml
# litellm_config.yaml
model_list:
  - model_name: gemini-2.5-flash-lite
    litellm_params:
      model: gemini/gemini-2.5-flash-lite
      api_key: os.environ/GEMINI_API_KEY
```

```bash
litellm --config litellm_config.yaml --port 4000   # API_BASE_URL=http://localhost:4000/v1
```

Open-weight models (Qwen3.5-4B, Qwen3-235B-A22B-Instruct-2507) can be served by any
OpenAI-compatible server with tool calling (e.g. vLLM), directly or behind the same proxy.

**Web search (GAIA).** Set `SERPER_API_KEY` and `SCRAPINGDOG_API_KEY`.

**Data.** AIME 2024 and AIME 2025 are loaded from the Hugging Face Hub
(`HuggingFaceH4/aime_2024`, `opencompass/AIME2025`). For GAIA, download the gated
[GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA) so that
`data/GAIA/2023/validation/metadata.jsonl` exists. Alternatively, set `GAIA_DIR` to its
location. The evaluated GAIA tasks are the first 50 validation tasks of each level
(all 27 for Level 3), listed in `benchmarks/gaia_task_ids.json`.

## Running

```bash
python run.py --method excomm --benchmark aime2024
python run.py --method excomm --benchmark gaia --level 1
python evaluate.py outputs/<run>
```

| `--method` | Method | Default N |
|---|---|---|
| `base` | Base agent | 1 |
| `self_refine` | Sequential revision (SR), Independent + SR with `--num-agents 4` | 1 |
| `independent` | Independent scaling | 4 |
| `tree_search` | Tree search (PRM-guided selection and branch cloning) | 4 |
| `mad` | Multi-agent debate | 4 |
| `moa` | Mixture-of-agents | 4 |
| `excomm` | ExComm | 4 |

Each task is solved in `outputs/<run>/<task_id>/`. That directory holds each agent's
workspace, the execution log and `result.json` with the agents' answers.

Interrupted runs are continued with `--resume --output-dir outputs/<run>`. This re-runs tasks
without a complete result, including tasks in which an agent stopped on an API error.

`evaluate.py` reports the majority-vote accuracy over all tasks of the benchmark, counting tasks
without a complete result as wrong. It also reports pass@1 and pass@k.

Other options: `--n-concurrent` (tasks in parallel, default 4), `--num-agents`,
`--model` (overrides `MODEL_NAME`), `--max-samples` and `--task-ids`. With
`--no-plan-dependencies`, the planner writes the plan as an ordered list of steps that run one
after another. We use it for the Qwen models.

ExComm ablations: `--no-diversify` (disable trajectory diversification), `--hard-update`
(overwrite conflicting facts with the verified value) and
`--no-verifier` (share the conflicting values between agents without verification).

Framework ports and analysis scripts are documented in `framework_ports/README.md` and
`analysis/README.md`.

## Repository layout

```
run.py, evaluate.py              entry points
excomm/executor.py               multi-agent executor (ExComm, Independent, MAD, MoA)
excomm/consistency.py            conflict detection
baselines/                       Self-Refine and Tree Search
benchmarks/                      task loaders, prompts and scorers
cosight/                         single-agent framework (planner, actors, tools)
framework_ports/                 ExComm and baselines on LangGraph and smolagents
analysis/                        error-recovery and diversity analyses
assets/                          figures
```

## Citation

```bibtex
@inproceedings{song2026excomm,
  title     = {ExComm: Exploration-Stage Communication for Error-Resilient Agentic Test-Time Scaling},
  author    = {Song, Woomin and Kim, Beomjun and Choi, Daewon and Jayanthi, Sai Muralidhar and Dingliwal, Saket and Shin, Jinwoo and Galstyan, Aram},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
