# Forecasting Agents — Workshop Notebooks

Lab notebooks for **Building Multi-Agent Forecasting Systems** (Maven, with
Stefan Jansen). These ten notebooks are the mechanism behind the live
`aia-forecaster` system you run during the workshop: each isolates one moving
part — the reasoning loop, tool contracts, agent state, aggregation math, the
supervisor, scoring and calibration — so you can read the part in code before
you change it in the running system.

They are sequenced to the five workshop segments. Keep the relevant notebook
open while we work that segment; we walk the mechanism in the notebook and
exercise it in the system.

> Built for the workshop. The notebooks run **out of the box in mock mode**
> (deterministic, no API keys, no network) by replaying pinned traces, so every
> cell reproduces exactly what you see live. Add one provider key to run them
> against a real model.

## Notebook → segment map

| Segment | Notebooks | What the code shows |
|---|---|---|
| **1 · Foundations and first run** | `01_react_reasoning` | The provider abstraction and the reason→act→observe loop |
| **2 · The single research agent** | `02_tool_contracts`, `03_state_and_memory`, `04_research_agent` | Typed tool schemas + provenance; explicit state, quality gates, replay; the complete `ResearchAgent` |
| **3 · From one agent to many** | `05_aggregation_math`, `06_multi_agent_research`, `07_adversarial_debate` | Neyman/log-odds extremization and √3; parallel fan-out and natural diversity; debate as the tested alternative |
| **4 · Scoring and calibration** | `08_forecasting_pipeline`, `09_evaluation_and_governance` | The full agent→aggregate→supervise pipeline; Brier/log/ECE, reliability curves, ablations, and the governance controls |
| **5 · Production and where it generalizes** | `10_framework_comparison` | The same pipeline expressed natively, in CrewAI, and in LangGraph — and the notebook→service migration |

## Running the notebooks

These are meant to be **run**, not just read. Every notebook executes in **mock
mode** — deterministic, no API keys, no network — so you can open it and step
through every cell, watching each piece work. They also ship with their outputs,
so you can read ahead or check your run against the expected result.

```bash
# From the repo root — one environment for the system and the notebooks:
uv sync --extra notebooks
uv run jupyter lab                     # open any notebooks/0N_*.ipynb and Run All

# Notebooks-only alternative (plain pip, in this folder):
#   pip install -r requirements.txt && jupyter lab

# Mock mode is the default — deterministic, no API keys, no network.
# To run live, put ONE provider key + model in the repo-root .env (the SAME file
# the `aia` system uses — the notebooks auto-load it):
#   OPENAI_API_KEY=...                             your OpenRouter / DeepSeek / OpenAI key
#   OPENAI_BASE_URL=https://openrouter.ai/api/v1   or https://api.deepseek.com, or OpenAI
#   OPENAI_MODEL=deepseek/deepseek-chat-v3.1       the model (any slug, e.g. z-ai/glm-4.6)
#   TAVILY_API_KEY=...                             web search for the research agent
# Then set RUN_LIVE = True in the notebook's config cell and Run All.
```

The shared support code the notebooks import lives in `utils/` (the `agent_*`
modules plus `reproducibility`); `forecast_traces/` holds the pinned runs that
make mock mode exact. Provider auto-detect picks the first key it finds; with
none set, every notebook falls back to mock.

## A note on the numbers

Every performance figure in these notebooks is **illustrative of the method**,
not a claim that this system is good. Where a result is quoted as a benchmark —
superforecaster parity, ForecastBench scores — it is attributed to the AIA
Forecaster technical report (Bridgewater, arXiv:2511.07678), not to your run.
The skill being taught is the protocol that makes a forecast *scorable*, not any
single score.
