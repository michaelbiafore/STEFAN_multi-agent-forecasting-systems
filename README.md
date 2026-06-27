# Multi-Agent Forecasting Systems

Workshop materials — Maven, with **Stefan Jansen** (author of *Machine Learning
for Trading*, 3rd ed). A working multi-agent forecasting system **and** the ten
notebooks that build it, piece by piece. You run it live, take a forecast apart,
change a component, and score whether the change helped.

This is the same system that runs nightly behind **ml4trading.io/agent-lab** —
you get the whole thing, not a slide reproduction.

This README is the **reference** for the package: what's in it, how to install
it, how to run both halves, and how the system is wired end to end. The
pre-workshop email gives the 15-minute version; this is everything.

---

## What's in the package

```
README.md            This file — the reference.
SETUP.md             Install, OS by OS (uv or Docker) + troubleshooting. Start there.
.env.example         Copy to .env and paste your API keys (see "API keys" below).

notebooks/           Ten notebooks — the mechanism, one moving part each,
  01_react_reasoning … 10_framework_comparison    sequenced to the five segments.
  utils/             Notebook-local copies of the agent pieces (providers, tools,
                     schemas) so each notebook reads on its own.
  forecast_traces/   Pinned runs the notebooks replay when RUN_LIVE = False.

src/aia_forecaster/  The system: question rewriter, research agents, supervisor,
                     aggregation, calibration, market connectors, dashboard, CLI,
                     daily runner. This is what `aia` runs.
config/profiles/     mock · workshop · local · openrouter · deepseek · production —
                     each a one-file preset of the same config object.
aia-config.yaml      The default config (every paper component is a knob).
scripts/             run_daily_forecasts.sh — the nightly cron entrypoint.
dist/                workshop-fixtures.zip — 5 markets + 150 real forecasts for
                     offline replay (unzip into var/).
var/                 Created on first run: the SQLite store (aia.db) + caches.

check_env.py         Prints which provider/model your .env will use.
selftest.py          `uv run python selftest.py` → SELF-TEST PASSED when ready.
```

---

## Install (the short path)

Full OS-by-OS steps (macOS / Linux / Windows-WSL) and a Docker alternative are in
**[`SETUP.md`](SETUP.md)** — do it **before the workshop** (~15 min). The short
path, from the unzipped folder:

```bash
uv sync --extra notebooks                 # one environment runs BOTH halves
unzip dist/workshop-fixtures.zip -d var/  # real traces for offline replay
uv run python selftest.py                 # expect: SELF-TEST PASSED
```

> ⚠️ Unzip into a **local** folder — **not** Dropbox / iCloud / OneDrive /
> Google Drive. Setup builds a `.venv/` (~750 MB) and `var/` fills with caches; a
> sync client will grind for hours trying to upload them. Both are git-ignored
> and regenerable.

`uv sync --extra notebooks` installs the **whole system** (the `aia` CLI and
dashboard are in the base package) **plus** Jupyter — one environment runs the
notebooks and the system.

---

## API keys — get these before Saturday

**You will run the system live.** Watching real agents search the live web and
reason over real sources is the point — far more than replaying a recording. Set
up two keys before the workshop:

| Key | Why | Cost | Get it |
|---|---|---|---|
| **OpenRouter** *(default)* | One key, every model — swap DeepSeek ↔ Claude ↔ GPT ↔ GLM with a one-line model change and watch the forecast move. | Pay-as-you-go; **~$5 of credit covers the whole day.** | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Tavily** | The agents' web search. | **Free tier, no credit card** — enough for the workshop. | [app.tavily.com](https://app.tavily.com) |

```bash
cp .env.example .env      # then edit .env:
```
```bash
LLM_PROVIDER=openrouter
LLM_API_KEY=sk-or-...                      # your OpenRouter key
LLM_MODEL=deepseek/deepseek-v4-flash       # cheap + fast; swap any slug from openrouter.ai/models
TAVILY_API_KEY=tvly-...                    # your Tavily key
```

Confirm what will run: `uv run python check_env.py`.

- **Prefer a different provider?** Set `LLM_PROVIDER=anthropic` / `openai` /
  `google` with that provider's key, or `ollama` for a local model. One `.env`
  drives both the notebooks and the system.
- **Mock is the fallback, not the goal.** With **no keys**, everything still runs
  deterministically offline (notebooks replay pinned traces; the dashboard
  replays the fixtures) — use it if a key or the Wi-Fi fails. But note: **without
  a `TAVILY_API_KEY`, web search silently falls back to a canned mock** — the
  agents return stock results, not real evidence. For a real run, set the Tavily key.

---

## Run the notebooks

```bash
uv run jupyter lab        # → http://localhost:8888 ; open any notebooks/0N_*.ipynb
```

The notebooks are meant to be **run**, not just read — open one and **Run All**.
Each has a config cell:

```python
RUN_LIVE = False    # replay a pinned trace: deterministic, no keys, no calls
```

Set `RUN_LIVE = True` (with your `.env` keys) to fetch a fresh question and run
the agent for real; the printed `Provider:` line echoes which model ran. The
notebooks build the system bottom-up: the ReAct loop (01) → tools and state
(02–03) → a single research agent (04) → aggregation and the multi-agent ensemble
(05–07) → the full pipeline (08) → evaluation and governance (09) → the same
pipeline in three agent frameworks (10).

---

## Run the system

The `aia` CLI is the productionized assembly of what the notebooks build. One
forecast runs this pipeline — independent agents gather evidence traceably, a
supervisor reconciles them, and the result is calibrated, with every step kept as
an audit artifact:

![The forecast pipeline](docs/figures/pipeline.png)

Three commands carry the whole arc:

```bash
# 1. The dashboard — explore forecasts and their full agent traces (no keys; fixtures)
uv run aia serve                              # → http://localhost:8501

# 2. A live multi-agent forecast (~2–3 min) — narrate the agent loop as it runs
uv run aia forecast --market KXFED-27APR-T3.75 \
    --override search.provider=tavily \
    --override agents.num_agents=3
#   → then open the dashboard and walk the trace it just wrote.

# 3. The nightly cycle — select markets → forecast → store (the production story)
uv run aia run-daily
```

Hero markets in the fixtures (clean, fast to narrate): `KXFED-27APR-T3.75`,
`KXFED-27JAN-T3.75`, `KXPCECORE-26APR-T0.3`, `KX10Y2Y-26DEC31-T1.00`,
`KXPAYROLLS-26SEP-T60000`. (Avoid `--limit 1` — it grabs whatever is first in the
DB.)

The full CLI:

| Command | What it does |
|---|---|
| `aia pull` | Fetch current questions + prices from the public market APIs into `var/aia.db`. |
| `aia forecast` | Run the pipeline on stored markets (`--market ID`, `--limit N`, `--profile`, `--override key=value`). |
| `aia track` | Score forecasts against resolved outcomes (Brier, calibration). |
| `aia serve` | The Streamlit dashboard. |
| `aia run-daily` | The full cycle: select → pull → forecast → emit to sinks. |
| `aia api` | The REST API over the same store. |
| `aia markets` | List markets available from the connectors. |

Every run is parameterized by a **profile** (`--profile workshop` is tuned for
laptop speed: 3 agents, short loops). Any single knob is overridable inline:
`--override agents.num_agents=5`, `--override supervisor.enabled=false`. For a
heavier live run that mirrors the nightly config, use `--profile deepseek`.

---

## Architecture & data flow

The pipeline is **fixed**; the backends are **swappable by config, never code**.
A question becomes a calibrated, scored probability with a full audit trail, and
every run is persisted so it can be re-read and scored later.

![Production architecture and data flow](docs/figures/production_arch.png)

**How a question flows through the system:**

1. **Get** — connectors (`aia pull`) read live questions and prices from four
   **public, read-only** market APIs: Manifold and Polymarket (no auth),
   Metaculus, and Kalshi. The system **only reads** — it never places a trade or
   a bet. (You can also stay on the shipped fixtures and run fully offline.)
2. **Store** — each pulled market is written to the `markets` table in
   `var/aia.db`; any price lands in `price_snapshots`.
3. **Forecast** — `aia forecast` rewrites the raw title into a binary,
   timestamped question, runs *N* independent ReAct agents (each searching the
   web and recording every query + source), aggregates them, lets a supervisor
   run clarifying searches and—only when confident—override, then Platt-calibrates
   the result.
4. **Persist (the audit trail is the product)** — every run writes a
   `forecast_runs` row with the **sanitized config snapshot** (which model, how
   many agents, which aggregation + calibration), the **per-agent traces**, and
   token counts; the probability lands in `forecasts`. That snapshot is what makes
   a run reproducible.
5. **Score + update** — after a market resolves, `aia track` writes `evaluations`
   (Brier, calibration). `aia run-daily` is the whole loop on a schedule; the
   dashboard and REST API are just **views over the store** (`docs/screenshots/`
   shows the dashboard surfaces).

**The three swap points you'll actually touch:**

| Swap point | Config field | Options |
|---|---|---|
| **LLM** | `llm.provider` (+ model) | `mock` · `ollama` (local) · `openrouter`/`openai` · `anthropic` · `google` |
| **Search** | `search.provider` | `none` (mock) · `tavily` · `exa` · `brave` |
| **Market source** | connector | manifold · polymarket · metaculus · kalshi |

The system forecasts **binary** questions (it records `p_yes` and scores with
Brier/Platt). A continuous target keeps this same shape but needs a different
aggregation + scoring layer — an extension, not what the repo does today.

---

## A note on the numbers

Every figure you see is **illustrative of the method**, not a claim the system is
good. Benchmark results — superforecaster parity, ForecastBench — are the AIA
Forecaster technical report's (Bridgewater, arXiv:2511.07678), not ours. The
skill is the protocol that makes a forecast scorable.

## Scope

This system **only reads** — it forecasts; it never trades. Turning a forecast
into a trading decision — execution, costs, risk, the full
research-to-production loop — is out of scope here.
