# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Workshop materials for *Building Multi-Agent Forecasting Systems* (Maven, with Stefan Jansen). Two halves share **one environment**:

- **`src/aia_forecaster/`** — the productionized system (`aia` CLI + Streamlit dashboard + REST API). An operational replication of the Bridgewater AIA Forecaster (arXiv:2511.07678): agentic web search, supervisor reconciliation, ensemble aggregation, Platt calibration. It **only reads** prediction markets — it forecasts, never trades.
- **`notebooks/`** — ten lab notebooks (`01_react_reasoning` … `10_framework_comparison`) that build the mechanism one piece at a time. They use their own self-contained copies of the agent code under `notebooks/utils/` (the `agent_*` modules), **not** `src/`. Treat the two trees as parallel implementations — changing one does not change the other.

## Commands

```bash
# Setup (installs system + Jupyter into one venv, then loads offline fixtures)
uv sync --extra notebooks
unzip dist/workshop-fixtures.zip -d var/   # creates var/aia.db with 5 markets + 150 forecasts
uv run python selftest.py                  # end-to-end smoke test → "SELF-TEST PASSED"

# Tests / lint / types (dev extra)
uv sync --extra dev --frozen
uv run pytest -q                           # full suite (CI runs this)
uv run pytest tests/test_neyman.py -q      # single file
uv run pytest tests/test_neyman.py::test_name -q   # single test
uv run ruff check src tests                # lint (CI gate)
uv run ruff check --fix src tests          # autofix
uv run mypy src                            # type-check (strict: disallow_untyped_defs)

# Run the system
uv run aia serve                           # dashboard at http://localhost:8501 (no keys; replays fixtures)
uv run aia forecast --profile development --market KXFED-27JAN-T3.75   # mock forecast, deterministic
uv run aia forecast --market KXFED-27APR-T3.75 --override search.provider=tavily   # live
uv run python check_env.py                 # print which provider/model the .env resolves to

# Notebooks
uv run jupyter lab                         # set RUN_LIVE in the config cell; False replays forecast_traces/
```

CI (`.github/workflows/ci.yml`) gates on `ruff check` then `pytest -q` (Python 3.13, `uv sync --extra dev --frozen`). No git remote is configured in this checkout.

> Hero fixture markets (present in `var/aia.db` after unzip): `KXFED-27APR-T3.75`, `KXFED-27JAN-T3.75`, `KXPCECORE-26APR-T0.3`, `KX10Y2Y-26DEC31-T1.00`, `KXPAYROLLS-26SEP-T60000`. Avoid `--limit 1` (grabs whatever is first in the DB).

## Forecast pipeline (`src/aia_forecaster/agent/forecaster.py`)

`AIAForecaster.forecast_market()` is the core. One market → one calibrated `p_yes`, in this fixed order:

1. **Question rewrite** (optional) — raw market title → binary, timestamped question.
2. **N independent ReAct research agents** run in parallel (`ThreadPoolExecutor`), each doing reason→act(search)→observe loops, recording every query + source as `AgentTrace`.
3. **Aggregate** — `mean` (default/baseline), `median`, `trimmed_mean`, `neyman`, or `neyman_weighted` (see `agent/calibration.py`).
4. **Debate** (optional, off by default) — bull-vs-bear; overrides aggregate only on consensus.
5. **Supervisor** — runs clarifying searches and overrides the ensemble **only at `confidence == "high"`**. Deliberately never sees the market price (forecast must stay orthogonal to the market).
6. **Calibrate** — `platt` (default), `logodds_extremize`, or `none`.

> **Gotcha:** Neyman aggregation already extremizes; stacking Platt on top double-extremizes. The forecaster logs a `double_extremization_warning` — pair `neyman`/`neyman_weighted` with `calibration.method: none`.

**The audit trail is the product.** Every run persists a `ForecastRunRecord` to `var/aia.db` with a sanitized config snapshot (model, agent count, aggregation, calibration), per-agent traces, and token counts. That snapshot is what makes a run reproducible. The dashboard, REST API (`aia api`), and publisher (`aia publish`) are all just **views over the store** — they do not recompute forecasts.

## Wiring & configuration

**`runtime.py`** is the dependency-injection seam: `build_llm()`, `build_search()`, and `build_forecaster()` translate an `AIAConfig` into concrete clients. The pipeline is fixed; **backends swap by config, never by code.** Three swap points:

| Swap point | Config field | Options |
|---|---|---|
| LLM | `llm.provider` | `mock` · `ollama` · `openai` · `anthropic` (openrouter/deepseek go through the `openai` provider with a `base_url` override) |
| Search | `search.provider` | `none` (mock) · `tavily` · `exa` · `brave` · `linkup` |
| Market source | `markets.filters.platforms` | `manifold` · `polymarket` · `metaculus` · `kalshi` (all public read-only APIs) |

**Config resolution** (`config/loader.py`, later wins): base `aia-config.yaml` → `--profile` (a file in `config/profiles/`) → `${VAR}` interpolation → env-var secrets (`SECRET_ENV_MAPPINGS`) → unified `LLM_PROVIDER`/`LLM_API_KEY`/`LLM_MODEL` bridge (only when no `--profile` given) → `--override key=value`. The schema is Pydantic (`config/schema.py`); add new knobs there. `--override` parses values as JSON first, falling back to string.

- **`.env` drives everything** (CLI, dashboard, notebooks all auto-load it). Set `LLM_PROVIDER` + `LLM_API_KEY` + optional `LLM_MODEL`; never set a base URL by hand for hosted providers. Copy from `.env.example`.
- **Secrets only ever come from env vars**, never YAML.
- **Mock fallback is silent:** with no `TAVILY_API_KEY`, search falls back to canned mock results rather than erroring. `check_env.py` shows what will actually run.

## Package map (`src/aia_forecaster/`)

- `agent/` — `forecaster.py` (orchestrator), `research_agent.py` (ReAct loop), `supervisor_agent.py`, `debate_agent.py`, `question_rewriter.py`, `calibration.py` (Neyman + Platt + log-odds math). Jinja prompt templates live in `agent/prompts/`.
- `agent/llm/` & `agent/search/` — provider clients behind `base.py` protocols; `llm/cache.py` is a file-backed cache keyed for reproducibility.
- `connectors/` — one module per market platform, all subclassing `connectors/base.py`; read-only.
- `runner/` — `cycle.py` is the `aia run-daily` pipeline (select → pull → forecast → emit); `selection.py` picks markets; `sinks/` ship results out; `sanitize.py` scrubs the config snapshot before publishing. Configured by a separate **runner TOML** (see `runner.example.toml`), layered on top of `AIAConfig`.
- `storage/` — SQLAlchemy. `models.py` = tables, `repo.py` = the `Repository` access layer (`upsert_market`, `insert_run_record`, `insert_forecast`, `insert_evaluation`, …), `db.py` = engine/session.
- `evaluation/` — Brier/log-score/ECE metrics, calibration curves, slices.
- `schemas/` — Pydantic domain types (`Market`, `Forecast`, `ForecastRunRecord`, `AgentForecastArtifact`, `AgentTrace`).
- `benchmarks/forecastbench/` — ForecastBench adapter + backtest runner (`aia forecastbench …`).
- `ui/streamlit_app.py`, `api/app.py`, `publisher/` — read-side surfaces.

## Conventions

- Python ≥3.11, `from __future__ import annotations` everywhere, full type annotations (mypy strict). Ruff line-length 100 (E501 ignored), import sorting on, `aia_forecaster` is first-party.
- All paths in this checkout are Windows (`win32` / PowerShell). The shell-script entrypoints (`scripts/run_daily_forecasts.sh`) and `unzip`/`curl` in docs assume a POSIX shell — use the Bash tool or WSL for those.
- `var/` (SQLite DB, caches) and `.venv/` are regenerable and git-ignored. Keep the repo **off** synced folders (Dropbox/OneDrive/iCloud) — caches are thousands of small files.
