# Setup — Multi-Agent Forecasting Systems

One environment runs everything: the **system** (`aia` + the dashboard) and the
**notebooks**. Do this **before the workshop** (~15 min). Install needs **no API
keys** — but on the day we run **live**, so also grab an OpenRouter + Tavily key
(see *Live mode* below and the README). Everything still falls back to a
deterministic offline mode if a key or the Wi-Fi fails.

Two ways to set up: **uv** (recommended) or **Docker** (fallback).

> ⚠️ **Put this folder somewhere that is NOT synced by Dropbox / iCloud / OneDrive / Google Drive.**
> Setup builds a `.venv/` (~750 MB, ~18k files) and live runs write a cache under
> `var/` (thousands of small JSON files). A sync client will try to upload every
> one and grind for ages. Use a plain local path like `~/ml4t-workshop/`. These
> directories are regenerable and are already git-ignored.

---

## Option A — uv (recommended)

[uv](https://docs.astral.sh/uv/) manages the Python version and the environment.

**1. Install uv** (once):

- **macOS / Ubuntu / Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh`
  (macOS: or `brew install uv`). Restart the terminal; check `uv --version`.
- **Windows:** use **WSL2 (Ubuntu)** and follow the Linux line — `wsl --install`
  in an admin PowerShell, reboot, open Ubuntu, keep files in `~/` (not
  `/mnt/c/`). Native PowerShell works
  (`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`),
  but we support WSL for the workshop.

**2. Create the one environment** (from the repo root):

```bash
uv sync --extra notebooks                     # system + notebooks, one env
unzip dist/workshop-fixtures.zip -d var/      # 5 markets + 150 real forecasts
```

**3. Run either half — same environment:**

```bash
# The system — dashboard with real forecasts and agent traces
uv run aia serve                              # → http://localhost:8501

# The notebooks — run them, don't just read them
uv run jupyter lab                            # open any notebooks/0N_*.ipynb and Run All
```

**You're ready when** the dashboard opens at `localhost:8501` showing forecasts
with their traces, and Jupyter Lab opens at `localhost:8888`.

**Verify your setup:** `uv run python selftest.py` (prints `SELF-TEST PASSED`).

Optional — watch a forecast form in mock mode (no keys):

```bash
uv run aia forecast --profile development --market KXFED-27JAN-T3.75
```

---

## Option B — Docker (fallback)

One image serves both. Requires [Docker](https://docs.docker.com/get-docker/)
(Windows: Docker Desktop with the WSL2 backend).

```bash
docker compose up        # builds once, then runs both:
                         #   dashboard → http://localhost:8501
                         #   Jupyter   → http://localhost:8888
```

The fixtures are baked into the image, so the dashboard shows real forecasts
with no extra steps.

---

## Live mode (the default on the day)

On the day we run **live** — real model calls against current questions. You need
two keys: an **LLM provider** (default **OpenRouter** — one key reaches every
model; ~$5 of credit covers the day; [openrouter.ai/keys](https://openrouter.ai/keys))
and a **web-search** provider (**Tavily** — free tier, no card;
[app.tavily.com](https://app.tavily.com)). **Without a Tavily key, web search
silently falls back to a canned mock** — set it for a real run. Everything still
replays fully offline from the fixtures if a key or the Wi-Fi fails. (The
prediction-market questions need no key — see *Where the questions come from*.)

```bash
cp .env.example .env
```

**One `.env` drives everything — the dashboard, the CLI, and the notebooks.** You
set three things: which provider, your key, and (optionally) a model. **You never
set a base URL** — it is predefined per provider.

```bash
# in .env
LLM_PROVIDER=openrouter                  # openrouter | deepseek | openai | anthropic | google | ollama | mock
LLM_API_KEY=sk-or-...                    # your key for that provider
LLM_MODEL=deepseek/deepseek-v4-flash     # any slug from openrouter.ai/models; blank = provider default
TAVILY_API_KEY=tvly-...                  # web search (free tier at app.tavily.com)
```

- **Notebooks** auto-load this `.env`. Set `RUN_LIVE = True` in the config cell and
  Run All; the printed `Provider:` line echoes the model, so you can confirm
  which one actually ran.
- **System** reads the **same three variables** — `aia` auto-loads `.env`, so just
  `uv run aia …`. (Tuned `--profile deepseek` / `--profile openrouter` shortcuts
  still exist for the production presets, but you don't need them.)

```bash
# live forecast from the system — driven entirely by .env (LLM_PROVIDER=openrouter)
uv run aia forecast --override search.provider=tavily --market KXFED-27APR-T3.75
```

Confirm what will run with `uv run python check_env.py`. If a key is missing the
run still works — it falls back to the offline mock — so you're never blocked.

### Where the questions come from

The system **only reads** — it pulls live questions and prices from four public
prediction-market APIs and forecasts them; it never trades. **None of these need
an API key:**

| Platform | Source | Key to read questions |
|---|---|---|
| Polymarket | Gamma API (`gamma-api.polymarket.com`) | none — public |
| Manifold | public API | none |
| Metaculus | public API | none (a token only raises rate limits) |
| Kalshi | public read API | none (a key is only needed to *trade* — which this system never does) |

So the only keys live mode needs are the LLM + search keys above. Run `aia pull`
to fetch current questions into the local SQLite DB, or stay on the shipped
fixtures to run **completely offline**. Which platforms are queried is set by
`AIA_ENABLED_CONNECTORS` in `.env`.

---

## Customization

The system is a generic forecasting engine; production specifics live in config,
not code. Set the markets in `runner.toml` (see `runner.example.toml`),
credentials in `.env`, and the LLM/search provider via `--profile`. No code
changes are needed to adapt it to other markets or backends.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uv: command not found` | Restart the terminal, or `source ~/.bashrc` / `~/.zshrc` |
| `API key required` on a live run | Put your key in `LLM_API_KEY` in `.env` (or use `--profile development` for mock). Run `uv run python check_env.py` to see what's detected. |
| Port 8501/8888 already in use | `uv run aia serve --override server.port=8502`; for Jupyter `uv run jupyter lab --port 8889` |
| Import error in a notebook | Run it from `notebooks/` so `utils/` resolves (Jupyter does this automatically) |
| Windows native install errors | Switch to WSL2 — don't debug native Windows live |
