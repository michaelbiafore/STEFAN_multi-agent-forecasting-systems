# Ablations

Every component of the AIA pipeline is a profile knob. This page shows how to
run paper-faithful versus ablated configurations on the same markets and compare
results in the dashboard.

## TL;DR

```bash
# Pick a small market panel
uv run aia pull --limit 25

# Run the paper-faithful reference
uv run aia forecast --profile production --limit 5

# Run an ablation on the same markets
uv run aia forecast --profile paper_with_market_price --limit 5

# Open the dashboard, pick any forecast in the Detail tab
uv run aia serve
```

The **Config** sub-tab inside Detail surfaces the key knobs that produced each
forecast. Comparing two runs side by side is a matter of picking each from the
Forecast selector.

## What the profiles vary

Every profile in `config/profiles/` is a partial override of `aia-config.yaml`.
The profile loading order is documented in the README; in short: base ←
profile ← env vars ← `--override` flags.

The components a profile may swap:

| Component | Knob | Paper default | Notes |
|---|---|---|---|
| LLM provider | `llm.provider` | `anthropic` | `openai`, `ollama`, `mock`, plus DeepSeek/OpenRouter via OpenAI-compatible base URL |
| Agent count | `agents.num_agents` | `10` (paper §3.2) | Reduced in cheap profiles for cost |
| Max research steps | `agents.max_steps` | `6` | Per-agent search-loop budget |
| Aggregation | `aggregation.method` | `neyman` | `mean`, `median`, `trimmed_mean`, `neyman`, `neyman_weighted` |
| Neyman correlation | `aggregation.neyman_correlation` | `0.3` | Effective-n shrinkage |
| Supervisor | `supervisor.enabled` | `true` | When `false`, raw aggregate is returned |
| Supervisor budget | `supervisor.max_queries` | `3` | Clarifying searches |
| Supervisor gating | `supervisor.confidence_threshold` | `high` | Override agents only at this confidence |
| Calibration | `calibration.method` | `platt` (a=√3, paper §3.5) | `none`, `platt`, `logodds_extremize` |
| Search backend | `search.provider` | `exa` | `tavily`, `brave`, `linkup`, `none` |
| Question rewriting | `rewrite_question` | `true` (paper App. F) | Templatized market titles → explicit yes/no questions |
| Debate (experimental) | `debate.enabled` | `false` | Bull/Bear adversarial round |
| **Market price visibility** | `include_market_price_in_prompt` | `false` (paper §4.4) | When `true`, agents see current market consensus |

## Worked example: paper vs. market-price-aware

The paper's central methodological choice in §4.4 is to withhold the live market
price from agents. The argument: the AIA Forecaster's value as an ensemble
component depends on it being *orthogonal* to the market consensus it is being
combined with. Anchor the agents to the consensus and the lift collapses.

Two profiles, identical except for one knob:

- `config/profiles/production.yaml` — paper-faithful, `include_market_price_in_prompt: false` (inherited default).
- `config/profiles/paper_with_market_price.yaml` — same configuration with the flag flipped.

Run both on the same panel:

```bash
uv run aia pull --limit 25
uv run aia forecast --profile production --limit 5
uv run aia forecast --profile paper_with_market_price --limit 5
```

Both runs land in `var/aia.db` with full config snapshots. In the dashboard:

- **Forecasts** tab: filter by market_id to see both runs side by side.
- **Detail** tab → Config: confirms the exact knob that differed.
- **Detail** tab → Agents: read the rationales — agents in the second run will frequently
  reference the market price in their reasoning. That is the orthogonality leak the
  paper warns about.
- **Performance** tab (when forecasts resolve): joint Brier score across both
  configurations, on the resolved subset.

## Other ablations worth running

Each is a one-line command — the corresponding profile already exists, or you
can override on the CLI.

```bash
# Aggregation: mean vs. Neyman extremize
uv run aia forecast --profile production --override aggregation.method=mean

# Supervisor on/off
uv run aia forecast --profile production --override supervisor.enabled=false

# Calibration on/off (paper §3.5 claims Platt is a polish step)
uv run aia forecast --profile production --override calibration.method=none

# Agent count sensitivity (paper figure 5)
uv run aia forecast --profile production --override agents.num_agents=3
uv run aia forecast --profile production --override agents.num_agents=5
uv run aia forecast --profile production --override agents.num_agents=10

# Backend swap: same prompts, different LLM
uv run aia forecast --profile haiku
uv run aia forecast --profile deepseek
uv run aia forecast --profile local
```

## Authoring a new ablation profile

1. Copy `config/profiles/production.yaml` to `config/profiles/my_ablation.yaml`.
2. Change only the knobs you want to vary; everything else inherits from base.
3. Document the single intended ablation at the top of the file (one paragraph).
4. Run `uv run aia config show --profile my_ablation` to confirm the merged config.
5. Run forecasts; inspect via the Detail tab.

## Reproducibility

Every `forecast_runs` row stores a sanitized snapshot of the full active config
(`record_json.config_snapshot`). Secrets are stripped via
`runner/sanitize.py` before storage. To reproduce a forecast, the snapshot
contains every knob that was active — model, temperature, agent count,
aggregation, calibration, search provider, and the `include_market_price_in_prompt`
flag.
