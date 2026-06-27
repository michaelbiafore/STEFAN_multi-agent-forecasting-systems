"""Regime C: end-to-end forecast quality vs LLM backend.

Holds search constant, varies the LLM. For each (market, model_spec) pair,
clone the base config with the model swapped in, run a forecast, and persist
the full record_json so post-hoc Brier scores are computable once markets
resolve.

Mirrors `forecast_eval.py` (Regime B) — same panel-selection logic, same
output shape — only the override axis changes from `search.provider` to
`llm.provider/openai.{base_url,model}`.

Usage:
    from aia_forecaster.evaluation.forecast_eval import select_market_panel
    from aia_forecaster.evaluation.llm_eval import (
        ModelSpec, run_regime_c, aggregate_regime_c,
    )

    models = [
        ModelSpec(slug="qwen3-32b-local", provider="ollama",
                  base_url="http://localhost:11434", model="qwen3:32b"),
        ModelSpec(slug="deepseek-v4-pro", provider="openai",
                  base_url="https://api.deepseek.com", model="deepseek-reasoner",
                  api_key_env="DEEPSEEK_API_KEY"),
        ModelSpec(slug="qwen3-235b-thinking", provider="openai",
                  base_url="https://openrouter.ai/api/v1",
                  model="qwen/qwen3-235b-a22b-thinking-2507",
                  api_key_env="OPENROUTER_API_KEY"),
    ]
    panel = select_market_panel(db_path, n_active=3, n_stress=2)
    runs_path = run_regime_c(panel, base_config, models, "./var/eval/regime_c")
"""

from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from aia_forecaster.config.schema import AIAConfig, LLMProvider
from aia_forecaster.evaluation.forecast_eval import PanelEntry
from aia_forecaster.logging import get_logger
from aia_forecaster.runtime import build_forecaster, init_db
from aia_forecaster.storage.repo import Repository

logger = get_logger(component="llm_eval")


# ---------------------------------------------------------------------------
# Model spec
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    """Identifies one LLM under test.

    `provider` is the AIA LLM provider name ("openai" or "ollama"). For
    OpenAI-compatible gateways (DeepSeek direct, OpenRouter, vLLM, etc.)
    use ``provider="openai"`` and point ``base_url`` at the gateway.
    """

    slug: str  # display label used in output
    provider: str  # "openai" or "ollama"
    base_url: str
    model: str
    api_key_env: str | None = None  # required for openai; ignored for ollama
    think: bool | None = None  # ollama-only: force thinking-mode on/off


# ---------------------------------------------------------------------------
# Per-model forecast execution
# ---------------------------------------------------------------------------


@dataclass
class ModelRun:
    model_slug: str
    market_platform: str
    market_id: str
    market_title: str
    bucket: str
    p_yes_final: float | None
    p_yes_raw: float | None
    market_p_yes: float | None
    n_search_queries: int
    n_agents: int
    agent_p_yes_spread: float | None  # stdev of agent p_yes
    total_input_tokens: int
    total_output_tokens: int
    duration_seconds: float
    error: str | None = None


def _override_llm_for_model(base: AIAConfig, spec: ModelSpec) -> AIAConfig:
    """Clone the base config with the LLM swapped to `spec`."""
    cfg = base.model_copy(deep=True)
    if spec.provider == "openai":
        if not spec.api_key_env:
            raise ValueError(
                f"ModelSpec(slug={spec.slug!r}) needs api_key_env for provider=openai"
            )
        api_key = os.environ.get(spec.api_key_env)
        if not api_key:
            raise ValueError(
                f"Env var {spec.api_key_env} not set (required for {spec.slug})"
            )
        cfg.llm.provider = LLMProvider.OPENAI
        cfg.llm.openai.base_url = spec.base_url
        cfg.llm.openai.model = spec.model
        cfg.llm.openai.api_key = SecretStr(api_key)
    elif spec.provider == "ollama":
        cfg.llm.provider = LLMProvider.OLLAMA
        cfg.llm.ollama.base_url = spec.base_url
        cfg.llm.ollama.model = spec.model
        if spec.think is not None:
            cfg.llm.ollama.think = spec.think
    else:
        raise ValueError(f"Unsupported provider for ModelSpec: {spec.provider!r}")
    return cfg


def run_regime_c(
    panel: list[PanelEntry],
    base_config: AIAConfig,
    models: list[ModelSpec],
    output_dir: Path | str,
) -> Path:
    """Run the forecaster on every (market, model) pair; persist results.

    Returns the path of the JSONL output.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "regime_c_runs.jsonl"
    record_dir = output_dir / "records"
    record_dir.mkdir(exist_ok=True)

    # Lazy import — avoids pulling connectors when tests import this module.
    from aia_forecaster.cli import _build_connectors

    connectors = {c.name(): c for c in _build_connectors(base_config)}

    rows: list[ModelRun] = []
    with out_path.open("w") as f:
        for entry in panel:
            connector = connectors.get(entry.platform)
            if connector is None:
                logger.warning("connector_unavailable", platform=entry.platform)
                continue
            try:
                market = connector.get_market(entry.market_id)
                price = connector.get_price_snapshot(entry.market_id)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "market_fetch_failed", market_id=entry.market_id, error=str(e)
                )
                continue

            for spec in models:
                cfg = _override_llm_for_model(base_config, spec)
                db = init_db(cfg)
                forecaster = build_forecaster(cfg)

                t0 = time.perf_counter()
                error: str | None = None
                run_record = None
                try:
                    with db.session() as s:
                        repo = Repository(s)
                        _, run_record = forecaster.forecast_market(
                            repo=repo,
                            market=market,
                            price=price,
                            config_snapshot=cfg.model_dump(mode="json"),
                        )
                except Exception as e:  # noqa: BLE001
                    error = f"{type(e).__name__}: {e}"

                duration = time.perf_counter() - t0

                if run_record is not None:
                    record_id = (
                        f"regime_c_{spec.slug}_{entry.platform}_{entry.market_id}"
                        f"_{uuid.uuid4().hex[:6]}"
                    )
                    (record_dir / f"{record_id}.json").write_text(
                        run_record.model_dump_json(indent=2)
                    )
                    agent_pys = [a.p_yes for a in run_record.agents if a.p_yes is not None]
                    spread = statistics.stdev(agent_pys) if len(agent_pys) >= 2 else None
                    mr = ModelRun(
                        model_slug=spec.slug,
                        market_platform=entry.platform,
                        market_id=entry.market_id,
                        market_title=entry.title,
                        bucket=entry.bucket,
                        p_yes_final=run_record.p_yes_final,
                        p_yes_raw=run_record.aggregate_p_yes,
                        # Connectors return PriceSnapshot(p_yes=None) for
                        # illiquid Kalshi markets; fall through to the panel
                        # entry's stored price in that case.
                        market_p_yes=(
                            price.p_yes
                            if (price is not None and price.p_yes is not None)
                            else entry.market_p_yes
                        ),
                        n_search_queries=run_record.total_search_queries,
                        n_agents=len(run_record.agents),
                        agent_p_yes_spread=spread,
                        total_input_tokens=run_record.total_token_usage.input_tokens,
                        total_output_tokens=run_record.total_token_usage.output_tokens,
                        duration_seconds=duration,
                        error=None,
                    )
                else:
                    mr = ModelRun(
                        model_slug=spec.slug,
                        market_platform=entry.platform,
                        market_id=entry.market_id,
                        market_title=entry.title,
                        bucket=entry.bucket,
                        p_yes_final=None,
                        p_yes_raw=None,
                        market_p_yes=entry.market_p_yes,
                        n_search_queries=0,
                        n_agents=0,
                        agent_p_yes_spread=None,
                        total_input_tokens=0,
                        total_output_tokens=0,
                        duration_seconds=duration,
                        error=error,
                    )

                f.write(json.dumps(asdict(mr)) + "\n")
                rows.append(mr)
                logger.info(
                    "regime_c_run",
                    model=spec.slug,
                    market_id=entry.market_id,
                    bucket=entry.bucket,
                    p_yes_final=mr.p_yes_final,
                    n_search_queries=mr.n_search_queries,
                    duration_s=round(duration, 1),
                    error=error,
                )

    return out_path


def aggregate_regime_c(runs_path: Path | str) -> dict[str, Any]:
    """Aggregate Regime C results by model slug."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    with Path(runs_path).open() as f:
        for line in f:
            row = json.loads(line)
            by_model.setdefault(row["model_slug"], []).append(row)

    out: dict[str, Any] = {}
    for slug, items in by_model.items():
        ok = [r for r in items if not r.get("error")]
        n_ok = len(ok)
        if not ok:
            out[slug] = {"n": 0, "n_failed": len(items)}
            continue
        # Mean absolute deviation from market price (proxy until markets resolve).
        delta_items = [
            abs(r["p_yes_final"] - r["market_p_yes"])
            for r in ok
            if r["p_yes_final"] is not None and r["market_p_yes"] is not None
        ]
        out[slug] = {
            "n": n_ok,
            "n_failed": len(items) - n_ok,
            "avg_search_queries": sum(r["n_search_queries"] for r in ok) / n_ok,
            "avg_input_tokens": sum(r["total_input_tokens"] for r in ok) / n_ok,
            "avg_output_tokens": sum(r["total_output_tokens"] for r in ok) / n_ok,
            "avg_duration_s": sum(r["duration_seconds"] for r in ok) / n_ok,
            "avg_agent_spread": (
                sum(
                    r["agent_p_yes_spread"]
                    for r in ok
                    if r["agent_p_yes_spread"] is not None
                )
                / max(1, sum(1 for r in ok if r["agent_p_yes_spread"] is not None))
            ),
            "mean_abs_delta_market": (
                sum(delta_items) / len(delta_items) if delta_items else None
            ),
        }
    return out
