"""Regime B: end-to-end forecast quality evaluation.

For each (market, search_backend) pair, build a forecaster with that backend
wired in, run a forecast on the market, and persist the full record_json.
Then aggregate: search calls per forecast, agent disagreement spread, token
usage, wall-clock latency, and (when markets resolve) Brier scores.

This is the test that actually informs the production-backend decision —
intrinsic search quality (Regime A) is upstream, end-to-end forecast
quality is what we ship on.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from aia_forecaster.config.schema import AIAConfig
from aia_forecaster.logging import get_logger
from aia_forecaster.runtime import build_forecaster, init_db
from aia_forecaster.storage.repo import Repository

logger = get_logger(component="forecast_eval")


# ---------------------------------------------------------------------------
# Market panel selection
# ---------------------------------------------------------------------------


@dataclass
class PanelEntry:
    platform: str
    market_id: str
    title: str
    bucket: str  # "active_near", "active_far", "stress", "resolved"
    market_p_yes: float | None = None
    historical_forecast_p_yes: float | None = None
    historical_divergence: float | None = None


def select_market_panel(
    db_path: Path | str,
    n_active: int = 3,
    n_stress: int = 2,
) -> list[PanelEntry]:
    """Pick a small, balanced market panel for the eval.

    n_active markets currently open with future close times (mix of horizons).
    n_stress markets where the historical forecast diverged most from market
    consensus — the cases where search quality plausibly matters most.
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    panel: list[PanelEntry] = []
    seen: set[tuple[str, str]] = set()

    # Active markets, spread across close-time horizons.
    active_rows = conn.execute(
        """
        SELECT m.platform, m.market_id, m.title, m.close_time
        FROM markets m
        JOIN forecasts f ON f.market_pk = m.id
        WHERE m.status = 'open'
          AND m.resolution IS NULL
          AND date(m.close_time) >= date('now')
        GROUP BY m.id
        ORDER BY m.close_time
        """
    ).fetchall()

    if active_rows and n_active > 0:
        # Take evenly-spaced indices to span the horizon range.
        step = max(1, len(active_rows) // n_active)
        for i in range(0, min(len(active_rows), n_active * step), step):
            r = active_rows[i]
            key = (r["platform"], r["market_id"])
            if key in seen:
                continue
            seen.add(key)
            bucket = "active_near" if i < step else "active_far"
            panel.append(
                PanelEntry(
                    platform=r["platform"],
                    market_id=r["market_id"],
                    title=r["title"],
                    bucket=bucket,
                )
            )
            if len([p for p in panel if p.bucket.startswith("active")]) >= n_active:
                break

    # Stress cases: largest historical divergence between forecaster and market.
    stress_rows = conn.execute(
        """
        SELECT m.platform, m.market_id, m.title, m.status, m.resolution,
               f.p_yes_final, f.market_p_yes_at_forecast,
               ABS(f.p_yes_final - f.market_p_yes_at_forecast) AS divergence
        FROM forecasts f
        JOIN markets m ON m.id = f.market_pk
        WHERE m.status = 'open'
          AND m.resolution IS NULL
          AND f.market_p_yes_at_forecast IS NOT NULL
          AND date(m.close_time) >= date('now')
        ORDER BY divergence DESC
        """
    ).fetchall()

    for r in stress_rows:
        if len([p for p in panel if p.bucket == "stress"]) >= n_stress:
            break
        key = (r["platform"], r["market_id"])
        if key in seen:
            continue
        seen.add(key)
        panel.append(
            PanelEntry(
                platform=r["platform"],
                market_id=r["market_id"],
                title=r["title"],
                bucket="stress",
                market_p_yes=r["market_p_yes_at_forecast"],
                historical_forecast_p_yes=r["p_yes_final"],
                historical_divergence=r["divergence"],
            )
        )

    conn.close()
    logger.info(
        "panel_selected",
        n_total=len(panel),
        buckets={b: sum(1 for p in panel if p.bucket == b) for b in {p.bucket for p in panel}},
    )
    return panel


# ---------------------------------------------------------------------------
# Per-backend forecast execution
# ---------------------------------------------------------------------------


@dataclass
class ProviderRun:
    provider: str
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


def _override_search_for_provider(base: AIAConfig, provider: str) -> AIAConfig:
    """Clone the base config with `search.provider` swapped to `provider`.

    Provider-specific api_key fields are populated from the env-loader pattern
    via the shared SECRET_ENV_MAPPINGS, so the cloned config picks them up.
    """
    cfg = base.model_copy(deep=True)
    cfg.search.provider = provider  # type: ignore[assignment]
    return cfg


def run_regime_b(
    panel: list[PanelEntry],
    base_config: AIAConfig,
    providers: list[str],
    output_dir: Path | str,
) -> Path:
    """Run the forecaster on every (market, provider) pair; persist results.

    Returns the path of the JSONL output.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "regime_b_runs.jsonl"
    record_dir = output_dir / "records"
    record_dir.mkdir(exist_ok=True)

    # Lazy import to avoid pulling connectors when only Regime A is used.
    from aia_forecaster.cli import _build_connectors

    connectors = {c.name(): c for c in _build_connectors(base_config)}

    rows: list[ProviderRun] = []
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
                logger.warning("market_fetch_failed", market_id=entry.market_id, error=str(e))
                continue

            for provider in providers:
                cfg = _override_search_for_provider(base_config, provider)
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
                        f"regime_b_{provider}_{entry.platform}_{entry.market_id}_{uuid.uuid4().hex[:6]}"
                    )
                    (record_dir / f"{record_id}.json").write_text(
                        run_record.model_dump_json(indent=2)
                    )
                    agent_pys = [a.p_yes for a in run_record.agents if a.p_yes is not None]
                    spread = statistics.stdev(agent_pys) if len(agent_pys) >= 2 else None
                    pr = ProviderRun(
                        provider=provider,
                        market_platform=entry.platform,
                        market_id=entry.market_id,
                        market_title=entry.title,
                        bucket=entry.bucket,
                        p_yes_final=run_record.p_yes_final,
                        p_yes_raw=run_record.aggregate_p_yes,
                        market_p_yes=(price.p_yes if price else entry.market_p_yes),
                        n_search_queries=run_record.total_search_queries,
                        n_agents=len(run_record.agents),
                        agent_p_yes_spread=spread,
                        total_input_tokens=run_record.total_token_usage.input_tokens,
                        total_output_tokens=run_record.total_token_usage.output_tokens,
                        duration_seconds=duration,
                        error=None,
                    )
                else:
                    pr = ProviderRun(
                        provider=provider,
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

                f.write(json.dumps(asdict(pr)) + "\n")
                rows.append(pr)
                logger.info(
                    "regime_b_run",
                    provider=provider,
                    market_id=entry.market_id,
                    bucket=entry.bucket,
                    p_yes_final=pr.p_yes_final,
                    n_search_queries=pr.n_search_queries,
                    duration_s=round(duration, 1),
                    error=error,
                )

    return out_path


def aggregate_regime_b(runs_path: Path | str) -> dict[str, Any]:
    """Aggregate Regime B results by provider."""
    by_provider: dict[str, list[dict[str, Any]]] = {}
    with Path(runs_path).open() as f:
        for line in f:
            row = json.loads(line)
            by_provider.setdefault(row["provider"], []).append(row)

    out: dict[str, Any] = {}
    for provider, items in by_provider.items():
        ok = [r for r in items if not r.get("error")]
        n_ok = len(ok)
        if not ok:
            out[provider] = {"n": 0, "n_failed": len(items)}
            continue
        out[provider] = {
            "n": n_ok,
            "n_failed": len(items) - n_ok,
            "avg_search_queries": sum(r["n_search_queries"] for r in ok) / n_ok,
            "avg_input_tokens": sum(r["total_input_tokens"] for r in ok) / n_ok,
            "avg_output_tokens": sum(r["total_output_tokens"] for r in ok) / n_ok,
            "avg_duration_s": sum(r["duration_seconds"] for r in ok) / n_ok,
            "avg_agent_spread": (
                sum(r["agent_p_yes_spread"] for r in ok if r["agent_p_yes_spread"] is not None)
                / max(1, sum(1 for r in ok if r["agent_p_yes_spread"] is not None))
            ),
        }
    return out
