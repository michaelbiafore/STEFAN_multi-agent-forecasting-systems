"""End-to-end daily cycle: pull → select → forecast → emit to sinks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aia_forecaster.agent import AIAForecaster
from aia_forecaster.config import AIAConfig, load_config
from aia_forecaster.logging import get_logger
from aia_forecaster.runner.config import (
    RunnerConfig,
    RunnerMarket,
    RunnerProfile,
)
from aia_forecaster.runner.sanitize import sanitize_run_record
from aia_forecaster.runner.selection import (
    build_default_selectors,
    cap_featured_per_category,
    merge_selections,
)
from aia_forecaster.runner.sinks import ForecastSink
from aia_forecaster.runner.types import ForecastBundle
from aia_forecaster.runtime import build_forecaster, init_db
from aia_forecaster.schemas.markets import Market, MarketPriceSnapshot, Platform
from aia_forecaster.storage import Database, Repository
from aia_forecaster.storage.models import MarketRow

logger = get_logger(component="runner.cycle")


@dataclass
class MarketResult:
    market: RunnerMarket
    forecast_id: str | None
    p_yes_final: float | None
    sink_results: dict[str, Any]
    error: str | None = None


def run_daily_cycle(
    runner_config: RunnerConfig,
    sinks: list[ForecastSink],
    modes: list[str] | None = None,
    skip_pull: bool = False,
    use_tracked: bool = False,
    dry_run: bool = False,
) -> list[MarketResult]:
    """Execute one daily cycle and return per-market results.

    The forecaster, connectors, and DB are built once per mode (since profile
    overrides may differ between modes).
    """
    selected_modes = set(modes or runner_config.profiles.keys())
    if not selected_modes:
        selected_modes = {"daily"}

    base_db = _open_db_for(runner_config, runner_config.base_profile)
    with base_db.session() as session:
        repo = Repository(session)
        selectors = build_default_selectors(
            runner_config, repo=repo, modes=selected_modes, use_tracked=use_tracked
        )
        selections = [selector.select() for selector in selectors]
        markets = merge_selections(selections, skip_markets=runner_config.skip_markets)
        markets = cap_featured_per_category(markets)

    logger.info("cycle_selected", count=len(markets), modes=sorted(selected_modes))

    if not markets:
        return []

    if not skip_pull:
        _run_pull(runner_config, dry_run=dry_run)

    by_mode: dict[str, list[RunnerMarket]] = {}
    for market in markets:
        by_mode.setdefault(market.mode, []).append(market)

    results: list[MarketResult] = []
    for mode, mode_markets in by_mode.items():
        profile = runner_config.profiles.get(mode)
        if profile is None:
            logger.warning("mode_missing_profile", mode=mode)
            continue
        results.extend(
            _run_mode(runner_config, profile, mode_markets, sinks, dry_run=dry_run)
        )
    return results


def _run_mode(
    runner_config: RunnerConfig,
    profile: RunnerProfile,
    markets: list[RunnerMarket],
    sinks: list[ForecastSink],
    dry_run: bool,
) -> list[MarketResult]:
    cfg = _load_aia_config(runner_config, profile)
    db = init_db(cfg)
    forecaster = build_forecaster(cfg) if not dry_run else None
    config_snapshot = cfg.model_dump(mode="json")

    # One DB session per market: a crash on market N must not roll back the
    # already-completed forecasts for markets 1..N-1.
    results: list[MarketResult] = []
    for market in markets:
        with db.session() as session:
            repo = Repository(session)
            results.append(
                _run_one_market(
                    market=market,
                    session=session,
                    repo=repo,
                    forecaster=forecaster,
                    config_snapshot=config_snapshot,
                    sinks=sinks,
                    upload_enabled=profile.upload_enabled,
                    dry_run=dry_run,
                )
            )
    return results


def _run_one_market(
    market: RunnerMarket,
    session: Any,
    repo: Repository,
    forecaster: AIAForecaster | None,
    config_snapshot: dict[str, Any],
    sinks: list[ForecastSink],
    upload_enabled: bool,
    dry_run: bool,
) -> MarketResult:
    try:
        platform = Platform(market.platform)
    except ValueError:
        return MarketResult(
            market=market,
            forecast_id=None,
            p_yes_final=None,
            sink_results={},
            error=f"unknown platform: {market.platform}",
        )

    market_row = repo.get_market(platform=platform, market_id=market.market_id)
    if market_row is None:
        return MarketResult(
            market=market,
            forecast_id=None,
            p_yes_final=None,
            sink_results={},
            error="market not in DB (run pull first)",
        )

    if dry_run or forecaster is None:
        logger.info("dry_run_skip_forecast", market_id=market.market_id)
        return MarketResult(
            market=market,
            forecast_id=None,
            p_yes_final=None,
            sink_results={"dry_run": True},
        )

    try:
        market_obj = _market_from_row(market_row)
        price = _latest_price_snapshot(repo, platform, market.market_id)
        forecast_obj, run_record = forecaster.forecast_market(
            repo=repo,
            market=market_obj,
            price=price,
            config_snapshot=config_snapshot,
        )
        repo.insert_run_record(run_record)
        repo.insert_forecast(forecast_obj)
        # Persist before emitting to external sinks: if the HTTP ingest sees a
        # forecast, the local DB must have it too.
        session.commit()
    except Exception as exc:  # pragma: no cover - integration boundary
        logger.exception("forecast_failed", market_id=market.market_id)
        return MarketResult(
            market=market,
            forecast_id=None,
            p_yes_final=None,
            sink_results={},
            error=str(exc),
        )

    bundle = _bundle_from_repo(repo, market_row, forecast_obj.forecast_id)
    sink_results: dict[str, Any] = {}
    for sink in sinks:
        if not upload_enabled and sink.__class__.__name__ == "HttpIngestSink":
            sink_results[sink.__class__.__name__] = {"skipped_upload": True}
            continue
        try:
            sink_results[sink.__class__.__name__] = sink.emit(bundle, market)
        except Exception as exc:  # pragma: no cover - integration boundary
            logger.exception("sink_failed", sink=sink.__class__.__name__)
            sink_results[sink.__class__.__name__] = {"error": str(exc)}

    return MarketResult(
        market=market,
        forecast_id=forecast_obj.forecast_id,
        p_yes_final=forecast_obj.p_yes_final,
        sink_results=sink_results,
    )


def _bundle_from_repo(
    repo: Repository, market_row: MarketRow, forecast_id: str
) -> ForecastBundle:
    """Assemble a ForecastBundle from the freshly-written rows."""
    platform = Platform(market_row.platform)
    forecast_row = repo.latest_forecast(platform=platform, market_id=market_row.market_id)
    if forecast_row is None or forecast_row.forecast_id != forecast_id:
        raise RuntimeError(f"latest forecast mismatch for {market_row.market_id}")
    run_row = repo.get_run_record(forecast_row.run_id)
    if run_row is None:
        raise RuntimeError(f"run record missing for {forecast_row.run_id}")

    return ForecastBundle(
        forecast_id=forecast_row.forecast_id,
        run_id=forecast_row.run_id,
        platform=forecast_row.platform,
        market_id=forecast_row.market_id,
        question=forecast_row.question,
        created_at=forecast_row.created_at,
        p_yes_final=forecast_row.p_yes_final,
        market_p_yes_at_forecast=forecast_row.market_p_yes_at_forecast,
        rationale_short=forecast_row.rationale_short,
        market_title=market_row.title,
        market_description=market_row.description or "",
        market_status=market_row.status,
        close_time=market_row.close_time,
        resolution=market_row.resolution,
        market_raw_json=market_row.raw_json or {},
        artifacts_json=forecast_row.artifacts_json or {},
        run_record_json=sanitize_run_record(run_row.record_json or {}),
    )


def _market_from_row(row: MarketRow) -> Market:
    return Market(
        platform=Platform(row.platform),
        market_id=row.market_id,
        title=row.title,
        description=row.description,
        url=row.url,
        market_type=row.market_type,
        status=row.status,
        open_time=row.open_time,
        close_time=row.close_time,
        resolution_time=row.resolution_time,
        resolution=None if row.resolution is None else bool(row.resolution),
        outcomes=[],
        raw=row.raw_json or {},
    )


def _latest_price_snapshot(
    repo: Repository, platform: Platform, market_id: str
) -> MarketPriceSnapshot | None:
    price_row = repo.latest_price(platform=platform, market_id=market_id)
    if price_row is None:
        return None
    return MarketPriceSnapshot(
        platform=platform,
        market_id=market_id,
        ts=price_row.ts,
        p_yes=price_row.p_yes,
        raw=price_row.raw_json or {},
    )


def _load_aia_config(
    runner_config: RunnerConfig, profile: RunnerProfile
) -> AIAConfig:
    """Load AIAConfig with the runner's base profile + mode overrides applied."""
    base_profile = profile.base_profile or runner_config.base_profile
    return load_config(
        config_path=runner_config.aia_config_path,
        profile=base_profile,
        overrides=_expand_dotted(profile.overrides) if profile.overrides else None,
    )


def _expand_dotted(flat: dict[str, Any]) -> dict[str, Any]:
    """Expand a dict of dotted keys (``a.b.c``) into a nested dict."""
    nested: dict[str, Any] = {}
    for key, value in flat.items():
        parts = key.split(".")
        node = nested
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return nested


def _open_db_for(runner_config: RunnerConfig, base_profile: str) -> Database:
    """Open the DB defined by the base AIAConfig (no overrides needed)."""
    cfg = load_config(
        config_path=runner_config.aia_config_path,
        profile=base_profile,
        overrides=None,
    )
    return init_db(cfg)


def _run_pull(runner_config: RunnerConfig, dry_run: bool) -> None:
    """Refresh local markets from configured connectors."""
    if dry_run:
        logger.info("dry_run_skip_pull")
        return

    from aia_forecaster.cli import _build_connectors

    cfg = load_config(
        config_path=runner_config.aia_config_path,
        profile=runner_config.base_profile,
        overrides=None,
    )
    db = init_db(cfg)
    with db.session() as session:
        repo = Repository(session)
        for connector in _build_connectors(cfg):
            try:
                markets, _ = connector.list_markets(limit=runner_config.pull_limit, cursor=None)
            except Exception as exc:  # pragma: no cover - network boundary
                logger.error("pull_failed", connector=connector.name(), error=str(exc))
                continue
            binary = [m for m in markets if m.market_type.value == "binary"]
            for market in binary:
                repo.upsert_market(market)
                try:
                    snap = connector.get_price_snapshot(market.market_id)
                    if snap is not None:
                        repo.insert_price_snapshot(snap)
                except Exception:
                    pass
            logger.info("pull_complete", connector=connector.name(), count=len(binary))
