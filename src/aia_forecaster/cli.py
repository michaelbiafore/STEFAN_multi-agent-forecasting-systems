"""Enhanced CLI for AIA Forecaster.

Supports:
- YAML configuration files
- Configuration profiles
- Command-line overrides
- Multiple LLM providers (OpenAI, Anthropic, Ollama)
- Better output formatting
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Import agent components
from aia_forecaster.agent import AIAForecaster
from aia_forecaster.benchmarks.forecastbench.cli import app as forecastbench_app
from aia_forecaster.config import AIAConfig, create_default_config, create_profile, load_config
from aia_forecaster.config.schema import LLMProvider, MarketPlatform

# Import connectors
from aia_forecaster.connectors.kalshi import KalshiAuth, KalshiConnector
from aia_forecaster.connectors.manifold import ManifoldConnector
from aia_forecaster.connectors.metaculus import MetaculusConnector
from aia_forecaster.connectors.polymarket import PolymarketGammaConnector

# Import evaluation
from aia_forecaster.evaluation.metrics import (
    brier_score,
    expected_calibration_error,
    log_score,
    sharpness,
)
from aia_forecaster.logging import configure_logging, get_logger

# Import publisher
from aia_forecaster.publisher import FeedPublisher
from aia_forecaster.runtime import (
    build_forecaster,
    init_db,
)
from aia_forecaster.runtime import (
    build_llm as runtime_build_llm,
)
from aia_forecaster.runtime import (
    build_search as runtime_build_search,
)
from aia_forecaster.schemas.forecasts import ForecastEvaluation
from aia_forecaster.schemas.markets import Market, MarketPriceSnapshot, Platform
from aia_forecaster.storage import Database, Repository
from aia_forecaster.utils.time import utc_now

# Rich console for pretty output
console = Console()

# Main CLI app
app = typer.Typer(
    name="aia",
    help="AIA Forecaster - AI-powered prediction market forecasting",
    add_completion=True,
    no_args_is_help=True,
)

# Subcommand groups
config_app = typer.Typer(help="Configuration management")
app.add_typer(config_app, name="config")

app.add_typer(forecastbench_app, name="forecastbench")


# =============================================================================
# Shared Options
# =============================================================================


def parse_overrides(overrides: list[str]) -> dict[str, Any]:
    """Parse --override key=value options into nested dict."""
    result: dict[str, Any] = {}
    for override in overrides:
        if "=" not in override:
            console.print(f"[red]Invalid override format: {override}[/red]")
            console.print("Expected: key=value or nested.key=value")
            raise typer.Exit(1)

        key, value = override.split("=", 1)

        # Try to parse as JSON for complex values
        try:
            parsed_value = json.loads(value)
        except json.JSONDecodeError:
            parsed_value = value

        # Handle nested keys
        keys = key.split(".")
        current = result
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        current[keys[-1]] = parsed_value

    return result


def load_config_with_options(
    config: Path | None,
    profile: str | None,
    overrides: list[str],
) -> AIAConfig:
    """Load configuration with CLI options applied."""
    override_dict = parse_overrides(overrides) if overrides else None
    return load_config(
        config_path=config,
        profile=profile,
        overrides=override_dict,
    )


# =============================================================================
# Builder Functions
# =============================================================================


def _init_db(config: AIAConfig) -> Database:
    """Initialize database."""
    return init_db(config)


def _build_connectors(config: AIAConfig) -> list[Any]:
    """Build market connectors based on configuration."""
    conns: list[Any] = []
    creds = config.markets.credentials

    for platform in config.markets.filters.platforms:
        if platform == MarketPlatform.MANIFOLD:
            conns.append(ManifoldConnector(base_url="https://api.manifold.markets/v0"))
        elif platform == MarketPlatform.POLYMARKET:
            conns.append(PolymarketGammaConnector(base_url="https://gamma-api.polymarket.com"))
        elif platform == MarketPlatform.METACULUS:
            conns.append(MetaculusConnector(
                base_url="https://www.metaculus.com/api2",
                token=creds.metaculus_token.get_secret_value() if creds.metaculus_token else None,
            ))
        elif platform == MarketPlatform.KALSHI:
            auth = None
            if creds.kalshi_api_key_id and creds.kalshi_private_key_path:
                auth = KalshiAuth(
                    api_key_id=creds.kalshi_api_key_id.get_secret_value(),
                    private_key_pem_path=creds.kalshi_private_key_path,
                )
            conns.append(KalshiConnector(
                base_url="https://api.elections.kalshi.com/trade-api/v2",
                auth=auth,
            ))

    return conns


def _build_llm(config: AIAConfig) -> Any:
    """Build LLM client based on configuration."""
    try:
        return runtime_build_llm(config)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


def _build_search(config: AIAConfig) -> Any:
    """Build search client based on configuration."""
    try:
        return runtime_build_search(config)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


def _build_forecaster(config: AIAConfig) -> AIAForecaster:
    """Build complete forecaster from configuration."""
    try:
        return build_forecaster(config)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


# =============================================================================
# Config Commands
# =============================================================================


@config_app.command("init")
def config_init(
    output: Path = typer.Option(Path("aia-config.yaml"), "--output", "-o", help="Output file path"),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing file"),
) -> None:
    """Create a default configuration file."""
    if output.exists() and not force:
        console.print(f"[yellow]Configuration file already exists: {output}[/yellow]")
        console.print("Use --force to overwrite")
        raise typer.Exit(1)

    create_default_config(output)
    console.print(f"[green]Created configuration file: {output}[/green]")
    console.print("\nNext steps:")
    console.print("  1. Edit the file to configure your settings")
    console.print("  2. Set API keys via environment variables:")
    console.print("     export OPENAI_API_KEY='sk-...'")
    console.print("     export TAVILY_API_KEY='tvly-...'")
    console.print("  3. Run: aia forecast")


@config_app.command("profile")
def config_profile(
    name: str = typer.Argument(..., help="Profile name"),
    profile_type: str = typer.Option(
        "custom",
        "--type", "-t",
        help="Profile type: production, fast, backtest, local, custom",
    ),
    profiles_dir: Path = typer.Option(
        Path("config/profiles"),
        "--dir", "-d",
        help="Profiles directory",
    ),
) -> None:
    """Create a new configuration profile."""
    path = create_profile(name, profile_type, profiles_dir)
    console.print(f"[green]Created profile: {path}[/green]")
    console.print(f"\nUse with: aia forecast --profile {name}")


@config_app.command("show")
def config_show(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Configuration profile"),
) -> None:
    """Show current configuration."""
    try:
        cfg = load_config(config_path=config, profile=profile)
    except FileNotFoundError as e:
        console.print(f"[red]Configuration not found: {e}[/red]")
        raise typer.Exit(1) from e

    # Create table
    table = Table(title="AIA Forecaster Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    # LLM
    table.add_row("LLM Provider", cfg.llm.provider.value)
    if cfg.llm.provider == LLMProvider.OPENAI:
        table.add_row("  Model", cfg.llm.openai.model)
    elif cfg.llm.provider == LLMProvider.ANTHROPIC:
        table.add_row("  Model", cfg.llm.anthropic.model)
    elif cfg.llm.provider == LLMProvider.OLLAMA:
        table.add_row("  Model", cfg.llm.ollama.model)
        table.add_row("  URL", cfg.llm.ollama.base_url)

    # Agents
    table.add_row("Agents", str(cfg.agents.num_agents))
    table.add_row("  Max Steps", str(cfg.agents.max_steps))

    # Aggregation
    table.add_row("Aggregation", cfg.aggregation.method.value)
    if "neyman" in cfg.aggregation.method.value:
        table.add_row("  Correlation", str(cfg.aggregation.neyman_correlation))

    # Calibration
    table.add_row("Calibration", cfg.calibration.method.value)

    # Markets
    platforms = ", ".join(p.value for p in cfg.markets.filters.platforms)
    table.add_row("Platforms", platforms)

    # Backtest
    if cfg.backtest.enabled:
        table.add_row("Backtest Mode", "Enabled")
        if cfg.backtest.cutoff_date:
            table.add_row("  Cutoff Date", str(cfg.backtest.cutoff_date))

    console.print(table)


# =============================================================================
# Main Commands
# =============================================================================


@app.command()
def pull(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Configuration profile"),
    override: list[str] | None = typer.Option(None, "--override", "-o", help="Override setting: key=value"),
    limit: int = typer.Option(200, "--limit", "-l", help="Max markets per platform"),
) -> None:
    """Pull markets from prediction market platforms."""
    cfg = load_config_with_options(config, profile, override or [])
    configure_logging(cfg.logging.level)
    logger = get_logger(cmd="pull")

    db = _init_db(cfg)
    connectors = _build_connectors(cfg)

    if not connectors:
        console.print("[yellow]No connectors configured. Check markets.filters.platforms in config.[/yellow]")
        raise typer.Exit(1)

    console.print(f"[blue]Pulling markets from {len(connectors)} platform(s)...[/blue]")

    with db.session() as s:
        repo = Repository(s)
        total_markets = 0

        for c in connectors:
            console.print(f"  {c.name()}...", end=" ")
            try:
                markets, _ = c.list_markets(limit=limit, cursor=None)
                binary_markets = [m for m in markets if m.market_type.value == "binary"]

                for m in binary_markets:
                    repo.upsert_market(m)
                    try:
                        snap = c.get_price_snapshot(m.market_id)
                        if snap is not None:
                            repo.insert_price_snapshot(snap)
                    except Exception:
                        pass

                total_markets += len(binary_markets)
                console.print(f"[green]{len(binary_markets)} markets[/green]")

            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                logger.error("pull_failed", connector=c.name(), error=str(e))

    console.print(f"\n[green]Done! Pulled {total_markets} markets total.[/green]")


@app.command()
def forecast(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Configuration profile"),
    override: list[str] | None = typer.Option(None, "--override", "-o", help="Override setting: key=value"),
    limit: int = typer.Option(None, "--limit", "-l", help="Max markets to forecast"),
    platform: str | None = typer.Option(None, "--platform", help="Filter to specific platform"),
    market_id: str | None = typer.Option(None, "--market", "-m", help="Forecast specific market ID"),
) -> None:
    """Generate forecasts for prediction markets."""
    cfg = load_config_with_options(config, profile, override or [])
    configure_logging(cfg.logging.level)
    logger = get_logger(cmd="forecast")

    # Use config limit if not overridden
    if limit is None:
        limit = cfg.markets.forecast_limit

    db = _init_db(cfg)
    connectors = {c.name(): c for c in _build_connectors(cfg)}
    forecaster = _build_forecaster(cfg)

    # Show configuration summary
    console.print(Panel(
        f"[cyan]LLM:[/cyan] {cfg.llm.provider.value} ({_get_model_name(cfg)})\n"
        f"[cyan]Agents:[/cyan] {cfg.agents.num_agents}\n"
        f"[cyan]Aggregation:[/cyan] {cfg.aggregation.method.value}\n"
        f"[cyan]Calibration:[/cyan] {cfg.calibration.method.value}",
        title="Forecast Configuration",
    ))

    with db.session() as s:
        repo = Repository(s)
        platform_enum = Platform(platform) if platform else None

        if market_id:
            # Single market lookup by (platform, market_id) — direct DB query
            # to avoid list_markets limit missing markets outside the top N.
            from sqlalchemy import select

            from aia_forecaster.storage.models import MarketRow
            stmt = select(MarketRow).where(MarketRow.market_id == market_id)
            if platform_enum is not None:
                stmt = stmt.where(MarketRow.platform == platform_enum.value)
            market_rows = list(s.execute(stmt).scalars().all())
        else:
            market_rows = repo.list_markets(platform=platform_enum, status="open", limit=limit)

        if not market_rows:
            console.print("[yellow]No markets found. Run 'aia pull' first.[/yellow]")
            raise typer.Exit(1)

        console.print(f"\n[blue]Forecasting {len(market_rows)} market(s)...[/blue]\n")

        for i, row in enumerate(market_rows, 1):
            conn = connectors.get(row.platform)
            if conn is None:
                continue

            console.print(f"[{i}/{len(market_rows)}] {row.title[:60]}...")

            market = Market(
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
                raw=row.raw_json,
            )

            price_row = repo.latest_price(platform=market.platform, market_id=market.market_id)
            price = None
            if price_row is not None:
                price = MarketPriceSnapshot(
                    platform=market.platform,
                    market_id=market.market_id,
                    ts=price_row.ts,
                    p_yes=price_row.p_yes,
                    raw=price_row.raw_json,
                )

            try:
                forecast_obj, run_record = forecaster.forecast_market(
                    repo=repo,
                    market=market,
                    price=price,
                    config_snapshot=cfg.model_dump(mode="json"),
                )
                repo.insert_run_record(run_record)
                repo.insert_forecast(forecast_obj)

                # Show result
                market_price = f" (market: {price.p_yes:.0%})" if price and price.p_yes else ""
                console.print(f"  → [green]{forecast_obj.p_yes_final:.1%}[/green]{market_price}")

            except Exception as e:
                console.print(f"  → [red]Error: {e}[/red]")
                logger.error("forecast_failed", market_id=market.market_id, error=str(e))

    console.print(f"\n[green]Done! Forecasted {len(market_rows)} markets.[/green]")


@app.command()
def track(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Configuration profile"),
    limit: int = typer.Option(200, "--limit", "-l", help="Max forecasts to check"),
) -> None:
    """Track forecast accuracy on resolved markets."""
    cfg = load_config_with_options(config, profile, [])
    configure_logging(cfg.logging.level)
    logger = get_logger(cmd="track")

    db = _init_db(cfg)
    connectors = {c.name(): c for c in _build_connectors(cfg)}

    with db.session() as s:
        repo = Repository(s)
        rows = repo.unresolved_forecasts(limit=limit)

        if not rows:
            console.print("[yellow]No unresolved forecasts to track.[/yellow]")
            return

        console.print(f"[blue]Checking {len(rows)} forecast(s) for resolution...[/blue]\n")

        ps: list[float] = []
        ys: list[int] = []
        resolved_count = 0

        for fc in rows:
            conn = connectors.get(fc.platform)
            if conn is None:
                continue

            try:
                resolved = conn.get_resolution(fc.market_id)
            except Exception as e:
                logger.warning("resolution_fetch_failed", market_id=fc.market_id, error=str(e))
                continue

            if resolved is None:
                continue

            resolved_count += 1
            y = 1 if resolved else 0
            p = float(fc.p_yes_final)

            ps.append(p)
            ys.append(y)

            ev = ForecastEvaluation(
                evaluation_id=repo.new_id("ev"),
                forecast_id=fc.forecast_id,
                platform=Platform(fc.platform),
                market_id=fc.market_id,
                evaluated_at=utc_now(),
                resolved=True,
                outcome=y,
                brier=brier_score(p, y),
                log_score=log_score(p, y),
                ece=None,
                sharpness=sharpness(p),
                horizon_hours=None,
            )
            repo.insert_evaluation(ev)

            result = "✓" if (p > 0.5 and y == 1) or (p < 0.5 and y == 0) else "✗"
            console.print(f"  {result} {fc.market_id[:20]}... p={p:.1%} outcome={'YES' if y else 'NO'}")

        if ps:
            avg_brier = sum(brier_score(p, y) for p, y in zip(ps, ys, strict=False)) / len(ps)
            ece_val = expected_calibration_error(ps, ys, n_bins=10)
            console.print(f"\n[green]Evaluated {resolved_count} forecasts[/green]")
            console.print(f"  Brier Score: {avg_brier:.4f}")
            console.print(f"  ECE: {ece_val:.4f}")
        else:
            console.print("[yellow]No forecasts resolved yet.[/yellow]")


@app.command()
def serve(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    host: str = typer.Option("127.0.0.1", "--host", help="Server host"),
    port: int = typer.Option(8501, "--port", help="Server port"),
) -> None:
    """Start the web dashboard."""
    cfg = load_config_with_options(config, None, [])
    configure_logging(cfg.logging.level)
    _init_db(cfg)

    app_path = Path(__file__).resolve().parent / "ui" / "streamlit_app.py"
    console.print(f"[green]Starting dashboard at http://{host}:{port}[/green]")

    cmd = [
        "streamlit", "run", str(app_path),
        "--server.address", host,
        "--server.port", str(port),
    ]
    subprocess.run(cmd, check=True)


@app.command()
def publish(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Configuration profile"),
    output: Path = typer.Option(Path("./output"), "--output", "-o", help="Output directory for artifacts"),
    markets_file: Path | None = typer.Option(None, "--markets", "-m", help="Markets config file (YAML)"),
    forecast: bool = typer.Option(False, "--forecast", "-f", help="Run forecasts before publishing"),
    limit: int = typer.Option(20, "--limit", "-l", help="Max markets to include"),
) -> None:
    """Generate static site artifacts (feed.json, market histories, etc.).

    This command generates JSON artifacts suitable for a static website:
    - feed.json: Latest forecasts for all tracked markets
    - markets/<id>/history.json: Per-market time series
    - markets/<id>/evidence.jsonl: Evidence ledger

    Example:
        aia publish --output ./public --forecast
    """
    import yaml

    cfg = load_config_with_options(config, profile, [])
    configure_logging(cfg.logging.level)
    logger = get_logger(cmd="publish")

    db = _init_db(cfg)
    connectors = {c.name(): c for c in _build_connectors(cfg)}
    publisher = FeedPublisher(output_dir=output, connectors=connectors)

    # Load markets config or use defaults
    markets: list[dict[str, Any]] = []
    if markets_file and markets_file.exists():
        with open(markets_file) as f:
            markets_cfg = yaml.safe_load(f)
            markets = markets_cfg.get("markets", [])
    else:
        # Default: get markets from database
        with db.session() as s:
            repo = Repository(s)
            market_rows = repo.list_markets(status="open", limit=limit)
            markets = [
                {"platform": r.platform, "market_id": r.market_id}
                for r in market_rows
            ]

    if not markets:
        console.print("[yellow]No markets found. Run 'aia pull' first or specify --markets.[/yellow]")
        raise typer.Exit(1)

    console.print(f"[blue]Publishing {len(markets)} market(s) to {output}[/blue]")

    # Run forecasts if requested
    if forecast:
        console.print("[cyan]Running forecasts first...[/cyan]")
        forecaster = _build_forecaster(cfg)

        with db.session() as s:
            repo = Repository(s)
            for market_cfg in markets:
                platform = Platform(market_cfg["platform"])
                market_id = market_cfg["market_id"]

                # Check if update needed
                market_rows = [
                    r for r in repo.list_markets(platform=platform, limit=1000)
                    if r.market_id == market_id
                ]
                if not market_rows:
                    continue

                row = market_rows[0]
                resolution_date = row.close_time

                if not publisher.needs_update(market_id, platform.value, resolution_date):
                    console.print(f"  [dim]Skipping {market_id} (up to date)[/dim]")
                    continue

                console.print(f"  Forecasting {market_id}...")

                market = Market(
                    platform=platform,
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
                    raw=row.raw_json,
                )

                price_row = repo.latest_price(platform=platform, market_id=market_id)
                price = None
                if price_row is not None:
                    price = MarketPriceSnapshot(
                        platform=platform,
                        market_id=market_id,
                        ts=price_row.ts,
                        p_yes=price_row.p_yes,
                        raw=price_row.raw_json,
                    )

                try:
                    forecast_obj, run_record = forecaster.forecast_market(
                        repo=repo,
                        market=market,
                        price=price,
                        config_snapshot=cfg.model_dump(mode="json"),
                    )
                    repo.insert_run_record(run_record)
                    repo.insert_forecast(forecast_obj)

                    # Update market history
                    publisher.update_market_history(
                        platform=platform.value,
                        market_id=market_id,
                        question=market.title,
                        market_probability=price.p_yes if price else None,
                        aia_probability=forecast_obj.p_yes_final,
                        aia_confidence=forecast_obj.supervisor_confidence,
                        resolution_date=resolution_date,
                    )

                    # Append evidence
                    publisher.append_evidence(platform.value, market_id, forecast_obj)

                    console.print(f"    → [green]{forecast_obj.p_yes_final:.1%}[/green]")

                except Exception as e:
                    console.print(f"    → [red]Error: {e}[/red]")
                    logger.error("forecast_failed", market_id=market_id, error=str(e))

    # Generate and write feed
    with db.session() as s:
        repo = Repository(s)
        feed = publisher.generate_feed(repo, markets)
        feed_path = publisher.write_feed(feed)

    console.print(f"\n[green]Published {len(feed.markets)} markets to {output}[/green]")
    console.print(f"  → {feed_path}")


@app.command()
def markets(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Configuration profile"),
    platform: str | None = typer.Option(None, "--platform", help="Filter by platform"),
    limit: int = typer.Option(20, "--limit", "-l", help="Max markets to show"),
    series: str | None = typer.Option(None, "--series", "-s", help="Kalshi series ticker"),
) -> None:
    """List available markets from connectors.

    Shows markets available for forecasting from connected platforms.
    If --platform is specified, creates connector directly (no config needed).

    Example:
        aia markets --platform kalshi --series KXFED
        aia markets --platform manifold --limit 10
    """
    cfg = load_config_with_options(config, profile, [])
    configure_logging(cfg.logging.level)

    # Build connectors - either from config or directly for specified platform
    connectors: list[Any] = []
    if platform:
        # Direct connector creation for specified platform
        if platform == "kalshi":
            connectors.append(KalshiConnector(
                base_url="https://api.elections.kalshi.com/trade-api/v2"
            ))
        elif platform == "manifold":
            connectors.append(ManifoldConnector(
                base_url="https://api.manifold.markets/v0"
            ))
        elif platform == "polymarket":
            connectors.append(PolymarketGammaConnector(
                base_url="https://gamma-api.polymarket.com"
            ))
    else:
        connectors = _build_connectors(cfg)

    table = Table(title="Available Markets")
    table.add_column("Platform", style="cyan")
    table.add_column("ID", style="dim")
    table.add_column("Prob", justify="right", style="green")
    table.add_column("Question", max_width=50)

    for conn in connectors:
        try:
            if conn.name() == "kalshi" and series:
                # Use series filter for Kalshi
                if isinstance(conn, KalshiConnector):
                    market_list, _ = conn.list_markets(limit=limit, series_ticker=series)
            else:
                market_list, _ = conn.list_markets(limit=limit)

            for m in market_list:
                # Get probability
                prob = "N/A"
                if hasattr(conn, "_extract_yes_mid"):
                    p = conn._extract_yes_mid(m.raw)
                    if p is not None:
                        prob = f"{p:.0%}"
                elif m.raw.get("probability"):
                    prob = f"{m.raw['probability']:.0%}"

                table.add_row(
                    conn.name(),
                    m.market_id[:25],
                    prob,
                    m.title[:50],
                )
        except Exception as e:
            console.print(f"[red]Error listing {conn.name()}: {e}[/red]")

    console.print(table)


@app.command("run-daily")
def run_daily(
    config: Path = typer.Option(..., "--config", "-c", help="Runner TOML config path"),
    mode: list[str] | None = typer.Option(None, "--mode", help="Run only these modes (repeatable)"),
    skip_pull: bool = typer.Option(False, "--skip-pull", help="Skip the market pull step"),
    use_tracked: bool = typer.Option(False, "--use-tracked", help="Fetch markets from the tracked-portfolio API"),
    list_markets: bool = typer.Option(False, "--list-markets", help="Preview selection and exit"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip forecasts and uploads"),
) -> None:
    """Run a full daily cycle: select markets → pull → forecast → emit to sinks.

    The runner config (TOML) layers selection rules, profile overrides, and
    sink targets on top of the main AIAConfig. See ``runner.example.toml``.
    """
    from aia_forecaster.runner import load_runner_config
    from aia_forecaster.runner.cycle import run_daily_cycle
    from aia_forecaster.runner.selection import build_default_selectors, merge_selections
    from aia_forecaster.runner.sinks import ForecastSink
    from aia_forecaster.runner.sinks.http_ingest import HttpIngestSink

    runner_cfg = load_runner_config(config)

    if list_markets:
        cfg = load_config(config_path=runner_cfg.aia_config_path, profile=runner_cfg.base_profile)
        configure_logging(cfg.logging.level)
        db = init_db(cfg)
        with db.session() as session:
            repo = Repository(session)
            modes = set(mode or runner_cfg.profiles.keys())
            selectors = build_default_selectors(runner_cfg, repo=repo, modes=modes, use_tracked=use_tracked)
            selections = [s.select() for s in selectors]
            markets = merge_selections(selections, skip_markets=runner_cfg.skip_markets)

        table = Table(title="Selected markets")
        table.add_column("Platform", style="cyan")
        table.add_column("Market ID", style="dim")
        table.add_column("Mode", style="green")
        table.add_column("Priority", justify="right")
        for m in markets:
            table.add_row(m.platform, m.market_id, m.mode, str(m.priority))
        console.print(table)
        console.print(f"\n[blue]{len(markets)} market(s) would be forecasted[/blue]")
        return

    sinks: list[ForecastSink] = []
    if runner_cfg.ingest is not None:
        sinks.append(HttpIngestSink(runner_cfg.ingest, dry_run=dry_run))

    cfg = load_config(config_path=runner_cfg.aia_config_path, profile=runner_cfg.base_profile)
    configure_logging(cfg.logging.level)

    results = run_daily_cycle(
        runner_config=runner_cfg,
        sinks=sinks,
        modes=mode,
        skip_pull=skip_pull,
        use_tracked=use_tracked,
        dry_run=dry_run,
    )

    succeeded = sum(1 for r in results if r.error is None and r.forecast_id is not None)
    failed = sum(1 for r in results if r.error is not None)
    console.print(
        f"\n[green]{succeeded} forecasted[/green], "
        f"[red]{failed} errored[/red], "
        f"[dim]{len(results)} total[/dim]"
    )
    for r in results:
        prob = f"{r.p_yes_final:.1%}" if r.p_yes_final is not None else "-"
        status = r.error or "ok"
        console.print(f"  {r.market.market_id}: {prob} ({status})")


@app.command()
def api(
    config: Path | None = typer.Option(None, "--config", "-c", help="Configuration file"),
    host: str = typer.Option("0.0.0.0", "--host", help="Host to bind to"),
    port: int = typer.Option(8000, "--port", help="Port to bind to"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development"),
    cors_origins: str = typer.Option("*", "--cors-origins", help="Comma-separated CORS origins"),
) -> None:
    """Run the REST API server."""
    import uvicorn

    from aia_forecaster.api import create_app

    cfg = load_config_with_options(config, profile=None, overrides=[])
    configure_logging(cfg.logging.level)
    logger = get_logger(cmd="api")

    origins = [o.strip() for o in cors_origins.split(",") if o.strip()]
    api_app = create_app(cors_origins=origins)

    logger.info("api_server_starting", host=host, port=port, cors_origins=origins)
    console.print(f"[green]Starting API server at http://{host}:{port}[/green]")

    uvicorn.run(api_app, host=host, port=port, reload=reload, log_level="info")


@app.command()
def version() -> None:
    """Show version information."""
    from aia_forecaster import __version__
    console.print(f"AIA Forecaster v{__version__}")


# =============================================================================
# Helpers
# =============================================================================


def _get_model_name(config: AIAConfig) -> str:
    """Get current model name from config."""
    if config.llm.provider == LLMProvider.OPENAI:
        return config.llm.openai.model
    elif config.llm.provider == LLMProvider.ANTHROPIC:
        return config.llm.anthropic.model
    elif config.llm.provider == LLMProvider.OLLAMA:
        return config.llm.ollama.model
    return "mock"


# =============================================================================
# Entry Point
# =============================================================================


def _load_dotenv() -> None:
    """Load the repo-root .env so `aia` reads the same config as the notebooks.

    Best-effort: python-dotenv ships with the workshop env (the `notebooks`
    extra). If it is absent (system-only install), this is a no-op and the
    classic `set -a; source .env; set +a` still works. Never overrides a
    variable already set in the environment.
    """
    try:
        from dotenv import find_dotenv, load_dotenv
    except ModuleNotFoundError:
        return
    load_dotenv(find_dotenv(usecwd=True))


def main() -> None:
    """Main entry point."""
    _load_dotenv()
    app()


if __name__ == "__main__":
    main()
