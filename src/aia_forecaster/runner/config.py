"""Runner configuration: TOML schema and loader.

The runner config layers on top of ``AIAConfig``. It captures runner-level
concerns (market selection rules, sink targets, per-mode profile overrides)
that don't belong in the forecaster's own config.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunnerProfile:
    """Per-mode overrides applied on top of the runner's base profile."""

    name: str
    overrides: dict[str, Any]
    upload_enabled: bool = True
    base_profile: str | None = None


@dataclass(frozen=True)
class RunnerSeries:
    """A market series to track (e.g. ``KXFED``, ``KXCPIYOY``).

    The runner queries the local DB for open markets matching the prefix and
    selects the most uncertain ones (nearest to 50% probability).
    """

    platform: str
    series_prefix: str
    mode: str
    max_markets: int = 3
    category: str = "economics"
    priority: int = 10
    is_featured: bool = True
    min_probability: int = 10  # 0-100 scale (Kalshi yes_ask units)
    max_probability: int = 90
    max_horizon_days: int | None = None  # drop markets resolving beyond this


@dataclass(frozen=True)
class RunnerMarket:
    """A specific market selected for a runner cycle."""

    platform: str
    market_id: str
    mode: str
    category: str = "economics"
    priority: int = 0
    is_featured: bool = False


@dataclass(frozen=True)
class IngestConfig:
    """Optional HTTP ingest sink — POSTs forecasts to an external service."""

    url: str
    api_key: str
    timeout_seconds: float = 30.0
    tracked_url: str | None = None


@dataclass(frozen=True)
class PublishConfig:
    """Optional static-artifact sink — writes JSON feeds to a directory."""

    output_dir: Path


@dataclass(frozen=True)
class RunnerConfig:
    base_profile: str
    aia_config_path: Path | None
    pull_limit: int
    profiles: dict[str, RunnerProfile]
    markets: list[RunnerMarket]
    series: list[RunnerSeries] = field(default_factory=list)
    skip_markets: frozenset[str] = field(default_factory=frozenset)
    ingest: IngestConfig | None = None
    publish: PublishConfig | None = None


def load_runner_config(path: str | Path) -> RunnerConfig:
    """Load a runner config from TOML.

    Resolves environment variables for the ingest API key. Returns a frozen
    ``RunnerConfig``.
    """
    config_path = Path(path)
    with config_path.open("rb") as fp:
        data = tomllib.load(fp)

    runner_data = data.get("runner", {})
    profile_data = data.get("profiles", {})

    profiles = {
        name: RunnerProfile(
            name=name,
            overrides=values.get("overrides", {}),
            upload_enabled=values.get("upload_enabled", True),
            base_profile=values.get("base_profile"),
        )
        for name, values in profile_data.items()
    }

    markets = [
        RunnerMarket(
            platform=m["platform"],
            market_id=m["market_id"],
            mode=m["mode"],
            category=m.get("category", "economics"),
            priority=m.get("priority", 0),
            is_featured=m.get("is_featured", False),
        )
        for m in data.get("markets", [])
    ]

    series_list = [
        RunnerSeries(
            platform=s["platform"],
            series_prefix=s["series_prefix"],
            mode=s["mode"],
            max_markets=s.get("max_markets", 3),
            category=s.get("category", "economics"),
            priority=s.get("priority", 10),
            is_featured=s.get("is_featured", True),
            min_probability=s.get("min_probability", 10),
            max_probability=s.get("max_probability", 90),
            max_horizon_days=s.get("max_horizon_days"),
        )
        for s in data.get("series", [])
    ]

    ingest = None
    if "ingest" in data:
        ingest_data = data["ingest"]
        ingest = IngestConfig(
            url=ingest_data["url"],
            api_key=_read_env_key(ingest_data["api_key_env"]),
            timeout_seconds=ingest_data.get("timeout_seconds", 30.0),
            tracked_url=ingest_data.get("tracked_url"),
        )

    publish = None
    if "publish" in data:
        publish = PublishConfig(output_dir=Path(data["publish"]["output_dir"]))

    aia_config_path = (
        Path(runner_data["aia_config_path"]) if "aia_config_path" in runner_data else None
    )

    return RunnerConfig(
        base_profile=runner_data.get("base_profile", "local"),
        aia_config_path=aia_config_path,
        pull_limit=runner_data.get("pull_limit", 200),
        profiles=profiles,
        markets=markets,
        series=series_list,
        skip_markets=frozenset(runner_data.get("skip_markets", [])),
        ingest=ingest,
        publish=publish,
    )


def _read_env_key(env_name: str) -> str:
    value = os.environ.get(env_name, "")
    if not value:
        raise ValueError(f"Environment variable {env_name} is required")
    return value
