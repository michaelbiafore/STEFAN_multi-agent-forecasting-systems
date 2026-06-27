"""Runner config + selection unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from aia_forecaster.runner.config import RunnerMarket, RunnerSeries, load_runner_config
from aia_forecaster.runner.selection import (
    SeriesSelector,
    StaticSelector,
    merge_selections,
)
from aia_forecaster.schemas.markets import Market, MarketStatus, MarketType, Platform


@pytest.fixture
def kalshi_markets():
    """Three open KXFED markets at different uncertainty levels."""

    def make(market_id: str, yes_ask: int) -> Market:
        return Market(
            platform=Platform.kalshi,
            market_id=market_id,
            title=f"Kalshi {market_id}",
            description="",
            url=None,
            market_type=MarketType.binary,
            status=MarketStatus.open,
            open_time=None,
            close_time=None,
            resolution_time=None,
            resolution=None,
            outcomes=[],
            raw={"yes_ask": yes_ask, "last_price": yes_ask},
        )

    return [
        make("KXFED-26MAY-T4.50", 50),  # max uncertainty
        make("KXFED-26MAY-T4.75", 5),   # near-cert NO, filtered out
        make("KXFED-26MAY-T4.25", 65),  # mid-band, picked
        make("KXFED-26JUN-T4.50", 30),  # mid-band, picked
        make("KXOTHER-99", 50),         # different series, ignored
    ]


def test_series_selector_picks_nearest_to_50(kalshi_markets, tmp_path):
    from aia_forecaster.storage import Database, Repository

    db = Database(f"sqlite:///{tmp_path / 'aia.db'}")
    db.create_all()
    with db.session() as session:
        repo = Repository(session)
        for market in kalshi_markets:
            repo.upsert_market(market)

    series = RunnerSeries(
        platform="kalshi",
        series_prefix="KXFED",
        mode="daily",
        max_markets=2,
        min_probability=10,
        max_probability=90,
    )

    with db.session() as session:
        repo = Repository(session)
        selector = SeriesSelector([series], repo=repo, modes={"daily"})
        picked = selector.select()

    market_ids = [m.market_id for m in picked]
    # Event dedupe collapses the two 26MAY strikes (same meeting) to the most
    # uncertain one (T4.50→0 beats T4.25→15), so we get one market per meeting:
    # 26MAY-T4.50 (dist 0) then 26JUN-T4.50 (dist 20).
    assert market_ids == ["KXFED-26MAY-T4.50", "KXFED-26JUN-T4.50"]


def test_series_selector_skips_modes_not_requested(kalshi_markets, tmp_path):
    from aia_forecaster.storage import Database, Repository

    db = Database(f"sqlite:///{tmp_path / 'aia.db'}")
    db.create_all()
    with db.session() as session:
        repo = Repository(session)
        for market in kalshi_markets:
            repo.upsert_market(market)

    series = RunnerSeries(
        platform="kalshi", series_prefix="KXFED", mode="deep", max_markets=2
    )

    with db.session() as session:
        repo = Repository(session)
        selector = SeriesSelector([series], repo=repo, modes={"daily"})
        assert selector.select() == []


def test_static_selector_filters_by_mode():
    markets = [
        RunnerMarket(platform="polymarket", market_id="A", mode="daily"),
        RunnerMarket(platform="polymarket", market_id="B", mode="deep"),
    ]
    assert [m.market_id for m in StaticSelector(markets, {"daily"}).select()] == ["A"]


def test_merge_selections_dedupes_and_skips():
    a = [RunnerMarket(platform="kalshi", market_id="X", mode="daily")]
    b = [
        RunnerMarket(platform="kalshi", market_id="X", mode="daily"),  # dupe
        RunnerMarket(platform="kalshi", market_id="Y", mode="daily"),
        RunnerMarket(platform="kalshi", market_id="Z", mode="daily"),  # skipped
    ]
    merged = merge_selections([a, b], skip_markets=frozenset({"Z"}))
    assert [m.market_id for m in merged] == ["X", "Y"]


def test_merge_selections_earlier_source_wins():
    a = [RunnerMarket(platform="kalshi", market_id="X", mode="deep", priority=99)]
    b = [RunnerMarket(platform="kalshi", market_id="X", mode="daily", priority=0)]
    merged = merge_selections([a, b])
    assert len(merged) == 1
    assert merged[0].mode == "deep"
    assert merged[0].priority == 99


def test_load_runner_config_minimal(tmp_path):
    config_path = tmp_path / "runner.toml"
    config_path.write_text(
        """
[runner]
base_profile = "local"
pull_limit = 50

[profiles.daily]
upload_enabled = true
overrides = { "agents.num_agents" = 3 }

[[series]]
platform = "kalshi"
series_prefix = "KXFED"
mode = "daily"
max_markets = 3
"""
    )
    cfg = load_runner_config(config_path)
    assert cfg.base_profile == "local"
    assert cfg.pull_limit == 50
    assert cfg.ingest is None
    assert cfg.publish is None
    assert "daily" in cfg.profiles
    assert cfg.profiles["daily"].overrides == {"agents.num_agents": 3}
    assert len(cfg.series) == 1
    assert cfg.series[0].series_prefix == "KXFED"


def test_load_runner_config_with_ingest_reads_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_INGEST_KEY", "secret-token-xyz")
    config_path = tmp_path / "runner.toml"
    config_path.write_text(
        """
[runner]
base_profile = "deepseek"

[profiles.daily]
overrides = {}

[ingest]
url = "https://example.com/api/ingest/"
api_key_env = "MY_INGEST_KEY"
tracked_url = "https://example.com/api/tracked/"
"""
    )
    cfg = load_runner_config(config_path)
    assert cfg.ingest is not None
    assert cfg.ingest.url == "https://example.com/api/ingest/"
    assert cfg.ingest.api_key == "secret-token-xyz"
    assert cfg.ingest.tracked_url == "https://example.com/api/tracked/"


def test_load_runner_config_missing_env_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("DOES_NOT_EXIST", raising=False)
    config_path = tmp_path / "runner.toml"
    config_path.write_text(
        """
[runner]
base_profile = "local"

[profiles.daily]
overrides = {}

[ingest]
url = "https://example.com/api/ingest/"
api_key_env = "DOES_NOT_EXIST"
"""
    )
    with pytest.raises(ValueError, match="DOES_NOT_EXIST"):
        load_runner_config(config_path)


def test_example_runner_toml_loads():
    """The committed runner.example.toml must always load successfully."""
    repo_root = Path(__file__).resolve().parents[2]
    example = repo_root / "runner.example.toml"
    assert example.exists()
    # The example has no [ingest] block by default, so no env vars required.
    cfg = load_runner_config(example)
    assert cfg.base_profile  # non-empty
    assert "daily" in cfg.profiles
    assert len(cfg.series) >= 1
