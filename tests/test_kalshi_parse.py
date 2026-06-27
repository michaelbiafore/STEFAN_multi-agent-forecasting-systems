"""Unit tests for KalshiConnector._parse_market timestamp extraction."""

from datetime import UTC, datetime

from aia_forecaster.connectors.kalshi import KalshiConnector, _parse_dt
from aia_forecaster.schemas.markets import MarketStatus


def test_parse_dt_handles_z_suffix_and_junk():
    assert _parse_dt("2026-05-07T14:00:00Z") == datetime(2026, 5, 7, 14, 0, tzinfo=UTC)
    assert _parse_dt(None) is None
    assert _parse_dt("") is None
    assert _parse_dt("not-a-date") is None


def test_parse_market_extracts_resolution_and_open_times():
    item = {
        "ticker": "KXFED-26",
        "title": "Will the upper bound of the federal funds rate be above 3.00%?",
        "status": "active",
        "open_time": "2025-10-06T14:00:00Z",
        "close_time": "2027-01-27T18:55:00Z",
        "expiration_time": "2027-02-03T19:05:00Z",
        "latest_expiration_time": "2027-02-03T19:05:00Z",
    }
    market = KalshiConnector._parse_market(item)
    assert market.status == MarketStatus.open
    assert market.open_time == datetime(2025, 10, 6, 14, 0, tzinfo=UTC)
    # close_time should reflect the resolution (expiration), not trading close.
    assert market.close_time == datetime(2027, 2, 3, 19, 5, tzinfo=UTC)
    assert market.resolution_time is None  # only set once resolved


def test_parse_market_falls_back_to_close_time_when_no_expiration():
    item = {"ticker": "X", "title": "t", "status": "open", "close_time": "2026-06-04T14:00:00Z"}
    market = KalshiConnector._parse_market(item)
    assert market.close_time == datetime(2026, 6, 4, 14, 0, tzinfo=UTC)


def test_parse_market_sets_resolution_time_when_settled():
    item = {
        "ticker": "Y",
        "title": "t",
        "status": "settled",
        "result": "yes",
        "expiration_time": "2026-05-07T14:00:00Z",
        "settled_time": "2026-05-07T15:00:00Z",
    }
    market = KalshiConnector._parse_market(item)
    assert market.status == MarketStatus.resolved
    assert market.resolution is True
    assert market.resolution_time == datetime(2026, 5, 7, 15, 0, tzinfo=UTC)
