"""Tests for horizon filtering, event dedupe, and per-category featured cap."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from aia_forecaster.runner.config import RunnerMarket, RunnerSeries
from aia_forecaster.runner.selection import (
    SeriesSelector,
    cap_featured_per_category,
)

NOW = datetime(2026, 6, 16, tzinfo=UTC)


class _Row:
    def __init__(self, market_id, raw_json):
        self.market_id = market_id
        self.raw_json = raw_json


def _raw(yes, days, event):
    exp = (NOW + timedelta(days=days)).isoformat().replace("+00:00", "Z")
    return {"yes_ask": yes, "expiration_time": exp, "event_ticker": event}


class _FakeRepo:
    def __init__(self, rows):
        self._rows = rows

    def list_markets_in_series(self, platform, series_prefix, status):
        return self._rows


def _series(**kw):
    base = dict(
        platform="kalshi", series_prefix="KXFED", mode="daily",
        max_markets=1, category="fed_rates", min_probability=15, max_probability=85,
    )
    base.update(kw)
    return RunnerSeries(**base)


def _select(rows, **series_kw):
    sel = SeriesSelector([_series(**series_kw)], repo=_FakeRepo(rows), modes={"daily"})
    return [m.market_id for m in sel._select_one(_series(**series_kw), NOW)]


def test_horizon_filter_drops_far_out_markets():
    rows = [
        _Row("KXFED-26SEP-T3", _raw(50, 90, "KXFED-26SEP")),    # near, uncertain
        _Row("KXFED-27MAR-T3", _raw(50, 280, "KXFED-27MAR")),   # far, uncertain
    ]
    picked = _select(rows, max_markets=5, max_horizon_days=180)
    assert picked == ["KXFED-26SEP-T3"]


def test_no_horizon_cap_keeps_far_out():
    rows = [_Row("KXFED-27MAR-T3", _raw(50, 280, "KXFED-27MAR"))]
    assert _select(rows, max_markets=5, max_horizon_days=None) == ["KXFED-27MAR-T3"]


def test_event_dedupe_keeps_one_strike_per_meeting():
    # Three strikes of the SAME meeting; only the most uncertain survives.
    rows = [
        _Row("KXFED-26SEP-T3.00", _raw(52, 90, "KXFED-26SEP")),  # |52-50|=2 (best)
        _Row("KXFED-26SEP-T3.25", _raw(70, 90, "KXFED-26SEP")),
        _Row("KXFED-26SEP-T2.75", _raw(30, 90, "KXFED-26SEP")),
    ]
    assert _select(rows, max_markets=5) == ["KXFED-26SEP-T3.00"]


def test_probability_band_excludes_certain_markets():
    rows = [
        _Row("KXFED-26SEP-T9", _raw(96, 90, "KXFED-26SEP")),  # out of 15-85 band
        _Row("KXFED-26DEC-T3", _raw(55, 90, "KXFED-26DEC")),  # in band
    ]
    assert _select(rows, max_markets=5) == ["KXFED-26DEC-T3"]


def test_cap_featured_per_category_demotes_extras():
    def mk(mid, cat, feat):
        return RunnerMarket(
            platform="kalshi", market_id=mid, mode="daily",
            category=cat, is_featured=feat,
        )

    markets = [
        mk("fed1", "fed_rates", True),
        mk("fed2", "fed_rates", True),   # demote
        mk("fed3", "fed_rates", True),   # demote
        mk("infl", "inflation", True),
        mk("bg", "gdp", False),          # untouched non-featured
    ]
    capped = cap_featured_per_category(markets, max_per_category=1)
    featured = {m.market_id for m in capped if m.is_featured}
    assert featured == {"fed1", "infl"}
    # order and membership preserved
    assert [m.market_id for m in capped] == ["fed1", "fed2", "fed3", "infl", "bg"]
