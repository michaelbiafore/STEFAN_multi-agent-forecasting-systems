"""Contract test for the website's forecast-ingest payload shape.

Pins the keys, types, and decimal precision the website's
``ForecastIngestPayloadSerializer`` expects. Schema drift on the consumer
side fails this test on the producer side, before a single forecast is
attempted in production.

Source of truth (consumer side):
``~/ml4t/website/apps/forecasts/serializers.py:ForecastIngestPayloadSerializer``.
Update both together when fields change.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from aia_forecaster.runner.config import RunnerMarket
from aia_forecaster.runner.sinks.ingest_payload import build_ingest_payload
from aia_forecaster.runner.types import ForecastBundle

REQUIRED_TOP_LEVEL = {"market", "probability", "model_name", "created_at"}
REQUIRED_MARKET = {"platform", "platform_id", "question"}

OPTIONAL_TOP_LEVEL_WITH_DEFAULTS = {
    "confidence",
    "reasoning",
    "framework",
    "search_actions",
    "reasoning_steps",
    "specialist_analyses",
    "input_tokens",
    "output_tokens",
    "search_queries",
    "duration_seconds",
    "market_price_at_forecast",
    "source_run_id",
    "profile_name",
}


@pytest.fixture
def bundle() -> ForecastBundle:
    return ForecastBundle(
        forecast_id="fc_abc123",
        run_id="run_def456",
        platform="kalshi",
        market_id="KXFED-26MAY-T4.50",
        question="Will the Fed funds rate be 4.50% on the May 2026 meeting?",
        created_at=datetime(2026, 5, 7, 4, 30, tzinfo=UTC),
        p_yes_final=0.7321,
        market_p_yes_at_forecast=0.65,
        rationale_short="Strong recent CPI prints and dot plot guidance support.",
        market_title="Fed funds rate target after May 2026 FOMC",
        market_description="Resolves YES if the upper bound is exactly 4.50%.",
        market_status="open",
        close_time=datetime(2026, 5, 28, 18, 0, tzinfo=UTC),
        resolution=None,
        market_raw_json={
            "yes_ask": 65,
            "last_price": 65,
            "volume_24h": 1234.56,
            "liquidity_dollars": 5678.90,
        },
        artifacts_json={
            "supervisor_confidence": "high",
            "agent_outputs": [
                {"agent_id": "a1", "p_yes": 0.71, "confidence": 0.8, "sentiment": "neutral"},
                {"agent_id": "a2", "p_yes": 0.74, "confidence": 0.75, "sentiment": "neutral"},
            ],
        },
        run_record_json={
            "config_snapshot": {
                "llm": {"provider": "anthropic", "anthropic": {"model": "claude-sonnet-4-6"}},
            },
            "total_token_usage": {"input_tokens": 12345, "output_tokens": 678},
            "total_search_queries": 9,
            "duration_seconds": 234.56,
        },
    )


@pytest.fixture
def market() -> RunnerMarket:
    return RunnerMarket(
        platform="kalshi",
        market_id="KXFED-26MAY-T4.50",
        mode="daily",
        category="fed_rates",
        priority=20,
        is_featured=True,
    )


def test_required_top_level_keys_present(bundle, market):
    payload = build_ingest_payload(bundle, market)
    missing = REQUIRED_TOP_LEVEL - set(payload.keys())
    assert not missing, f"missing required top-level keys: {missing}"


def test_required_market_keys_present(bundle, market):
    payload = build_ingest_payload(bundle, market)
    missing = REQUIRED_MARKET - set(payload["market"].keys())
    assert not missing, f"missing required market keys: {missing}"


def test_optional_keys_emitted_with_defaults(bundle, market):
    """Producer should emit every optional key, not rely on serializer defaults.

    This protects against silent regressions where a server-side default
    masks a producer bug.
    """
    payload = build_ingest_payload(bundle, market)
    missing = OPTIONAL_TOP_LEVEL_WITH_DEFAULTS - set(payload.keys())
    assert not missing, f"optional keys not emitted: {missing}"


def test_probability_decimal_precision(bundle, market):
    payload = build_ingest_payload(bundle, market)
    # Serializer is DecimalField(max_digits=5, decimal_places=4) — must round-trip.
    parsed = Decimal(payload["probability"])
    assert parsed.as_tuple().exponent == -4
    assert Decimal("0") <= parsed <= Decimal("1")


def test_market_price_decimal_precision(bundle, market):
    payload = build_ingest_payload(bundle, market)
    parsed = Decimal(payload["market_price_at_forecast"])
    assert parsed.as_tuple().exponent == -4


def test_volume_and_liquidity_two_dp(bundle, market):
    payload = build_ingest_payload(bundle, market)
    # Serializer is DecimalField(decimal_places=2).
    for field_name in ("volume_24h", "liquidity"):
        value = payload["market"][field_name]
        assert value is not None
        parsed = Decimal(value)
        assert parsed.as_tuple().exponent == -2, f"{field_name} not 2dp: {value}"


def test_duration_two_dp(bundle, market):
    payload = build_ingest_payload(bundle, market)
    parsed = Decimal(payload["duration_seconds"])
    assert parsed.as_tuple().exponent == -2


def test_outcome_uses_int_or_none(bundle, market):
    payload = build_ingest_payload(bundle, market)
    outcome = payload["market"]["outcome"]
    assert outcome is None or outcome in (0, 1)


def test_token_counts_are_int(bundle, market):
    payload = build_ingest_payload(bundle, market)
    assert isinstance(payload["input_tokens"], int)
    assert isinstance(payload["output_tokens"], int)
    assert isinstance(payload["search_queries"], int)


def test_model_name_resolved_from_run_record(bundle, market):
    payload = build_ingest_payload(bundle, market)
    assert payload["model_name"] == "claude-sonnet-4-6"


def test_model_name_falls_back_to_mode_when_missing(bundle, market):
    bundle_no_provider = ForecastBundle(
        **{**bundle.__dict__, "run_record_json": {}}
    )
    payload = build_ingest_payload(bundle_no_provider, market)
    assert payload["model_name"] == "daily"


def test_specialist_analyses_shape(bundle, market):
    payload = build_ingest_payload(bundle, market)
    analyses = payload["specialist_analyses"]
    assert isinstance(analyses, list)
    assert len(analyses) == 2
    for entry in analyses:
        assert set(entry.keys()) == {"agent_id", "probability", "confidence", "sentiment"}


def test_created_at_is_iso_string(bundle, market):
    payload = build_ingest_payload(bundle, market)
    # Server expects DateTimeField — ISO 8601 string parses cleanly.
    parsed = datetime.fromisoformat(payload["created_at"])
    assert parsed == bundle.created_at


def test_is_active_reflects_market_status(bundle, market):
    # Open status with a future resolution time → live.
    future = datetime.now(UTC) + timedelta(days=30)
    open_bundle = ForecastBundle(**{**bundle.__dict__, "close_time": future})
    assert build_ingest_payload(open_bundle, market)["market"]["is_active"] is True

    # Non-open status → inactive.
    closed_bundle = ForecastBundle(**{**bundle.__dict__, "market_status": "closed"})
    assert build_ingest_payload(closed_bundle, market)["market"]["is_active"] is False


def test_is_active_false_when_past_close_time_despite_open_status(bundle, market):
    # Kalshi lags: status stays "open" after a market has resolved. A past
    # close_time must override the stale status so the website stops listing it.
    past = datetime.now(UTC) - timedelta(days=12)
    stale = ForecastBundle(
        **{**bundle.__dict__, "market_status": "open", "close_time": past}
    )
    assert build_ingest_payload(stale, market)["market"]["is_active"] is False


def test_is_active_true_when_open_and_no_close_time(bundle, market):
    # Undated markets (no close_time) fall back to the source status.
    undated = ForecastBundle(
        **{**bundle.__dict__, "market_status": "open", "close_time": None}
    )
    assert build_ingest_payload(undated, market)["market"]["is_active"] is True
