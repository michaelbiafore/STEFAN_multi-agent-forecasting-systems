"""Map a ``ForecastBundle`` to the website's ingest API JSON shape.

The payload contract is owned by the website's ``apps/forecasts/serializers.py``.
A contract test pins the keys and types so drift fails fast on the producer
side rather than at runtime in production.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from aia_forecaster.runner.config import RunnerMarket
from aia_forecaster.runner.sanitize import extract_model_name
from aia_forecaster.runner.types import ForecastBundle


def build_ingest_payload(
    bundle: ForecastBundle, market: RunnerMarket
) -> dict[str, Any]:
    """Convert a forecast bundle to the website ingest payload shape."""
    metrics = _extract_market_metrics(bundle.market_raw_json)

    market_price = bundle.market_p_yes_at_forecast
    if market_price is None:
        for field in ("yes_ask_dollars", "last_price_dollars"):
            val = bundle.market_raw_json.get(field)
            if val is not None:
                market_price = float(val)
                break

    model_name = extract_model_name(bundle.run_record_json) or market.mode

    agent_outputs = bundle.artifacts_json.get("agent_outputs", []) or []
    specialist_analyses = [
        {
            "agent_id": agent.get("agent_id"),
            "probability": agent.get("p_yes"),
            "confidence": agent.get("confidence"),
            "sentiment": agent.get("sentiment"),
        }
        for agent in agent_outputs
    ]

    return {
        "market": {
            "platform": bundle.platform,
            "platform_id": bundle.market_id,
            "question": bundle.market_title,
            "description": bundle.market_description,
            "category": market.category,
            "current_price": _decimal_str(market_price),
            "volume_24h": metrics["volume_24h"],
            "liquidity": metrics["liquidity"],
            "end_date": _iso(bundle.close_time),
            "outcome": bundle.resolution,
            "is_active": _is_active(bundle),
            "is_featured": market.is_featured,
            "priority": market.priority,
        },
        "probability": _decimal_str(bundle.p_yes_final),
        "confidence": _decimal_str(_extract_confidence(bundle.artifacts_json)),
        "reasoning": bundle.rationale_short,
        "model_name": model_name,
        "framework": "aia_forecaster",
        "search_actions": [],
        "reasoning_steps": [],
        "specialist_analyses": specialist_analyses,
        "input_tokens": _token_usage(bundle.run_record_json, "input_tokens"),
        "output_tokens": _token_usage(bundle.run_record_json, "output_tokens"),
        "search_queries": int(bundle.run_record_json.get("total_search_queries", 0) or 0),
        "duration_seconds": f"{float(bundle.run_record_json.get('duration_seconds', 0) or 0):.2f}",
        "market_price_at_forecast": _decimal_str(market_price),
        "created_at": _iso(bundle.created_at),
        "source_run_id": bundle.run_id,
        "profile_name": market.mode,
    }


def _is_active(bundle: ForecastBundle) -> bool:
    """Whether the market is still live and worth listing as "currently scored".

    Kalshi can keep reporting a market's status as ``active`` for days after it
    closes while settlement is pending, so status alone is not enough: a market
    whose resolution time has passed is treated as inactive regardless.
    """
    if bundle.market_status != "open":
        return False
    close_time = bundle.close_time
    if close_time is not None:
        if close_time.tzinfo is None:
            close_time = close_time.replace(tzinfo=UTC)
        if close_time <= datetime.now(UTC):
            return False
    return True


def _extract_market_metrics(raw: dict[str, Any]) -> dict[str, str | None]:
    volume = raw.get("volume_24h") or raw.get("volume24hr") or raw.get("volume_24hr")
    liquidity = raw.get("liquidity_dollars") or raw.get("liquidity")
    return {
        "volume_24h": _round_str(volume, 2),
        "liquidity": _round_str(liquidity, 2),
    }


def _extract_confidence(artifacts_json: dict[str, Any]) -> Decimal:
    confidence = artifacts_json.get("supervisor_confidence")
    if confidence in {"high", "HIGH"}:
        return Decimal("0.80")
    if confidence in {"medium", "MEDIUM"}:
        return Decimal("0.65")
    if confidence in {"low", "LOW"}:
        return Decimal("0.45")
    return Decimal("0.70")


def _token_usage(run_record_json: dict[str, Any], key: str) -> int:
    usage = run_record_json.get("total_token_usage") or {}
    try:
        return int(usage.get(key, 0))
    except (TypeError, ValueError):
        return 0


def _round_str(value: Any, places: int) -> str | None:
    if value in (None, "", 0):
        return None
    return f"{float(value):.{places}f}"


def _decimal_str(value: Any) -> str | None:
    if value in (None, ""):
        return None
    if isinstance(value, Decimal):
        return f"{value:.4f}"
    return f"{float(value):.4f}"


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)
