from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class ForecastBundle:
    """Denormalized view assembling a forecast with its market and run record.

    The runner sinks (HTTP ingest, static publisher) consume this rather than
    issuing their own JOINs against the ORM.
    """

    forecast_id: str
    run_id: str
    platform: str
    market_id: str
    question: str
    created_at: datetime
    p_yes_final: float
    market_p_yes_at_forecast: float | None
    rationale_short: str
    market_title: str
    market_description: str
    market_status: str
    close_time: datetime | None
    resolution: int | None
    market_raw_json: dict[str, Any]
    artifacts_json: dict[str, Any]
    run_record_json: dict[str, Any]
