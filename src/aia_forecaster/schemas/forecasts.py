from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from aia_forecaster.schemas.markets import Platform


class Forecast(BaseModel):
    forecast_id: str
    run_id: str
    platform: Platform
    market_id: str
    question: str
    created_at: datetime

    p_yes_raw: float
    p_yes_final: float
    calibration_method: str
    aggregation_method: str

    supervisor_used: bool
    supervisor_confidence: str | None = None

    market_p_yes_at_forecast: float | None = None

    rationale_short: str
    artifacts: dict[str, Any] = Field(default_factory=dict)


class ForecastEvaluation(BaseModel):
    evaluation_id: str
    forecast_id: str
    platform: Platform
    market_id: str
    evaluated_at: datetime
    resolved: bool
    outcome: int | None = None

    brier: float | None = None
    log_score: float | None = None
    ece: float | None = None
    sharpness: float | None = None
    horizon_hours: float | None = None
