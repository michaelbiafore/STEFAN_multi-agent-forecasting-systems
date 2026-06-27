"""Pydantic schemas for API responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    database_connected: bool


class ForecastSummary(BaseModel):
    """Summary of a forecast for list views."""

    forecast_id: str
    platform: str
    market_id: str
    question: str
    created_at: str | None
    p_yes_final: float
    p_yes_raw: float
    market_p_yes: float | None = Field(description="Market price at time of forecast")
    supervisor_used: bool
    calibration_method: str | None


class ForecastListResponse(BaseModel):
    """Paginated list of forecasts."""

    forecasts: list[ForecastSummary]
    total: int
    limit: int
    offset: int


class ForecastDetailResponse(BaseModel):
    """Detailed forecast with all artifacts."""

    forecast_id: str
    run_id: str | None
    platform: str
    market_id: str
    question: str
    created_at: str | None
    p_yes_final: float
    p_yes_raw: float
    market_p_yes: float | None
    supervisor_used: bool
    supervisor_confidence: str | None
    calibration_method: str | None
    aggregation_method: str | None
    rationale: str | None

    # Agent data
    agent_probabilities: list[float] = Field(default_factory=list)
    agent_confidences: list[float] = Field(default_factory=list)
    agent_outputs: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Full agent outputs with traces, findings, rationale",
    )

    # Aggregation and supervisor artifacts
    aggregation: dict[str, Any] | None = None
    supervisor: dict[str, Any] | None = None


class MarketResponse(BaseModel):
    """Market information."""

    platform: str
    market_id: str
    title: str
    description: str | None
    url: str | None
    status: str | None
    close_time: str | None
    resolution: bool | None = Field(description="True=YES, False=NO, None=unresolved")


class MetricsResponse(BaseModel):
    """Aggregate evaluation metrics."""

    total_forecasts: int
    total_evaluations: int
    average_brier_score: float | None = Field(
        description="Lower is better. Perfect=0, Baseline(0.5)=0.25"
    )
    average_log_score: float | None = Field(
        description="Higher (less negative) is better"
    )
    forecasts_by_platform: dict[str, int] = Field(default_factory=dict)


class EvaluationResponse(BaseModel):
    """Single forecast evaluation."""

    evaluation_id: str
    forecast_id: str
    platform: str
    market_id: str
    evaluated_at: str | None
    outcome: int | None = Field(description="1=YES resolved, 0=NO resolved")
    brier_score: float | None
    log_score: float | None
