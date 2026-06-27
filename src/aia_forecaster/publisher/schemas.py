"""Output schemas for the static site publisher."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """A source used in evidence gathering."""

    title: str
    url: str
    snippet: str = ""
    published_at: datetime | None = None


class EvidenceEntry(BaseModel):
    """A single evidence entry in the ledger (one per forecast run)."""

    ts: datetime
    sources: list[SourceReference] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)


class FeedItem(BaseModel):
    """A single market in the feed."""

    id: str  # Composite: platform:market_id
    platform: str
    market_id: str
    question: str

    market_probability: float | None = None
    aia_probability: float | None = None
    delta: float | None = None  # aia - market

    aia_confidence: str | None = None  # high/medium/low
    last_updated: datetime | None = None
    next_update: datetime | None = None
    resolution_date: datetime | None = None

    evidence_summary: list[str] = Field(default_factory=list)
    status: str = "open"  # open/closed/resolved


class FeedSnapshot(BaseModel):
    """The main feed.json output."""

    generated_at: datetime
    markets: list[FeedItem] = Field(default_factory=list)

    # Metadata
    version: str = "1.0"
    generator: str = "aia-forecaster"


class MarketHistoryPoint(BaseModel):
    """A single point in market history."""

    timestamp: datetime
    market_probability: float | None = None
    aia_probability: float | None = None
    aia_confidence: str | None = None


class MarketHistory(BaseModel):
    """Per-market history.json output."""

    market_id: str
    platform: str
    question: str
    resolution_date: datetime | None = None
    resolution: bool | None = None

    history: list[MarketHistoryPoint] = Field(default_factory=list)


class HorizonMetrics(BaseModel):
    """Metrics for a specific forecast horizon."""

    n: int = 0
    brier: float | None = None
    log_score: float | None = None
    vs_market: float | None = None  # brier_aia - brier_market (negative = better)


class EdgeBucketMetrics(BaseModel):
    """Metrics for an edge (delta) bucket."""

    n: int = 0
    accuracy: float | None = None  # Did we beat the market direction?
    avg_edge: float | None = None


class CalibrationData(BaseModel):
    """Calibration curve data."""

    bins: list[float] = Field(default_factory=list)
    predicted: list[float] = Field(default_factory=list)
    observed: list[float] = Field(default_factory=list)
    counts: list[int] = Field(default_factory=list)


class ResolvedMarketResult(BaseModel):
    """A single resolved market for the track record."""

    id: str
    question: str
    aia_forecast: float
    market_at_forecast: float | None = None
    resolution: bool
    brier_aia: float
    brier_market: float | None = None
    resolved_at: datetime | None = None


class TrackRecordSummary(BaseModel):
    """Summary statistics for the track record."""

    total_forecasts: int = 0
    resolved_markets: int = 0
    brier_score: float | None = None
    log_score: float | None = None
    ece: float | None = None  # Expected calibration error


class TrackRecord(BaseModel):
    """The track-record.json output."""

    generated_at: datetime
    summary: TrackRecordSummary = Field(default_factory=TrackRecordSummary)

    by_horizon: dict[str, HorizonMetrics] = Field(default_factory=dict)
    by_edge_bucket: dict[str, EdgeBucketMetrics] = Field(default_factory=dict)

    calibration: CalibrationData = Field(default_factory=CalibrationData)
    resolved_markets: list[ResolvedMarketResult] = Field(default_factory=list)

    # Metadata
    version: str = "1.0"
    generator: str = "aia-forecaster"
