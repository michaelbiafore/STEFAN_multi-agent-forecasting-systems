from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from aia_forecaster.schemas.markets import Platform


class Sentiment(StrEnum):
    """Agent sentiment towards YES outcome."""

    STRONGLY_BULLISH = "strongly_bullish"
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"
    STRONGLY_BEARISH = "strongly_bearish"


class EvidenceQuality(StrEnum):
    """Quality of evidence found during research."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Confidence(StrEnum):
    """Agent/supervisor confidence level."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SearchResult(BaseModel):
    title: str
    url: str | None = None
    snippet: str | None = None
    published: str | None = None
    score: float | None = None


class AgentTrace(BaseModel):
    step: int
    action: str
    query: str | None = None
    results: list[SearchResult] = Field(default_factory=list)
    llm_raw: str | None = None


class TokenUsage(BaseModel):
    """Token usage tracking for cost monitoring."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class AgentForecastArtifact(BaseModel):
    """Enhanced agent forecast with rich metadata.

    Includes confidence, sentiment, key findings, and token tracking
    following the forecasting-agent patterns for better analysis.
    """

    agent_id: str
    p_yes: float
    rationale: str
    traces: list[AgentTrace] = Field(default_factory=list)

    # Rich output fields (synthesis from forecasting-agent)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Agent confidence in forecast")
    sentiment: Sentiment = Field(default=Sentiment.NEUTRAL, description="Agent sentiment towards YES")
    key_findings: list[str] = Field(default_factory=list, description="Key evidence points")
    evidence_quality: EvidenceQuality = Field(default=EvidenceQuality.MEDIUM)
    uncertainties: list[str] = Field(default_factory=list, description="Identified uncertainties")

    # Token usage tracking
    token_usage: TokenUsage = Field(default_factory=TokenUsage)

    # Search metadata
    search_queries_made: int = 0
    sources_consulted: int = 0


class SupervisorArtifact(BaseModel):
    """Enhanced supervisor artifact with structured confidence and tracking."""

    disagreements: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    search_results: dict[str, list[SearchResult]] = Field(default_factory=dict)
    p_yes: float | None = None
    confidence: str | None = None  # high/medium/low per paper
    rationale: str | None = None

    # Enhanced tracking (synthesis from forecasting-agent)
    resolved_disagreements: list[str] = Field(default_factory=list)
    unresolved_uncertainties: list[str] = Field(default_factory=list)
    clarifying_searches_performed: int = 0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class DebateRound(BaseModel):
    """A single round in the Bull vs Bear debate."""

    round_number: int
    bull_argument: str
    bull_probability: float
    bear_argument: str
    bear_probability: float
    consensus_reached: bool = False


class DebateArtifact(BaseModel):
    """Debate mechanism artifact (new feature from forecasting-agent)."""

    enabled: bool = False
    rounds: list[DebateRound] = Field(default_factory=list)
    bull_final_probability: float | None = None
    bear_final_probability: float | None = None
    consensus_reached: bool = False
    early_termination: bool = False
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class AggregationResult(BaseModel):
    """Detailed aggregation result with Neyman extremization support."""

    method: str  # mean, median, trimmed_mean, neyman, neyman_weighted
    raw_probability: float
    extremized_probability: float | None = None
    extremization_factor: float | None = None  # d value used
    input_probabilities: list[float] = Field(default_factory=list)
    input_weights: list[float] = Field(default_factory=list)
    effective_n: float | None = None


class ForecastRunRecord(BaseModel):
    """Complete forecast run record with enhanced tracking."""

    run_id: str
    ts: datetime
    app_version: str
    config_snapshot: dict[str, Any]

    platform: Platform
    market_id: str
    question: str
    market_url: str | None = None

    inputs: dict[str, Any] = Field(default_factory=dict)

    agents: list[AgentForecastArtifact]
    aggregate_p_yes: float
    aggregation: AggregationResult | None = None  # New: detailed aggregation info
    supervisor: SupervisorArtifact | None = None
    debate: DebateArtifact | None = None  # New: debate mechanism

    calibration: dict[str, Any] = Field(default_factory=dict)
    p_yes_final: float
    rationale_short: str

    errors: list[dict[str, Any]] = Field(default_factory=list)

    # Operational metrics (synthesis from forecasting-agent)
    total_token_usage: TokenUsage = Field(default_factory=TokenUsage)
    total_search_queries: int = 0
    duration_seconds: float | None = None
