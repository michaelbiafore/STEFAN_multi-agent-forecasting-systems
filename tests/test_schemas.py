"""Tests for enhanced schemas including token tracking and rich outputs."""

from __future__ import annotations

from datetime import UTC, datetime

from aia_forecaster.schemas.markets import Platform
from aia_forecaster.schemas.runs import (
    AgentForecastArtifact,
    AggregationResult,
    EvidenceQuality,
    ForecastRunRecord,
    Sentiment,
    SupervisorArtifact,
    TokenUsage,
)


class TestTokenUsage:
    """Tests for TokenUsage tracking."""

    def test_token_usage_creation(self) -> None:
        """TokenUsage should be created with default values."""
        usage = TokenUsage()
        assert usage.input_tokens == 0
        assert usage.output_tokens == 0
        assert usage.total_tokens == 0

    def test_token_usage_addition(self) -> None:
        """TokenUsage instances should be addable."""
        usage1 = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
        usage2 = TokenUsage(input_tokens=200, output_tokens=75, total_tokens=275)

        combined = usage1 + usage2

        assert combined.input_tokens == 300
        assert combined.output_tokens == 125
        assert combined.total_tokens == 425

    def test_token_usage_chain_addition(self) -> None:
        """Multiple TokenUsage additions should work."""
        usage1 = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
        usage2 = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
        usage3 = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)

        total = usage1 + usage2 + usage3

        assert total.input_tokens == 300
        assert total.output_tokens == 150
        assert total.total_tokens == 450


class TestSentiment:
    """Tests for Sentiment enum."""

    def test_sentiment_values(self) -> None:
        """All sentiment values should be defined."""
        assert Sentiment.STRONGLY_BULLISH.value == "strongly_bullish"
        assert Sentiment.BULLISH.value == "bullish"
        assert Sentiment.NEUTRAL.value == "neutral"
        assert Sentiment.BEARISH.value == "bearish"
        assert Sentiment.STRONGLY_BEARISH.value == "strongly_bearish"


class TestEvidenceQuality:
    """Tests for EvidenceQuality enum."""

    def test_evidence_quality_values(self) -> None:
        """All evidence quality values should be defined."""
        assert EvidenceQuality.HIGH.value == "high"
        assert EvidenceQuality.MEDIUM.value == "medium"
        assert EvidenceQuality.LOW.value == "low"


class TestAgentForecastArtifact:
    """Tests for enhanced AgentForecastArtifact."""

    def test_minimal_creation(self) -> None:
        """AgentForecastArtifact should be creatable with minimal fields."""
        artifact = AgentForecastArtifact(
            agent_id="agent_1",
            p_yes=0.65,
            rationale="Test rationale",
        )
        assert artifact.agent_id == "agent_1"
        assert artifact.p_yes == 0.65
        assert artifact.rationale == "Test rationale"

    def test_default_rich_fields(self) -> None:
        """Rich fields should have sensible defaults."""
        artifact = AgentForecastArtifact(
            agent_id="agent_1",
            p_yes=0.65,
            rationale="Test",
        )
        assert artifact.confidence == 0.5
        assert artifact.sentiment == Sentiment.NEUTRAL
        assert artifact.key_findings == []
        assert artifact.evidence_quality == EvidenceQuality.MEDIUM
        assert artifact.uncertainties == []
        assert artifact.token_usage.total_tokens == 0
        assert artifact.search_queries_made == 0
        assert artifact.sources_consulted == 0

    def test_full_creation(self) -> None:
        """AgentForecastArtifact should accept all rich fields."""
        artifact = AgentForecastArtifact(
            agent_id="agent_1",
            p_yes=0.75,
            rationale="Strong evidence supports this",
            confidence=0.85,
            sentiment=Sentiment.BULLISH,
            key_findings=["Finding 1", "Finding 2"],
            evidence_quality=EvidenceQuality.HIGH,
            uncertainties=["Some uncertainty"],
            token_usage=TokenUsage(input_tokens=500, output_tokens=200, total_tokens=700),
            search_queries_made=3,
            sources_consulted=12,
        )
        assert artifact.confidence == 0.85
        assert artifact.sentiment == Sentiment.BULLISH
        assert len(artifact.key_findings) == 2
        assert artifact.evidence_quality == EvidenceQuality.HIGH
        assert artifact.token_usage.total_tokens == 700
        assert artifact.search_queries_made == 3

    def test_confidence_bounds(self) -> None:
        """Confidence should be bounded between 0 and 1."""
        # Valid bounds
        artifact = AgentForecastArtifact(
            agent_id="agent_1",
            p_yes=0.5,
            rationale="Test",
            confidence=0.0,
        )
        assert artifact.confidence == 0.0

        artifact = AgentForecastArtifact(
            agent_id="agent_1",
            p_yes=0.5,
            rationale="Test",
            confidence=1.0,
        )
        assert artifact.confidence == 1.0


class TestSupervisorArtifact:
    """Tests for enhanced SupervisorArtifact."""

    def test_minimal_creation(self) -> None:
        """SupervisorArtifact should be creatable with minimal fields."""
        artifact = SupervisorArtifact()
        assert artifact.disagreements == []
        assert artifact.queries == []
        assert artifact.p_yes is None
        assert artifact.confidence is None

    def test_full_creation(self) -> None:
        """SupervisorArtifact should accept all enhanced fields."""
        artifact = SupervisorArtifact(
            disagreements=["Disagreement 1"],
            queries=["Query 1", "Query 2"],
            p_yes=0.6,
            confidence="high",
            rationale="Resolved via clarifying search",
            resolved_disagreements=["Resolved 1"],
            unresolved_uncertainties=["Still uncertain about X"],
            clarifying_searches_performed=2,
            token_usage=TokenUsage(input_tokens=300, output_tokens=150, total_tokens=450),
        )
        assert artifact.clarifying_searches_performed == 2
        assert len(artifact.resolved_disagreements) == 1
        assert artifact.token_usage.total_tokens == 450


class TestAggregationResult:
    """Tests for AggregationResult."""

    def test_simple_aggregation(self) -> None:
        """Basic aggregation result."""
        result = AggregationResult(
            method="mean",
            raw_probability=0.65,
            input_probabilities=[0.6, 0.65, 0.7],
        )
        assert result.method == "mean"
        assert result.raw_probability == 0.65
        assert result.extremized_probability is None

    def test_neyman_aggregation(self) -> None:
        """Neyman aggregation result with extremization."""
        result = AggregationResult(
            method="neyman",
            raw_probability=0.65,
            extremized_probability=0.72,
            extremization_factor=1.732,
            input_probabilities=[0.6, 0.65, 0.7],
            effective_n=3.0,
        )
        assert result.extremized_probability == 0.72
        assert result.extremization_factor == 1.732
        assert result.effective_n == 3.0

    def test_weighted_aggregation(self) -> None:
        """Weighted aggregation with confidence values."""
        result = AggregationResult(
            method="neyman_weighted",
            raw_probability=0.65,
            extremized_probability=0.70,
            extremization_factor=1.5,
            input_probabilities=[0.6, 0.7, 0.65],
            input_weights=[0.8, 0.5, 0.6],
            effective_n=2.3,
        )
        assert len(result.input_weights) == 3
        assert result.effective_n == 2.3


class TestForecastRunRecord:
    """Tests for enhanced ForecastRunRecord."""

    def test_minimal_creation(self) -> None:
        """ForecastRunRecord should be creatable with minimal fields."""
        record = ForecastRunRecord(
            run_id="run_123",
            ts=datetime.now(UTC),
            app_version="1.0.0",
            config_snapshot={},
            platform=Platform.manifold,
            market_id="market_123",
            question="Will X happen?",
            agents=[],
            aggregate_p_yes=0.5,
            p_yes_final=0.5,
            rationale_short="Test",
        )
        assert record.run_id == "run_123"
        assert record.total_token_usage.total_tokens == 0

    def test_full_creation_with_metrics(self) -> None:
        """ForecastRunRecord should track all operational metrics."""
        agent = AgentForecastArtifact(
            agent_id="agent_1",
            p_yes=0.65,
            rationale="Test",
            token_usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
            search_queries_made=2,
        )

        aggregation = AggregationResult(
            method="neyman",
            raw_probability=0.65,
            extremized_probability=0.72,
            extremization_factor=1.732,
        )

        record = ForecastRunRecord(
            run_id="run_123",
            ts=datetime.now(UTC),
            app_version="1.0.0",
            config_snapshot={"num_agents": 10},
            platform=Platform.manifold,
            market_id="market_123",
            question="Will X happen?",
            agents=[agent],
            aggregate_p_yes=0.65,
            aggregation=aggregation,
            p_yes_final=0.72,
            rationale_short="Test",
            total_token_usage=TokenUsage(input_tokens=500, output_tokens=200, total_tokens=700),
            total_search_queries=5,
            duration_seconds=12.5,
        )

        assert record.aggregation is not None
        assert record.aggregation.method == "neyman"
        assert record.total_token_usage.total_tokens == 700
        assert record.total_search_queries == 5
        assert record.duration_seconds == 12.5
