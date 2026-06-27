"""Feed publisher for generating static forecast artifacts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from aia_forecaster.connectors.base import MarketConnector
from aia_forecaster.logging import get_logger
from aia_forecaster.publisher.schemas import (
    EvidenceEntry,
    FeedItem,
    FeedSnapshot,
    MarketHistory,
    MarketHistoryPoint,
    SourceReference,
    TrackRecord,
)
from aia_forecaster.schemas.forecasts import Forecast
from aia_forecaster.schemas.markets import Platform
from aia_forecaster.storage.repo import Repository

logger = get_logger(component="publisher")


class FeedPublisher:
    """Publisher that generates static JSON artifacts for the web demo.

    Generates:
    - feed.json: Main feed with all tracked markets
    - markets/<id>/history.json: Per-market time series
    - markets/<id>/evidence.jsonl: Append-only evidence ledger
    - track-record.json: Aggregate scoring metrics
    """

    def __init__(
        self,
        output_dir: Path,
        connectors: dict[str, MarketConnector],
    ) -> None:
        self._output_dir = output_dir
        self._connectors = connectors
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def get_update_interval(self, resolution_date: datetime | None) -> timedelta:
        """Calculate update interval based on time to resolution.

        Adaptive scheduling:
        - Resolution > 14 days: every 12 hours
        - 14d to 3d: every 6 hours
        - 3d to 12h: every 2 hours
        - < 12h: hourly
        """
        if resolution_date is None:
            return timedelta(hours=12)

        now = datetime.now(UTC)
        time_to_resolution = resolution_date - now

        if time_to_resolution > timedelta(days=14):
            return timedelta(hours=12)
        elif time_to_resolution > timedelta(days=3):
            return timedelta(hours=6)
        elif time_to_resolution > timedelta(hours=12):
            return timedelta(hours=2)
        else:
            return timedelta(hours=1)

    def needs_update(
        self,
        market_id: str,
        platform: str,
        resolution_date: datetime | None,
    ) -> bool:
        """Check if a market needs an update based on adaptive scheduling."""
        history_path = self._market_history_path(platform, market_id)
        if not history_path.exists():
            return True

        try:
            history = MarketHistory.model_validate_json(history_path.read_text())
            if not history.history:
                return True

            last_update = history.history[-1].timestamp
            interval = self.get_update_interval(resolution_date)
            return datetime.now(UTC) - last_update > interval

        except Exception:
            return True

    def generate_feed(self, repo: Repository, markets: list[dict[str, Any]]) -> FeedSnapshot:
        """Generate the main feed.json from database forecasts.

        Args:
            repo: Repository for querying forecasts
            markets: List of market configs with platform, market_id, etc.
        """
        items: list[FeedItem] = []

        for market_cfg in markets:
            platform = market_cfg["platform"]
            market_id = market_cfg["market_id"]
            composite_id = f"{platform}:{market_id}"

            # Get latest forecast from DB
            forecasts = repo.forecast_history(Platform(platform), market_id)
            if not forecasts:
                continue

            latest = forecasts[0]

            # Get market info
            market_rows = [
                r for r in repo.list_markets(platform=Platform(platform), limit=1000)
                if r.market_id == market_id
            ]
            market_row = market_rows[0] if market_rows else None

            # Get latest price
            price_row = repo.latest_price(Platform(platform), market_id)

            # Extract evidence summary from artifacts
            evidence_summary = self._extract_evidence_summary(latest.artifacts_json)

            # Calculate next update time
            resolution_date = market_row.close_time if market_row else None
            interval = self.get_update_interval(resolution_date)
            next_update = latest.created_at + interval

            item = FeedItem(
                id=composite_id,
                platform=platform,
                market_id=market_id,
                question=latest.question,
                market_probability=price_row.p_yes if price_row else None,
                aia_probability=latest.p_yes_final,
                delta=(latest.p_yes_final - price_row.p_yes) if price_row and price_row.p_yes else None,
                aia_confidence=latest.supervisor_confidence,
                last_updated=latest.created_at,
                next_update=next_update,
                resolution_date=resolution_date,
                evidence_summary=evidence_summary,
                status=market_row.status if market_row else "unknown",
            )
            items.append(item)

        return FeedSnapshot(
            generated_at=datetime.now(UTC),
            markets=items,
        )

    def update_market_history(
        self,
        platform: str,
        market_id: str,
        question: str,
        market_probability: float | None,
        aia_probability: float,
        aia_confidence: str | None,
        resolution_date: datetime | None = None,
        resolution: bool | None = None,
    ) -> MarketHistory:
        """Update per-market history file."""
        history_path = self._market_history_path(platform, market_id)

        # Load existing or create new
        if history_path.exists():
            try:
                history = MarketHistory.model_validate_json(history_path.read_text())
            except Exception:
                history = MarketHistory(
                    market_id=market_id,
                    platform=platform,
                    question=question,
                )
        else:
            history = MarketHistory(
                market_id=market_id,
                platform=platform,
                question=question,
            )

        # Add new point
        point = MarketHistoryPoint(
            timestamp=datetime.now(UTC),
            market_probability=market_probability,
            aia_probability=aia_probability,
            aia_confidence=aia_confidence,
        )
        history.history.append(point)

        # Update metadata
        history.resolution_date = resolution_date
        history.resolution = resolution

        # Write back
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(history.model_dump_json(indent=2))

        return history

    def append_evidence(
        self,
        platform: str,
        market_id: str,
        forecast: Forecast,
    ) -> None:
        """Append evidence entry to the market's evidence ledger."""
        evidence_path = self._market_evidence_path(platform, market_id)
        evidence_path.parent.mkdir(parents=True, exist_ok=True)

        # Extract evidence from forecast artifacts
        entry = self._extract_evidence_entry(forecast)

        # Append as JSONL
        with evidence_path.open("a") as f:
            f.write(entry.model_dump_json() + "\n")

    def write_feed(self, feed: FeedSnapshot) -> Path:
        """Write feed.json to output directory."""
        feed_path = self._output_dir / "feed.json"
        feed_path.write_text(feed.model_dump_json(indent=2))
        logger.info("feed_written", path=str(feed_path), markets=len(feed.markets))
        return feed_path

    def write_track_record(self, track_record: TrackRecord) -> Path:
        """Write track-record.json to output directory."""
        track_path = self._output_dir / "track-record.json"
        track_path.write_text(track_record.model_dump_json(indent=2))
        logger.info("track_record_written", path=str(track_path))
        return track_path

    def _market_dir(self, platform: str, market_id: str) -> Path:
        """Get the directory for a market's files."""
        # Sanitize market_id for filesystem
        safe_id = market_id.replace("/", "_").replace("\\", "_")
        return self._output_dir / "markets" / platform / safe_id

    def _market_history_path(self, platform: str, market_id: str) -> Path:
        """Get path to market history file."""
        return self._market_dir(platform, market_id) / "history.json"

    def _market_evidence_path(self, platform: str, market_id: str) -> Path:
        """Get path to market evidence ledger."""
        return self._market_dir(platform, market_id) / "evidence.jsonl"

    def _extract_evidence_summary(self, artifacts: dict[str, Any] | None) -> list[str]:
        """Extract evidence summary bullets from forecast artifacts."""
        if not artifacts:
            return []

        # Collect key findings from all agents
        aggregation = artifacts.get("aggregation", {})
        agent_outputs = aggregation.get("agent_outputs", [])

        findings: list[str] = []
        for agent in agent_outputs:
            for finding in agent.get("key_findings", [])[:2]:  # Top 2 per agent
                if finding and finding not in findings:
                    findings.append(finding)

        return findings[:6]  # Max 6 bullets

    def _extract_evidence_entry(self, forecast: Forecast) -> EvidenceEntry:
        """Extract full evidence entry from forecast."""
        artifacts = forecast.artifacts or {}
        aggregation = artifacts.get("aggregation", {})
        agent_outputs = aggregation.get("agent_outputs", [])

        sources: list[SourceReference] = []
        key_findings: list[str] = []
        queries: list[str] = []

        for agent in agent_outputs:
            # Collect key findings
            for finding in agent.get("key_findings", []):
                if finding and finding not in key_findings:
                    key_findings.append(finding)

            # Collect sources from traces
            for trace in agent.get("traces", []):
                if trace.get("query"):
                    queries.append(trace["query"])
                for result in trace.get("results", []):
                    sources.append(SourceReference(
                        title=result.get("title", ""),
                        url=result.get("url", ""),
                        snippet=result.get("content", "")[:500],
                    ))

        return EvidenceEntry(
            ts=forecast.created_at,
            sources=sources[:20],  # Limit sources
            key_findings=key_findings[:10],  # Limit findings
            search_queries=queries[:10],  # Limit queries
        )
