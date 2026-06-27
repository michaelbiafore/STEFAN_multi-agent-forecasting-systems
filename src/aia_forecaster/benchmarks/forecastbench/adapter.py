"""Adapter to convert ForecastBench questions to aia-forecaster Market schema."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from aia_forecaster.benchmarks.forecastbench.schemas import (
    FBQuestion,
    FBQuestionSet,
    FBSource,
)
from aia_forecaster.schemas.markets import Market, MarketStatus, MarketType, Platform

# Standard resolution horizons for dataset questions (days from forecast due date)
DATASET_RESOLUTION_HORIZONS = [7, 30, 90, 180, 365, 1095, 1825, 3650]


@dataclass
class ForecastTask:
    """A single forecast task derived from a ForecastBench question.

    For market questions: one task per question
    For dataset questions: one task per resolution date
    """

    fb_question: FBQuestion
    market: Market
    resolution_date: date | None  # None for market questions

    @property
    def task_id(self) -> str:
        """Unique identifier for this task."""
        if self.resolution_date:
            return f"{self.fb_question.id}:{self.resolution_date.isoformat()}"
        return self.fb_question.id


class ForecastBenchAdapter:
    """Converts ForecastBench questions to aia-forecaster format."""

    # Map ForecastBench sources to aia-forecaster Platform
    SOURCE_TO_PLATFORM = {
        FBSource.manifold: Platform.manifold,
        FBSource.metaculus: Platform.metaculus,
        FBSource.polymarket: Platform.polymarket,
        # Non-market sources default to manifold (we're just using it for structure)
        FBSource.infer: Platform.manifold,
        FBSource.acled: Platform.manifold,
        FBSource.dbnomics: Platform.manifold,
        FBSource.fred: Platform.manifold,
        FBSource.wikipedia: Platform.manifold,
        FBSource.yfinance: Platform.manifold,
    }

    def __init__(self, question_set: FBQuestionSet) -> None:
        self.question_set = question_set

    def get_platform(self, source: FBSource) -> Platform:
        """Map ForecastBench source to aia-forecaster Platform."""
        return self.SOURCE_TO_PLATFORM.get(source, Platform.manifold)

    def question_to_market(
        self,
        question: FBQuestion,
        resolution_date: date | None = None,
    ) -> Market:
        """Convert a ForecastBench question to an aia-forecaster Market.

        Args:
            question: The ForecastBench question
            resolution_date: For dataset questions, the specific resolution date

        Returns:
            Market object suitable for AIAForecaster
        """
        # Format the question with actual dates
        formatted_question = question.format_question(
            forecast_due_date=self.question_set.forecast_due_date,
            resolution_date=resolution_date,
        )

        # Build market ID
        market_id = f"fb:{question.source.value}:{question.id}"
        if resolution_date:
            market_id += f":{resolution_date.isoformat()}"

        # Build description from available context
        description_parts = []
        if question.background:
            description_parts.append(question.background)
        if question.fine_print:
            description_parts.append(f"Resolution criteria: {question.fine_print}")
        description = "\n\n".join(description_parts) if description_parts else ""

        # Determine resolution time
        resolution_time = None
        if resolution_date:
            resolution_time = datetime.combine(
                resolution_date,
                datetime.min.time(),
                tzinfo=UTC,
            )

        return Market(
            platform=self.get_platform(question.source),
            market_id=market_id,
            title=formatted_question,
            description=description,
            url=question.url,
            market_type=MarketType.binary,
            status=MarketStatus.open,
            open_time=question.freeze_datetime,
            close_time=resolution_time,
            resolution_time=resolution_time,
            resolution=None,
            outcomes=[],
            raw=question.raw,
        )

    def iter_market_tasks(self) -> Iterator[ForecastTask]:
        """Iterate over market question tasks (250 questions, 1 forecast each)."""
        for q in self.question_set.market_questions:
            market = self.question_to_market(q)
            yield ForecastTask(
                fb_question=q,
                market=market,
                resolution_date=None,
            )

    def iter_dataset_tasks(
        self,
        max_horizons: int | None = None,
    ) -> Iterator[ForecastTask]:
        """Iterate over dataset question tasks (250 questions, up to 8 forecasts each).

        Args:
            max_horizons: Limit to first N resolution horizons (for testing)
        """
        for q in self.question_set.dataset_questions:
            # Get resolution dates from question or use standard horizons
            res_dates_list = q.get_resolution_dates_list()
            if res_dates_list:
                resolution_dates = [
                    date.fromisoformat(d) for d in res_dates_list
                ]
            else:
                # Generate standard horizons
                resolution_dates = [
                    self.question_set.forecast_due_date + timedelta(days=h)
                    for h in DATASET_RESOLUTION_HORIZONS
                ]

            # Optionally limit horizons
            if max_horizons:
                resolution_dates = resolution_dates[:max_horizons]

            for res_date in resolution_dates:
                market = self.question_to_market(q, resolution_date=res_date)
                yield ForecastTask(
                    fb_question=q,
                    market=market,
                    resolution_date=res_date,
                )

    def iter_all_tasks(
        self,
        max_dataset_horizons: int | None = None,
    ) -> Iterator[ForecastTask]:
        """Iterate over all forecast tasks.

        For a full submission, you need:
        - 250 market forecasts (1 per question)
        - 250 dataset forecasts with up to 8 horizons each (potentially 2000)

        Total: ~2250 forecasts for a complete submission
        """
        yield from self.iter_market_tasks()
        yield from self.iter_dataset_tasks(max_horizons=max_dataset_horizons)

    def get_task_count(self, max_dataset_horizons: int | None = None) -> dict[str, int]:
        """Count tasks without iterating."""
        market_count = len(self.question_set.market_questions)

        dataset_count = 0
        for q in self.question_set.dataset_questions:
            res_dates_list = q.get_resolution_dates_list()
            horizons = len(res_dates_list) if res_dates_list else len(DATASET_RESOLUTION_HORIZONS)

            if max_dataset_horizons:
                horizons = min(horizons, max_dataset_horizons)

            dataset_count += horizons

        return {
            "market_questions": market_count,
            "market_tasks": market_count,
            "dataset_questions": len(self.question_set.dataset_questions),
            "dataset_tasks": dataset_count,
            "total_tasks": market_count + dataset_count,
        }
