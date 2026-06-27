"""Pydantic schemas for ForecastBench data structures.

Based on the ForecastBench submission format:
https://github.com/forecastingresearch/forecastbench/wiki/How-to-submit-to-ForecastBench
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class FBSource(StrEnum):
    """ForecastBench question sources."""

    # Market sources
    infer = "infer"
    manifold = "manifold"
    metaculus = "metaculus"
    polymarket = "polymarket"

    # Dataset sources
    acled = "acled"
    dbnomics = "dbnomics"
    fred = "fred"
    wikipedia = "wikipedia"
    yfinance = "yfinance"

    @property
    def is_market(self) -> bool:
        """Check if this is a market source (vs dataset)."""
        return self in {
            FBSource.infer,
            FBSource.manifold,
            FBSource.metaculus,
            FBSource.polymarket,
        }


class FBQuestion(BaseModel):
    """A single ForecastBench question.

    Market questions have a single resolution (null resolution_date in forecast).
    Dataset questions have multiple resolution dates (7, 30, 90, 180, 365, 1095, 1825, 3650 days).
    """

    id: str = Field(description="Unique question identifier")
    source: FBSource = Field(description="Question source platform/dataset")
    question: str = Field(
        description="Question template with {forecast_due_date} and {resolution_date} placeholders"
    )

    # Optional fields that may be present
    # Note: ForecastBench uses "N/A" string for market questions instead of null/list
    resolution_dates: list[str] | str | None = Field(
        default=None,
        description="For dataset questions: list of resolution dates to forecast. 'N/A' for market questions.",
    )
    freeze_datetime: datetime | None = Field(
        default=None,
        description="When the question set was generated (10 days before due date)",
    )
    background: str | None = Field(
        default=None,
        description="Additional context for the question",
    )
    fine_print: str | None = Field(
        default=None,
        description="Resolution criteria details",
    )
    resolution_criteria: str | None = Field(
        default=None,
        description="Resolution criteria from ForecastBench",
    )
    url: str | None = Field(
        default=None,
        description="URL to the original question on source platform",
    )
    freeze_datetime_value: str | float | None = Field(
        default=None,
        description="Market value at freeze time",
    )

    # Raw data
    raw: dict[str, Any] = Field(default_factory=dict)

    def get_resolution_dates_list(self) -> list[str] | None:
        """Get resolution_dates as a list, handling 'N/A' string."""
        if self.resolution_dates is None or self.resolution_dates == "N/A":
            return None
        if isinstance(self.resolution_dates, list):
            return self.resolution_dates
        return None

    def format_question(
        self, forecast_due_date: date, resolution_date: date | None = None
    ) -> str:
        """Format the question template with actual dates."""
        q = self.question
        q = q.replace("{forecast_due_date}", forecast_due_date.isoformat())
        if resolution_date:
            q = q.replace("{resolution_date}", resolution_date.isoformat())
        return q

    @property
    def is_market_question(self) -> bool:
        """Check if this is a market question (single forecast) vs dataset (multiple)."""
        return self.source.is_market


class FBQuestionSet(BaseModel):
    """A complete ForecastBench question set (released bi-weekly)."""

    question_set: str = Field(
        description="Question set identifier, e.g., '2025-03-02-llm'"
    )
    forecast_due_date: date = Field(description="Deadline for forecast submission")
    questions: list[FBQuestion] = Field(description="List of 500 questions")
    freeze_datetime: datetime | None = Field(
        default=None,
        description="When the question set was generated",
    )

    @property
    def market_questions(self) -> list[FBQuestion]:
        """Get the 250 market questions."""
        return [q for q in self.questions if q.is_market_question]

    @property
    def dataset_questions(self) -> list[FBQuestion]:
        """Get the 250 dataset questions."""
        return [q for q in self.questions if not q.is_market_question]


class FBForecast(BaseModel):
    """A single forecast for submission to ForecastBench."""

    id: str = Field(description="Question ID (must match question set)")
    source: FBSource = Field(description="Question source (must match question set)")
    forecast: float = Field(ge=0.0, le=1.0, description="Probability forecast [0, 1]")
    resolution_date: str | None = Field(
        default=None,
        description="null for market questions; specific date for dataset questions",
    )
    reasoning: str | None = Field(
        default=None,
        description="Optional explanation (set to null if file size is a concern)",
    )


class FBSubmission(BaseModel):
    """Complete ForecastBench submission file.

    Submission files must be named: <<forecast_due_date>>.<<organization>>.<<N>>.json
    Example: 2025-03-02.ML4Trading.1.json
    """

    organization: str = Field(description="Your organization name (appears on leaderboard)")
    model: str = Field(description="Model identifier or ensemble name")
    model_organization: str = Field(description="Organization that created the model")
    question_set: str = Field(description="Question set identifier from downloaded file")
    forecasts: list[FBForecast] = Field(description="List of forecasts")

    def to_file(self, output_dir: str, submission_number: int = 1) -> str:
        """Generate submission filename and save."""
        import json
        from pathlib import Path

        # Extract date from question_set (e.g., "2025-03-02-llm" -> "2025-03-02")
        due_date = self.question_set.replace("-llm", "")
        filename = f"{due_date}.{self.organization}.{submission_number}.json"
        filepath = Path(output_dir) / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(mode="json"), f, indent=2)

        return str(filepath)

    @property
    def coverage_stats(self) -> dict[str, float]:
        """Calculate forecast coverage statistics."""
        market_ids = {f.id for f in self.forecasts if f.resolution_date is None}
        dataset_ids = {f.id for f in self.forecasts if f.resolution_date is not None}

        # Assuming 250 market + 250 dataset questions
        return {
            "market_coverage": len(market_ids) / 250 if market_ids else 0,
            "dataset_coverage": len(dataset_ids) / 250 if dataset_ids else 0,
            "total_forecasts": len(self.forecasts),
        }
