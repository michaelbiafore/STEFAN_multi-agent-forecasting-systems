"""ForecastBench submission file builder."""

from __future__ import annotations

import json
from pathlib import Path

from aia_forecaster.benchmarks.forecastbench.schemas import (
    FBForecast,
    FBQuestionSet,
    FBSubmission,
)
from aia_forecaster.logging import get_logger

logger = get_logger(component="forecastbench.submission")


class SubmissionBuilder:
    """Builds ForecastBench submission files.

    Usage:
        builder = SubmissionBuilder(
            organization="ML4Trading",
            model="AIA-Forecaster-v1",
            model_organization="ML4Trading",
        )
        builder.add_forecasts(fb_forecasts)
        submission = builder.build(question_set)
        filepath = builder.save(submission, output_dir="./submissions")
    """

    def __init__(
        self,
        organization: str,
        model: str,
        model_organization: str | None = None,
    ) -> None:
        self.organization = organization
        self.model = model
        self.model_organization = model_organization or organization
        self._forecasts: list[FBForecast] = []

    def add_forecast(self, forecast: FBForecast) -> None:
        """Add a single forecast."""
        self._forecasts.append(forecast)

    def add_forecasts(self, forecasts: list[FBForecast]) -> None:
        """Add multiple forecasts."""
        self._forecasts.extend(forecasts)

    def clear_forecasts(self) -> None:
        """Clear all forecasts."""
        self._forecasts = []

    def build(self, question_set: FBQuestionSet) -> FBSubmission:
        """Build the submission object.

        Args:
            question_set: The question set being answered

        Returns:
            FBSubmission ready to save
        """
        submission = FBSubmission(
            organization=self.organization,
            model=self.model,
            model_organization=self.model_organization,
            question_set=question_set.question_set,
            forecasts=self._forecasts.copy(),
        )

        # Log coverage stats
        stats = submission.coverage_stats
        logger.info(
            "submission_built",
            organization=self.organization,
            model=self.model,
            question_set=question_set.question_set,
            total_forecasts=stats["total_forecasts"],
            market_coverage=round(stats["market_coverage"], 3),
            dataset_coverage=round(stats["dataset_coverage"], 3),
        )

        # Warn if coverage is below 95% threshold
        if stats["market_coverage"] < 0.95:
            logger.warning(
                "low_market_coverage",
                coverage=round(stats["market_coverage"], 3),
                required=0.95,
            )
        if stats["dataset_coverage"] < 0.95:
            logger.warning(
                "low_dataset_coverage",
                coverage=round(stats["dataset_coverage"], 3),
                required=0.95,
            )

        return submission

    def save(
        self,
        submission: FBSubmission,
        output_dir: str | Path,
        submission_number: int = 1,
        include_reasoning: bool = True,
    ) -> Path:
        """Save submission to JSON file.

        Args:
            submission: The submission to save
            output_dir: Directory to save the file
            submission_number: Submission attempt number (1-3 allowed per round)
            include_reasoning: Include reasoning in output (set False to reduce file size)

        Returns:
            Path to the saved file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build filename: <<forecast_due_date>>.<<organization>>.<<N>>.json
        due_date = submission.question_set.replace("-llm", "")
        filename = f"{due_date}.{submission.organization}.{submission_number}.json"
        filepath = output_dir / filename

        # Prepare data for serialization
        data = submission.model_dump(mode="json")

        # Optionally strip reasoning to reduce file size
        if not include_reasoning:
            for forecast in data["forecasts"]:
                forecast["reasoning"] = None

        # Write with nice formatting
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        file_size_mb = filepath.stat().st_size / (1024 * 1024)

        logger.info(
            "submission_saved",
            filepath=str(filepath),
            file_size_mb=round(file_size_mb, 2),
            forecasts=len(submission.forecasts),
        )

        return filepath

    def validate_submission(
        self,
        submission: FBSubmission,
        question_set: FBQuestionSet,
    ) -> list[str]:
        """Validate a submission before upload.

        Args:
            submission: The submission to validate
            question_set: The original question set

        Returns:
            List of validation errors (empty if valid)
        """
        errors: list[str] = []

        # Check question set matches
        if submission.question_set != question_set.question_set:
            errors.append(
                f"Question set mismatch: {submission.question_set} != {question_set.question_set}"
            )

        # Check required fields
        if not submission.organization:
            errors.append("Missing organization")
        if not submission.model:
            errors.append("Missing model")
        if not submission.model_organization:
            errors.append("Missing model_organization")

        # Build sets of expected question IDs
        market_ids = {q.id for q in question_set.market_questions}
        dataset_ids = {q.id for q in question_set.dataset_questions}

        # Check forecast coverage
        submitted_market_ids = set()
        submitted_dataset_ids = set()

        for fc in submission.forecasts:
            # Validate forecast probability
            if not (0.0 <= fc.forecast <= 1.0):
                errors.append(f"Invalid forecast probability for {fc.id}: {fc.forecast}")

            # Check source matches
            question = next(
                (q for q in question_set.questions if q.id == fc.id),
                None,
            )
            if question is None:
                errors.append(f"Unknown question ID: {fc.id}")
            elif question.source != fc.source:
                errors.append(f"Source mismatch for {fc.id}: {fc.source} != {question.source}")

            # Track coverage
            if fc.resolution_date is None:
                submitted_market_ids.add(fc.id)
            else:
                submitted_dataset_ids.add(fc.id)

        # Check 95% coverage requirement
        market_coverage = len(submitted_market_ids) / len(market_ids) if market_ids else 0
        dataset_coverage = len(submitted_dataset_ids) / len(dataset_ids) if dataset_ids else 0

        if market_coverage < 0.95:
            errors.append(
                f"Market coverage below 95%: {market_coverage:.1%} "
                f"({len(submitted_market_ids)}/{len(market_ids)})"
            )
        if dataset_coverage < 0.95:
            errors.append(
                f"Dataset coverage below 95%: {dataset_coverage:.1%} "
                f"({len(submitted_dataset_ids)}/{len(dataset_ids)})"
            )

        # Check for missing market forecasts
        missing_markets = market_ids - submitted_market_ids
        if missing_markets and len(missing_markets) <= 10:
            errors.append(f"Missing market forecasts: {missing_markets}")

        return errors


def load_submission(filepath: str | Path) -> FBSubmission:
    """Load a submission from a JSON file."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    return FBSubmission.model_validate(data)


def merge_submissions(
    submissions: list[FBSubmission],
    prefer_latest: bool = True,
) -> FBSubmission:
    """Merge multiple partial submissions into one.

    Args:
        submissions: List of submissions to merge
        prefer_latest: If True, later submissions override earlier for same question

    Returns:
        Merged submission
    """
    if not submissions:
        raise ValueError("No submissions to merge")

    # Use first submission for metadata
    base = submissions[0]

    # Collect all forecasts, keyed by (id, resolution_date)
    forecast_map: dict[tuple[str, str | None], FBForecast] = {}

    for sub in submissions:
        for fc in sub.forecasts:
            key = (fc.id, fc.resolution_date)
            if prefer_latest or key not in forecast_map:
                forecast_map[key] = fc

    return FBSubmission(
        organization=base.organization,
        model=base.model,
        model_organization=base.model_organization,
        question_set=base.question_set,
        forecasts=list(forecast_map.values()),
    )
