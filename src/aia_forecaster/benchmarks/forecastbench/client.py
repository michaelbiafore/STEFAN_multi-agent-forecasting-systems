"""ForecastBench client for fetching question sets.

Downloads question sets from:
https://github.com/forecastingresearch/forecastbench-datasets
"""

from __future__ import annotations

import json
from contextlib import suppress
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

from aia_forecaster.benchmarks.forecastbench.schemas import (
    FBQuestion,
    FBQuestionSet,
    FBSource,
)
from aia_forecaster.logging import get_logger

logger = get_logger(component="forecastbench.client")

# GitHub raw content URLs
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main"
QUESTION_SETS_PATH = "datasets/question_sets"

# GitHub API for listing files
GITHUB_API_BASE = "https://api.github.com/repos/forecastingresearch/forecastbench-datasets"


class ForecastBenchClient:
    """Client for fetching ForecastBench question sets from GitHub."""

    def __init__(
        self,
        cache_dir: str | Path = "./var/forecastbench",
        timeout: float = 30.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._client: httpx.Client | None = None

    def __enter__(self) -> ForecastBenchClient:
        self._client = httpx.Client(timeout=self.timeout)
        return self

    def __exit__(self, *args: Any) -> None:
        if self._client:
            self._client.close()
            self._client = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def list_available_question_sets(self) -> list[str]:
        """List available question sets from GitHub.

        Returns list of question set identifiers like '2025-03-02-llm'.
        """
        url = f"{GITHUB_API_BASE}/contents/{QUESTION_SETS_PATH}"
        response = self.client.get(url)
        response.raise_for_status()

        files = response.json()
        question_sets = []

        for f in files:
            name = f.get("name", "")
            if name.endswith("-llm.json"):
                # Extract identifier: "2025-03-02-llm.json" -> "2025-03-02-llm"
                question_sets.append(name.replace(".json", ""))

        question_sets.sort(reverse=True)  # Most recent first
        logger.info("list_question_sets", count=len(question_sets))
        return question_sets

    def get_latest_question_set_id(self) -> str | None:
        """Get the most recent question set identifier."""
        sets = self.list_available_question_sets()
        return sets[0] if sets else None

    def download_question_set(
        self,
        question_set_id: str,
        force: bool = False,
    ) -> Path:
        """Download a question set JSON file.

        Args:
            question_set_id: e.g., "2025-03-02-llm"
            force: Re-download even if cached

        Returns:
            Path to the downloaded JSON file
        """
        filename = f"{question_set_id}.json"
        local_path = self.cache_dir / filename

        if local_path.exists() and not force:
            logger.info("using_cached_question_set", path=str(local_path))
            return local_path

        url = f"{GITHUB_RAW_BASE}/{QUESTION_SETS_PATH}/{filename}"
        logger.info("downloading_question_set", url=url)

        response = self.client.get(url)
        response.raise_for_status()

        with open(local_path, "w", encoding="utf-8") as f:
            f.write(response.text)

        logger.info("downloaded_question_set", path=str(local_path))
        return local_path

    def load_question_set(
        self,
        question_set_id: str | None = None,
        force_download: bool = False,
    ) -> FBQuestionSet:
        """Load a question set, downloading if necessary.

        Args:
            question_set_id: e.g., "2025-03-02-llm". If None, uses latest.
            force_download: Re-download even if cached

        Returns:
            Parsed FBQuestionSet
        """
        if question_set_id is None:
            question_set_id = self.get_latest_question_set_id()
            if question_set_id is None:
                raise ValueError("No question sets available")

        local_path = self.download_question_set(question_set_id, force=force_download)
        return self.parse_question_set(local_path, question_set_id)

    def parse_question_set(self, path: Path, question_set_id: str) -> FBQuestionSet:
        """Parse a question set JSON file into structured objects."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        # Extract forecast due date from question_set_id (e.g., "2025-03-02-llm" -> 2025-03-02)
        date_str = question_set_id.replace("-llm", "")
        forecast_due_date = date.fromisoformat(date_str)

        # Parse questions
        raw_questions = data.get("questions", [])
        questions = []

        for q in raw_questions:
            try:
                source = FBSource(q.get("source", ""))
            except ValueError:
                logger.warning("unknown_source", source=q.get("source"), id=q.get("id"))
                continue

            # Parse freeze_datetime if present
            freeze_dt = None
            if "freeze_datetime" in q:
                with suppress(ValueError, TypeError):
                    freeze_dt = datetime.fromisoformat(q["freeze_datetime"].replace("Z", "+00:00"))

            questions.append(
                FBQuestion(
                    id=str(q.get("id", "")),
                    source=source,
                    question=q.get("question", ""),
                    resolution_dates=q.get("resolution_dates"),
                    freeze_datetime=freeze_dt,
                    background=q.get("background"),
                    fine_print=q.get("fine_print"),
                    resolution_criteria=q.get("resolution_criteria"),
                    url=q.get("url"),
                    freeze_datetime_value=q.get("freeze_datetime_value"),
                    raw=q,
                )
            )

        # Parse global freeze_datetime
        global_freeze = None
        if "freeze_datetime" in data:
            with suppress(ValueError, TypeError):
                global_freeze = datetime.fromisoformat(
                    data["freeze_datetime"].replace("Z", "+00:00")
                )

        question_set = FBQuestionSet(
            question_set=question_set_id,
            forecast_due_date=forecast_due_date,
            questions=questions,
            freeze_datetime=global_freeze,
        )

        logger.info(
            "parsed_question_set",
            question_set=question_set_id,
            total_questions=len(questions),
            market_questions=len(question_set.market_questions),
            dataset_questions=len(question_set.dataset_questions),
        )

        return question_set

    def download_human_forecasts(self, forecast_type: str = "superforecaster") -> Path:
        """Download human forecast baseline data.

        Args:
            forecast_type: "superforecaster" or "public"

        Returns:
            Path to downloaded JSON file
        """
        valid_types = {"superforecaster", "public"}
        if forecast_type not in valid_types:
            raise ValueError(f"forecast_type must be one of {valid_types}")

        filename = f"human_forecasts_{forecast_type}.json"
        local_path = self.cache_dir / filename

        if local_path.exists():
            return local_path

        # Human forecasts are in a different location
        url = f"{GITHUB_RAW_BASE}/datasets/human_forecasts/{filename}"
        logger.info("downloading_human_forecasts", url=url)

        response = self.client.get(url)
        response.raise_for_status()

        with open(local_path, "w", encoding="utf-8") as f:
            f.write(response.text)

        return local_path
