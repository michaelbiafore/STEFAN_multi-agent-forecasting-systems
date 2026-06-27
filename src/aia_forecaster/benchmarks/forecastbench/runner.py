"""Batch forecaster for ForecastBench questions."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from aia_forecaster.agent import AIAForecaster
from aia_forecaster.agent.forecaster import AIAForecasterConfig
from aia_forecaster.benchmarks.forecastbench.adapter import ForecastBenchAdapter, ForecastTask
from aia_forecaster.benchmarks.forecastbench.schemas import FBForecast, FBQuestionSet
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.forecasts import Forecast
from aia_forecaster.schemas.runs import ForecastRunRecord
from aia_forecaster.storage import Database, Repository

logger = get_logger(component="forecastbench.runner")


@dataclass
class ForecastResult:
    """Result of forecasting a single task."""

    task: ForecastTask
    forecast: Forecast | None = None
    run_record: ForecastRunRecord | None = None
    error: str | None = None
    duration_seconds: float = 0.0

    @property
    def success(self) -> bool:
        return self.forecast is not None and self.error is None


@dataclass
class BatchRunStats:
    """Statistics from a batch forecasting run."""

    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    total_duration_seconds: float = 0.0

    @property
    def success_rate(self) -> float:
        if self.completed_tasks == 0:
            return 0.0
        return (self.completed_tasks - self.failed_tasks) / self.completed_tasks

    @property
    def avg_duration_seconds(self) -> float:
        if self.completed_tasks == 0:
            return 0.0
        return self.total_duration_seconds / self.completed_tasks


class ForecastBenchRunner:
    """Runs AIA Forecaster on ForecastBench question sets.

    This is the main orchestrator that:
    1. Takes a question set
    2. Converts questions to Market format
    3. Runs AIAForecaster on each
    4. Collects results for submission
    """

    def __init__(
        self,
        forecaster: AIAForecaster,
        config: AIAForecasterConfig,
        database: Database,
        output_dir: str | Path = "./var/forecastbench/runs",
    ) -> None:
        self.forecaster = forecaster
        self.config = config
        self.database = database
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_single(
        self,
        task: ForecastTask,
        repo: Repository,
        config_snapshot: dict,
    ) -> ForecastResult:
        """Run a single forecast task."""
        start_time = time.time()

        try:
            # No market price for ForecastBench (that's the point - pure forecasting)
            price = None

            forecast, run_record = self.forecaster.forecast_market(
                repo=repo,
                market=task.market,
                price=price,
                config_snapshot=config_snapshot,
            )

            # Store in database
            repo.insert_run_record(run_record)
            repo.insert_forecast(forecast)

            duration = time.time() - start_time

            logger.info(
                "forecast_complete",
                task_id=task.task_id,
                p_yes=forecast.p_yes_final,
                duration=round(duration, 2),
            )

            return ForecastResult(
                task=task,
                forecast=forecast,
                run_record=run_record,
                duration_seconds=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(
                "forecast_failed",
                task_id=task.task_id,
                error=str(e),
                duration=round(duration, 2),
            )
            return ForecastResult(
                task=task,
                error=str(e),
                duration_seconds=duration,
            )

    def run_batch(
        self,
        question_set: FBQuestionSet,
        max_tasks: int | None = None,
        max_dataset_horizons: int | None = None,
        parallel_workers: int = 1,
        progress_callback: Callable[[int, int, ForecastResult], None] | None = None,
    ) -> tuple[list[ForecastResult], BatchRunStats]:
        """Run forecasts on a batch of questions.

        Args:
            question_set: The ForecastBench question set
            max_tasks: Limit total tasks (for testing)
            max_dataset_horizons: Limit dataset horizons per question
            parallel_workers: Number of parallel forecast workers
            progress_callback: Called after each forecast with (completed, total, result)

        Returns:
            Tuple of (results list, batch stats)
        """
        adapter = ForecastBenchAdapter(question_set)
        task_counts = adapter.get_task_count(max_dataset_horizons=max_dataset_horizons)

        stats = BatchRunStats(
            total_tasks=min(task_counts["total_tasks"], max_tasks or float("inf")),
        )

        logger.info(
            "batch_start",
            question_set=question_set.question_set,
            total_tasks=stats.total_tasks,
            market_tasks=task_counts["market_tasks"],
            dataset_tasks=task_counts["dataset_tasks"],
            parallel_workers=parallel_workers,
        )

        # Collect tasks
        tasks = list(adapter.iter_all_tasks(max_dataset_horizons=max_dataset_horizons))
        if max_tasks:
            tasks = tasks[:max_tasks]

        results: list[ForecastResult] = []

        # Get config snapshot for logging
        config_snapshot = {
            "num_agents": self.config.num_agents,
            "agent_max_steps": self.config.agent_max_steps,
            "aggregation_method": self.config.aggregation_method,
            "calibration_method": self.config.calibration_method,
        }

        with self.database.session() as session:
            repo = Repository(session)

            if parallel_workers <= 1:
                # Sequential execution
                for i, task in enumerate(tasks):
                    result = self.run_single(task, repo, config_snapshot)
                    results.append(result)

                    stats.completed_tasks += 1
                    stats.total_duration_seconds += result.duration_seconds
                    if result.error:
                        stats.failed_tasks += 1

                    if progress_callback:
                        progress_callback(i + 1, len(tasks), result)
            else:
                # Parallel execution
                # Note: Each worker needs its own session for thread safety
                def run_task(task: ForecastTask) -> ForecastResult:
                    with self.database.session() as task_session:
                        task_repo = Repository(task_session)
                        return self.run_single(task, task_repo, config_snapshot)

                with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                    futures = {executor.submit(run_task, task): task for task in tasks}

                    for i, future in enumerate(as_completed(futures)):
                        result = future.result()
                        results.append(result)

                        stats.completed_tasks += 1
                        stats.total_duration_seconds += result.duration_seconds
                        if result.error:
                            stats.failed_tasks += 1

                        if progress_callback:
                            progress_callback(i + 1, len(tasks), result)

        stats.completed_at = datetime.now(UTC)

        logger.info(
            "batch_complete",
            question_set=question_set.question_set,
            completed=stats.completed_tasks,
            failed=stats.failed_tasks,
            success_rate=round(stats.success_rate, 3),
            avg_duration=round(stats.avg_duration_seconds, 2),
            total_duration=round(stats.total_duration_seconds, 2),
        )

        return results, stats

    def results_to_forecasts(
        self,
        results: list[ForecastResult],
    ) -> list[FBForecast]:
        """Convert forecast results to ForecastBench submission format."""
        fb_forecasts: list[FBForecast] = []

        for result in results:
            if not result.success or result.forecast is None:
                continue

            fb_forecast = FBForecast(
                id=result.task.fb_question.id,
                source=result.task.fb_question.source,
                forecast=result.forecast.p_yes_final,
                resolution_date=result.task.resolution_date.isoformat() if result.task.resolution_date else None,
                reasoning=result.forecast.rationale_short[:500] if result.forecast.rationale_short else None,
            )
            fb_forecasts.append(fb_forecast)

        return fb_forecasts
