"""ForecastBench integration for AIA Forecaster.

ForecastBench is a dynamic, contamination-free benchmark for LLM forecasting
accuracy with human comparison groups. This module provides:

- Question set fetching from GitHub
- Conversion to aia-forecaster Market format
- Batch forecasting runner
- Submission file generation

See: https://www.forecastbench.org/
Repository: https://github.com/forecastingresearch/forecastbench
"""

from __future__ import annotations

from aia_forecaster.benchmarks.forecastbench.adapter import ForecastBenchAdapter
from aia_forecaster.benchmarks.forecastbench.client import ForecastBenchClient
from aia_forecaster.benchmarks.forecastbench.runner import ForecastBenchRunner
from aia_forecaster.benchmarks.forecastbench.schemas import (
    FBForecast,
    FBQuestion,
    FBQuestionSet,
    FBSource,
    FBSubmission,
)
from aia_forecaster.benchmarks.forecastbench.submission import SubmissionBuilder

__all__ = [
    "FBQuestion",
    "FBQuestionSet",
    "FBForecast",
    "FBSubmission",
    "FBSource",
    "ForecastBenchClient",
    "ForecastBenchAdapter",
    "ForecastBenchRunner",
    "SubmissionBuilder",
]
