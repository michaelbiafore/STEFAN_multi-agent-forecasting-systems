"""Sinks fan out a finished forecast to one or more downstream consumers.

Each sink is a small adapter that consumes a ``ForecastBundle`` and a
``RunnerMarket`` and emits to its target (HTTP endpoint, JSON files, etc.).
The runner cycle accepts a list of sinks and emits to each in order.
"""

from typing import Protocol

from aia_forecaster.runner.config import RunnerMarket
from aia_forecaster.runner.types import ForecastBundle


class ForecastSink(Protocol):
    """Emit a single forecast bundle to a downstream consumer."""

    def emit(self, bundle: ForecastBundle, market: RunnerMarket) -> dict:  # pragma: no cover - protocol
        ...


__all__ = ["ForecastSink"]
