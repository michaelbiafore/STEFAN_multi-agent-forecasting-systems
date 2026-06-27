"""HTTP ingest sink — POSTs forecast payloads to a remote service."""

from __future__ import annotations

from typing import Any

import requests

from aia_forecaster.logging import get_logger
from aia_forecaster.runner.config import IngestConfig, RunnerMarket
from aia_forecaster.runner.sinks.ingest_payload import build_ingest_payload
from aia_forecaster.runner.types import ForecastBundle


class HttpIngestSink:
    """POST forecasts to an authenticated ingest endpoint."""

    def __init__(self, config: IngestConfig, dry_run: bool = False) -> None:
        self._config = config
        self._dry_run = dry_run
        self._logger = get_logger(sink="http_ingest")

    def emit(self, bundle: ForecastBundle, market: RunnerMarket) -> dict[str, Any]:
        payload = build_ingest_payload(bundle, market)
        if self._dry_run:
            return {"created": False, "dry_run": True}

        response = requests.post(
            self._config.url,
            json=payload,
            headers={"X-Forecast-Ingest-Key": self._config.api_key},
            timeout=self._config.timeout_seconds,
        )
        response.raise_for_status()
        return response.json()
