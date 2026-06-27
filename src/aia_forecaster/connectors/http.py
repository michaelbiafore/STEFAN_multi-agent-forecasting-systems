from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from aia_forecaster.logging import get_logger


@dataclass
class RateLimiter:
    min_interval_seconds: float
    _last_ts: float = 0.0

    def wait(self) -> None:
        now = time.time()
        delta = now - self._last_ts
        if delta < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - delta)
        self._last_ts = time.time()


def _before_sleep(retry_state: RetryCallState) -> None:
    logger = get_logger(component="http_retry")
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "request_retry",
        attempt=retry_state.attempt_number,
        sleep=float(retry_state.next_action.sleep) if retry_state.next_action else None,
        exc=str(exc) if exc else None,
    )


class HttpClient:
    def __init__(
        self,
        base_url: str,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._client = httpx.Client(base_url=base_url, headers=headers, timeout=timeout_seconds)
        self._rate = rate_limiter
        self._logger = get_logger(component="http_client", base_url=base_url)

    def close(self) -> None:
        self._client.close()

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        wait=wait_exponential(min=0.5, max=8.0),
        stop=stop_after_attempt(5),
        before_sleep=_before_sleep,
        reraise=True,
    )
    def get(self, path: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
        if self._rate:
            self._rate.wait()
        resp = self._client.get(path, params=params, headers=headers)
        self._logger.debug("http_get", path=path, status_code=resp.status_code)
        resp.raise_for_status()
        return resp
