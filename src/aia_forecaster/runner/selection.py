"""Market selection strategies for a runner cycle.

Three sources, applied in priority order: tracked (from a remote portfolio
API), series (rule-based on the local DB), and static (explicit IDs).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Protocol

import requests

from aia_forecaster.logging import get_logger
from aia_forecaster.runner.config import (
    IngestConfig,
    RunnerConfig,
    RunnerMarket,
    RunnerSeries,
)
from aia_forecaster.schemas.markets import Platform
from aia_forecaster.storage import Repository


class MarketSelector(Protocol):
    """Strategy for choosing which markets to forecast in a run."""

    def select(self) -> list[RunnerMarket]:  # pragma: no cover - protocol
        ...


class StaticSelector:
    """Use markets explicitly listed in the runner config."""

    def __init__(self, markets: list[RunnerMarket], modes: set[str]) -> None:
        self._markets = markets
        self._modes = modes

    def select(self) -> list[RunnerMarket]:
        return [m for m in self._markets if m.mode in self._modes]


class SeriesSelector:
    """Pick the most uncertain markets from each configured series.

    "Most uncertain" = nearest to 50% probability, since those are the most
    informative to forecast. Markets self-cycle as they resolve — no manual
    ID updates needed.
    """

    def __init__(
        self,
        series: list[RunnerSeries],
        repo: Repository,
        modes: set[str],
    ) -> None:
        self._series = series
        self._repo = repo
        self._modes = modes
        self._logger = get_logger(selector="series")

    def select(self) -> list[RunnerMarket]:
        now = datetime.now(UTC)
        picked: list[RunnerMarket] = []
        for series in self._series:
            if series.mode not in self._modes:
                continue
            picked.extend(self._select_one(series, now))
        return picked

    def _select_one(
        self, series: RunnerSeries, now: datetime
    ) -> list[RunnerMarket]:
        platform = Platform(series.platform)
        rows = self._repo.list_markets_in_series(
            platform=platform, series_prefix=series.series_prefix, status="open"
        )

        # Collect in-band candidates, dropping anything resolving beyond the
        # series' horizon. Far-out economic markets are where the agent anchors
        # worst (and where prices cluster near 50%, so the old nearest-50% pick
        # was structurally biased toward them).
        best_by_event: dict[str, tuple[int, int, str]] = {}
        in_band = 0
        for row in rows:
            prob = _extract_probability(row.raw_json)
            if prob is None:
                continue
            if not (series.min_probability <= prob <= series.max_probability):
                continue
            days = _horizon_days(row.raw_json, now)
            if (
                series.max_horizon_days is not None
                and days is not None
                and days > series.max_horizon_days
            ):
                continue
            in_band += 1
            # Dedupe near-identical strikes of the same event (e.g. all the
            # KXFED-27JAN-T* contracts for one FOMC meeting): keep the most
            # uncertain representative per event.
            event = _event_key(row.raw_json, row.market_id)
            uncertainty = abs(prob - 50)
            current = best_by_event.get(event)
            if current is None or uncertainty < current[0]:
                best_by_event[event] = (uncertainty, prob, row.market_id)

        ranked = sorted(best_by_event.values(), key=lambda item: item[0])
        chosen = ranked[: series.max_markets]

        self._logger.info(
            "series_selected",
            series=series.series_prefix,
            open=len(rows),
            in_band=in_band,
            events=len(best_by_event),
            picked=[mid for _, _, mid in chosen],
        )

        return [
            RunnerMarket(
                platform=series.platform,
                market_id=market_id,
                mode=series.mode,
                category=series.category,
                priority=series.priority,
                is_featured=series.is_featured,
            )
            for _, _, market_id in chosen
        ]


class TrackedSelector:
    """Fetch the active portfolio from a remote tracked-markets endpoint."""

    def __init__(
        self,
        ingest: IngestConfig,
        default_mode: str,
    ) -> None:
        if not ingest.tracked_url:
            raise ValueError("Tracked selector requires ingest.tracked_url")
        self._url = ingest.tracked_url
        self._api_key = ingest.api_key
        self._timeout = ingest.timeout_seconds
        self._default_mode = default_mode
        self._logger = get_logger(selector="tracked")

    def select(self) -> list[RunnerMarket]:
        try:
            response = requests.get(
                self._url,
                headers={"X-Forecast-Ingest-Key": self._api_key},
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            self._logger.warning("tracked_fetch_failed", error=str(exc))
            return []

        markets = [
            RunnerMarket(
                platform=entry["platform"],
                market_id=entry["market_id"],
                mode=self._default_mode,
                category=entry.get("category", "economics"),
                priority=entry.get("priority", 0),
                is_featured=entry.get("is_featured", False),
            )
            for entry in data.get("markets", [])
        ]
        self._logger.info("tracked_returned", count=len(markets))
        return markets


def merge_selections(
    sources: list[list[RunnerMarket]],
    skip_markets: frozenset[str] = frozenset(),
) -> list[RunnerMarket]:
    """Merge selections from multiple sources, deduplicate, apply skip-list.

    Earlier sources win on duplicates (e.g. tracked > series > static).
    """
    seen: set[str] = set()
    merged: list[RunnerMarket] = []
    for source in sources:
        for market in source:
            if market.market_id in skip_markets:
                continue
            if market.market_id in seen:
                continue
            seen.add(market.market_id)
            merged.append(market)
    return merged


def build_default_selectors(
    config: RunnerConfig,
    repo: Repository,
    modes: set[str],
    use_tracked: bool,
) -> list[MarketSelector]:
    """Construct the default selector list per the runner config.

    Order: tracked → series → static. If ``use_tracked`` is set and the
    ingest config carries a tracked URL, the tracked selector goes first.
    """
    selectors: list[MarketSelector] = []
    if use_tracked and config.ingest and config.ingest.tracked_url:
        default_mode = next(iter(modes), "daily")
        selectors.append(TrackedSelector(config.ingest, default_mode=default_mode))
    if config.series:
        selectors.append(SeriesSelector(config.series, repo=repo, modes=modes))
    if config.markets:
        selectors.append(StaticSelector(config.markets, modes=modes))
    return selectors


def cap_featured_per_category(
    markets: list[RunnerMarket], max_per_category: int = 1
) -> list[RunnerMarket]:
    """Demote excess featured markets so each category features at most N.

    Keeps the original order; the first ``max_per_category`` featured markets in
    a category stay featured and the rest are demoted to ``is_featured=False``
    (still forecast, just not surfaced). Sources are merged highest-priority
    first, so the survivors are the most prominent per category. This stops one
    busy category (e.g. several federal-funds contracts) from monopolising the
    site's featured strip.
    """
    counts: dict[str, int] = {}
    result: list[RunnerMarket] = []
    for market in markets:
        if not market.is_featured:
            result.append(market)
            continue
        n = counts.get(market.category, 0)
        if n < max_per_category:
            counts[market.category] = n + 1
            result.append(market)
        else:
            result.append(replace(market, is_featured=False))
    return result


def _horizon_days(raw_json: dict | None, now: datetime) -> int | None:
    """Days until a market resolves, from its Kalshi expiration/close time."""
    if not isinstance(raw_json, dict):
        return None
    for field in ("expiration_time", "latest_expiration_time", "close_time"):
        value = raw_json.get(field)
        if not value:
            continue
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        return (dt - now).days
    return None


def _event_key(raw_json: dict | None, market_id: str) -> str:
    """Group key for near-identical contracts of the same underlying event.

    Kalshi exposes ``event_ticker`` (e.g. ``KXFED-27JAN``) shared by every
    strike of one event; fall back to stripping the trailing ``-T<strike>``.
    """
    if isinstance(raw_json, dict):
        event = raw_json.get("event_ticker")
        if event:
            return str(event)
    return market_id.rsplit("-", 1)[0]


def _extract_probability(raw_json: dict | None) -> int | None:
    """Extract a 0-100 integer probability from a market's raw_json blob.

    Kalshi serializes ``yes_ask`` / ``last_price`` on the 0-100 scale.
    Other platforms may not — series selection is currently Kalshi-only.
    """
    if not isinstance(raw_json, dict):
        return None
    for field in ("yes_ask", "last_price"):
        value = raw_json.get(field)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None
