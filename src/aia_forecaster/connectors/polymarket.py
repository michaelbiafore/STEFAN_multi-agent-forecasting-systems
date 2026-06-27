from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from aia_forecaster.connectors.base import MarketConnector
from aia_forecaster.connectors.http import HttpClient, RateLimiter
from aia_forecaster.schemas.markets import (
    Market,
    MarketOutcome,
    MarketPriceSnapshot,
    MarketStatus,
    MarketType,
    Platform,
)


class PolymarketGammaConnector(MarketConnector):
    def __init__(self, base_url: str) -> None:
        rate = RateLimiter(min_interval_seconds=0.05)
        self._http = HttpClient(base_url=base_url, rate_limiter=rate)

    def name(self) -> str:
        return Platform.polymarket.value

    def list_markets(self, limit: int = 200, cursor: str | None = None) -> tuple[list[Market], str | None]:
        offset = int(cursor) if cursor else 0
        params = {
            "closed": "false",
            "limit": min(limit, 200),
            "offset": offset,
        }
        resp = self._http.get("/markets", params=params).json()
        markets = [self._parse_market(item) for item in resp]
        next_cursor = str(offset + len(markets)) if markets else None
        return markets, next_cursor

    def get_market(self, market_id: str) -> Market:
        resp = self._http.get(f"/markets/{market_id}").json()
        return self._parse_market(resp)

    def get_price_snapshot(self, market_id: str) -> MarketPriceSnapshot | None:
        m = self.get_market(market_id)
        p_yes = self._extract_yes_price(m.raw)
        return MarketPriceSnapshot(
            platform=Platform.polymarket,
            market_id=market_id,
            ts=datetime.now(UTC),
            p_yes=p_yes,
            raw={"source": "polymarket_gamma", "market": m.raw},
        )

    def get_resolution(self, market_id: str) -> bool | None:
        m = self.get_market(market_id)
        return m.resolution

    @staticmethod
    def _extract_yes_price(raw: dict[str, Any]) -> float | None:
        outcomes = raw.get("outcomes")
        outcome_prices = raw.get("outcomePrices")
        if not isinstance(outcomes, list) or not isinstance(outcome_prices, list):
            return None
        if len(outcomes) != len(outcome_prices):
            return None

        for name, price in zip(outcomes, outcome_prices, strict=False):
            if str(name).strip().lower() == "yes":
                try:
                    return float(price)
                except Exception:
                    return None
        return None

    @staticmethod
    def _parse_market(item: dict[str, Any]) -> Market:
        title = str(item.get("question") or item.get("title") or "")
        description = item.get("description")
        slug = item.get("slug")
        url = f"https://polymarket.com/market/{slug}" if slug else None

        closed = bool(item.get("closed") or False)
        resolved = bool(item.get("resolved") or False)

        status = MarketStatus.open
        if resolved:
            status = MarketStatus.resolved
        elif closed:
            status = MarketStatus.closed

        resolution = None
        if resolved:
            outcome = item.get("outcome")
            if isinstance(outcome, str):
                if outcome.lower() == "yes":
                    resolution = True
                elif outcome.lower() == "no":
                    resolution = False

        market_type = MarketType.binary
        outcomes: list[MarketOutcome] = [MarketOutcome(name="YES"), MarketOutcome(name="NO")]

        end_date = item.get("endDate")
        resolution_time = None
        if isinstance(end_date, str):
            try:
                resolution_time = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
            except Exception:
                resolution_time = None

        return Market(
            platform=Platform.polymarket,
            market_id=str(item.get("id")),
            title=title,
            description=description,
            url=url,
            market_type=market_type,
            status=status,
            open_time=None,
            close_time=None,
            resolution_time=resolution_time,
            resolution=resolution,
            outcomes=outcomes,
            raw=item,
        )
