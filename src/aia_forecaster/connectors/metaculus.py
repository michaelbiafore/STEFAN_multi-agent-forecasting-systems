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


class MetaculusConnector(MarketConnector):
    def __init__(self, base_url: str, token: str | None) -> None:
        rate = RateLimiter(min_interval_seconds=0.3)
        headers = {}
        if token:
            headers["Authorization"] = f"Token {token}"
        self._http = HttpClient(base_url=base_url, headers=headers, rate_limiter=rate)
        self._has_token = bool(token)

    def name(self) -> str:
        return Platform.metaculus.value

    def list_markets(self, limit: int = 100, cursor: str | None = None) -> tuple[list[Market], str | None]:
        if not self._has_token:
            raise RuntimeError("Metaculus connector requires METACULUS_TOKEN (official API requires auth).")

        offset = int(cursor) if cursor else 0
        params = {"limit": min(limit, 100), "offset": offset, "status": "open"}
        resp = self._http.get("/questions/", params=params).json()
        items = resp.get("results", [])
        markets = [self._parse_question(item) for item in items]
        next_cursor = str(offset + len(markets)) if markets else None
        return markets, next_cursor

    def get_market(self, market_id: str) -> Market:
        if not self._has_token:
            raise RuntimeError("Metaculus connector requires METACULUS_TOKEN (official API requires auth).")
        resp = self._http.get(f"/questions/{market_id}/").json()
        return self._parse_question(resp)

    def get_price_snapshot(self, market_id: str) -> MarketPriceSnapshot | None:
        q = self.get_market(market_id)
        p_yes = self._extract_community_p_yes(q.raw)
        return MarketPriceSnapshot(
            platform=Platform.metaculus,
            market_id=market_id,
            ts=datetime.now(UTC),
            p_yes=p_yes,
            raw={"source": "metaculus_api2", "question": q.raw},
        )

    def get_resolution(self, market_id: str) -> bool | None:
        q = self.get_market(market_id)
        return q.resolution

    @staticmethod
    def _extract_community_p_yes(raw: dict[str, Any]) -> float | None:
        cp = raw.get("community_prediction") or raw.get("communityPrediction") or raw.get("prediction")
        if isinstance(cp, dict):
            val = cp.get("full") or cp.get("q2") or cp.get("median")
            if isinstance(val, (int, float)):
                return float(val)
        if isinstance(cp, (int, float)):
            return float(cp)
        return None

    @staticmethod
    def _parse_question(item: dict[str, Any]) -> Market:
        title = str(item.get("title") or "")
        description = item.get("description") or item.get("resolution_criteria")
        url = item.get("url") or item.get("page_url")

        status_raw = str(item.get("status") or "").lower()
        status = MarketStatus.unknown
        if "open" in status_raw:
            status = MarketStatus.open
        elif "closed" in status_raw:
            status = MarketStatus.closed
        elif "resolved" in status_raw:
            status = MarketStatus.resolved

        resolution = None
        if status == MarketStatus.resolved:
            res = item.get("resolution") or item.get("answer")
            if isinstance(res, bool):
                resolution = res
            if isinstance(res, str):
                if res.lower() in ("yes", "true", "1"):
                    resolution = True
                elif res.lower() in ("no", "false", "0"):
                    resolution = False

        market_type = MarketType.binary
        outcomes = [MarketOutcome(name="YES"), MarketOutcome(name="NO")]

        close_time = None
        if item.get("close_time"):
            try:
                close_time = datetime.fromisoformat(str(item["close_time"]).replace("Z", "+00:00"))
            except Exception:
                close_time = None

        return Market(
            platform=Platform.metaculus,
            market_id=str(item.get("id")),
            title=title,
            description=description,
            url=url,
            market_type=market_type,
            status=status,
            open_time=None,
            close_time=close_time,
            resolution_time=None,
            resolution=resolution,
            outcomes=outcomes,
            raw=item,
        )
