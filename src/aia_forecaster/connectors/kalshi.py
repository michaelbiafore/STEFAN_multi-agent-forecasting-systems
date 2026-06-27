from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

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


def _parse_dt(value: Any) -> datetime | None:
    """Parse a Kalshi ISO8601 timestamp (e.g. ``2026-05-07T14:00:00Z``)."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class KalshiAuth:
    api_key_id: str
    private_key_pem_path: str

    def load_private_key(self) -> rsa.RSAPrivateKey:
        key_bytes = Path(self.private_key_pem_path).read_bytes()
        return serialization.load_pem_private_key(key_bytes, password=None)  # type: ignore[return-value]

    def sign(self, timestamp_ms: str, method: str, path: str) -> str:
        message = f"{timestamp_ms}{method.upper()}{path}".encode()
        private_key = self.load_private_key()
        signature = private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(signature).decode("utf-8")

    def headers(self, method: str, path: str) -> dict[str, str]:
        ts_ms = str(int(datetime.now(UTC).timestamp() * 1000))
        sig = self.sign(ts_ms, method, path)
        return {
            "KALSHI-ACCESS-KEY": self.api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts_ms,
            "KALSHI-ACCESS-SIGNATURE": sig,
        }


class KalshiConnector(MarketConnector):
    """Kalshi market connector.

    Supports public read-only access (no auth required) for market data.
    Authentication is only required for trading operations.
    """

    def __init__(self, base_url: str, auth: KalshiAuth | None = None) -> None:
        self._auth = auth
        rate = RateLimiter(min_interval_seconds=0.25)
        self._http = HttpClient(base_url=base_url, rate_limiter=rate)

    def name(self) -> str:
        return Platform.kalshi.value

    def _get_headers(self, method: str, path: str) -> dict[str, str]:
        """Get headers for request. Returns auth headers if configured, empty dict otherwise."""
        if self._auth is not None:
            return self._auth.headers(method, f"/trade-api/v2{path}")
        return {}

    def list_markets(
        self,
        limit: int = 200,
        cursor: str | None = None,
        series_ticker: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Market], str | None]:
        """List markets. Works without authentication (public read access)."""
        params: dict[str, Any] = {"limit": min(limit, 200)}
        if cursor:
            params["cursor"] = cursor
        if series_ticker:
            params["series_ticker"] = series_ticker
        if status:
            params["status"] = status
        path = "/markets"
        headers = self._get_headers("GET", path)
        resp = self._http.get(path, params=params, headers=headers).json()
        items = resp.get("markets", []) if isinstance(resp, dict) else []
        markets = [self._parse_market(item) for item in items]
        next_cursor = resp.get("cursor") if isinstance(resp, dict) else None
        return markets, next_cursor

    def list_series(self, limit: int = 200) -> list[dict[str, Any]]:
        """List available series (event categories). Works without authentication."""
        path = "/series"
        headers = self._get_headers("GET", path)
        resp = self._http.get(path, params={"limit": limit}, headers=headers).json()
        return resp.get("series", []) if isinstance(resp, dict) else []

    def list_events(self, limit: int = 200, status: str | None = None) -> list[dict[str, Any]]:
        """List events. Works without authentication."""
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        path = "/events"
        headers = self._get_headers("GET", path)
        resp = self._http.get(path, params=params, headers=headers).json()
        return resp.get("events", []) if isinstance(resp, dict) else []

    def get_market(self, market_id: str) -> Market:
        """Get a single market by ticker. Works without authentication."""
        path = f"/markets/{market_id}"
        headers = self._get_headers("GET", path)
        resp = self._http.get(path, headers=headers).json()
        return self._parse_market(resp.get("market", resp))

    def get_price_snapshot(self, market_id: str) -> MarketPriceSnapshot | None:
        m = self.get_market(market_id)
        p_yes = self._extract_yes_mid(m.raw)
        return MarketPriceSnapshot(
            platform=Platform.kalshi,
            market_id=market_id,
            ts=datetime.now(UTC),
            p_yes=p_yes,
            raw={"source": "kalshi_trade_api", "market": m.raw},
        )

    def get_resolution(self, market_id: str) -> bool | None:
        m = self.get_market(market_id)
        return m.resolution

    def _require_auth(self) -> None:
        """Raise error if auth not configured. Used for trading operations."""
        if self._auth is None:
            raise RuntimeError("This operation requires authentication. Set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH.")

    @staticmethod
    def _extract_yes_mid(raw: dict[str, Any]) -> float | None:
        """Extract YES probability from market data.

        Kalshi returns prices in cents (0-100 integers), so we divide by 100
        to get probabilities in [0.0, 1.0] range.
        """
        yes_bid = raw.get("yes_bid") or raw.get("yesBid")
        yes_ask = raw.get("yes_ask") or raw.get("yesAsk")
        last = raw.get("last_price") or raw.get("lastPrice")
        try:
            if yes_bid is not None and yes_ask is not None:
                return (float(yes_bid) + float(yes_ask)) / 200.0  # cents to probability
            if last is not None:
                return float(last) / 100.0  # cents to probability
        except Exception:
            return None
        return None

    @staticmethod
    def _parse_market(item: dict[str, Any]) -> Market:
        title = str(item.get("title") or item.get("subtitle") or item.get("ticker") or "")
        description = item.get("rules") or item.get("description")
        url = item.get("url")

        status_raw = str(item.get("status") or "").lower()
        status = MarketStatus.unknown
        if "open" in status_raw or "active" in status_raw:
            status = MarketStatus.open
        elif "closed" in status_raw:
            status = MarketStatus.closed
        elif "settled" in status_raw or "resolved" in status_raw:
            status = MarketStatus.resolved

        resolution = None
        if status == MarketStatus.resolved:
            res = item.get("result") or item.get("resolution")
            if isinstance(res, str):
                if res.lower() in ("yes", "true"):
                    resolution = True
                elif res.lower() in ("no", "false"):
                    resolution = False

        outcomes = [MarketOutcome(name="YES"), MarketOutcome(name="NO")]

        # Resolution ("when does it settle?") is the expiration time, not the
        # trading-close time — the question outcome isn't known until then.
        # Prefer expiration_time, falling back through Kalshi's variants and
        # finally close_time. Without this the downstream website shows no
        # "Resolves:" date and can't tell that a market has ended.
        close_time = _parse_dt(
            item.get("expiration_time")
            or item.get("latest_expiration_time")
            or item.get("expected_expiration_time")
            or item.get("close_time")
        )
        resolution_time = (
            _parse_dt(item.get("settled_time"))
            if status == MarketStatus.resolved
            else None
        )

        return Market(
            platform=Platform.kalshi,
            market_id=str(item.get("ticker") or item.get("id") or ""),
            title=title,
            description=description,
            url=url,
            market_type=MarketType.binary,
            status=status,
            open_time=_parse_dt(item.get("open_time")),
            close_time=close_time,
            resolution_time=resolution_time,
            resolution=resolution,
            outcomes=outcomes,
            raw=item,
        )
