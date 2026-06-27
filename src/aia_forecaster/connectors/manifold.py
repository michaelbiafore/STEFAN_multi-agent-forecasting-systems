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


def _ms_to_dt(ms: int | None) -> datetime | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC)


def _extract_text_from_rich_content(content: dict[str, Any] | str | None) -> str | None:
    """Extract plain text from Manifold's TipTap/ProseMirror rich text format.

    Manifold API may return description as:
    - str: Plain text (legacy)
    - dict: TipTap document with {"type": "doc", "content": [...]}
    - None: No description
    """
    if content is None:
        return None
    if isinstance(content, str):
        return content

    if not isinstance(content, dict):
        return None

    # TipTap format: {"type": "doc", "content": [nodes...]}
    if content.get("type") != "doc":
        return None

    parts: list[str] = []

    def extract_text(node: dict[str, Any]) -> None:
        """Recursively extract text from TipTap nodes."""
        if node.get("type") == "text":
            text = node.get("text", "")
            if text:
                parts.append(text)
        # Handle child nodes
        for child in node.get("content", []):
            if isinstance(child, dict):
                extract_text(child)

    for node in content.get("content", []):
        if isinstance(node, dict):
            extract_text(node)
            # Add newline between block elements
            if node.get("type") in ("paragraph", "heading", "listItem"):
                parts.append("\n")

    text = "".join(parts).strip()
    return text if text else None


class ManifoldConnector(MarketConnector):
    def __init__(self, base_url: str) -> None:
        rate = RateLimiter(min_interval_seconds=60.0 / 500.0)
        self._http = HttpClient(base_url=base_url, rate_limiter=rate)

    def name(self) -> str:
        return Platform.manifold.value

    def list_markets(self, limit: int = 200, cursor: str | None = None) -> tuple[list[Market], str | None]:
        params: dict[str, Any] = {"limit": min(limit, 500)}
        if cursor:
            params["before"] = cursor
        resp = self._http.get("/markets", params=params).json()
        markets = [self._parse_market(item) for item in resp]
        next_cursor = markets[-1].market_id if markets else None
        return markets, next_cursor

    def get_market(self, market_id: str) -> Market:
        resp = self._http.get(f"/market/{market_id}").json()
        return self._parse_market(resp)

    def get_price_snapshot(self, market_id: str) -> MarketPriceSnapshot | None:
        m = self.get_market(market_id)
        p_yes = None
        if m.raw.get("probability") is not None:
            try:
                p_yes = float(m.raw["probability"])
            except Exception:
                p_yes = None
        return MarketPriceSnapshot(
            platform=Platform.manifold,
            market_id=market_id,
            ts=datetime.now(UTC),
            p_yes=p_yes,
            raw={"source": "manifold_market", "market": m.raw},
        )

    def get_resolution(self, market_id: str) -> bool | None:
        m = self.get_market(market_id)
        return m.resolution

    @staticmethod
    def _parse_market(item: dict[str, Any]) -> Market:
        title = str(item.get("question") or item.get("text") or item.get("title") or "")
        # Handle both plain text and TipTap rich text descriptions
        raw_description = item.get("description") or item.get("textDescription")
        description = _extract_text_from_rich_content(raw_description)
        url = item.get("url")
        market_type_raw = str(item.get("outcomeType") or item.get("type") or "BINARY").upper()

        market_type = MarketType.binary if "BINARY" in market_type_raw else MarketType.multi
        is_resolved = bool(item.get("isResolved") or False)
        is_closed = bool(item.get("isClosed") or False)

        status = MarketStatus.open
        if is_resolved:
            status = MarketStatus.resolved
        elif is_closed:
            status = MarketStatus.closed

        resolution = None
        if is_resolved:
            res = item.get("resolution")
            if res in ("YES", "NO"):
                resolution = res == "YES"
            elif isinstance(res, bool):
                resolution = res

        outcomes: list[MarketOutcome] = []
        if market_type == MarketType.binary:
            outcomes = [MarketOutcome(name="YES"), MarketOutcome(name="NO")]
        else:
            answers = item.get("answers") or []
            for ans in answers:
                outcomes.append(MarketOutcome(name=str(ans.get("text", "")), id=str(ans.get("id", ""))))

        return Market(
            platform=Platform.manifold,
            market_id=str(item.get("id")),
            title=title,
            description=description,
            url=url,
            market_type=market_type,
            status=status,
            open_time=_ms_to_dt(item.get("createdTime")),
            close_time=_ms_to_dt(item.get("closeTime")),
            resolution_time=_ms_to_dt(item.get("resolutionTime")),
            resolution=resolution,
            outcomes=outcomes,
            raw=item,
        )
