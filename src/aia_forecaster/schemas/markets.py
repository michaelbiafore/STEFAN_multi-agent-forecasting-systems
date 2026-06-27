from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Platform(StrEnum):
    manifold = "manifold"
    polymarket = "polymarket"
    metaculus = "metaculus"
    kalshi = "kalshi"


class MarketType(StrEnum):
    binary = "binary"
    multi = "multi"
    unknown = "unknown"


class MarketStatus(StrEnum):
    open = "open"
    closed = "closed"
    resolved = "resolved"
    unknown = "unknown"


class MarketOutcome(BaseModel):
    name: str
    id: str | None = None


class Market(BaseModel):
    platform: Platform
    market_id: str
    title: str
    description: str | None = None
    url: str | None = None

    market_type: MarketType = MarketType.binary
    status: MarketStatus = MarketStatus.unknown

    open_time: datetime | None = None
    close_time: datetime | None = None
    resolution_time: datetime | None = None
    resolution: bool | None = None

    outcomes: list[MarketOutcome] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class MarketPriceSnapshot(BaseModel):
    platform: Platform
    market_id: str
    ts: datetime
    p_yes: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
