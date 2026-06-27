from __future__ import annotations

from abc import ABC, abstractmethod

from aia_forecaster.schemas.markets import Market, MarketPriceSnapshot


class MarketConnector(ABC):
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def list_markets(self, limit: int = 200, cursor: str | None = None) -> tuple[list[Market], str | None]:
        raise NotImplementedError

    @abstractmethod
    def get_market(self, market_id: str) -> Market:
        raise NotImplementedError

    @abstractmethod
    def get_price_snapshot(self, market_id: str) -> MarketPriceSnapshot | None:
        raise NotImplementedError

    @abstractmethod
    def get_resolution(self, market_id: str) -> bool | None:
        raise NotImplementedError
