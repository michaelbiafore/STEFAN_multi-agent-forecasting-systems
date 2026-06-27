from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str | None
    snippet: str | None
    published: str | None = None
    score: float | None = None


class SearchClient(Protocol):
    """Protocol for search clients.

    Implementations must support point-in-time filtering via cutoff_date
    to prevent lookahead bias in backtesting scenarios.
    """

    def search(
        self,
        query: str,
        max_results: int,
        cutoff_date: date | None = None,
    ) -> list[SearchResult]:
        """Search for query, optionally filtering to results before cutoff_date.

        Args:
            query: Search query string
            max_results: Maximum number of results to return
            cutoff_date: If set, only return results published before this date.
                        Critical for backtesting to avoid lookahead bias.
        """
        raise NotImplementedError
