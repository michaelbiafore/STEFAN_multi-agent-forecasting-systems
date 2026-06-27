from __future__ import annotations

from aia_forecaster.agent.search.base import SearchClient, SearchResult
from aia_forecaster.agent.search.brave import BraveSearchClient
from aia_forecaster.agent.search.exa import ExaSearchClient
from aia_forecaster.agent.search.linkup import LinkupSearchClient
from aia_forecaster.agent.search.tavily import TavilySearchClient

__all__ = [
    "BraveSearchClient",
    "ExaSearchClient",
    "LinkupSearchClient",
    "SearchClient",
    "SearchResult",
    "TavilySearchClient",
]
