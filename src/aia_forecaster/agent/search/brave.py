"""Brave Search API client (SEARCH-B / snippet engine).

Uses the Web Search REST endpoint with the X-Subscription-Token header.
Supports coarse freshness filtering (pd/pw/pm/py) plus a post-fetch date
safety net for backtesting.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

from aia_forecaster.agent.search._shared import (
    SearchCache,
    domain_allowed,
    filter_by_date,
)
from aia_forecaster.agent.search.base import SearchClient, SearchResult
from aia_forecaster.logging import get_logger


def _freshness_for_cutoff(cutoff_date: date) -> str:
    """Pick the smallest Brave freshness window that contains the cutoff.

    Brave only supports pd/pw/pm/py. We pass the loosest window and rely
    on filter_by_date for precise enforcement.
    """
    days_ago = (datetime.now(tz=None).date() - cutoff_date).days
    if days_ago <= 1:
        return "pd"
    if days_ago <= 7:
        return "pw"
    if days_ago <= 31:
        return "pm"
    return "py"


class BraveSearchClient(SearchClient):
    """Brave Search API client with caching and point-in-time filtering."""

    PROVIDER = "brave"

    def __init__(
        self,
        api_key: str,
        allowed_domains: list[str],
        blocked_domains: list[str],
        endpoint: str = "https://api.search.brave.com/res/v1/web/search",
        safesearch: str = "moderate",
        cache_dir: str | Path | None = None,
        enable_cache: bool = True,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._safesearch = safesearch
        self._allowed = {d.lower() for d in allowed_domains}
        self._blocked = {d.lower() for d in blocked_domains}
        self._logger = get_logger(component="brave_search")
        self._cache = SearchCache(cache_dir, provider=self.PROVIDER) if enable_cache else None

    def search(
        self,
        query: str,
        max_results: int,
        cutoff_date: date | None = None,
    ) -> list[SearchResult]:
        if self._cache:
            cached = self._cache.get(query, max_results, cutoff_date)
            if cached is not None:
                self._logger.debug("cache_hit", query=query[:50], cutoff_date=str(cutoff_date))
                return [
                    SearchResult(
                        title=r["title"],
                        url=r.get("url"),
                        snippet=r.get("snippet"),
                        published=r.get("published"),
                        score=r.get("score"),
                    )
                    for r in cached
                ]

        params: dict[str, Any] = {
            "q": query,
            "count": min(max_results * 2 if cutoff_date else max_results, 20),
            "safesearch": self._safesearch,
        }
        if cutoff_date:
            params["freshness"] = _freshness_for_cutoff(cutoff_date)

        headers = {
            "X-Subscription-Token": self._api_key,
            "Accept": "application/json",
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.get(self._endpoint, params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        items = (data.get("web") or {}).get("results", [])
        results = self._parse_results(items)

        if cutoff_date:
            before = len(results)
            results = filter_by_date(results, cutoff_date)
            if len(results) < before:
                self._logger.info(
                    "filtered_future_results",
                    original_count=before,
                    filtered_count=len(results),
                    cutoff_date=cutoff_date.isoformat(),
                )

        results = results[:max_results]

        if self._cache:
            ttl = SearchCache.NEWS_TTL_SECONDS if cutoff_date else SearchCache.DEFAULT_TTL_SECONDS
            self._cache.set(
                query,
                max_results,
                cutoff_date,
                [
                    {
                        "title": r.title,
                        "url": r.url,
                        "snippet": r.snippet,
                        "published": r.published,
                        "score": r.score,
                    }
                    for r in results
                ],
                ttl=ttl,
            )

        return results

    def _parse_results(self, items: list[dict[str, Any]]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for item in items:
            url = item.get("url")
            if url and not domain_allowed(url, self._allowed, self._blocked):
                continue
            # Brave returns published-ish dates as page_age (ISO) and human "age"
            published = item.get("page_age") or item.get("age")
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=url,
                    snippet=item.get("description"),
                    published=published,
                    score=None,  # Brave does not expose a relevance score
                )
            )
        return results
