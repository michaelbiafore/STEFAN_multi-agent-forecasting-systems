from __future__ import annotations

from datetime import date, timedelta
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


class TavilySearchClient(SearchClient):
    """Tavily search client with point-in-time filtering and caching.

    Supports backtesting by filtering results to those published before a
    specified cutoff date, preventing lookahead bias.
    """

    PROVIDER = "tavily"

    def __init__(
        self,
        api_key: str,
        allowed_domains: list[str],
        blocked_domains: list[str],
        cache_dir: str | Path | None = None,
        enable_cache: bool = True,
    ) -> None:
        self._api_key = api_key
        self._allowed = {d.lower() for d in allowed_domains}
        self._blocked = {d.lower() for d in blocked_domains}
        self._logger = get_logger(component="tavily_search")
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

        if cutoff_date:
            results = self._search_with_date_filter(query, max_results, cutoff_date)
        else:
            results = self._search_general(query, max_results)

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

    def _search_general(self, query: str, max_results: int) -> list[SearchResult]:
        payload: dict[str, Any] = {
            "api_key": self._api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            data = resp.json()

        return self._parse_results(data.get("results", []))

    def _search_with_date_filter(
        self,
        query: str,
        max_results: int,
        cutoff_date: date,
    ) -> list[SearchResult]:
        start_date = cutoff_date - timedelta(days=90)

        payload: dict[str, Any] = {
            "api_key": self._api_key,
            "query": query,
            "max_results": max_results * 2,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
            "days": 90,
        }

        self._logger.info(
            "point_in_time_search",
            query=query[:50],
            cutoff_date=cutoff_date.isoformat(),
            start_date=start_date.isoformat(),
        )

        with httpx.Client(timeout=30.0) as client:
            resp = client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            data = resp.json()

        results = self._parse_results(data.get("results", []))
        filtered = filter_by_date(results, cutoff_date)

        if len(filtered) < len(results):
            self._logger.info(
                "filtered_future_results",
                original_count=len(results),
                filtered_count=len(filtered),
                cutoff_date=cutoff_date.isoformat(),
            )

        return filtered[:max_results]

    def _parse_results(self, items: list[dict[str, Any]]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for item in items:
            url = item.get("url")
            if url and not domain_allowed(url, self._allowed, self._blocked):
                continue
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=url,
                    snippet=item.get("content"),
                    published=item.get("published_date"),
                    score=item.get("score"),
                )
            )
        return results
