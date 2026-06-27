"""Linkup search client (SEARCH-A / answer engine).

In sourcedAnswer mode, returns one synthesized answer plus citation list.
We expose the answer as the snippet of the first result (no URL; the
content *is* the answer) and the citations as subsequent results.
"""

from __future__ import annotations

from datetime import date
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


class LinkupSearchClient(SearchClient):
    """Linkup search client with caching and point-in-time filtering."""

    PROVIDER = "linkup"

    def __init__(
        self,
        api_key: str,
        allowed_domains: list[str],
        blocked_domains: list[str],
        endpoint: str = "https://api.linkup.so/v1/search",
        depth: str = "standard",
        output_type: str = "sourcedAnswer",
        cache_dir: str | Path | None = None,
        enable_cache: bool = True,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._depth = depth
        self._output_type = output_type
        self._allowed = {d.lower() for d in allowed_domains}
        self._blocked = {d.lower() for d in blocked_domains}
        self._logger = get_logger(component="linkup_search")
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

        payload: dict[str, Any] = {
            "q": query,
            "depth": self._depth,
            "outputType": self._output_type,
        }
        if cutoff_date:
            payload["toDate"] = cutoff_date.isoformat()

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(self._endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        if self._output_type == "sourcedAnswer":
            results = self._parse_sourced_answer(data, max_results)
        else:
            results = self._parse_search_results(data.get("results", []))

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

    def _parse_sourced_answer(self, data: dict[str, Any], max_results: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        answer = data.get("answer")
        if answer:
            results.append(
                SearchResult(
                    title="Linkup synthesized answer",
                    url=None,
                    snippet=str(answer),
                    published=None,
                    score=None,
                )
            )
        for source in data.get("sources", []):
            url = source.get("url")
            if url and not domain_allowed(url, self._allowed, self._blocked):
                continue
            results.append(
                SearchResult(
                    title=str(source.get("name") or source.get("title") or ""),
                    url=url,
                    snippet=source.get("snippet") or source.get("content"),
                    published=source.get("publishedDate") or source.get("date"),
                    score=None,
                )
            )
        return results

    def _parse_search_results(self, items: list[dict[str, Any]]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for item in items:
            url = item.get("url")
            if url and not domain_allowed(url, self._allowed, self._blocked):
                continue
            results.append(
                SearchResult(
                    title=str(item.get("name") or item.get("title") or ""),
                    url=url,
                    snippet=item.get("snippet") or item.get("content"),
                    published=item.get("publishedDate") or item.get("date"),
                    score=None,
                )
            )
        return results
