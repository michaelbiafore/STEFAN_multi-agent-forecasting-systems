"""Exa search client (neural / semantic search).

Uses /search with embedded contents (single call). Default mode is
highlights with maxCharacters=4000 — SEARCH-A-style targeted excerpts that
fit comfortably in agent context. Set use_highlights=False to fetch
compact text instead (token-heavy; use only for benchmarking).
"""

from __future__ import annotations

from datetime import date, datetime, time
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


class ExaSearchClient(SearchClient):
    """Exa neural search client with caching and point-in-time filtering."""

    PROVIDER = "exa"

    def __init__(
        self,
        api_key: str,
        allowed_domains: list[str],
        blocked_domains: list[str],
        endpoint: str = "https://api.exa.ai/search",
        search_type: str = "auto",
        use_highlights: bool = True,
        highlights_max_characters: int = 4000,
        text_max_characters: int = 20000,
        cache_dir: str | Path | None = None,
        enable_cache: bool = True,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._search_type = search_type
        self._use_highlights = use_highlights
        self._highlights_max_characters = highlights_max_characters
        self._text_max_characters = text_max_characters
        self._allowed = {d.lower() for d in allowed_domains}
        self._blocked = {d.lower() for d in blocked_domains}
        self._logger = get_logger(component="exa_search")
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

        if self._use_highlights:
            contents: dict[str, Any] = {
                "highlights": {"maxCharacters": self._highlights_max_characters}
            }
        else:
            contents = {"text": {"maxCharacters": self._text_max_characters}}

        # Domain filtering at the API layer when configured (Exa supports
        # includeDomains / excludeDomains directly).
        domain_filters: dict[str, Any] = {}
        if self._allowed:
            domain_filters["includeDomains"] = sorted(self._allowed)
        if self._blocked:
            domain_filters["excludeDomains"] = sorted(self._blocked)

        payload: dict[str, Any] = {
            "query": query,
            "type": self._search_type,
            "numResults": max_results * 2 if cutoff_date else max_results,
            "contents": contents,
            **domain_filters,
        }
        if cutoff_date:
            payload["endPublishedDate"] = datetime.combine(cutoff_date, time.min).isoformat() + "Z"

        headers = {
            "x-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(self._endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        results = self._parse_results(data.get("results", []))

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
        """Parse /search response with embedded contents.

        Highlights mode: results contain a `highlights` array. Concatenate them.
        Text mode: results contain `text`.
        Domain filtering at the client side as a safety net (Exa filters at
        the API layer when includeDomains/excludeDomains are passed).
        """
        results: list[SearchResult] = []
        for item in items:
            url = item.get("url")
            if url and not domain_allowed(url, self._allowed, self._blocked):
                continue

            highlights = item.get("highlights") or []
            if highlights:
                snippet: str | None = " … ".join(str(h) for h in highlights)
            else:
                snippet = item.get("text") or item.get("summary")

            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=url,
                    snippet=snippet,
                    published=item.get("publishedDate"),
                    score=item.get("score"),
                )
            )
        return results
