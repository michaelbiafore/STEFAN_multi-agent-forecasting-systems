"""Shared helpers for search provider implementations.

All SearchClient implementations reuse:
- SearchCache: disk-backed TTL cache, keyed by provider+query+cutoff
- parse_published_date: tolerant date parsing for filtering
- filter_by_date: post-fetch safety net for point-in-time queries
- domain_allowed: allow/block list checking with subdomain support
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from aia_forecaster.agent.search.base import SearchResult
from aia_forecaster.logging import get_logger


class SearchCache:
    """Disk-based cache for search results with TTL support.

    Keys include the provider name so multiple providers can share the same
    cache directory without collisions.
    """

    DEFAULT_TTL_SECONDS = 86400  # 24 hours for general search
    NEWS_TTL_SECONDS = 3600  # 1 hour for news (more volatile)

    def __init__(self, cache_dir: str | Path | None = None, provider: str = "search") -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else Path("./var/search_cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._provider = provider
        self._logger = get_logger(component="search_cache")

    def _make_key(self, query: str, max_results: int, cutoff_date: date | None) -> str:
        key_data = {
            "provider": self._provider,
            "query": query,
            "max_results": max_results,
            "cutoff_date": cutoff_date.isoformat() if cutoff_date else None,
        }
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get(self, query: str, max_results: int, cutoff_date: date | None) -> list[dict[str, Any]] | None:
        """Get cached results if they exist and haven't expired."""
        key = self._make_key(query, max_results, cutoff_date)
        cache_file = self._cache_dir / f"{key}.json"

        if not cache_file.exists():
            return None

        try:
            with cache_file.open() as f:
                cached = json.load(f)

            cached_at = datetime.fromisoformat(cached["cached_at"])
            if cached_at.tzinfo is None:
                cached_at = cached_at.replace(tzinfo=UTC)
            ttl = cached.get("ttl", self.DEFAULT_TTL_SECONDS)
            if datetime.now(UTC) - cached_at > timedelta(seconds=ttl):
                cache_file.unlink(missing_ok=True)
                return None

            return cached["results"]
        except (json.JSONDecodeError, KeyError, ValueError):
            cache_file.unlink(missing_ok=True)
            return None

    def set(
        self,
        query: str,
        max_results: int,
        cutoff_date: date | None,
        results: list[dict[str, Any]],
        ttl: int | None = None,
    ) -> None:
        """Cache search results with specified TTL."""
        key = self._make_key(query, max_results, cutoff_date)
        cache_file = self._cache_dir / f"{key}.json"

        cache_data = {
            "cached_at": datetime.now(UTC).isoformat(),
            "ttl": ttl or self.DEFAULT_TTL_SECONDS,
            "results": results,
        }

        with cache_file.open("w") as f:
            json.dump(cache_data, f)


def parse_published_date(published: str | None) -> date | None:
    """Parse various published-date formats into a date.

    Handles ISO 8601, RFC 2822, and common human-readable formats.
    Returns None on unparseable input (callers should fail-open).
    """
    if not published:
        return None

    published = published.strip()

    try:
        return datetime.fromisoformat(published.replace("Z", "+00:00")).date()
    except ValueError:
        pass

    try:
        return parsedate_to_datetime(published).date()
    except (ValueError, TypeError):
        pass

    formats = [
        "%Y-%m-%d",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
        "%m/%d/%Y",
        "%d/%m/%Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(published, fmt).date()
        except ValueError:
            continue

    return None


def filter_by_date(results: list[SearchResult], cutoff_date: date) -> list[SearchResult]:
    """Drop results published on/after cutoff_date. Fail-open on unparseable dates.

    Safety net to prevent lookahead contamination — providers should respect
    date params, but we double-check here.
    """
    filtered: list[SearchResult] = []
    for r in results:
        if r.published:
            try:
                pub_date = parse_published_date(r.published)
                if pub_date and pub_date >= cutoff_date:
                    continue
            except (ValueError, TypeError):
                pass
        filtered.append(r)
    return filtered


def domain_allowed(url: str, allowed: set[str], blocked: set[str]) -> bool:
    """Check if a URL's domain passes allow/block filters.

    Matches subdomains (news.example.com matches example.com).
    Empty allowed set means "permit all non-blocked".
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()

    if not host:
        return True

    for b in blocked:
        if host == b or host.endswith("." + b):
            return False

    if not allowed:
        return True

    return any(host == a or host.endswith("." + a) for a in allowed)
