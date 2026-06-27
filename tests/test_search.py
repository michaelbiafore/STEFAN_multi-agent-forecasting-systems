"""Tests for search functionality including point-in-time filtering."""

from __future__ import annotations

import tempfile
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from aia_forecaster.agent.search._shared import SearchCache
from aia_forecaster.agent.search.base import SearchResult
from aia_forecaster.agent.search.tavily import TavilySearchClient


class TestSearchCache:
    """Tests for disk-based search cache."""

    def test_cache_miss_returns_none(self) -> None:
        """Cache miss should return None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = SearchCache(tmpdir)
            result = cache.get("test query", 5, None)
            assert result is None

    def test_cache_hit_returns_results(self) -> None:
        """Cached results should be returned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = SearchCache(tmpdir)
            results = [{"title": "Test", "url": "https://test.com"}]

            cache.set("test query", 5, None, results)
            cached = cache.get("test query", 5, None)

            assert cached == results

    def test_cache_key_includes_cutoff_date(self) -> None:
        """Different cutoff dates should have different cache keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = SearchCache(tmpdir)
            results1 = [{"title": "Result1"}]
            results2 = [{"title": "Result2"}]

            cache.set("query", 5, date(2024, 1, 1), results1)
            cache.set("query", 5, date(2024, 1, 2), results2)

            cached1 = cache.get("query", 5, date(2024, 1, 1))
            cached2 = cache.get("query", 5, date(2024, 1, 2))

            assert cached1 == results1
            assert cached2 == results2

    def test_expired_cache_returns_none(self) -> None:
        """Expired cache entries should return None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = SearchCache(tmpdir)
            results = [{"title": "Test"}]

            # Set with negative TTL to ensure immediate expiration
            cache.set("query", 5, None, results, ttl=-1)

            # Should be expired immediately
            cached = cache.get("query", 5, None)
            assert cached is None

    def test_cache_key_deterministic(self) -> None:
        """Same inputs should produce same cache key."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = SearchCache(tmpdir)
            key1 = cache._make_key("query", 5, date(2024, 1, 1))
            key2 = cache._make_key("query", 5, date(2024, 1, 1))
            assert key1 == key2


class TestTavilySearchClient:
    """Tests for Tavily search client."""

    @patch("httpx.Client")
    def test_search_returns_results(self, mock_client_class: MagicMock) -> None:
        """Basic search should return parsed results."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {
                    "title": "Test Result",
                    "url": "https://example.com",
                    "content": "Test snippet",
                    "published_date": "2024-01-15",
                    "score": 0.95,
                }
            ]
        }
        mock_client_class.return_value.__enter__.return_value.post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = TavilySearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )

            results = client.search("test query", max_results=5)

            assert len(results) == 1
            assert results[0].title == "Test Result"
            assert results[0].url == "https://example.com"
            assert results[0].snippet == "Test snippet"

    @patch("httpx.Client")
    def test_blocked_domains_filtered(self, mock_client_class: MagicMock) -> None:
        """Results from blocked domains should be filtered out."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"title": "Good", "url": "https://good.com", "content": "Good"},
                {"title": "Bad", "url": "https://blocked.com", "content": "Bad"},
            ]
        }
        mock_client_class.return_value.__enter__.return_value.post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = TavilySearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=["blocked.com"],
                cache_dir=tmpdir,
            )

            results = client.search("test query", max_results=5)

            assert len(results) == 1
            assert results[0].title == "Good"

    @patch("httpx.Client")
    def test_allowed_domains_only(self, mock_client_class: MagicMock) -> None:
        """Only results from allowed domains should be returned."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"title": "Allowed", "url": "https://allowed.com", "content": "OK"},
                {"title": "Other", "url": "https://other.com", "content": "Filtered"},
            ]
        }
        mock_client_class.return_value.__enter__.return_value.post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = TavilySearchClient(
                api_key="test-key",
                allowed_domains=["allowed.com"],
                blocked_domains=[],
                cache_dir=tmpdir,
            )

            results = client.search("test query", max_results=5)

            assert len(results) == 1
            assert results[0].title == "Allowed"

    @patch("httpx.Client")
    def test_point_in_time_filtering(self, mock_client_class: MagicMock) -> None:
        """Results after cutoff date should be filtered."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"title": "Old", "url": "https://a.com", "content": "Old", "published_date": "2024-01-01"},
                {"title": "New", "url": "https://b.com", "content": "New", "published_date": "2024-06-01"},
            ]
        }
        mock_client_class.return_value.__enter__.return_value.post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = TavilySearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )

            # Cutoff date is May 1, 2024 - should filter out June result
            results = client.search("test query", max_results=5, cutoff_date=date(2024, 5, 1))

            assert len(results) == 1
            assert results[0].title == "Old"

    @patch("httpx.Client")
    def test_caching_works(self, mock_client_class: MagicMock) -> None:
        """Second search should use cache and not call API."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [{"title": "Result", "url": "https://a.com", "content": "Test"}]
        }
        mock_client_class.return_value.__enter__.return_value.post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = TavilySearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )

            # First search
            results1 = client.search("test query", max_results=5)
            # Second search - should use cache
            results2 = client.search("test query", max_results=5)

            assert results1[0].title == results2[0].title
            # API should only be called once
            assert mock_client_class.return_value.__enter__.return_value.post.call_count == 1

    def test_cache_disabled(self) -> None:
        """Cache can be disabled."""
        client = TavilySearchClient(
            api_key="test-key",
            allowed_domains=[],
            blocked_domains=[],
            enable_cache=False,
        )
        assert client._cache is None


class TestSearchResult:
    """Tests for SearchResult dataclass."""

    def test_search_result_creation(self) -> None:
        """SearchResult should be created with required fields."""
        result = SearchResult(
            title="Test",
            url="https://test.com",
            snippet="Test snippet",
            published="2024-01-15",
            score=0.95,
        )
        assert result.title == "Test"
        assert result.url == "https://test.com"
        assert result.snippet == "Test snippet"
        assert result.published == "2024-01-15"
        assert result.score == 0.95

    def test_search_result_optional_fields(self) -> None:
        """Optional fields should default to None."""
        result = SearchResult(title="Test", url=None, snippet=None)
        assert result.url is None
        assert result.snippet is None
        assert result.published is None
        assert result.score is None

    def test_search_result_is_frozen(self) -> None:
        """SearchResult should be immutable."""
        result = SearchResult(title="Test", url=None, snippet=None)
        with pytest.raises(AttributeError):
            result.title = "Changed"  # type: ignore
