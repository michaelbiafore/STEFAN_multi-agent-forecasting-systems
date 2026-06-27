"""Tests for Brave/Exa/Linkup search clients.

Mock the HTTP layer; verify provider-specific request shape, response
parsing, domain filtering, point-in-time filtering, and caching behavior.
"""

from __future__ import annotations

import tempfile
from datetime import date
from unittest.mock import MagicMock, patch

from aia_forecaster.agent.search.brave import BraveSearchClient
from aia_forecaster.agent.search.exa import ExaSearchClient
from aia_forecaster.agent.search.linkup import LinkupSearchClient

# ---------------------------------------------------------------------------
# Brave
# ---------------------------------------------------------------------------


class TestBraveSearchClient:
    @patch("httpx.Client")
    def test_search_returns_results(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "web": {
                "results": [
                    {
                        "title": "Brave Result",
                        "url": "https://example.com/a",
                        "description": "Snippet text",
                        "page_age": "2026-04-15T00:00:00Z",
                    }
                ]
            }
        }
        mock_client_class.return_value.__enter__.return_value.get.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = BraveSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )
            results = client.search("test query", max_results=5)

        assert len(results) == 1
        assert results[0].title == "Brave Result"
        assert results[0].url == "https://example.com/a"
        assert results[0].snippet == "Snippet text"
        assert results[0].published == "2026-04-15T00:00:00Z"

    @patch("httpx.Client")
    def test_blocked_domain_filtered(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "web": {
                "results": [
                    {"title": "Good", "url": "https://good.com", "description": "ok"},
                    {"title": "Bad", "url": "https://blocked.com", "description": "no"},
                ]
            }
        }
        mock_client_class.return_value.__enter__.return_value.get.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = BraveSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=["blocked.com"],
                cache_dir=tmpdir,
            )
            results = client.search("test", max_results=5)

        assert len(results) == 1
        assert results[0].title == "Good"

    @patch("httpx.Client")
    def test_point_in_time_filter(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "web": {
                "results": [
                    {"title": "Old", "url": "https://a.com", "description": "old", "page_age": "2024-01-01"},
                    {"title": "New", "url": "https://b.com", "description": "new", "page_age": "2024-06-01"},
                ]
            }
        }
        mock_client_class.return_value.__enter__.return_value.get.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = BraveSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )
            results = client.search("test", max_results=5, cutoff_date=date(2024, 5, 1))

        assert len(results) == 1
        assert results[0].title == "Old"

    @patch("httpx.Client")
    def test_subscription_token_header(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"web": {"results": []}}
        mock_get = mock_client_class.return_value.__enter__.return_value.get
        mock_get.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = BraveSearchClient(
                api_key="my-secret-token",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )
            client.search("test", max_results=5)

        _, kwargs = mock_get.call_args
        assert kwargs["headers"]["X-Subscription-Token"] == "my-secret-token"


# ---------------------------------------------------------------------------
# Exa
# ---------------------------------------------------------------------------


class TestExaSearchClient:
    @patch("httpx.Client")
    def test_search_with_highlights(self, mock_client_class: MagicMock) -> None:
        search_resp = MagicMock()
        search_resp.json.return_value = {
            "results": [
                {
                    "id": "doc-1",
                    "title": "Exa Result",
                    "url": "https://example.com/x",
                    "publishedDate": "2026-03-15T00:00:00Z",
                    "score": 0.87,
                    "highlights": ["First sentence.", "Second sentence."],
                }
            ]
        }
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = search_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            client = ExaSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
                use_highlights=True,
            )
            results = client.search("query", max_results=5)

        assert len(results) == 1
        assert results[0].title == "Exa Result"
        assert results[0].snippet is not None
        assert "First sentence" in results[0].snippet
        assert results[0].score == 0.87
        # Single API call (no separate /contents call)
        assert mock_post.call_count == 1
        _, kwargs = mock_post.call_args
        assert kwargs["json"]["contents"]["highlights"]["maxCharacters"] == 4000

    @patch("httpx.Client")
    def test_search_without_highlights(self, mock_client_class: MagicMock) -> None:
        search_resp = MagicMock()
        search_resp.json.return_value = {
            "results": [
                {
                    "id": "doc-1",
                    "title": "Exa Result",
                    "url": "https://example.com/x",
                    "text": "Body text snippet",
                }
            ]
        }
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = search_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            client = ExaSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
                use_highlights=False,
            )
            results = client.search("query", max_results=5)

        assert len(results) == 1
        assert results[0].snippet == "Body text snippet"
        assert mock_post.call_count == 1
        _, kwargs = mock_post.call_args
        assert "text" in kwargs["json"]["contents"]
        assert kwargs["json"]["contents"]["text"]["maxCharacters"] == 20000

    @patch("httpx.Client")
    def test_point_in_time_sends_end_published_date(self, mock_client_class: MagicMock) -> None:
        search_resp = MagicMock()
        search_resp.json.return_value = {"results": []}
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = search_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            client = ExaSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
                use_highlights=False,
            )
            client.search("query", max_results=5, cutoff_date=date(2025, 6, 15))

        _, kwargs = mock_post.call_args
        assert "endPublishedDate" in kwargs["json"]
        assert kwargs["json"]["endPublishedDate"].startswith("2025-06-15")
        assert kwargs["headers"]["x-api-key"] == "test-key"

    @patch("httpx.Client")
    def test_blocked_domains_sent_as_exclude(self, mock_client_class: MagicMock) -> None:
        search_resp = MagicMock()
        search_resp.json.return_value = {"results": []}
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = search_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            client = ExaSearchClient(
                api_key="test-key",
                allowed_domains=["arxiv.org"],
                blocked_domains=["pinterest.com"],
                cache_dir=tmpdir,
            )
            client.search("query", max_results=5)

        _, kwargs = mock_post.call_args
        assert kwargs["json"]["includeDomains"] == ["arxiv.org"]
        assert kwargs["json"]["excludeDomains"] == ["pinterest.com"]


# ---------------------------------------------------------------------------
# Linkup
# ---------------------------------------------------------------------------


class TestLinkupSearchClient:
    @patch("httpx.Client")
    def test_sourced_answer_emits_answer_first(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "answer": "The synthesized answer text.",
            "sources": [
                {
                    "name": "Source 1",
                    "url": "https://src1.com",
                    "snippet": "Source 1 snippet",
                    "publishedDate": "2026-04-10",
                }
            ],
        }
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = LinkupSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
                output_type="sourcedAnswer",
            )
            results = client.search("query", max_results=5)

        assert len(results) == 2
        assert results[0].url is None
        assert results[0].snippet == "The synthesized answer text."
        assert results[1].title == "Source 1"
        assert results[1].url == "https://src1.com"

    @patch("httpx.Client")
    def test_search_results_mode(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"name": "R1", "url": "https://a.com", "snippet": "s1"},
                {"name": "R2", "url": "https://b.com", "snippet": "s2"},
            ]
        }
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = LinkupSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
                output_type="searchResults",
            )
            results = client.search("query", max_results=5)

        assert len(results) == 2
        assert results[0].title == "R1"
        assert results[1].title == "R2"

    @patch("httpx.Client")
    def test_to_date_sent_for_cutoff(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"answer": "", "sources": []}
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = LinkupSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=[],
                cache_dir=tmpdir,
            )
            client.search("query", max_results=5, cutoff_date=date(2025, 9, 1))

        _, kwargs = mock_post.call_args
        assert kwargs["json"]["toDate"] == "2025-09-01"
        assert kwargs["headers"]["Authorization"] == "Bearer test-key"

    @patch("httpx.Client")
    def test_blocked_domain_filtered_in_sources(self, mock_client_class: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "answer": "Answer",
            "sources": [
                {"name": "Good", "url": "https://good.com", "snippet": "ok"},
                {"name": "Bad", "url": "https://blocked.com", "snippet": "no"},
            ],
        }
        mock_post = mock_client_class.return_value.__enter__.return_value.post
        mock_post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            client = LinkupSearchClient(
                api_key="test-key",
                allowed_domains=[],
                blocked_domains=["blocked.com"],
                cache_dir=tmpdir,
            )
            results = client.search("q", max_results=5)

        # Answer + good source only (blocked source dropped)
        assert len(results) == 2
        assert results[1].title == "Good"
