from __future__ import annotations

import pytest

from aia_forecaster.config import load_config
from aia_forecaster.runtime import build_forecaster, build_llm, build_search, init_db


def test_runtime_builds_with_mock_provider(tmp_path) -> None:
    config = load_config(
        overrides={
            "llm": {"provider": "mock", "cache_enabled": False},
            "search": {"provider": "none"},
            "storage": {"database_url": f"sqlite:///{tmp_path / 'runtime.db'}"},
        }
    )

    db = init_db(config)
    assert db is not None
    assert build_search(config) is None
    assert build_llm(config) is not None
    assert build_forecaster(config) is not None


def test_runtime_requires_tavily_key_when_search_enabled() -> None:
    config = load_config(
        overrides={
            "llm": {"provider": "mock", "cache_enabled": False},
            "search": {"provider": "tavily", "tavily": {"api_key": None}},
        }
    )

    with pytest.raises(ValueError, match="Tavily API key required"):
        build_search(config)
