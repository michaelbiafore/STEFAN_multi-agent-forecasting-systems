"""Strip provider credentials from a serialized run record.

The forecaster persists the full ``AIAConfig`` snapshot inside each run
record so runs are reproducible. That snapshot may include API keys (e.g.
``llm.anthropic.api_key``) when secrets are loaded into config rather than
read from env at provider construction. Sanitize before sending the record
to any external sink.
"""

from __future__ import annotations

import copy
from typing import Any

# Nested paths inside ``config_snapshot`` that may hold provider credentials.
SENSITIVE_PATHS: tuple[tuple[str, ...], ...] = (
    ("llm", "openai", "api_key"),
    ("llm", "anthropic", "api_key"),
    ("llm", "deepseek", "api_key"),
    ("llm", "openrouter", "api_key"),
    ("search", "tavily", "api_key"),
    ("search", "brave", "api_key"),
    ("search", "exa", "api_key"),
    ("search", "linkup", "api_key"),
    ("markets", "credentials", "manifold_api_key"),
    ("markets", "credentials", "metaculus_token"),
    ("markets", "credentials", "kalshi_api_key_id"),
    ("markets", "credentials", "kalshi_private_key_path"),
)


def sanitize_run_record(record_json: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``record_json`` with provider credentials stripped."""
    sanitized = copy.deepcopy(record_json)
    config_snapshot = sanitized.get("config_snapshot")
    if not isinstance(config_snapshot, dict):
        return sanitized
    for path in SENSITIVE_PATHS:
        _drop_nested_key(config_snapshot, path)
    return sanitized


def extract_model_name(run_record_json: dict[str, Any]) -> str | None:
    """Return the concrete LLM model id from a sanitized run record.

    Resolves ``config_snapshot.llm.{provider}.model``.
    """
    cfg = run_record_json.get("config_snapshot") or {}
    if not isinstance(cfg, dict):
        return None
    llm = cfg.get("llm")
    if not isinstance(llm, dict):
        return None
    provider = llm.get("provider")
    if not isinstance(provider, str):
        return None
    section = llm.get(provider)
    if not isinstance(section, dict):
        return None
    model = section.get("model")
    return model if isinstance(model, str) and model else None


def _drop_nested_key(obj: dict[str, Any], path: tuple[str, ...]) -> None:
    node: Any = obj
    for key in path[:-1]:
        if not isinstance(node, dict) or key not in node:
            return
        node = node[key]
    if isinstance(node, dict):
        node.pop(path[-1], None)
