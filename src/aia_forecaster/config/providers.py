"""Provider presets for the ``aia`` system — mirrors the notebooks' table.

The notebooks resolve the same three intent-named variables
(``LLM_PROVIDER`` / ``LLM_API_KEY`` / ``LLM_MODEL``) in
``notebooks/utils/provider_presets.py``. This module is the system-side mirror:
the ``base_url`` and ``default_model`` columns are identical (a parity test in
``tests/test_provider_presets_parity.py`` enforces it), so one ``.env`` drives
both surfaces and a student never types a base URL.

The difference from the notebook table is ``system_provider``: the system
runtime (``runtime.build_llm``) only knows the four ``LLMProvider`` values
``openai | anthropic | ollama | mock``. OpenAI-compatible hosts (deepseek,
openrouter) map to ``openai`` + their fixed ``base_url``. ``google`` is
notebook-only; on the system it is ``None`` and the bridge skips it.
"""

from __future__ import annotations

import os
import warnings

# base_url / default_model MUST match notebooks/utils/provider_presets.py.
PROVIDER_PRESETS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "system_provider": "openai",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-v4-pro",
    },
    "openrouter": {
        "system_provider": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "deepseek/deepseek-chat-v3.1",
    },
    "openai": {
        "system_provider": "openai",
        "base_url": None,
        "default_model": "gpt-4.1-mini",
    },
    "anthropic": {
        "system_provider": "anthropic",
        "base_url": None,
        "default_model": "claude-sonnet-4-20250514",
    },
    "google": {
        "system_provider": None,  # notebook-only; system runtime has no Gemini path
        "base_url": None,
        "default_model": "gemini-2.5-flash",
    },
    "ollama": {
        "system_provider": "ollama",
        "base_url": "http://localhost:11434",
        "default_model": "qwen3:8b",
    },
    "mock": {
        "system_provider": "mock",
        "base_url": None,
        "default_model": "mock-model",
    },
}

SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(PROVIDER_PRESETS)


def expand_env_presets() -> dict:
    """Translate LLM_PROVIDER/LLM_API_KEY/LLM_MODEL into a config-overrides dict.

    Returns ``{}`` when ``LLM_PROVIDER`` is unset (so the system's normal config
    resolution is untouched) or names a provider the system can't run. The
    caller merges the result into ``config_data`` AFTER profiles/secrets but
    BEFORE explicit ``--override`` flags, and only when no ``--profile`` was
    given — so ``--profile`` and ``--override`` always win.
    """
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if not provider:
        return {}

    preset = PROVIDER_PRESETS.get(provider)
    if preset is None:
        warnings.warn(
            f"Unknown LLM_PROVIDER={provider!r}. Supported: "
            f"{', '.join(SUPPORTED_PROVIDERS)}. Ignoring.",
            stacklevel=2,
        )
        return {}

    sys_provider = preset["system_provider"]
    if sys_provider is None:
        warnings.warn(
            f"LLM_PROVIDER={provider} works in the notebooks but the aia system "
            "has no path for it; ignoring. Use a supported provider or --profile.",
            stacklevel=2,
        )
        return {}

    model = os.environ.get("LLM_MODEL") or preset["default_model"]
    key = os.environ.get("LLM_API_KEY", "")
    llm: dict = {"provider": sys_provider}

    if sys_provider == "openai":
        openai: dict = {"model": model}
        if preset["base_url"]:
            openai["base_url"] = preset["base_url"]
        if key:
            openai["api_key"] = key
        llm["openai"] = openai
    elif sys_provider == "anthropic":
        anthropic: dict = {"model": model}
        if key:
            anthropic["api_key"] = key
        llm["anthropic"] = anthropic
    elif sys_provider == "ollama":
        ollama: dict = {"model": model}
        if preset["base_url"]:
            ollama["base_url"] = preset["base_url"]
        llm["ollama"] = ollama
    # mock: provider alone is enough.

    return {"llm": llm}
