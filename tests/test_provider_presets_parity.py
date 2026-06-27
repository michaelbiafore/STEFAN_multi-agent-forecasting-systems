"""The notebook and system provider-preset tables must agree.

One ``.env`` (LLM_PROVIDER/LLM_API_KEY/LLM_MODEL) drives both the notebooks and
the ``aia`` system. That only holds if both tables fix the SAME base URL and
default model per provider. This test fails loudly if the two drift.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from aia_forecaster.config.providers import PROVIDER_PRESETS as SYS_PRESETS

_NB_PATH = (
    Path(__file__).resolve().parents[1] / "notebooks" / "utils" / "provider_presets.py"
)


def _load_notebook_presets() -> dict:
    spec = importlib.util.spec_from_file_location("nb_provider_presets", _NB_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROVIDER_PRESETS


def test_same_providers() -> None:
    nb = _load_notebook_presets()
    assert set(nb) == set(SYS_PRESETS), (
        f"provider sets differ: notebook-only={set(nb) - set(SYS_PRESETS)}, "
        f"system-only={set(SYS_PRESETS) - set(nb)}"
    )


def test_base_url_and_default_model_match() -> None:
    nb = _load_notebook_presets()
    for provider, sys_preset in SYS_PRESETS.items():
        nb_preset = nb[provider]
        assert nb_preset["base_url"] == sys_preset["base_url"], (
            f"{provider}: base_url differs "
            f"(notebook={nb_preset['base_url']!r}, system={sys_preset['base_url']!r})"
        )
        assert nb_preset["default_model"] == sys_preset["default_model"], (
            f"{provider}: default_model differs "
            f"(notebook={nb_preset['default_model']!r}, system={sys_preset['default_model']!r})"
        )
