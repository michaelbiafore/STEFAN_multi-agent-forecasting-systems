#!/usr/bin/env python3
"""Preflight: show exactly which model the notebooks (and system) will use.

    uv run python check_env.py

Loads .env the same way the notebooks do, then reports the resolved
provider/model so you can confirm a live run BEFORE launching Jupyter — and
flags the common mistakes (no .env, empty key, silent mock).
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "notebooks"))  # so `import utils` resolves

try:
    import utils  # noqa: F401  (importing utils auto-loads the repo-root .env)
    from utils.agent_providers import create_llm_client
    from utils.provider_presets import SUPPORTED_PROVIDERS
except Exception as exc:  # pragma: no cover
    print(f"x  could not import notebook utils: {exc}")
    raise SystemExit(1)


def _shown(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        return "-- empty --"
    if "KEY" in name:
        return f"set ({val[:4]}…{val[-2:]})" if len(val) > 8 else "set"
    return val


print("Workshop environment check")
print("==========================")

env_path = ROOT / ".env"
if env_path.exists():
    print(f"[1] .env            : found  ({env_path})")
else:
    print("[1] .env            : NOT FOUND  -> run `cp .env.example .env`, then edit .env")
    print("                      (the loader reads .env, never .env.example)")

print("[2] Unified LLM config (one .env drives notebooks AND the aia system):")
print(f"      {'LLM_PROVIDER':<16} {_shown('LLM_PROVIDER')}")
print(f"      {'LLM_API_KEY':<16} {_shown('LLM_API_KEY')}")
print(f"      {'LLM_MODEL':<16} {_shown('LLM_MODEL')}   (optional; blank = provider default)")
print(f"      {'TAVILY_API_KEY':<16} {_shown('TAVILY_API_KEY')}   (web search for live runs)")
print(f"      supported providers: {', '.join(SUPPORTED_PROVIDERS)}")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    client = create_llm_client()
cls = type(client).__name__
base = getattr(getattr(client, "_client", None), "base_url", "")
print(f"[3] Notebooks will use: {cls} / {client.model_name}" + (f"  @ {base}" if base else ""))
if cls == "MockLLMClient":
    print("      -> MOCK: no usable provider/key detected. Set LLM_PROVIDER + LLM_API_KEY in .env.")
    print("         (RUN_LIVE=True still replays mock outputs until a real key is set.)")
elif cls == "OllamaChatClient":
    print("      -> Local Ollama. Run `ollama serve` and pull the model first.")
else:
    print("      -> live cloud model ready (set RUN_LIVE = True in the notebook to use it).")

print()
print("Go-live recipe (.env):")
print("  LLM_PROVIDER=deepseek      # deepseek | openrouter | openai | anthropic | google | ollama | mock")
print("  LLM_API_KEY=<your key>     # the key for that provider")
print("  LLM_MODEL=                 # optional override; blank = provider default")
print("  TAVILY_API_KEY=<your key>  # web search")

raise SystemExit(0)
