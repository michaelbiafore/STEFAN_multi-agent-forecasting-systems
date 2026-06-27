"""Ollama LLM provider for local model inference.

Supports running local LLMs via Ollama (https://ollama.ai/).
Compatible with models like Llama 3, Mistral, Qwen, Phi, etc.

Benefits:
- No API costs
- Data stays local
- Works offline
- Full control over inference

Requirements:
- Ollama installed and running (default: http://localhost:11434)
- Model downloaded (e.g., `ollama pull llama3.2`)
"""

from __future__ import annotations

from typing import Any

import httpx

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.agent.llm.cache import FileLLMCache, LLMCacheKey
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.runs import TokenUsage


class OllamaChatClient(LLMClient):
    """Ollama chat client for local LLM inference.

    Uses Ollama's chat API for conversation-style interactions.
    Supports JSON mode via system prompt instructions.

    Example:
        ```python
        client = OllamaChatClient(
            base_url="http://localhost:11434",
            model="llama3.2",
            temperature=0.7,
            max_tokens=1200,
        )
        response = client.complete([
            ChatMessage(role="user", content="What is 2+2?")
        ])
        ```
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        max_tokens: int,
        cache: FileLLMCache | None,
        timeout: int = 120,
        think: bool | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._cache = cache
        self._timeout = timeout
        self._think = think  # None = let Ollama decide; False = disable for thinking-enabled models like Qwen3
        self._logger = get_logger(component="ollama_llm", model=model)

    @property
    def model_name(self) -> str:
        return self._model

    def complete(self, messages: list[ChatMessage], json_mode: bool) -> str:
        """Complete without token tracking (backwards compatible)."""
        text, _ = self.complete_with_usage(messages, json_mode)
        return text

    def complete_with_usage(
        self, messages: list[ChatMessage], json_mode: bool
    ) -> tuple[str, TokenUsage]:
        """Complete with token usage tracking."""
        # Check cache
        key = None
        if self._cache is not None:
            key = LLMCacheKey(
                provider="ollama",
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                json_mode=json_mode,
                messages=messages,
            )
            cached = self._cache.get(key)
            if cached is not None:
                return cached, TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

        # Format messages for Ollama
        ollama_messages = self._format_messages(messages, json_mode)

        # Build request
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }

        # Enable JSON mode if requested
        if json_mode:
            payload["format"] = "json"

        # Thinking mode override (Ollama 0.10+ accepts a top-level `think` bool
        # for models like qwen3 that default to chain-of-thought).
        if self._think is not None:
            payload["think"] = self._think

        # Make request
        url = f"{self._base_url}/api/chat"
        with httpx.Client(timeout=self._timeout) as client:
            try:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            except httpx.ConnectError as e:
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self._base_url}. "
                    "Is Ollama running? Start with: ollama serve"
                ) from e
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    raise ValueError(
                        f"Model '{self._model}' not found. "
                        f"Pull it with: ollama pull {self._model}"
                    ) from e
                raise

        # Extract response
        text = data.get("message", {}).get("content", "")

        # Extract token usage (Ollama provides this)
        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )

        self._logger.debug(
            "llm_complete",
            model=self._model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_duration_ms=data.get("total_duration", 0) // 1_000_000,
        )

        # Cache result
        if key is not None and self._cache is not None:
            self._cache.put(key, text)

        return text, usage

    def _format_messages(
        self, messages: list[ChatMessage], json_mode: bool
    ) -> list[dict[str, str]]:
        """Format messages for Ollama API."""
        formatted: list[dict[str, str]] = []

        for msg in messages:
            role = msg.role
            content = msg.content

            # Map tool role to user (Ollama doesn't have tool role)
            if role == "tool":
                role = "user"
                content = f"[Tool Result]\n{content}"

            # Add JSON instruction to system messages
            if json_mode and role == "system":
                content = content + "\n\nYou must respond with valid JSON only. No other text or explanation."

            formatted.append({"role": role, "content": content})

        # If no system message and JSON mode, add one
        if json_mode and not any(m.role == "system" for m in messages):
            formatted.insert(0, {
                "role": "system",
                "content": "You must respond with valid JSON only. No other text or explanation.",
            })

        return formatted

    def list_models(self) -> list[str]:
        """List available models in Ollama."""
        url = f"{self._base_url}/api/tags"
        with httpx.Client(timeout=10) as client:
            response = client.get(url)
            response.raise_for_status()
            data = response.json()
        return [m["name"] for m in data.get("models", [])]

    def pull_model(self, model: str) -> None:
        """Pull a model from Ollama library.

        This is a convenience method. For large models, use CLI:
        `ollama pull llama3.2`
        """
        url = f"{self._base_url}/api/pull"
        with httpx.Client(timeout=600) as client:  # Long timeout for downloads
            response = client.post(url, json={"name": model}, timeout=None)
            response.raise_for_status()
        self._logger.info("model_pulled", model=model)


# Recommended models for forecasting tasks
RECOMMENDED_MODELS = {
    "llama3.2": {
        "size": "3B",
        "context": "128K",
        "notes": "Good balance of speed and quality",
    },
    "llama3.2:70b": {
        "size": "70B",
        "context": "128K",
        "notes": "Best quality, requires significant GPU",
    },
    "qwen2.5:7b": {
        "size": "7B",
        "context": "128K",
        "notes": "Strong reasoning, good for analysis",
    },
    "qwen2.5:32b": {
        "size": "32B",
        "context": "128K",
        "notes": "Excellent quality, needs ~24GB VRAM",
    },
    "mistral": {
        "size": "7B",
        "context": "32K",
        "notes": "Fast inference, good general performance",
    },
    "mixtral": {
        "size": "8x7B MoE",
        "context": "32K",
        "notes": "Strong performance via mixture of experts",
    },
    "phi3:14b": {
        "size": "14B",
        "context": "128K",
        "notes": "Microsoft's efficient model",
    },
    "deepseek-r1:14b": {
        "size": "14B",
        "context": "128K",
        "notes": "Strong reasoning with chain-of-thought",
    },
}
