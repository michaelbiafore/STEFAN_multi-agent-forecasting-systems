"""Anthropic Claude LLM provider.

Provides Claude models (claude-3-5-sonnet, claude-3-opus, etc.) with
token tracking and caching support.
"""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.agent.llm.cache import FileLLMCache, LLMCacheKey
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.runs import TokenUsage


class AnthropicChatClient(LLMClient):
    """Anthropic Claude chat client with token tracking and caching."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        cache: FileLLMCache | None,
    ) -> None:
        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._cache = cache
        self._logger = get_logger(component="anthropic_llm", model=model)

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
                provider="anthropic",
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                json_mode=json_mode,
                messages=messages,
            )
            cached = self._cache.get(key)
            if cached is not None:
                return cached, TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

        # Separate system message from conversation
        system_content = None
        conversation_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_content = msg.content
            else:
                # Map roles to Anthropic format
                role = msg.role
                if role == "tool":
                    role = "user"  # Anthropic uses user for tool results

                conversation_messages.append({
                    "role": role,
                    "content": msg.content,
                })

        # Build request kwargs
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": conversation_messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }

        if system_content:
            kwargs["system"] = system_content

        # For JSON mode, add instruction to system prompt
        if json_mode:
            json_instruction = "\n\nYou must respond with valid JSON only. No other text."
            if system_content:
                kwargs["system"] = system_content + json_instruction
            else:
                kwargs["system"] = json_instruction

        # Make request
        response = self._client.messages.create(**kwargs)

        # Extract text
        text = ""
        for block in response.content:
            if hasattr(block, "text"):
                text += block.text

        # Extract token usage
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
        )

        self._logger.debug(
            "llm_complete",
            model=self._model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

        # Cache result
        if key is not None and self._cache is not None:
            self._cache.put(key, text)

        return text, usage
