from __future__ import annotations

from openai import OpenAI

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.agent.llm.cache import FileLLMCache, LLMCacheKey
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.runs import TokenUsage


class OpenAIChatClient(LLMClient):
    """OpenAI chat client with token tracking and caching."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float,
        max_tokens: int,
        cache: FileLLMCache | None,
        seed: int | None,
    ) -> None:
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._cache = cache
        self._seed = seed
        self._logger = get_logger(component="openai_llm", model=model)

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
        key = None
        if self._cache is not None:
            key = LLMCacheKey(
                provider="openai",
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                json_mode=json_mode,
                messages=messages,
            )
            cached = self._cache.get(key)
            if cached is not None:
                # For cached responses, estimate tokens (no actual usage)
                return cached, TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

        # Map role="tool" to role="user" since OpenAI doesn't support tool role
        # without function calling setup (Anthropic does this automatically)
        request_messages = []
        for m in messages:
            role = m.role
            content = m.content
            if role == "tool":
                role = "user"
                content = "[Tool Result]\n" + content
            request_messages.append({"role": role, "content": content})
        kwargs = {}
        if self._seed is not None:
            kwargs["seed"] = self._seed
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(
            model=self._model,
            messages=request_messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            **kwargs,
        )

        text = resp.choices[0].message.content or ""

        # Extract token usage
        usage = TokenUsage(
            input_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            output_tokens=resp.usage.completion_tokens if resp.usage else 0,
            total_tokens=resp.usage.total_tokens if resp.usage else 0,
        )

        self._logger.debug(
            "llm_complete",
            model=self._model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

        if key is not None and self._cache is not None:
            self._cache.put(key, text)

        return text, usage
