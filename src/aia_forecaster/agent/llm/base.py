from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from aia_forecaster.schemas.runs import TokenUsage


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class LLMClient(Protocol):
    """Protocol for LLM clients with token tracking support."""

    def complete(self, messages: list[ChatMessage], json_mode: bool) -> str:
        """Complete a chat conversation, returning the response text."""
        raise NotImplementedError

    def complete_with_usage(
        self, messages: list[ChatMessage], json_mode: bool
    ) -> tuple[str, TokenUsage]:
        """Complete a chat conversation, returning response and token usage.

        Returns:
            Tuple of (response_text, token_usage)
        """
        raise NotImplementedError

    @property
    def model_name(self) -> str:
        """Return the model name/identifier."""
        raise NotImplementedError
