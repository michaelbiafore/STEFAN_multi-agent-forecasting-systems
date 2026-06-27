from __future__ import annotations

import json
from dataclasses import dataclass

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.schemas.runs import TokenUsage


@dataclass
class MockLLMClient(LLMClient):
    """
    Deterministic mock that returns a fixed forecast flow:
    1) search once
    2) forecast
    Supervisor: always returns medium confidence so system falls back to mean.
    """

    @property
    def model_name(self) -> str:
        return "mock-model"

    def complete(self, messages: list[ChatMessage], json_mode: bool) -> str:
        text, _ = self.complete_with_usage(messages, json_mode)
        return text

    def complete_with_usage(
        self, messages: list[ChatMessage], json_mode: bool
    ) -> tuple[str, TokenUsage]:
        """Complete with mock token usage."""
        last = messages[-1].content.lower()

        if "supervisor" in last and "identify disagreements" in last:
            response = json.dumps({"disagreements": ["mock disagreement"], "queries": ["mock query"]})
        elif "supervisor" in last and "final forecast" in last:
            response = json.dumps(
                {"p_yes": 0.55, "confidence": "medium", "rationale": "mock supervisor rationale"}
            )
        elif "action schema" in last or "next action" in last:
            if any(m.role == "tool" for m in messages):
                response = json.dumps({
                    "action": "forecast",
                    "p_yes": 0.6,
                    "rationale": "mock rationale",
                    "confidence": 0.7,
                    "key_findings": ["Mock finding 1", "Mock finding 2"],
                })
            else:
                response = json.dumps({"action": "search", "query": "mock search query"})
        else:
            response = json.dumps({
                "action": "forecast",
                "p_yes": 0.6,
                "rationale": "mock rationale",
                "confidence": 0.7,
            })

        # Simulate token counts
        input_tokens = sum(len(m.content.split()) * 2 for m in messages)
        output_tokens = len(response.split()) * 2
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )

        return response, usage
