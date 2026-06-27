"""Bull vs Bear debate agent for probability refinement.

Implements structured adversarial debate between a Bull (argues for higher p_yes)
and a Bear (argues for lower p_yes). Terminates on consensus or max rounds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from jinja2 import Environment, FileSystemLoader

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.runs import DebateArtifact, DebateRound, TokenUsage


@dataclass(frozen=True)
class DebateConfig:
    """Configuration for debate rounds."""

    max_rounds: int = 3
    consensus_threshold: float = 0.05


class DebateAgent:
    """Bull vs Bear debate agent following SupervisorAgent patterns.

    Flow per round:
    1. Bull argues for higher probability (sees bear's previous argument after round 1)
    2. Bear argues for lower probability (sees bull's argument)
    3. Check consensus: |bull_p - bear_p| < threshold
    4. Terminate on consensus or max_rounds
    """

    def __init__(self, llm: LLMClient, prompts_dir: str) -> None:
        self._llm = llm
        self._logger = get_logger(component="debate")
        env = Environment(loader=FileSystemLoader(prompts_dir), autoescape=False)
        self._tmpl_bull = env.get_template("debate_bull.j2")
        self._tmpl_bear = env.get_template("debate_bear.j2")

    def run(
        self,
        cfg: DebateConfig,
        question: str,
        agent_summaries: str,
        aggregate_p_yes: float,
    ) -> DebateArtifact:
        total_tokens = TokenUsage()
        rounds: list[DebateRound] = []

        bear_argument: str | None = None
        bear_probability: float | None = None

        self._logger.info(
            "debate_start",
            max_rounds=cfg.max_rounds,
            consensus_threshold=cfg.consensus_threshold,
            aggregate_p_yes=aggregate_p_yes,
        )

        for round_num in range(1, cfg.max_rounds + 1):
            self._logger.info("debate_round", round=round_num)

            # Bull argues for higher probability
            bull_prompt = self._tmpl_bull.render(
                question=question,
                agent_summaries=agent_summaries,
                aggregate_p_yes=f"{aggregate_p_yes:.4f}",
                bear_argument=bear_argument,
                bear_probability=f"{bear_probability:.4f}" if bear_probability is not None else None,
            )
            bull_raw, bull_tokens = self._llm.complete_with_usage(
                [ChatMessage(role="user", content=bull_prompt)], json_mode=True
            )
            total_tokens = total_tokens + bull_tokens
            bull_parsed = self._parse_json(bull_raw)

            bull_argument = bull_parsed.get("argument", "")
            bull_p = float(bull_parsed.get("p_yes", aggregate_p_yes))

            # Bear argues for lower probability
            bear_prompt = self._tmpl_bear.render(
                question=question,
                agent_summaries=agent_summaries,
                aggregate_p_yes=f"{aggregate_p_yes:.4f}",
                bull_argument=bull_argument,
                bull_probability=f"{bull_p:.4f}",
            )
            bear_raw, bear_tokens = self._llm.complete_with_usage(
                [ChatMessage(role="user", content=bear_prompt)], json_mode=True
            )
            total_tokens = total_tokens + bear_tokens
            bear_parsed = self._parse_json(bear_raw)

            bear_argument = bear_parsed.get("argument", "")
            bear_probability = float(bear_parsed.get("p_yes", aggregate_p_yes))

            # Check consensus
            consensus = abs(bull_p - bear_probability) < cfg.consensus_threshold

            debate_round = DebateRound(
                round_number=round_num,
                bull_argument=bull_argument,
                bull_probability=bull_p,
                bear_argument=bear_argument,
                bear_probability=bear_probability,
                consensus_reached=consensus,
            )
            rounds.append(debate_round)

            self._logger.info(
                "debate_round_complete",
                round=round_num,
                bull_p=bull_p,
                bear_p=bear_probability,
                gap=abs(bull_p - bear_probability),
                consensus=consensus,
            )

            if consensus:
                break

        final_bull_p = rounds[-1].bull_probability if rounds else None
        final_bear_p = rounds[-1].bear_probability if rounds else None
        consensus_reached = rounds[-1].consensus_reached if rounds else False

        self._logger.info(
            "debate_complete",
            rounds=len(rounds),
            consensus=consensus_reached,
            bull_final=final_bull_p,
            bear_final=final_bear_p,
            total_tokens=total_tokens.total_tokens,
        )

        return DebateArtifact(
            enabled=True,
            rounds=rounds,
            bull_final_probability=final_bull_p,
            bear_final_probability=final_bear_p,
            consensus_reached=consensus_reached,
            early_termination=consensus_reached and len(rounds) < cfg.max_rounds,
            token_usage=total_tokens,
        )

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        """Parse JSON from LLM response with fallback extraction."""
        try:
            return json.loads(raw)
        except Exception:
            raw2 = raw.strip()
            start = raw2.find("{")
            end = raw2.rfind("}")
            if start >= 0 and end >= 0 and end > start:
                try:
                    return json.loads(raw2[start : end + 1])
                except Exception:
                    pass
        return {}
