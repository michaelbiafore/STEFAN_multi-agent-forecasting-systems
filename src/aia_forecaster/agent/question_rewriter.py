"""Question rewording preprocessor (paper Appendix F).

Takes a templatized market title plus its rules and produces a single
explicit natural-language yes/no question for the agents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from aia_forecaster.agent.llm.base import ChatMessage
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.markets import Market

_KALSHI_RULES_KEYS = (
    "rules_primary",
    "rules_secondary",
    "subtitle",
    "yes_sub_title",
    "no_sub_title",
)


def _extract_rules(market: Market) -> str:
    parts: list[str] = []
    if market.description:
        parts.append(market.description)
    for k in _KALSHI_RULES_KEYS:
        v = market.raw.get(k) if isinstance(market.raw, dict) else None
        if isinstance(v, str) and v.strip():
            parts.append(f"{k}: {v.strip()}")
    return "\n".join(parts) if parts else "(no rules provided)"


class QuestionRewriter:
    def __init__(self, llm: Any, prompts_dir: str | Path) -> None:
        env = Environment(loader=FileSystemLoader(str(prompts_dir)), autoescape=False)
        self._tmpl = env.get_template("question_rewording.j2")
        self._llm = llm
        self._logger = get_logger(component="question_rewriter")

    def rewrite(self, market: Market) -> str:
        rules = _extract_rules(market)
        prompt = self._tmpl.render(title=market.title, rules=rules)
        try:
            raw, _ = self._llm.complete_with_usage(
                [ChatMessage(role="user", content=prompt)],
                json_mode=False,
            )
            rewritten = raw.strip().strip('"').strip()
            if not rewritten or len(rewritten) < 10 or "\n" in rewritten:
                self._logger.warning(
                    "rewriting_fallback",
                    market_id=market.market_id,
                    raw_len=len(raw or ""),
                )
                return market.title
            self._logger.info(
                "question_rewritten",
                market_id=market.market_id,
                original=market.title[:120],
                rewritten=rewritten[:200],
            )
            return rewritten
        except Exception as e:  # noqa: BLE001
            self._logger.warning(
                "rewriting_error",
                market_id=market.market_id,
                error=str(e),
            )
            return market.title
