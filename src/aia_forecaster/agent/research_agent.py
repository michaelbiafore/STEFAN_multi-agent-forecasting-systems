from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from jinja2 import Environment, FileSystemLoader

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.agent.search.base import SearchClient
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.runs import (
    AgentForecastArtifact,
    AgentTrace,
    EvidenceQuality,
    Sentiment,
    TokenUsage,
)
from aia_forecaster.schemas.runs import (
    SearchResult as RunSearchResult,
)


@dataclass(frozen=True)
class ResearchAgentConfig:
    agent_id: str
    max_steps: int
    max_search_results: int
    cutoff_date: date | None = None  # Point-in-time filtering for backtesting


class ResearchAgent:
    """Research agent with rich output and token tracking.

    Enhanced with:
    - Confidence, sentiment, key_findings extraction
    - Token usage tracking
    - Point-in-time search filtering for backtesting
    - Better error handling
    """

    def __init__(
        self,
        llm: LLMClient,
        search: SearchClient | None,
        prompts_dir: str,
    ) -> None:
        self._llm = llm
        self._search = search
        self._logger = get_logger(component="research_agent")
        env = Environment(loader=FileSystemLoader(prompts_dir), autoescape=False)
        self._agent_system = env.get_template("agent_system.j2")
        self._agent_step = env.get_template("agent_step.j2")

    def run(
        self,
        cfg: ResearchAgentConfig,
        question: str,
        market_context: str | None,
        market_price: float | None,
    ) -> AgentForecastArtifact:
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=self._agent_system.render()),
            ChatMessage(role="user", content=f"Agent ID: {cfg.agent_id}"),
        ]
        traces: list[AgentTrace] = []
        total_tokens = TokenUsage()
        search_queries_made = 0
        sources_consulted = 0

        self._logger.info(
            "agent_start",
            agent_id=cfg.agent_id,
            max_steps=cfg.max_steps,
            cutoff_date=str(cfg.cutoff_date) if cfg.cutoff_date else None,
        )

        for step in range(cfg.max_steps):
            user_prompt = self._agent_step.render(
                question=question,
                market_context=market_context,
                market_price=market_price,
            )
            messages.append(ChatMessage(role="user", content=user_prompt))

            raw, tokens = self._llm.complete_with_usage(messages, json_mode=True)
            total_tokens = total_tokens + tokens

            action = self._parse_json(raw)
            if action.get("action") == "search":
                if self._search is None:
                    traces.append(
                        AgentTrace(
                            step=step,
                            action="search",
                            query=str(action.get("query")),
                            llm_raw=raw,
                        )
                    )
                    messages.append(ChatMessage(role="tool", content="Search disabled. No results."))
                    continue

                query = str(action.get("query") or "").strip()
                search_queries_made += 1

                # Use point-in-time filtering if configured
                results = self._search.search(
                    query,
                    max_results=cfg.max_search_results,
                    cutoff_date=cfg.cutoff_date,
                )
                sources_consulted += len(results)

                traces.append(
                    AgentTrace(
                        step=step,
                        action="search",
                        query=query,
                        results=[
                            RunSearchResult(
                                title=r.title,
                                url=r.url,
                                snippet=r.snippet,
                                published=r.published,
                                score=r.score,
                            )
                            for r in results
                        ],
                        llm_raw=raw,
                    )
                )
                tool_content = self._format_results(results)
                messages.append(ChatMessage(role="tool", content=tool_content))
                continue

            if action.get("action") == "forecast":
                try:
                    p_yes = float(action.get("p_yes"))
                except (TypeError, ValueError):
                    self._logger.warning(
                        "invalid_p_yes",
                        agent_id=cfg.agent_id,
                        raw_p_yes=action.get("p_yes"),
                    )
                    p_yes = 0.5

                # Validate probability
                if not 0.0 <= p_yes <= 1.0:
                    self._logger.warning(
                        "p_yes_out_of_range",
                        agent_id=cfg.agent_id,
                        p_yes=p_yes,
                    )
                    p_yes = max(0.0, min(1.0, p_yes))

                rationale = str(action.get("rationale") or "")
                traces.append(AgentTrace(step=step, action="forecast", llm_raw=raw))

                # Extract rich output fields
                confidence = self._extract_confidence(action, p_yes)
                sentiment = self._extract_sentiment(action, p_yes)
                key_findings = self._extract_key_findings(action, rationale)
                evidence_quality = self._assess_evidence_quality(sources_consulted, search_queries_made)
                uncertainties = self._extract_uncertainties(action, rationale)

                self._logger.info(
                    "agent_forecast",
                    agent_id=cfg.agent_id,
                    p_yes=p_yes,
                    confidence=confidence,
                    sentiment=sentiment.value,
                    steps=step + 1,
                    searches=search_queries_made,
                    sources=sources_consulted,
                    total_tokens=total_tokens.total_tokens,
                )

                return AgentForecastArtifact(
                    agent_id=cfg.agent_id,
                    p_yes=p_yes,
                    rationale=rationale,
                    traces=traces,
                    confidence=confidence,
                    sentiment=sentiment,
                    key_findings=key_findings,
                    evidence_quality=evidence_quality,
                    uncertainties=uncertainties,
                    token_usage=total_tokens,
                    search_queries_made=search_queries_made,
                    sources_consulted=sources_consulted,
                )

            traces.append(AgentTrace(step=step, action="unknown", llm_raw=raw))
            messages.append(ChatMessage(role="tool", content="Invalid action. Output JSON must match schema."))

        # Max steps reached without forecast: force one final forecast turn
        # rather than defaulting to 0.5. The agent has gathered evidence; we
        # ask it to commit to a probability now.
        self._logger.warning(
            "agent_max_steps_forcing_forecast",
            agent_id=cfg.agent_id,
            max_steps=cfg.max_steps,
        )

        messages.append(
            ChatMessage(
                role="user",
                content=(
                    "You have used all available search steps. No more searches are "
                    "permitted. Based ONLY on the evidence gathered above and your "
                    "prior knowledge, output your forecast NOW.\n\n"
                    "You MUST use the forecast action. Output JSON only:\n"
                    '{"action":"forecast",'
                    '"resolution_criterion":"...",'
                    '"time_frame":"...",'
                    '"yes_case":"...",'
                    '"no_case":"...",'
                    '"base_rate":"...",'
                    '"key_findings":[...],'
                    '"uncertainties":[...],'
                    '"p_yes":<float in [0,1]>,'
                    '"rationale":"..."}'
                ),
            )
        )
        forced_raw, forced_tokens = self._llm.complete_with_usage(messages, json_mode=True)
        total_tokens = total_tokens + forced_tokens
        forced_action = self._parse_json(forced_raw)
        traces.append(AgentTrace(step=cfg.max_steps, action="forecast_forced", llm_raw=forced_raw))

        try:
            p_yes = float(forced_action.get("p_yes"))
        except (TypeError, ValueError):
            self._logger.warning(
                "agent_forced_forecast_unparseable",
                agent_id=cfg.agent_id,
                raw_p_yes=forced_action.get("p_yes"),
            )
            p_yes = 0.5
        p_yes = max(0.0, min(1.0, p_yes))

        rationale = str(forced_action.get("rationale") or "Forced forecast at max_steps.")
        confidence = self._extract_confidence(forced_action, p_yes)
        sentiment = self._extract_sentiment(forced_action, p_yes)
        key_findings = self._extract_key_findings(forced_action, rationale)
        evidence_quality = self._assess_evidence_quality(sources_consulted, search_queries_made)
        uncertainties = self._extract_uncertainties(forced_action, rationale)

        self._logger.info(
            "agent_forecast_forced",
            agent_id=cfg.agent_id,
            p_yes=p_yes,
            confidence=confidence,
            steps=cfg.max_steps,
            searches=search_queries_made,
            sources=sources_consulted,
            total_tokens=total_tokens.total_tokens,
        )

        return AgentForecastArtifact(
            agent_id=cfg.agent_id,
            p_yes=p_yes,
            rationale=rationale,
            traces=traces,
            confidence=confidence,
            sentiment=sentiment,
            key_findings=key_findings,
            evidence_quality=evidence_quality,
            uncertainties=uncertainties,
            token_usage=total_tokens,
            search_queries_made=search_queries_made,
            sources_consulted=sources_consulted,
        )

    def _extract_confidence(self, action: dict[str, Any], p_yes: float) -> float:
        """Extract or infer confidence from action or probability."""
        # Check if explicitly provided
        if "confidence" in action:
            try:
                conf = float(action["confidence"])
                return max(0.0, min(1.0, conf))
            except (TypeError, ValueError):
                pass

        # Infer from probability extremity
        # More extreme forecasts often correlate with higher confidence
        extremity = abs(p_yes - 0.5) * 2  # 0 at 0.5, 1 at 0 or 1
        return 0.3 + 0.5 * extremity  # Range: 0.3 to 0.8

    def _extract_sentiment(self, action: dict[str, Any], p_yes: float) -> Sentiment:
        """Extract or infer sentiment from action or probability."""
        # Check if explicitly provided
        if "sentiment" in action:
            sent = str(action["sentiment"]).lower().replace("_", "")
            if "stronglybullish" in sent or "verybullish" in sent:
                return Sentiment.STRONGLY_BULLISH
            elif "bullish" in sent or "positive" in sent:
                return Sentiment.BULLISH
            elif "stronglybearish" in sent or "verybearish" in sent:
                return Sentiment.STRONGLY_BEARISH
            elif "bearish" in sent or "negative" in sent:
                return Sentiment.BEARISH
            return Sentiment.NEUTRAL

        # Infer from probability
        if p_yes >= 0.8:
            return Sentiment.STRONGLY_BULLISH
        elif p_yes >= 0.6:
            return Sentiment.BULLISH
        elif p_yes <= 0.2:
            return Sentiment.STRONGLY_BEARISH
        elif p_yes <= 0.4:
            return Sentiment.BEARISH
        return Sentiment.NEUTRAL

    def _extract_key_findings(self, action: dict[str, Any], rationale: str) -> list[str]:
        """Extract key findings from action or rationale."""
        # Check if explicitly provided
        if "key_findings" in action and isinstance(action["key_findings"], list):
            return [str(f) for f in action["key_findings"][:5]]

        # Try to extract from rationale (look for bullet points or numbered items)
        findings: list[str] = []

        # Look for bullet points
        bullet_pattern = r"[-•*]\s*(.+?)(?=\n|$)"
        bullets = re.findall(bullet_pattern, rationale)
        findings.extend(bullets[:3])

        # Look for numbered items
        if not findings:
            number_pattern = r"\d+[.)]\s*(.+?)(?=\n|$)"
            numbers = re.findall(number_pattern, rationale)
            findings.extend(numbers[:3])

        # If no structured findings, extract first sentence as summary
        if not findings and rationale:
            first_sentence = rationale.split(".")[0].strip()
            if len(first_sentence) > 10:
                findings.append(first_sentence)

        return findings

    def _extract_uncertainties(self, action: dict[str, Any], rationale: str) -> list[str]:
        """Extract identified uncertainties."""
        if "uncertainties" in action and isinstance(action["uncertainties"], list):
            return [str(u) for u in action["uncertainties"][:5]]

        # Look for uncertainty language in rationale
        uncertainties: list[str] = []
        uncertainty_patterns = [
            r"(?:uncertain|unclear|unknown|unsure|ambiguous)[^.]*\.",
            r"(?:may|might|could|possibly)[^.]*\.",
            r"(?:lack of|limited|insufficient)[^.]*(?:data|information|evidence)[^.]*\.",
        ]

        for pattern in uncertainty_patterns:
            matches = re.findall(pattern, rationale.lower())
            uncertainties.extend(matches[:2])

        return uncertainties[:3]

    def _assess_evidence_quality(self, sources: int, queries: int) -> EvidenceQuality:
        """Assess evidence quality based on research effort."""
        if sources >= 10 and queries >= 3:
            return EvidenceQuality.HIGH
        elif sources >= 5 or queries >= 2:
            return EvidenceQuality.MEDIUM
        return EvidenceQuality.LOW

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

    @staticmethod
    def _format_results(results: list[Any]) -> str:
        """Format search results for agent context."""
        lines: list[str] = ["SEARCH RESULTS:"]
        for i, r in enumerate(results, start=1):
            lines.append(f"{i}. {r.title}")
            if r.url:
                lines.append(f"URL: {r.url}")
            if r.snippet:
                lines.append(f"SNIPPET: {r.snippet}")
            if r.published:
                lines.append(f"PUBLISHED: {r.published}")
            lines.append("")
        return "\n".join(lines)
