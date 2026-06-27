"""Research agent class and supporting utilities.

Built step-by-step in NB04; downstream notebooks (NB06–NB08) import from here
rather than rebuilding the agent inline each time.
"""

from __future__ import annotations

import json
import re
from datetime import date

from .agent_providers import ChatMessage, LLMClient, TokenUsage
from .agent_schemas import (
    AgentForecastArtifact,
    AgentTrace,
    EvidenceQuality,
    ForecastQuestion,
    SearchResult,
    Sentiment,
)
from .agent_tools import SearchClient, ToolExecutor, format_search_results

# ---------------------------------------------------------------------------
# Prompt templates (inline for teaching visibility)
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = """\
You are a forecasting agent in a multi-agent forecasting system.

Your job:
1) Gather evidence by issuing web/news search queries when needed.
2) Then produce a binary probability forecast for the question.

You must follow the action schema exactly and output valid JSON only.
You must not browse prediction market prices unless they are explicitly provided."""


def build_step_prompt(
    question: ForecastQuestion,
    market_price: float | None = None,
    max_steps: int | None = None,
) -> str:
    """Format the step prompt with question context.

    When ``max_steps`` is given, the agent is told its search budget and is
    nudged to commit once it has enough evidence — searching is not free, and an
    agent that knows its budget stops reformulating the same query and forecasts.
    """
    prompt = f"QUESTION:\n{question.question}\n\n"
    if question.description:
        prompt += f"MARKET CONTEXT:\n{question.description}\n\n"
    if market_price is not None:
        prompt += f"MARKET IMPLIED PROBABILITY (p_yes):\n{market_price}\n\n"
    if max_steps is not None:
        prompt += (
            f"SEARCH BUDGET: you have at most {max_steps} steps. Search only when a "
            "specific, named fact is missing — do not reformulate a query you already "
            "ran. As soon as you have a base rate and the current signal, forecast.\n\n"
        )
    prompt += (
        "NEXT ACTION SCHEMA (output JSON only):\n"
        'If you need more info:\n{"action":"search","query":"..."}\n'
        "If you are ready to forecast:\n"
        '{"action":"forecast","p_yes":0.XX,"rationale":"short explanation '
        'grounded in evidence and base rates"}\n\n'
        "Pick exactly one action."
    )
    return prompt


# ---------------------------------------------------------------------------
# JSON parsing with fallback
# ---------------------------------------------------------------------------


def parse_json(raw: str) -> dict:
    """Parse JSON from LLM output with fallback bracket extraction."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Extract first {...} block
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return {"action": "forecast", "p_yes": 0.5, "rationale": "JSON parse failure"}


# ---------------------------------------------------------------------------
# Rich output extraction
# ---------------------------------------------------------------------------


def extract_confidence(action: dict) -> float:
    """Extract confidence from action dict or infer from probability."""
    if "confidence" in action:
        try:
            return max(0.0, min(1.0, float(action["confidence"])))
        except (TypeError, ValueError):
            pass
    p = float(action.get("p_yes", 0.5))
    return round(abs(p - 0.5) * 2, 3)


def extract_sentiment(p_yes: float) -> Sentiment:
    """Infer sentiment from probability."""
    if p_yes > 0.8:
        return Sentiment.STRONGLY_BULLISH
    if p_yes > 0.6:
        return Sentiment.BULLISH
    if p_yes > 0.4:
        return Sentiment.NEUTRAL
    if p_yes > 0.2:
        return Sentiment.BEARISH
    return Sentiment.STRONGLY_BEARISH


def extract_key_findings(rationale: str) -> list[str]:
    """Extract bullet points and numbered items from rationale."""
    findings = []
    for line in rationale.split("\n"):
        line = line.strip()
        if re.match(r"^[-•*]\s+", line):
            findings.append(re.sub(r"^[-•*]\s+", "", line).strip())
        elif re.match(r"^\d+[.)]\s+", line):
            findings.append(re.sub(r"^\d+[.)]\s+", "", line).strip())
    return findings[:10]


def extract_uncertainties(rationale: str) -> list[str]:
    """Identify sentences mentioning uncertainty."""
    uncertainty_words = {
        "uncertain",
        "unclear",
        "unknown",
        "risk",
        "caveat",
        "however",
        "but",
        "although",
    }
    sentences = re.split(r"[.!?]+", rationale)
    return [
        s.strip() for s in sentences if s.strip() and any(w in s.lower() for w in uncertainty_words)
    ][:5]


def assess_evidence_quality(sources_consulted: int, queries_made: int) -> EvidenceQuality:
    """Assess evidence quality from search metrics."""
    if sources_consulted >= 10 and queries_made >= 3:
        return EvidenceQuality.HIGH
    if sources_consulted >= 5 or queries_made >= 2:
        return EvidenceQuality.MEDIUM
    return EvidenceQuality.LOW


# ---------------------------------------------------------------------------
# ResearchAgent
# ---------------------------------------------------------------------------


class ResearchAgent:
    """ReAct-based research agent producing calibrated probability forecasts.

    Implements the same loop as the AIA Forecaster's research agent:
    search for evidence, then forecast with rich metadata.
    """

    def __init__(
        self,
        llm: LLMClient,
        search: SearchClient | None = None,
        agent_id: str = "agent_0",
        max_steps: int = 6,
        max_search_results: int = 5,
    ) -> None:
        self.llm = llm
        self.executor = ToolExecutor(search=search)
        self.agent_id = agent_id
        self.max_steps = max_steps
        self.max_search_results = max_search_results

    def run(
        self,
        question: ForecastQuestion,
        market_price: float | None = None,
    ) -> AgentForecastArtifact:
        """Run the agent on a question. Returns a rich forecast artifact."""
        cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None

        messages = [
            ChatMessage(role="system", content=AGENT_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=build_step_prompt(question, market_price, max_steps=self.max_steps),
            ),
        ]

        traces: list[AgentTrace] = []
        total_tokens = TokenUsage()
        queries_made = 0
        sources_consulted = 0
        p_yes = 0.5
        rationale = ""
        raw_action: dict = {}

        for step in range(1, self.max_steps + 1):
            response, usage = self.llm.complete_with_usage(messages, json_mode=True)
            total_tokens = total_tokens + usage

            action = parse_json(response)
            action_type = action.get("action", "forecast")

            if action_type == "search":
                query = action.get("query", "")
                results = self.executor.execute_search(
                    query,
                    max_results=self.max_search_results,
                    cutoff_date=cutoff,
                )
                queries_made += 1
                sources_consulted += len(results)

                traces.append(
                    AgentTrace(
                        step=step,
                        action="search",
                        query=query,
                        results=results,
                        llm_raw=response,
                    )
                )
                messages.append(ChatMessage(role="assistant", content=response))
                messages.append(ChatMessage(role="tool", content=format_search_results(results)))

            elif action_type == "forecast":
                p_yes = float(action.get("p_yes", 0.5))
                rationale = action.get("rationale", "")
                raw_action = action
                traces.append(AgentTrace(step=step, action="forecast", llm_raw=response))
                break

            else:
                # Unrecognized action — record in trace, feed error back to LLM
                traces.append(AgentTrace(step=step, action=action_type, llm_raw=response))
                messages.append(ChatMessage(role="assistant", content=response))
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=f"Error: unrecognized action '{action_type}'. "
                        "Use 'search' or 'forecast'.",
                    )
                )
        else:
            # Loop exhausted without a forecast. Rather than defaulting to a
            # meaningless 0.5, force one final forecast turn — the agent has
            # gathered evidence and must commit to a probability now. This
            # mirrors the production system (src/aia_forecaster/agent/
            # research_agent.py), which never ships a bare 0.5.
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "You have used all available search steps. No more searches "
                        "are permitted. Based ONLY on the evidence gathered above and "
                        "your prior knowledge, output your forecast NOW.\n\n"
                        "You MUST use the forecast action. Output JSON only:\n"
                        '{"action":"forecast","p_yes":0.XX,"rationale":"short '
                        'explanation grounded in evidence and base rates"}'
                    ),
                )
            )
            forced_raw, forced_usage = self.llm.complete_with_usage(messages, json_mode=True)
            total_tokens = total_tokens + forced_usage
            forced_action = parse_json(forced_raw)
            try:
                p_yes = max(0.0, min(1.0, float(forced_action.get("p_yes", 0.5))))
            except (TypeError, ValueError):
                p_yes = 0.5
            rationale = forced_action.get("rationale") or "Forced forecast at max_steps."
            raw_action = forced_action
            traces.append(AgentTrace(step=self.max_steps, action="forecast_forced", llm_raw=forced_raw))

        return AgentForecastArtifact(
            agent_id=self.agent_id,
            p_yes=p_yes,
            rationale=rationale,
            traces=traces,
            confidence=extract_confidence(raw_action),
            sentiment=extract_sentiment(p_yes),
            key_findings=extract_key_findings(rationale),
            evidence_quality=assess_evidence_quality(sources_consulted, queries_made),
            uncertainties=extract_uncertainties(rationale),
            token_usage=total_tokens,
            search_queries_made=queries_made,
            sources_consulted=sources_consulted,
        )


# ---------------------------------------------------------------------------
# Agent summary formatting (for supervisor/debate prompts)
# ---------------------------------------------------------------------------


def format_agent_summary(a: AgentForecastArtifact) -> str:
    """Format an agent artifact as a summary for supervisor/debate prompts."""
    lines = [
        f"Agent: {a.agent_id}",
        f"Probability (p_yes): {a.p_yes:.2f}",
        f"Confidence: {a.confidence:.2f}",
        f"Rationale: {a.rationale[:200]}",
    ]
    if a.key_findings:
        lines.append("Key findings:")
        for f in a.key_findings[:3]:
            lines.append(f"  - {f}")
    return "\n".join(lines)
