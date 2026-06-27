from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

from jinja2 import Environment, FileSystemLoader

from aia_forecaster.agent.llm.base import ChatMessage, LLMClient
from aia_forecaster.agent.search.base import SearchClient
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.runs import SearchResult as RunSearchResult
from aia_forecaster.schemas.runs import SupervisorArtifact, TokenUsage


@dataclass(frozen=True)
class SupervisorConfig:
    """Supervisor configuration with point-in-time support."""

    max_queries: int
    max_search_results: int
    cutoff_date: date | None = None  # Point-in-time filtering for backtesting


class SupervisorAgent:
    """Supervisor agent with enhanced tracking and point-in-time support.

    The supervisor:
    1. Identifies key disagreements among research agents
    2. Issues clarifying searches to resolve contradictions
    3. Produces a final probability with confidence level
    4. Only overrides agent ensemble if confidence is HIGH (per paper spec)
    """

    def __init__(self, llm: LLMClient, search: SearchClient | None, prompts_dir: str) -> None:
        self._llm = llm
        self._search = search
        self._logger = get_logger(component="supervisor")
        env = Environment(loader=FileSystemLoader(prompts_dir), autoescape=False)
        self._tmpl_disagreements = env.get_template("supervisor_disagreements.j2")
        self._tmpl_finalize = env.get_template("supervisor_finalize.j2")

    def run(
        self,
        cfg: SupervisorConfig,
        question: str,
        agent_summaries: str,
    ) -> SupervisorArtifact:
        total_tokens = TokenUsage()

        # Phase 1: Identify disagreements and generate queries
        self._logger.info("supervisor_phase1_start", max_queries=cfg.max_queries)

        msg1 = self._tmpl_disagreements.render(
            max_queries=cfg.max_queries,
            question=question,
            agent_summaries=agent_summaries,
        )
        raw1, tokens1 = self._llm.complete_with_usage(
            [ChatMessage(role="user", content=msg1)], json_mode=True
        )
        total_tokens = total_tokens + tokens1

        parsed1 = self._parse_json(raw1)
        disagreements = [str(x) for x in parsed1.get("disagreements", [])][:20]
        queries = [str(x) for x in parsed1.get("queries", [])][: cfg.max_queries]

        self._logger.info(
            "supervisor_disagreements",
            num_disagreements=len(disagreements),
            num_queries=len(queries),
        )

        # Phase 2: Execute clarifying searches
        search_results: dict[str, list[RunSearchResult]] = {}
        if self._search is not None:
            for q in queries:
                self._logger.debug("supervisor_search", query=q[:50])
                results = self._search.search(
                    q,
                    max_results=cfg.max_search_results,
                    cutoff_date=cfg.cutoff_date,
                )
                search_results[q] = [
                    RunSearchResult(
                        title=r.title,
                        url=r.url,
                        snippet=r.snippet,
                        published=r.published,
                        score=r.score,
                    )
                    for r in results
                ]

        # Phase 3: Generate final forecast
        self._logger.info("supervisor_phase3_start")

        evidence_text = self._format_search_results(search_results)
        msg2 = self._tmpl_finalize.render(
            question=question,
            agent_summaries=agent_summaries,
            supervisor_evidence=evidence_text,
        )
        raw2, tokens2 = self._llm.complete_with_usage(
            [ChatMessage(role="user", content=msg2)], json_mode=True
        )
        total_tokens = total_tokens + tokens2

        parsed2 = self._parse_json(raw2)

        p_yes = parsed2.get("p_yes")
        conf = parsed2.get("confidence")
        rationale = parsed2.get("rationale")

        # Extract enhanced fields
        resolved_disagreements = [str(x) for x in parsed2.get("resolved_disagreements", [])]
        unresolved_uncertainties = [str(x) for x in parsed2.get("unresolved_uncertainties", [])]

        # Validate confidence level - ensure it's a string first
        if conf is not None:
            conf_str = str(conf).lower()
            if conf_str not in ("high", "medium", "low"):
                self._logger.warning("invalid_confidence", raw_confidence=conf)
                conf_str = "medium"  # Default to medium if invalid
            conf = conf_str

        self._logger.info(
            "supervisor_complete",
            p_yes=p_yes,
            confidence=conf,
            clarifying_searches=len(queries),
            total_tokens=total_tokens.total_tokens,
        )

        return SupervisorArtifact(
            disagreements=disagreements,
            queries=queries,
            search_results=search_results,
            p_yes=float(p_yes) if p_yes is not None else None,
            confidence=str(conf).lower() if conf is not None else None,
            rationale=str(rationale) if rationale is not None else None,
            resolved_disagreements=resolved_disagreements,
            unresolved_uncertainties=unresolved_uncertainties,
            clarifying_searches_performed=len(queries),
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

    @staticmethod
    def _format_search_results(sr: dict[str, list[RunSearchResult]]) -> str:
        """Format search results for supervisor context."""
        lines: list[str] = []
        for q, results in sr.items():
            lines.append(f"QUERY: {q}")
            for i, r in enumerate(results, start=1):
                lines.append(f"{i}. {r.title}")
                if r.url:
                    lines.append(f"URL: {r.url}")
                if r.snippet:
                    lines.append(f"SNIPPET: {r.snippet}")
                if r.published:
                    lines.append(f"PUBLISHED: {r.published}")
            lines.append("")
        return "\n".join(lines) if lines else "No additional search evidence."
