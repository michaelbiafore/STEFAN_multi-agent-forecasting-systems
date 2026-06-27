from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Any

from aia_forecaster import __version__
from aia_forecaster.agent.calibration import (
    logodds_extremize,
    neyman_extremize,
    neyman_extremize_weighted,
    platt_scale,
)
from aia_forecaster.agent.question_rewriter import QuestionRewriter
from aia_forecaster.agent.research_agent import ResearchAgent, ResearchAgentConfig
from aia_forecaster.agent.supervisor_agent import SupervisorAgent, SupervisorConfig
from aia_forecaster.logging import get_logger
from aia_forecaster.schemas.forecasts import Forecast
from aia_forecaster.schemas.markets import Market, MarketPriceSnapshot
from aia_forecaster.schemas.runs import (
    AgentForecastArtifact,
    AggregationResult,
    DebateArtifact,
    ForecastRunRecord,
    TokenUsage,
)
from aia_forecaster.storage.repo import Repository
from aia_forecaster.utils.time import utc_now


@dataclass(frozen=True)
class AIAForecasterConfig:
    """Enhanced forecaster configuration with Neyman and point-in-time support."""

    num_agents: int
    agent_max_steps: int
    supervisor_max_queries: int
    search_max_results: int
    aggregation_method: str
    include_market_price_in_prompt: bool
    calibration_method: str
    platt_a: float
    platt_d: float

    # Neyman extremization settings
    neyman_correlation: float = 0.5
    neyman_use_confidence_weights: bool = True

    # Point-in-time backtesting
    backtest_cutoff_date: date | None = None

    # Debate mechanism
    enable_debate: bool = False
    debate_max_rounds: int = 3
    debate_consensus_threshold: float = 0.05


class AIAForecaster:
    """Enhanced AIA Forecaster with Neyman extremization and operational tracking.

    Synthesizes best practices from forecasting-agent:
    - Neyman extremization for aggregation
    - Token/cost/latency tracking
    - Point-in-time search filtering
    - Rich agent outputs
    """

    def __init__(
        self,
        cfg: AIAForecasterConfig,
        research_agent_factory: Callable[[], ResearchAgent],
        supervisor: SupervisorAgent,
        debate_agent: Any | None = None,
        question_rewriter: QuestionRewriter | None = None,
    ) -> None:
        self._cfg = cfg
        self._research_agent_factory = research_agent_factory
        self._supervisor = supervisor
        self._debate_agent = debate_agent
        self._question_rewriter = question_rewriter
        self._logger = get_logger(component="forecaster")

        # Warn about double extremization: Neyman already extremizes probabilities,
        # applying Platt calibration on top can cause over-extremization
        if cfg.aggregation_method in ("neyman", "neyman_weighted") and cfg.calibration_method != "none":
            self._logger.warning(
                "double_extremization_warning",
                aggregation=cfg.aggregation_method,
                calibration=cfg.calibration_method,
                message="Neyman aggregation already extremizes probabilities; "
                        "Platt calibration may cause over-extremization. "
                        "Consider using calibration_method='none' with Neyman aggregation.",
            )

    def forecast_market(
        self,
        repo: Repository,
        market: Market,
        price: MarketPriceSnapshot | None,
        config_snapshot: dict[str, Any],
    ) -> tuple[Forecast, ForecastRunRecord]:
        start_time = time.time()
        run_id = repo.new_id("run")
        forecast_id = repo.new_id("fc")

        if self._question_rewriter is not None:
            question = self._question_rewriter.rewrite(market)
        else:
            question = market.title
        market_context = market.description or ""

        market_p_yes = price.p_yes if (price and price.p_yes is not None) else None
        prompt_market_price = market_p_yes if self._cfg.include_market_price_in_prompt else None

        self._logger.info(
            "forecast_start",
            run_id=run_id,
            market_id=market.market_id,
            question=question[:100],
            num_agents=self._cfg.num_agents,
            cutoff_date=str(self._cfg.backtest_cutoff_date) if self._cfg.backtest_cutoff_date else None,
        )

        # Run agents
        agent_outputs = self._run_agents(
            question=question,
            market_context=market_context,
            market_price=prompt_market_price,
        )

        # Aggregate with enhanced method
        aggregation_result = self._aggregate_enhanced(agent_outputs)
        p_agg = aggregation_result.extremized_probability or aggregation_result.raw_probability

        # Debate phase (after aggregation, before supervisor)
        agent_summaries = self._format_agent_summaries(agent_outputs)
        debate_artifact: DebateArtifact | None = None
        if self._cfg.enable_debate and self._debate_agent is not None:
            from aia_forecaster.agent.debate_agent import DebateConfig as DebateAgentConfig

            debate_artifact = self._debate_agent.run(
                cfg=DebateAgentConfig(
                    max_rounds=self._cfg.debate_max_rounds,
                    consensus_threshold=self._cfg.debate_consensus_threshold,
                ),
                question=question,
                agent_summaries=agent_summaries,
                aggregate_p_yes=p_agg,
            )
            if (
                debate_artifact.consensus_reached
                and debate_artifact.bull_final_probability is not None
                and debate_artifact.bear_final_probability is not None
            ):
                p_agg = (
                    debate_artifact.bull_final_probability
                    + debate_artifact.bear_final_probability
                ) / 2.0
                self._logger.info(
                    "debate_override",
                    run_id=run_id,
                    debate_p_yes=p_agg,
                    consensus=True,
                )

        # Supervisor phase. Per the paper, the supervisor reconciles agents
        # without seeing the market price — the forecast must remain
        # informationally orthogonal to the market.
        supervisor_artifact = self._supervisor.run(
            SupervisorConfig(
                max_queries=self._cfg.supervisor_max_queries,
                max_search_results=self._cfg.search_max_results,
                cutoff_date=self._cfg.backtest_cutoff_date,
            ),
            question=question,
            agent_summaries=agent_summaries,
        )

        # Confidence gating: only use supervisor if HIGH confidence
        supervisor_used = False
        supervisor_conf = supervisor_artifact.confidence
        if supervisor_artifact.p_yes is not None and supervisor_conf == "high":
            p_agg = float(supervisor_artifact.p_yes)
            supervisor_used = True
            self._logger.info(
                "supervisor_override",
                run_id=run_id,
                supervisor_p_yes=p_agg,
                confidence=supervisor_conf,
            )

        # Final calibration
        p_final = self._calibrate(p_agg)

        # Calculate totals
        duration_seconds = time.time() - start_time
        total_tokens = self._sum_token_usage(agent_outputs) + supervisor_artifact.token_usage
        if debate_artifact is not None:
            total_tokens = total_tokens + debate_artifact.token_usage
        total_search_queries = sum(a.search_queries_made for a in agent_outputs) + len(supervisor_artifact.queries)

        rationale_short = self._short_rationale(agent_outputs, supervisor_artifact.rationale)

        self._logger.info(
            "forecast_complete",
            run_id=run_id,
            p_final=p_final,
            supervisor_used=supervisor_used,
            duration_seconds=round(duration_seconds, 2),
            total_tokens=total_tokens.total_tokens,
            total_searches=total_search_queries,
        )

        record = ForecastRunRecord(
            run_id=run_id,
            ts=utc_now(),
            app_version=__version__,
            config_snapshot=config_snapshot,
            platform=market.platform,
            market_id=market.market_id,
            question=question,
            market_url=market.url,
            inputs={
                "market_price_p_yes": market_p_yes,
                "include_market_price_in_prompt": self._cfg.include_market_price_in_prompt,
                "backtest_cutoff_date": self._cfg.backtest_cutoff_date.isoformat() if self._cfg.backtest_cutoff_date else None,
            },
            agents=agent_outputs,
            aggregate_p_yes=aggregation_result.raw_probability,
            aggregation=aggregation_result,
            supervisor=supervisor_artifact,
            debate=debate_artifact,
            calibration={
                "method": self._cfg.calibration_method,
                "platt_a": self._cfg.platt_a,
                "platt_d": self._cfg.platt_d,
            },
            p_yes_final=p_final,
            rationale_short=rationale_short,
            errors=[],
            total_token_usage=total_tokens,
            total_search_queries=total_search_queries,
            duration_seconds=duration_seconds,
        )

        forecast = Forecast(
            forecast_id=forecast_id,
            run_id=run_id,
            platform=market.platform,
            market_id=market.market_id,
            question=question,
            created_at=record.ts,
            p_yes_raw=float(aggregation_result.raw_probability),
            p_yes_final=float(p_final),
            calibration_method=self._cfg.calibration_method,
            aggregation_method=self._cfg.aggregation_method,
            supervisor_used=supervisor_used,
            supervisor_confidence=supervisor_conf,
            market_p_yes_at_forecast=market_p_yes,
            rationale_short=rationale_short,
            artifacts={
                # Full agent outputs with traces for evidence publishing
                "agent_outputs": [
                    {
                        "agent_id": a.agent_id,
                        "p_yes": a.p_yes,
                        "confidence": a.confidence,
                        "sentiment": a.sentiment.value,
                        "key_findings": a.key_findings,
                        "evidence_quality": a.evidence_quality.value,
                        "rationale": a.rationale[:500],  # Truncate for storage
                        "traces": [
                            {
                                "step": t.step,
                                "action": t.action,
                                "query": t.query,
                                "results": [
                                    {"title": r.title, "snippet": (r.snippet or "")[:200]}
                                    for r in (t.results or [])[:3]  # Top 3 results, truncated
                                ],
                            }
                            for t in a.traces
                            if t.action == "search"  # Only include search traces
                        ],
                    }
                    for a in agent_outputs
                ],
                # Legacy fields for backwards compatibility
                "agent_p_yes": [a.p_yes for a in agent_outputs],
                "agent_confidence": [a.confidence for a in agent_outputs],
                "aggregation": aggregation_result.model_dump(),
                "p_mean": aggregation_result.raw_probability,
                "supervisor": supervisor_artifact.model_dump() if supervisor_artifact else None,
            },
        )
        return forecast, record

    def _run_agents(
        self, question: str, market_context: str, market_price: float | None
    ) -> list[AgentForecastArtifact]:
        """Run research agents in parallel with point-in-time filtering."""

        def run_one(i: int) -> AgentForecastArtifact:
            agent = self._research_agent_factory()
            return agent.run(
                ResearchAgentConfig(
                    agent_id=f"agent_{i+1}",
                    max_steps=self._cfg.agent_max_steps,
                    max_search_results=self._cfg.search_max_results,
                    cutoff_date=self._cfg.backtest_cutoff_date,
                ),
                question=question,
                market_context=market_context,
                market_price=market_price,
            )

        with ThreadPoolExecutor(max_workers=min(8, self._cfg.num_agents)) as ex:
            return list(ex.map(run_one, range(self._cfg.num_agents)))

    def _aggregate_enhanced(self, agents: list[AgentForecastArtifact]) -> AggregationResult:
        """Enhanced aggregation with Neyman extremization support."""
        if not agents:
            return AggregationResult(
                method=self._cfg.aggregation_method,
                raw_probability=0.5,
            )

        probs = [a.p_yes for a in agents]
        confidences = [a.confidence for a in agents]
        method = self._cfg.aggregation_method

        # Calculate simple mean as base
        simple_mean = sum(probs) / len(probs)

        if method == "median":
            xs = sorted(probs)
            mid = len(xs) // 2
            raw_prob = float(xs[mid]) if len(xs) % 2 == 1 else float((xs[mid - 1] + xs[mid]) / 2.0)
            return AggregationResult(
                method=method,
                raw_probability=raw_prob,
                input_probabilities=probs,
            )

        if method == "trimmed_mean" and len(probs) >= 3:
            xs = sorted(probs)
            trimmed = xs[1:-1]
            raw_prob = float(sum(trimmed) / len(trimmed))
            return AggregationResult(
                method=method,
                raw_probability=raw_prob,
                input_probabilities=probs,
            )

        if method == "neyman":
            extremized, d = neyman_extremize(
                probs,
                base=0.5,
                correlation=self._cfg.neyman_correlation,
            )
            return AggregationResult(
                method=method,
                raw_probability=simple_mean,
                extremized_probability=extremized,
                extremization_factor=d,
                input_probabilities=probs,
                effective_n=d**2,
            )

        if method == "neyman_weighted":
            extremized, d, effective_n = neyman_extremize_weighted(
                probs,
                confidences,
                base=0.5,
                correlation=self._cfg.neyman_correlation,
            )
            return AggregationResult(
                method=method,
                raw_probability=simple_mean,
                extremized_probability=extremized,
                extremization_factor=d,
                input_probabilities=probs,
                input_weights=confidences,
                effective_n=effective_n,
            )

        # Default: simple mean
        return AggregationResult(
            method="mean",
            raw_probability=simple_mean,
            input_probabilities=probs,
        )

    def _calibrate(self, p: float) -> float:
        """Apply final probability calibration."""
        if self._cfg.calibration_method == "none":
            return float(p)
        if self._cfg.calibration_method == "logodds_extremize":
            return logodds_extremize(float(p), a=self._cfg.platt_a)
        return platt_scale(float(p), a=self._cfg.platt_a, d=self._cfg.platt_d)

    @staticmethod
    def _sum_token_usage(agents: list[AgentForecastArtifact]) -> TokenUsage:
        """Sum token usage across all agents."""
        total = TokenUsage()
        for a in agents:
            total = total + a.token_usage
        return total

    @staticmethod
    def _format_agent_summaries(agent_outputs: list[AgentForecastArtifact]) -> str:
        """Format agent outputs for supervisor with rich metadata and search evidence.

        Includes agent search results so supervisor has full context for
        disagreement resolution, following paper recommendations.
        """
        lines: list[str] = []
        for a in agent_outputs:
            lines.append(f"{a.agent_id}: p_yes={a.p_yes:.4f} (confidence={a.confidence:.2f}, sentiment={a.sentiment.value})")
            lines.append(f"rationale: {a.rationale[:300]}")
            if a.key_findings:
                lines.append(f"key_findings: {', '.join(a.key_findings[:3])}")

            # Include top search results for supervisor context
            search_traces = [t for t in a.traces if t.action == "search" and t.results]
            if search_traces:
                for t in search_traces[:2]:  # Top 2 searches per agent
                    lines.append(f"  searched: '{t.query}'")
                    for r in t.results[:2]:  # Top 2 results per search
                        snippet = (r.snippet or "")[:100].replace("\n", " ")
                        lines.append(f"    - {r.title}: {snippet}...")

            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _short_rationale(
        agent_outputs: list[AgentForecastArtifact], supervisor_rationale: str | None
    ) -> str:
        """Generate short rationale summary."""
        top = sorted(agent_outputs, key=lambda a: abs(a.p_yes - 0.5), reverse=True)[:2]
        parts = [f"{a.agent_id}={a.p_yes:.2f}" for a in top]
        sup = f" supervisor: {supervisor_rationale}" if supervisor_rationale else ""
        return f"Ensemble based on {len(agent_outputs)} agents ({', '.join(parts)}).{sup}"
