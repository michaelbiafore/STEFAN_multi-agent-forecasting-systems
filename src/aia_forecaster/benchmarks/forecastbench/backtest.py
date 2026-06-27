"""Backtesting utilities for prompt tuning without foreknowledge leakage.

The key challenge: How to evaluate prompt changes on historical data
without the LLM or search results leaking future information.

Approach:
1. Use ForecastBench's freeze_datetime as point-in-time cutoff
2. Filter all search results to before freeze_datetime
3. Only evaluate on questions that resolved AFTER model's knowledge cutoff
4. Optionally use LLM-as-judge to detect residual leakage

References:
- Paper Section 5.2: "Mitigating Foreknowledge Bias in Search"
- Paper estimates ~1.65% of search results contain foreknowledge
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from aia_forecaster.agent.llm.base import ChatMessage
from aia_forecaster.benchmarks.forecastbench.schemas import FBQuestion, FBQuestionSet
from aia_forecaster.logging import get_logger

logger = get_logger(component="forecastbench.backtest")


# Model knowledge cutoffs (approximate)
MODEL_KNOWLEDGE_CUTOFFS = {
    "claude-3-5-sonnet-20241022": date(2024, 4, 1),
    "claude-sonnet-4-20250514": date(2025, 3, 1),  # Approximate
    "gpt-4o": date(2023, 10, 1),
    "gpt-4-turbo": date(2023, 12, 1),
    "o3": date(2024, 5, 31),
    "qwen2.5:32b": date(2024, 6, 1),  # Approximate for local models
}


@dataclass
class BacktestConfig:
    """Configuration for backtesting with foreknowledge mitigation."""

    # Use the question's freeze_datetime as the search cutoff
    use_freeze_datetime: bool = True

    # Model being evaluated (for knowledge cutoff filtering)
    model_name: str = "claude-3-5-sonnet-20241022"

    # Only include questions that resolved after this date
    # (to avoid LLM training data leakage)
    min_resolution_date: date | None = None

    # Enable LLM-as-judge for leakage detection
    enable_leakage_detection: bool = False

    # Exclude questions where leakage was detected
    exclude_leaked_questions: bool = True

    @property
    def model_knowledge_cutoff(self) -> date | None:
        """Get the knowledge cutoff for the configured model."""
        return MODEL_KNOWLEDGE_CUTOFFS.get(self.model_name)


@dataclass
class BacktestQuestion:
    """A question prepared for backtesting with proper cutoffs."""

    fb_question: FBQuestion
    backtest_cutoff: date  # Use this as search filter
    expected_resolution: bool | None  # Ground truth (if resolved)
    resolution_date: date | None
    is_safe_for_model: bool  # True if resolved after model's knowledge cutoff


def prepare_backtest_questions(
    question_set: FBQuestionSet,
    config: BacktestConfig,
    resolutions: dict[str, tuple[bool, date]] | None = None,
) -> list[BacktestQuestion]:
    """Prepare questions for backtesting with proper cutoffs.

    Args:
        question_set: ForecastBench question set
        config: Backtest configuration
        resolutions: Dict of question_id -> (outcome, resolution_date)
                    from historical data

    Returns:
        List of BacktestQuestion ready for evaluation
    """
    model_cutoff = config.model_knowledge_cutoff
    questions = []

    for q in question_set.questions:
        # Determine backtest cutoff
        if config.use_freeze_datetime and q.freeze_datetime:
            backtest_cutoff = q.freeze_datetime.date()
        else:
            # Fall back to 10 days before due date
            backtest_cutoff = question_set.forecast_due_date

        # Get resolution if available
        resolution = None
        resolution_date = None
        if resolutions and q.id in resolutions:
            resolution, resolution_date = resolutions[q.id]

        # Check if safe for model (resolved after knowledge cutoff)
        is_safe = True
        if model_cutoff and resolution_date:
            is_safe = resolution_date > model_cutoff

        # Apply min_resolution_date filter
        if config.min_resolution_date and resolution_date and resolution_date < config.min_resolution_date:
            continue

        questions.append(
            BacktestQuestion(
                fb_question=q,
                backtest_cutoff=backtest_cutoff,
                expected_resolution=resolution,
                resolution_date=resolution_date,
                is_safe_for_model=is_safe,
            )
        )

    # Log statistics
    total = len(questions)
    safe = sum(1 for q in questions if q.is_safe_for_model)
    resolved = sum(1 for q in questions if q.expected_resolution is not None)

    logger.info(
        "prepared_backtest_questions",
        total=total,
        safe_for_model=safe,
        resolved=resolved,
        model=config.model_name,
        model_cutoff=str(model_cutoff) if model_cutoff else None,
    )

    return questions


LEAKAGE_DETECTION_PROMPT = """You are analyzing search results for potential foreknowledge bias.

The forecaster is supposed to predict an event as of {cutoff_date}.
Any information from AFTER this date would be "foreknowledge" and should be flagged.

Search query: {query}
Search result snippet: {snippet}
Result publication date: {pub_date}

Analyze whether this search result contains foreknowledge:
1. Does it mention the actual resolution/outcome of the event?
2. Does it reference events that occurred after {cutoff_date}?
3. Does it use past tense for something that should be future?
4. Does it contain specific numbers that reveal the outcome?

Respond with JSON:
{{
    "contains_foreknowledge": true/false,
    "confidence": "high"/"medium"/"low",
    "evidence": "brief explanation"
}}
"""


def detect_foreknowledge(
    query: str,
    snippet: str,
    pub_date: str | None,
    cutoff_date: date,
    llm_client: Any,
) -> dict[str, Any]:
    """Use LLM-as-judge to detect foreknowledge in a search result.

    This implements the paper's approach from Appendix D.

    Args:
        query: The search query that was issued
        snippet: The search result snippet
        pub_date: Publication date of the result (if known)
        cutoff_date: The point-in-time cutoff
        llm_client: LLM client for the judge

    Returns:
        Dict with contains_foreknowledge, confidence, evidence
    """
    import json

    prompt = LEAKAGE_DETECTION_PROMPT.format(
        cutoff_date=cutoff_date.isoformat(),
        query=query,
        snippet=snippet[:500],  # Truncate long snippets
        pub_date=pub_date or "unknown",
    )

    try:
        # LLM client expects list[ChatMessage], not str
        messages = [ChatMessage(role="user", content=prompt)]
        response = llm_client.complete(messages, json_mode=True)
        return json.loads(response)
    except Exception as e:
        logger.warning("leakage_detection_failed", error=str(e))
        return {
            "contains_foreknowledge": False,
            "confidence": "low",
            "evidence": f"Detection failed: {e}",
        }


@dataclass
class BacktestResult:
    """Result of a single backtest forecast."""

    question_id: str
    forecast_p_yes: float
    expected_outcome: bool | None
    brier_score: float | None
    backtest_cutoff: date
    search_queries_made: int
    leakage_flags: int = 0  # Number of search results flagged for leakage


@dataclass
class BacktestSummary:
    """Summary statistics from a backtest run."""

    total_questions: int
    resolved_questions: int
    mean_brier_score: float | None
    median_brier_score: float | None
    leakage_rate: float  # Fraction of searches with detected leakage
    model_name: str
    prompt_version: str | None = None


def calculate_brier_score(forecast: float, outcome: bool) -> float:
    """Calculate Brier score for a single forecast."""
    return (forecast - float(outcome)) ** 2


def summarize_backtest(
    results: list[BacktestResult],
    model_name: str,
    prompt_version: str | None = None,
) -> BacktestSummary:
    """Summarize backtest results."""
    resolved = [r for r in results if r.expected_outcome is not None]
    brier_scores = [r.brier_score for r in resolved if r.brier_score is not None]

    total_searches = sum(r.search_queries_made for r in results)
    total_leaks = sum(r.leakage_flags for r in results)

    mean_brier = sum(brier_scores) / len(brier_scores) if brier_scores else None
    sorted_scores = sorted(brier_scores) if brier_scores else []
    median_brier = (
        sorted_scores[len(sorted_scores) // 2] if sorted_scores else None
    )

    return BacktestSummary(
        total_questions=len(results),
        resolved_questions=len(resolved),
        mean_brier_score=mean_brier,
        median_brier_score=median_brier,
        leakage_rate=total_leaks / total_searches if total_searches > 0 else 0,
        model_name=model_name,
        prompt_version=prompt_version,
    )
