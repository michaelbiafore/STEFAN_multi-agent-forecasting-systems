"""Search backend evaluation harness.

Two regimes:
- Regime A (intrinsic): run a fixed query set across N backends, score each
  result set with an LLM judge on relevance / source quality / coverage.
- Regime B (end-to-end): run the full forecaster pipeline on a fixed market
  panel against each backend, compare Brier / agreement / cost.

Usage:
    from aia_forecaster.evaluation.search_eval import (
        collect_queries_from_history,
        run_regime_a,
        score_with_judge,
    )

This module deliberately avoids touching the production scheduler — all
output goes to ./var/eval/<run_id>/ and is reproducible.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from aia_forecaster.agent.search.base import SearchClient
from aia_forecaster.logging import get_logger

logger = get_logger(component="search_eval")

# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------


@dataclass
class QueryItem:
    """A query to evaluate, tagged with a coarse category."""

    query: str
    category: str  # one of: time_sensitive, base_rate, specific_fact, cross_asset, other
    source_question: str | None = None  # the forecasting question that produced this query
    source_run_id: str | None = None


@dataclass
class BackendRun:
    """One backend's response to one query."""

    provider: str
    query: str
    category: str
    results: list[dict[str, Any]]
    duration_ms: float
    error: str | None = None


@dataclass
class JudgeScore:
    """Rubric-based score from the LLM judge for one (query, backend) pair."""

    provider: str
    query: str
    category: str
    relevance: int  # 1-3
    recency: int  # 1-3
    source_quality: int  # 1-3
    coverage: int  # 1-3
    answer_directness: int  # 1-3
    reasoning: str
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.relevance + self.recency + self.source_quality + self.coverage + self.answer_directness


# ---------------------------------------------------------------------------
# Query extraction from production SQLite history
# ---------------------------------------------------------------------------


# Heuristic categorization based on query tokens. Coarse on purpose — we just
# want a balanced sample across rough buckets, not a clean taxonomy.
TIME_SENSITIVE_TOKENS = {"latest", "today", "yesterday", "this week", "current", "now", "2026", "breaking"}
BASE_RATE_TOKENS = {"how often", "historically", "history", "base rate", "frequency", "average", "since 19", "since 20"}
SPECIFIC_FACT_TOKENS = {"did ", "filed", "announced", "released", "reported", "confirmed", "appointed"}
CROSS_ASSET_TOKENS = {"vs ", "correlation", "spread", "implied", "vix", "yield", "spx", "bond", "treasury", "fx"}


def _categorize(query: str) -> str:
    q = query.lower()
    if any(t in q for t in CROSS_ASSET_TOKENS):
        return "cross_asset"
    if any(t in q for t in BASE_RATE_TOKENS):
        return "base_rate"
    if any(t in q for t in SPECIFIC_FACT_TOKENS):
        return "specific_fact"
    if any(t in q for t in TIME_SENSITIVE_TOKENS):
        return "time_sensitive"
    return "other"


def collect_queries_from_history(
    db_path: Path | str,
    target_n: int = 30,
    days_lookback: int = 30,
) -> list[QueryItem]:
    """Pull recent search queries from the forecast_runs SQLite history.

    Deduplicates and balances across categories. Returns at most target_n.
    """
    db_path = Path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        """
        SELECT run_id, ts, record_json
        FROM forecast_runs
        WHERE date(ts) >= date('now', ?)
        ORDER BY ts DESC
        """,
        (f"-{days_lookback} days",),
    ).fetchall()
    conn.close()

    seen_queries: set[str] = set()
    by_category: dict[str, list[QueryItem]] = {}

    for row in rows:
        try:
            rec = json.loads(row["record_json"])
        except (json.JSONDecodeError, TypeError):
            continue
        question = rec.get("question")
        run_id = rec.get("run_id")
        for agent in rec.get("agents") or []:
            for trace in agent.get("traces") or []:
                if not isinstance(trace, dict) or trace.get("action") != "search":
                    continue
                q = trace.get("query")
                if not q or not isinstance(q, str):
                    continue
                q_norm = q.strip()
                if q_norm in seen_queries:
                    continue
                seen_queries.add(q_norm)
                cat = _categorize(q_norm)
                by_category.setdefault(cat, []).append(
                    QueryItem(
                        query=q_norm,
                        category=cat,
                        source_question=question,
                        source_run_id=run_id,
                    )
                )

    # Round-robin across categories so the sample is balanced.
    out: list[QueryItem] = []
    cursors = {c: 0 for c in by_category}
    while len(out) < target_n and any(cursors[c] < len(by_category[c]) for c in by_category):
        for cat in list(by_category.keys()):
            if cursors[cat] < len(by_category[cat]):
                out.append(by_category[cat][cursors[cat]])
                cursors[cat] += 1
                if len(out) >= target_n:
                    break

    logger.info(
        "queries_collected",
        target_n=target_n,
        actual_n=len(out),
        category_counts={c: sum(1 for q in out if q.category == c) for c in {q.category for q in out}},
    )
    return out


# ---------------------------------------------------------------------------
# Regime A: intrinsic search-quality
# ---------------------------------------------------------------------------


def run_regime_a(
    queries: list[QueryItem],
    clients: dict[str, SearchClient],
    output_dir: Path | str,
    max_results: int = 5,
) -> Path:
    """Execute every query against every backend; persist raw results to JSON.

    Returns the path of the output file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "regime_a_results.jsonl"

    runs: list[BackendRun] = []
    with out_path.open("w") as f:
        for qi in queries:
            for provider, client in clients.items():
                t0 = time.perf_counter()
                error: str | None = None
                results_payload: list[dict[str, Any]] = []
                try:
                    results = client.search(qi.query, max_results=max_results)
                    results_payload = [
                        {
                            "title": r.title,
                            "url": r.url,
                            "snippet": r.snippet,
                            "published": r.published,
                            "score": r.score,
                        }
                        for r in results
                    ]
                except Exception as e:  # noqa: BLE001 — we want to record any failure
                    error = f"{type(e).__name__}: {e}"
                duration_ms = (time.perf_counter() - t0) * 1000.0
                run = BackendRun(
                    provider=provider,
                    query=qi.query,
                    category=qi.category,
                    results=results_payload,
                    duration_ms=duration_ms,
                    error=error,
                )
                f.write(json.dumps(asdict(run)) + "\n")
                runs.append(run)
                logger.info(
                    "regime_a_run",
                    provider=provider,
                    category=qi.category,
                    n_results=len(results_payload),
                    duration_ms=round(duration_ms, 1),
                    error=error,
                )

    logger.info("regime_a_complete", total_runs=len(runs), output=str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Claude-as-judge scoring
# ---------------------------------------------------------------------------


JUDGE_SYSTEM_PROMPT = """You are an evaluator scoring search-engine results for a forecasting agent.
The agent uses search results to forecast prediction-market questions. Quality of search
results is upstream of forecast quality.

For each set of results, score five dimensions on a 1-3 scale:

1. relevance (1=mostly off-topic, 3=all results clearly on-topic for the query)
2. recency (1=stale, missing recent context; 3=appropriately recent for the question)
3. source_quality (1=blogspam/forums; 2=mainstream news; 3=primary sources/official)
4. coverage (1=narrow, single angle; 3=multiple angles/facets covered across results)
5. answer_directness (1=link-bait/headlines only; 3=results contain quotable evidence)

Return JSON with keys: relevance, recency, source_quality, coverage, answer_directness, reasoning.
reasoning should be 1-2 sentences explaining the lowest score.
"""


def score_with_judge(
    runs_path: Path | str,
    output_dir: Path | str,
    judge_model: str = "claude-sonnet-4-5",
) -> Path:
    """Score every BackendRun in runs_path with the LLM judge.

    Imports anthropic lazily so module is importable without the dep.
    """
    import os

    import anthropic  # type: ignore[import-not-found]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "regime_a_scores.jsonl"

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY required for the judge.")
    client = anthropic.Anthropic(api_key=api_key)

    scores: list[JudgeScore] = []
    with Path(runs_path).open() as f, scores_path.open("w") as out:
        for line in f:
            run = json.loads(line)
            if run.get("error"):
                continue

            user_msg = _format_judge_prompt(run)
            try:
                resp = client.messages.create(
                    model=judge_model,
                    max_tokens=600,
                    temperature=0.0,
                    system=JUDGE_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_msg}],
                )
                text = "".join(b.text for b in resp.content if hasattr(b, "text"))
                parsed = _parse_judge_json(text)
                score = JudgeScore(
                    provider=run["provider"],
                    query=run["query"],
                    category=run["category"],
                    relevance=int(parsed.get("relevance", 0)),
                    recency=int(parsed.get("recency", 0)),
                    source_quality=int(parsed.get("source_quality", 0)),
                    coverage=int(parsed.get("coverage", 0)),
                    answer_directness=int(parsed.get("answer_directness", 0)),
                    reasoning=str(parsed.get("reasoning", "")),
                    raw=parsed,
                )
                out.write(json.dumps(asdict(score)) + "\n")
                scores.append(score)
                logger.info(
                    "judge_scored",
                    provider=score.provider,
                    category=score.category,
                    total=score.total,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("judge_failed", provider=run["provider"], error=str(e))
                continue

    logger.info("judge_complete", scored=len(scores), output=str(scores_path))
    return scores_path


def _format_judge_prompt(run: dict[str, Any]) -> str:
    lines = [
        f"Query: {run['query']}",
        f"Category: {run['category']}",
        f"Backend: {run['provider']}",
        "",
        "Results:",
    ]
    for i, r in enumerate(run.get("results") or [], 1):
        lines.append(f"[{i}] title: {r.get('title') or '(no title)'}")
        lines.append(f"    url: {r.get('url')}")
        lines.append(f"    published: {r.get('published')}")
        snippet = (r.get("snippet") or "").replace("\n", " ")
        if len(snippet) > 600:
            snippet = snippet[:600] + " …"
        lines.append(f"    snippet: {snippet}")
    lines.append("")
    lines.append("Return JSON only, no prose. Schema:")
    lines.append('{"relevance": 1-3, "recency": 1-3, "source_quality": 1-3,')
    lines.append(' "coverage": 1-3, "answer_directness": 1-3, "reasoning": "..."}')
    return "\n".join(lines)


def _parse_judge_json(text: str) -> dict[str, Any]:
    text = text.strip()
    # Strip markdown fences if the model added them despite instructions.
    if text.startswith("```"):
        first_nl = text.find("\n")
        if first_nl > 0:
            text = text[first_nl + 1 :]
        if text.endswith("```"):
            text = text[: -3]
    # Attempt to locate the JSON object even if there's prose around it.
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


# ---------------------------------------------------------------------------
# Aggregation / report
# ---------------------------------------------------------------------------


def aggregate_regime_a(scores_path: Path | str) -> dict[str, Any]:
    """Aggregate scores by provider and by (provider, category)."""
    by_provider: dict[str, list[JudgeScore]] = {}
    by_provider_cat: dict[tuple[str, str], list[JudgeScore]] = {}

    with Path(scores_path).open() as f:
        for line in f:
            row = json.loads(line)
            score = JudgeScore(**{k: row[k] for k in row if k in JudgeScore.__annotations__})
            by_provider.setdefault(score.provider, []).append(score)
            by_provider_cat.setdefault((score.provider, score.category), []).append(score)

    def _summary(items: list[JudgeScore]) -> dict[str, float]:
        if not items:
            return {}
        n = len(items)
        return {
            "n": n,
            "relevance": sum(s.relevance for s in items) / n,
            "recency": sum(s.recency for s in items) / n,
            "source_quality": sum(s.source_quality for s in items) / n,
            "coverage": sum(s.coverage for s in items) / n,
            "answer_directness": sum(s.answer_directness for s in items) / n,
            "total": sum(s.total for s in items) / n,
        }

    return {
        "by_provider": {p: _summary(items) for p, items in by_provider.items()},
        "by_provider_category": {
            f"{p}/{c}": _summary(items) for (p, c), items in by_provider_cat.items()
        },
    }
