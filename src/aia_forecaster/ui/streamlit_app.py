from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from aia_forecaster.config import AIAConfig, load_config
from aia_forecaster.evaluation.calibration import reliability_curve
from aia_forecaster.storage.models import (
    EvaluationRow,
    ForecastRow,
    ForecastRunRow,
    MarketRow,
    PriceSnapshotRow,
)

st.set_page_config(page_title="AIA Forecaster Demo", layout="wide")


def _db_session(config: AIAConfig) -> Session:
    engine = create_engine(config.storage.database_url, future=True)
    return Session(engine)


def main() -> None:
    config = load_config()

    st.title("AIA Forecaster Demo")
    st.caption("Read-only market tracking plus paper forecasts. No trading.")

    tab_markets, tab_forecasts, tab_detail, tab_perf = st.tabs(
        ["Markets", "Forecasts", "Detail", "Performance"]
    )

    with _db_session(config) as s:
        with tab_markets:
            show_markets(s)

        with tab_forecasts:
            show_forecasts(s)

        with tab_detail:
            show_forecast_detail(s)

        with tab_perf:
            show_performance(s)


def show_markets(s: Session) -> None:
    st.subheader("Ingested Markets")
    rows = s.execute(select(MarketRow).limit(500)).scalars().all()
    df = pd.DataFrame(
        [
            {
                "platform": r.platform,
                "market_id": r.market_id,
                "title": r.title,
                "status": r.status,
                "close_time": r.close_time,
                "resolution": r.resolution,
                "url": r.url,
            }
            for r in rows
        ]
    )
    st.dataframe(df, use_container_width=True)

    st.subheader("Latest Price Snapshots")
    price_rows = s.execute(select(PriceSnapshotRow).order_by(PriceSnapshotRow.ts.desc()).limit(200)).scalars().all()
    dfp = pd.DataFrame(
        [
            {
                "platform": r.platform,
                "market_id": r.market_id,
                "ts": r.ts,
                "p_yes": r.p_yes,
            }
            for r in price_rows
        ]
    )
    st.dataframe(dfp, use_container_width=True)


def show_forecasts(s: Session) -> None:
    st.subheader("Latest Forecasts")
    rows = s.execute(select(ForecastRow).order_by(ForecastRow.created_at.desc()).limit(200)).scalars().all()
    df = pd.DataFrame(
        [
            {
                "created_at": r.created_at,
                "platform": r.platform,
                "market_id": r.market_id,
                "p_yes_final": r.p_yes_final,
                "p_yes_raw": r.p_yes_raw,
                "market_p_yes": r.market_p_yes_at_forecast,
                "supervisor_used": bool(r.supervisor_used),
                "supervisor_confidence": r.supervisor_confidence,
                "question": r.question,
            }
            for r in rows
        ]
    )
    st.dataframe(df, use_container_width=True)

    st.subheader("Forecast History for Market")
    market_id = st.text_input("Market ID")
    platform = st.text_input("Platform (manifold, polymarket, metaculus, kalshi)")
    if st.button("Load History"):
        hist = (
            s.execute(
                select(ForecastRow)
                .where(ForecastRow.market_id == market_id)
                .where(ForecastRow.platform == platform)
                .order_by(ForecastRow.created_at.asc())
            )
            .scalars()
            .all()
        )
        dfh = pd.DataFrame(
            [{"created_at": r.created_at, "p_yes_final": r.p_yes_final, "p_yes_raw": r.p_yes_raw} for r in hist]
        )
        st.dataframe(dfh, use_container_width=True)
        if not dfh.empty:
            fig = plt.figure()
            plt.plot(dfh["created_at"], dfh["p_yes_final"])
            plt.xticks(rotation=30, ha="right")
            plt.title("p_yes_final over time")
            st.pyplot(fig)


def show_forecast_detail(s: Session) -> None:
    """Drill-down into a single forecast: config snapshot, agent traces, supervisor, debate."""

    st.subheader("Forecast Detail")
    st.caption("Pick a forecast to inspect the agents' research, the supervisor's review, and the full config.")

    rows = (
        s.execute(select(ForecastRow).order_by(ForecastRow.created_at.desc()).limit(500))
        .scalars()
        .all()
    )
    if not rows:
        st.info("No forecasts yet. Run: `uv run aia forecast`")
        return

    options = {
        f"{r.created_at:%Y-%m-%d %H:%M} | {r.platform}:{r.market_id} | p={r.p_yes_final:.3f}": r
        for r in rows
    }
    label = st.selectbox("Forecast", list(options.keys()), key="forecast_detail_select")
    if not label:
        return
    fr = options[label]

    run = s.get(ForecastRunRow, fr.run_id)
    record: dict[str, Any] = (run.record_json if run else None) or {}

    _render_header(fr, record)
    _render_detail_tabs(record)


def _render_header(fr: ForecastRow, rec: dict[str, Any]) -> None:
    cols = st.columns(4)
    cols[0].metric("p_yes_final", f"{fr.p_yes_final:.3f}")
    cols[1].metric("p_yes_raw", f"{fr.p_yes_raw:.3f}")
    market_p = fr.market_p_yes_at_forecast
    cols[2].metric("market p_yes", f"{market_p:.3f}" if market_p is not None else "—")
    cols[3].metric("supervisor", "used" if fr.supervisor_used else "off")

    st.markdown(f"**Question:** {fr.question}")
    if rec.get("market_url"):
        st.markdown(f"[Open market →]({rec['market_url']})")

    bits: list[str] = []
    if rec.get("run_id"):
        bits.append(f"run `{rec['run_id']}`")
    if rec.get("app_version"):
        bits.append(f"v{rec['app_version']}")
    duration = rec.get("duration_seconds")
    if duration:
        bits.append(f"{float(duration):.0f}s")
    tot = (rec.get("total_token_usage") or {}).get("total_tokens")
    if tot:
        bits.append(f"{int(tot):,} tokens")
    nq = rec.get("total_search_queries")
    if nq:
        bits.append(f"{int(nq)} search queries")
    if bits:
        st.caption(" • ".join(bits))


def _render_detail_tabs(rec: dict[str, Any]) -> None:
    tabs = st.tabs(["Config", "Aggregation", "Agents", "Supervisor", "Debate", "Errors", "Raw JSON"])

    with tabs[0]:
        _render_config(rec.get("config_snapshot") or {})
    with tabs[1]:
        _render_aggregation(rec.get("aggregation") or {}, rec.get("agents") or [])
    with tabs[2]:
        _render_agents(rec.get("agents") or [])
    with tabs[3]:
        _render_supervisor(rec.get("supervisor") or {})
    with tabs[4]:
        _render_debate(rec.get("debate") or {})
    with tabs[5]:
        _render_errors(rec.get("errors") or [])
    with tabs[6]:
        st.json(rec, expanded=False)


_KEY_KNOBS: list[tuple[str, list[str]]] = [
    ("LLM provider", ["llm", "provider"]),
    ("LLM model", ["llm", "openai", "model"]),
    ("LLM temperature", ["llm", "temperature"]),
    ("Num agents", ["agents", "num_agents"]),
    ("Max steps", ["agents", "max_steps"]),
    ("Parallel workers", ["agents", "parallel_workers"]),
    ("Aggregation method", ["aggregation", "method"]),
    ("Neyman correlation", ["aggregation", "neyman_correlation"]),
    ("Supervisor enabled", ["supervisor", "enabled"]),
    ("Supervisor max queries", ["supervisor", "max_queries"]),
    ("Calibration method", ["calibration", "method"]),
    ("Search provider", ["search", "provider"]),
    ("Debate enabled", ["debate", "enabled"]),
    ("Include market price", ["include_market_price_in_prompt"]),
]


def _dig(d: dict[str, Any], path: list[str]) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _render_config(cfg: dict[str, Any]) -> None:
    if not cfg:
        st.info("No config snapshot stored on this run.")
        return

    rows = []
    for label, path in _KEY_KNOBS:
        val = _dig(cfg, path)
        if val is not None:
            rows.append({"setting": label, "value": str(val)})
    # LLM model is provider-specific; pick the active provider's model
    provider = _dig(cfg, ["llm", "provider"])
    if provider and provider != "openai":
        model = _dig(cfg, ["llm", str(provider), "model"])
        if model is not None:
            rows = [r if r["setting"] != "LLM model" else {"setting": "LLM model", "value": str(model)} for r in rows]

    if rows:
        st.markdown("**Key knobs**")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Full config snapshot (sanitized — secrets stripped)"):
        st.json(cfg, expanded=False)


def _render_aggregation(agg: dict[str, Any], agents: list[dict[str, Any]]) -> None:
    if not agg:
        st.info("No aggregation detail recorded.")
        # fall back to per-agent table from agents list
        if agents:
            df = pd.DataFrame(
                [
                    {
                        "agent": a.get("agent_id", i),
                        "p_yes": a.get("p_yes"),
                        "confidence": a.get("confidence"),
                        "sentiment": a.get("sentiment"),
                    }
                    for i, a in enumerate(agents)
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        return

    cols = st.columns(4)
    cols[0].metric("method", str(agg.get("method") or "—"))
    raw = agg.get("raw_probability")
    cols[1].metric("raw", f"{float(raw):.3f}" if raw is not None else "—")
    extr = agg.get("extremized_probability")
    cols[2].metric("extremized", f"{float(extr):.3f}" if extr is not None else "—")
    factor = agg.get("extremization_factor")
    cols[3].metric("d (factor)", f"{float(factor):.3f}" if factor is not None else "—")

    eff_n = agg.get("effective_n")
    if eff_n is not None:
        st.caption(f"Effective n = {float(eff_n):.2f}")

    ips = agg.get("input_probabilities") or []
    iws = agg.get("input_weights") or []
    if ips:
        df = pd.DataFrame(
            {
                "agent": [a.get("agent_id", i) for i, a in enumerate(agents)] if len(agents) == len(ips) else list(range(len(ips))),
                "p_yes": ips,
                "weight": iws if iws else [None] * len(ips),
            }
        )
        st.markdown("**Per-agent inputs**")
        st.dataframe(df, use_container_width=True, hide_index=True)


def _render_agents(agents: list[dict[str, Any]]) -> None:
    if not agents:
        st.info("No agents recorded for this run.")
        return

    for i, a in enumerate(agents):
        agent_id = a.get("agent_id", f"agent_{i}")
        p = a.get("p_yes", 0.0)
        sentiment = a.get("sentiment", "")
        conf = a.get("confidence", 0.0)
        evid = a.get("evidence_quality", "")
        header = f"**{agent_id}** • p={float(p):.3f} • {sentiment} • conf={float(conf):.2f} • evidence={evid}"
        with st.expander(header):
            tu = a.get("token_usage") or {}
            cols = st.columns(4)
            cols[0].metric("queries", int(a.get("search_queries_made", 0) or 0))
            cols[1].metric("sources", int(a.get("sources_consulted", 0) or 0))
            cols[2].metric("input tok", int(tu.get("input_tokens", 0) or 0))
            cols[3].metric("output tok", int(tu.get("output_tokens", 0) or 0))

            rationale = a.get("rationale")
            if rationale:
                st.markdown("**Rationale**")
                st.write(rationale)

            kf = a.get("key_findings") or []
            if kf:
                st.markdown("**Key findings**")
                for f in kf:
                    st.markdown(f"- {f}")

            unc = a.get("uncertainties") or []
            if unc:
                st.markdown("**Uncertainties**")
                for u in unc:
                    st.markdown(f"- {u}")

            traces = a.get("traces") or []
            if traces:
                st.markdown(f"**Research trace ({len(traces)} steps)**")
                for t in traces:
                    step = t.get("step", "?")
                    action = t.get("action", "")
                    query = t.get("query") or ""
                    label = f"step {step} • {action}" + (f" — `{query[:80]}`" if query else "")
                    with st.expander(label):
                        if query:
                            st.markdown("**Query**")
                            st.code(query, language="text")
                        results = t.get("results") or []
                        if results:
                            df_r = pd.DataFrame(
                                [
                                    {
                                        "title": r.get("title"),
                                        "published": r.get("published"),
                                        "url": r.get("url"),
                                        "snippet": (r.get("snippet") or "")[:300],
                                    }
                                    for r in results
                                ]
                            )
                            st.dataframe(df_r, use_container_width=True, hide_index=True)
                        llm_raw = t.get("llm_raw")
                        if llm_raw:
                            with st.expander("LLM output"):
                                st.code(llm_raw, language="text")


def _render_supervisor(sup: dict[str, Any]) -> None:
    if not sup:
        st.info("Supervisor not used on this run.")
        return

    cols = st.columns(3)
    p = sup.get("p_yes")
    cols[0].metric("p_yes", f"{float(p):.3f}" if p is not None else "—")
    cols[1].metric("confidence", str(sup.get("confidence") or "—"))
    cols[2].metric("clarifying searches", int(sup.get("clarifying_searches_performed", 0) or 0))

    if sup.get("rationale"):
        st.markdown("**Rationale**")
        st.write(sup["rationale"])

    for label, key in [
        ("Disagreements", "disagreements"),
        ("Resolved", "resolved_disagreements"),
        ("Unresolved uncertainties", "unresolved_uncertainties"),
    ]:
        items = sup.get(key) or []
        if items:
            st.markdown(f"**{label}**")
            for x in items:
                st.markdown(f"- {x}")

    queries = sup.get("queries") or []
    search_results = sup.get("search_results") or {}
    if queries:
        st.markdown("**Clarifying queries**")
        for q in queries:
            with st.expander(q):
                rs = search_results.get(q) or []
                if rs:
                    df_sr = pd.DataFrame(
                        [
                            {
                                "title": r.get("title"),
                                "published": r.get("published"),
                                "url": r.get("url"),
                                "snippet": (r.get("snippet") or "")[:300],
                            }
                            for r in rs
                        ]
                    )
                    st.dataframe(df_sr, use_container_width=True, hide_index=True)
                else:
                    st.caption("(no results captured)")


def _render_debate(deb: dict[str, Any]) -> None:
    if not deb or not deb.get("enabled"):
        st.info("Debate mechanism not enabled for this run.")
        return

    rounds = deb.get("rounds") or []
    cols = st.columns(4)
    cols[0].metric("rounds", len(rounds))
    cols[1].metric("consensus", "yes" if deb.get("consensus_reached") else "no")
    cols[2].metric("early term", "yes" if deb.get("early_termination") else "no")
    bp = deb.get("bull_final_probability")
    cols[3].metric("bull / bear", f"{float(bp):.2f}" if bp is not None else "—")

    for r in rounds:
        with st.expander(f"Round {r.get('round_number', '?')}"):
            st.markdown(f"**Bull (p={float(r.get('bull_probability', 0)):.3f})**")
            st.write(r.get("bull_argument", ""))
            st.markdown(f"**Bear (p={float(r.get('bear_probability', 0)):.3f})**")
            st.write(r.get("bear_argument", ""))


def _render_errors(errs: list[dict[str, Any]]) -> None:
    if not errs:
        st.success("No errors recorded.")
        return
    for e in errs:
        st.error(e)


def show_performance(s: Session) -> None:
    st.subheader("Resolved Forecast Evaluations")
    rows = s.execute(select(EvaluationRow).order_by(EvaluationRow.evaluated_at.desc()).limit(1000)).scalars().all()
    if not rows:
        st.info("No evaluations yet. Run: aia track")
        return

    df = pd.DataFrame(
        [
            {
                "evaluated_at": r.evaluated_at,
                "platform": r.platform,
                "market_id": r.market_id,
                "outcome": r.outcome,
                "brier": r.brier,
                "log_score": r.log_score,
                "sharpness": r.sharpness,
            }
            for r in rows
        ]
    )
    st.dataframe(df, use_container_width=True)

    st.subheader("Aggregate Metrics")
    st.write(
        {
            "count": int(df.shape[0]),
            "brier_mean": float(df["brier"].mean()) if df["brier"].notna().any() else None,
            "log_score_mean": float(df["log_score"].mean()) if df["log_score"].notna().any() else None,
            "sharpness_mean": float(df["sharpness"].mean()) if df["sharpness"].notna().any() else None,
        }
    )

    st.subheader("Calibration Curve")
    frows = s.execute(select(ForecastRow).limit(5000)).scalars().all()
    joined = []
    eval_map = {r.forecast_id: r for r in rows}
    for fr in frows:
        er = eval_map.get(fr.forecast_id)
        if er is None or er.outcome is None:
            continue
        joined.append((float(fr.p_yes_final), int(er.outcome)))

    if not joined:
        st.info("No joined forecast/outcome data available.")
        return

    ps = [p for p, _ in joined]
    ys = [y for _, y in joined]
    bins = reliability_curve(ps, ys, n_bins=10)

    fig = plt.figure()
    xs = [(b.bin_lo + b.bin_hi) / 2.0 for b in bins]
    ys_plot = [b.avg_y if b.count > 0 else 0.0 for b in bins]
    plt.plot([0, 1], [0, 1])
    plt.plot(xs, ys_plot, marker="o")
    plt.title("Reliability curve")
    plt.xlabel("Predicted probability")
    plt.ylabel("Empirical frequency")
    st.pyplot(fig)


if __name__ == "__main__":
    main()
