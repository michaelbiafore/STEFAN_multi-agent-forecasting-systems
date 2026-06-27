# AIA Forecaster — paper summary

Source: Alur, R., Stadie, B. C., Gleichmann, F., Wijaya, J., Tao, J., Saliani, A., Yu, J., Wikner, R., Vasanthakumar, S., Vorvoreanu, R., Tian, J., Kostecki, M., Pucevich, B., Foster, D., Calhoun, C., Levin, A., Goldstein, M., Vagenas, M., Mitchell, R., Sgardelis, A., & Gao, J. (2025). *AIA Forecaster: Technical Report.* Bridgewater AIA Labs. arXiv:2511.07678 / https://doi.org/10.48550/arXiv.2511.07678.

Local copy of the paper as parsed markdown: `~/ml4t/aia-forecaster/docs/aia-forecaster.md`.

This summary is for the Issue 003 author (and future issues that touch agentic forecasting). It is methodology-first, with the specific numbers the paper actually quotes flagged inline. Figures 1–5 and Tables 1–17 are referenced by the names the paper uses.

---

## 1. The thesis

The AIA Forecaster is a multi-agent LLM forecasting system. Its central claim is that, on the ForecastBench benchmark (Karger et al. 2024), it produces forecasts that are **statistically indistinguishable from a panel of human superforecasters** — beating prior LLM baselines by a wide margin and surpassing the best off-the-shelf model (OpenAI o3) by a large margin too.

On the harder live-prediction-market subset the authors curate (MarketLiquid, 1,610 questions sourced from a popular prediction-market platform), AIA Forecaster *underperforms* market consensus on its own. But an ensemble of AIA Forecaster + market consensus outperforms the consensus alone — the AIA Forecaster contributes additive information even when it is not the better forecaster.

The pipeline has four components, each treated as load-bearing:

1. **Agentic, adaptive search** over a high-quality news index.
2. **Multi-agent ensembling** (M independent agents per question, M = 10 in the paper).
3. **Agentic supervisor reconciliation** that identifies disagreements among the M agents, runs clarifying searches, and finalizes.
4. **Statistical calibration** via Platt scaling (with a fixed coefficient √3, drawn a-priori from Neyman & Roughgarden 2022 to avoid overfitting).

The paper's broader argument is methodological: **upstream evidence quality and ensembling do most of the work**; statistical calibration is a polish step that only helps once forecasts are on the correct side of 0.5.

---

## 2. Architecture (Section 3.2)

### 2.1 The forecasting pipeline

For a question *q*, the system spawns M independent forecasting agents π₁ … π_M.

Each agent π_i runs an **agentic search loop**:
```
π_i: q → E₁ → E₂ → ⋯ → E_n → (R_i, p_i)
```
where each E_k is an evidence retrieval step that depends on E₁ … E_{k−1} (i.e. each query conditions on prior results), R_i is the agent's reasoning trace, and p_i is its terminal probability.

Each agent has full discretion over **whether and how to query** the search provider. Diversity across the M agents comes from the LLM's stochasticity, not from prescribed roles. The paper notes this is "both a bug and a feature": agents may diverge, miss key information, over-anchor to a wrong base rate, or produce outliers — but ensembling absorbs the variance.

The M tuples (R_i, p_i) feed a **supervisor agent**:
```
Supervisor: (R₁, R₂, …, R_M) → E_supervisor → p_final
```

The supervisor is *not* asked to aggregate forecasts directly. Instead it:

1. Reads the M reasoning traces.
2. Identifies sources of disagreement or ambiguity.
3. Generates and executes its own search queries to resolve them — typically things like a missing base rate, or a fact-check on a claim a single agent made.
4. Outputs an updated forecast and a self-rated **confidence** in the update: *high*, *medium*, or *low*.

Only **high-confidence supervisor updates override the simple mean** of the M agent forecasts. Medium- and low-confidence updates are discarded — the system falls back to mean aggregation.

Finally, the aggregated forecast passes through **Platt scaling** to produce p_final.

### 2.2 The hedging problem (why calibration is needed)

LLMs trained with RLHF systematically **hedge toward 0.5**. Forecasts for events with true probability ≈ 0.85 get attenuated to ~0.6; even questions with near-certain outcomes get reported as 0.95 rather than 1.0, with reasoning like "unexpected things might happen, and we need to be safe." The paper documents examples in Appendix G.

Platt scaling corrects this by applying a logistic transform to each forecast as it is produced. The transform pushes low probabilities lower and high probabilities higher — extremization. The paper proves (Appendix G.2) that **log-odds extremization with parameter d is mathematically equivalent to Platt scaling on the geometric mean of the forecasts with Platt coefficient d**. They adopt **d = √3** as a fixed value drawn from Neyman & Roughgarden (2022), explicitly to avoid overfitting the coefficient to their own benchmarks. This is *not* fit on a held-out resolution history.

The paper is careful that calibration only helps when initial judgments are on the correct side of 0.5. Pushing a wrong-side forecast further from 0.5 makes it *more* wrong — calibration is not a fix for upstream quality.

### 2.3 What is NOT in the paper's main pipeline

- **Question rewording is not a step in the live forecasting pipeline.** It appears in Appendix F as a step used to construct the MarketLiquid benchmark — converting raw market title + rules into a single, well-formed yes/no question. (Our implementation adopted it as a per-market preprocessing step before agents fan out, which is a sensible adaptation but not in the paper's main pipeline diagram.)
- **No bull/bear adversarial debate.** That pattern shows up in Chapter 24 of ML4T 3e and elsewhere; the AIA Forecaster pipeline doesn't use it.
- **No role-specialized agents.** Identical stochastic agents only. (Contrast with AlphaAgents from BlackRock AI Labs, which uses News / Fundamental / Valuation specialists.)

---

## 3. Benchmarks (Section 4.1)

The paper evaluates on four benchmark sets:

| Benchmark      | N questions | Source                                                                   | Resolution dates           |
|----------------|------------:|--------------------------------------------------------------------------|----------------------------|
| FB-7-21        |         498 | ForecastBench (Karger et al. 2024) — public markets and event datasets   | Jul 2024 – Jun 2025        |
| FB-Market      |    (subset) | The subset of FB-7-21 sourced from public prediction markets             | Same                       |
| FB-8-14        |         602 | ForecastBench updated snapshot 08/14/2025                                | Through Jun 2025           |
| MarketLiquid   |       1,610 | New, paper-curated. 322 markets resolved 04/02/2025–05/23/2025; for each, binary forecasts at five dates between market open and resolution | Apr–May 2025  |

MarketLiquid filters to: politics & policy, economics & financial markets, AI & technology. Excludes sports, weather, etc. Markets must have been open ≥ 1 week and traded ≥ 5,000 contracts.

Brier score is the evaluation metric throughout. Brier is the mean squared error between forecast probability and binary outcome; range 0 (perfect) to 1; uniform p = 0.5 mechanically achieves 0.25.

---

## 4. Headline results (Section 4.2)

### 4.1 ForecastBench — indistinguishable from superforecasters

The headline qualitative claim: AIA Forecaster's point estimate on FB-7-21 is *lower* (more accurate) than the superforecaster baseline, and the difference is statistically indistinguishable. AIA Forecaster also substantially outperforms (a) the OpenAI o3 baseline; (b) general-public-survey median; (c) the prior best LLM forecaster on the ForecastBench leaderboard.

(Specific Brier numbers for the FB-7-21 headline live in Table 2, which is not extractable from the parsed markdown — the table is rendered as an image-region in the source. The text reports ranges only. The widely-quoted **Brier 0.075** is *not* the FB-7-21 headline; it is the Section 5.1 result on FB-Market with market price provided to the best-performing configuration. The website's "0.075 Brier Score = Human vs Superforecasters" framing fuses the two.)

### 4.2 MarketLiquid — diversifying, not winning

On MarketLiquid, AIA Forecaster trails market consensus. But (Section 5.3) a bivariate simplex regression of resolution outcome on (market price, AIA forecast) assigns roughly **a third of the ensemble weight to the AIA forecasts**, and the leave-one-out ensemble outperforms both the AIA forecasts alone *and* the market price alone.

So: even when AIA underperforms consensus on its own, its forecasts contain information that is additive to the market.

Note: a "+15% improvement when combined with consensus" figure sometimes appears in downstream summaries as a single headline percentage; that is a presentation-specific framing. The paper expresses this as a qualitative ensemble-weight argument plus the regression-coefficient table, not as a single percentage.

---

## 5. The role of search (Section 5)

### 5.1 Search vs. no-search

A striking result. On 64 live MarketLiquid markets that resolved by Aug 26, 2025:

| Configuration            | Brier score |
|--------------------------|------------:|
| AIA Forecaster + search  |      0.1002 |
| AIA Forecaster − search  |      0.3609 |
| Always p = 0.5           |       0.25  |

**Excluding search makes the system worse than always predicting 50%.** Search is not garnish; it is the load-bearing component.

The paper anonymizes the two industrial-scale search providers tested as **Search-A** and **Search-B**. Search-A targets natural-language queries; Search-B targets agentic-AI integrations. They find Search-A consistently outperforms Search-B, conjecturing it is because Search-A returns higher density of relevant information per page returned.

They also find that **non-agentic search** — the pattern used in Halawi et al. 2024 and Karger et al. 2024, where the researcher pre-defines the queries and passes the results as static context — performs no better than no search at all. This is the partial explanation for why prior work concluded "search doesn't help": those authors used non-agentic search.

### 5.2 The market-price masking effect

The paper also shows that **providing the prediction market price in the prompt mediates** (and partially conceals) the contribution of search. On the FB-Market subset:

| Configuration                                | Brier  |
|----------------------------------------------|-------:|
| No-news baseline, no market price            | 0.116  |
| No-news baseline, with market price          | 0.103  |
| Best-performing config, no market price      | 0.085  |
| Best-performing config, with market price    | 0.075  |

Market prices add **~11% improvement on top of any configuration** because they summarize a lot of information that search would otherwise need to surface. So if you provide market price *and* skip search, you can match search-enabled results — which is why prior work missed the search effect.

This is also the key context for the famous **0.075** number: best-performing configuration on the FB-Market subset, with market price provided as input. Not the FB-7-21 headline.

### 5.3 Foreknowledge bias

A subtle methodological problem: events used in retrospective evaluation have already occurred, and search results may include articles that describe what happened — leaking the answer.

The paper builds an LLM-as-a-judge pipeline that flags potentially-foreknowledge-biased search results (Appendix C, D). They manually audit 502 traces. The judge is high-recall (flags often; many flags are false positives) but low false-negative-rate (clean classifications are reliable). They estimate **~1.65% of all search results contain some foreknowledge bias** (Appendix E).

Two robustness checks confirm Brier degrades by ≤ 0.001 (≤ 0.6% relative) when these flagged results are removed — so foreknowledge bias does not materially explain the results.

---

## 6. Live-market evaluation (Section 6)

To eliminate foreknowledge bias entirely, the authors run nightly forecasts on currently-open markets between Aug 15–21, 2025. ~1,500 questions per night, sampled to 250 random questions for evaluation. Markets included are filtered the same way as MarketLiquid (politics/policy, economics/markets, AI/tech; ≥ 1 week open; ≥ 5,000 contracts).

Two experiments:

1. **Brier vs. resolution** on the 64 markets that closed by Aug 26 (the search-vs-no-search numbers above). With search, AIA slightly outperforms market consensus on this subset, though N is small enough that the difference isn't statistically distinguishable.
2. **Brier vs. market price** on the 1,750 markets still open at evaluation time. Idea: a skilled forecaster shouldn't deviate far from market price. With search, AIA achieves 0.0522 against market price; without search, 0.0910 (3.6× the variance). Confirms search is critical.

The live-market evaluation is necessarily smaller-scale than the retrospective benchmarks, but the patterns hold.

---

## 7. Ensembling and synthesis (Section 7)

### 7.1 Simple averaging is a strong baseline

Naive aggregation method: take the arithmetic mean of N independent agent forecasts. This dramatically outperforms a single-shot forecast — single runs are noisy and unstable.

Variations: median of 10 forecasts, trimmed mean (drop the smallest and largest of 10), and the simple mean perform comparably. **The mean is a strong baseline that more sophisticated methods often fail to beat.**

The authors choose **N = 10** as their production configuration, citing diminishing returns beyond a handful of independent forecasts (Figure 3).

### 7.2 The supervisor — three variants, only one works well

The paper tests three supervisor designs:

| Supervisor variant | Mechanism                                                                          | Brier (Table 10) |
|--------------------|------------------------------------------------------------------------------------|------------------|
| Best-of-k          | Reads the 10 forecasts, must pick one of them as final. Constrained.                | (poor)           |
| Non-agentic        | Reads the 10 forecasts and reasons toward a final, unconstrained synthesis (Halawi et al. 2024 method) | (modest)         |
| Agentic            | (1) Identifies disagreements among the 10 traces, (2) executes additional search queries to resolve them, (3) outputs updated forecast + self-rated confidence | **0.1125** (best) |

Notable finding: the **best-of-k method picks the worst forecast 7.2% of the time** (significantly worse than chance for N = 10). LLMs are bad at picking out which of N candidate forecasts is best, even when shown the reasoning behind each one.

The non-agentic supervisor produces "good" forecasts (top@3 of all 10) only 7.8% of the time. The agentic supervisor wins on Brier, top@3 accuracy, outperformance rate, and worst@3 rate.

The agentic supervisor's confidence threshold matters: only **high-confidence updates override** the simple mean. Medium- and low-confidence updates are discarded — the system reverts to the mean. This is the safety net that prevents the supervisor from making things worse when it's not sure.

### 7.3 Statistical corrections (Platt scaling)

Five correction methods compared (Table 11): isotonic regression, OLS, Platt scaling (learnable parameter), Platt scaling at d = √3 (fixed), and log-odds extremization at d = √3. Result: **Platt scaling and log-odds extremization win** (and are mathematically equivalent under appropriate transformations — proved in Appendix G.2). Isotonic regression and OLS are notably worse.

The paper adopts d = √3 as fixed (per Neyman & Roughgarden 2022) rather than learning the coefficient, explicitly to avoid overfitting to the benchmarks.

Mechanism of improvement: extremization pushes a forecast of (e.g.) 0.497 to 0.381, which produces a Brier improvement of −0.102 *if the true outcome is 0*. But — critically — it also pushes wrong-side-of-0.5 forecasts further from the truth. So extremization helps only when upstream forecasts are already correct in direction. Otherwise it amplifies error.

The largest Brier-score improvements (Figure 5) come from forecasts originally in [0.2, 0.4) ∪ [0.6, 0.8). For forecasts already at the extremes (e.g., 0.995 → 0.999), the marginal Brier improvement is mechanically tiny (~2.4 × 10⁻⁵).

---

## 8. Discussion (Section 8)

The paper closes with four practical claims worth quoting:

1. **Ensembling is not optional.** Single-run performance is noisier and worse than even simple averages of a handful of independent runs. Prior work that omitted variance quantification of LLM outputs may have validity problems.
2. **Generative verification is not automatically superior to averaging.** Naive supervisor designs perform poorly; only an agentic supervisor that can run *additional* search to resolve disagreements yields meaningful gains.
3. **Statistical correction is a polish step.** Post-hoc calibration only helps when initial judgments are on the correct side of 0.5. Upstream evidence and reasoning are the primary mechanisms for improvement.
4. **Agentic search outperforms non-agentic search**, and high-density search providers (Search-A in their anonymization) outperform agent-friendly low-density providers (Search-B).

Limitations the authors flag:

- The **temporal evaluation window is narrow** — pre-cutoff events may be memorized by the LLM (Sarkar & Vafa 2024); post-cutoff events have to wait for resolution before they can score forecasts. Foreknowledge bias is a related concern (Paleka et al. 2025).
- LLMs hallucinate (Huang et al. 2025) and reason inconsistently (Valmeekam et al. 2023; Vafa et al. 2024).
- The paper's scope is **unconditional binary events** ("will X happen by Y date?"). Other forecasting forms — k-class, point estimate, conditional — are amenable in principle but require additional work.

The closing line: "AI forecasters may soon achieve superhuman performance."

---

## 9. Newsletter material

The richest seams for future Insights issues, beyond what Issue 003 already covers:

1. **The "no search is worse than always saying 50%" finding (Section 5.1).** Single most striking number in the paper: 0.1002 with search vs 0.3609 without, on live markets. Strong teaching example for "what tools actually do" in agentic systems.

2. **The market-price masking effect (Section 5.2).** Why every prior LLM-forecasting paper concluded "search doesn't help" — they were giving the model market prices, which already summarize the searchable information. Methodology lesson: when you build evaluation harnesses, the "obvious" inputs can hide the contribution of components you actually care about.

3. **Best-of-k supervisor picks worst forecast 7.2% of the time (Section 7.2).** Counter-intuitive failure of "let the LLM pick the best of N candidates." Naive verification doesn't work; the supervisor needs to *do work* (run additional searches) rather than just judge.

4. **"Non-agentic search performs no better than no search at all."** Specific result that overturns earlier conclusions. ML4T Chapter 24 already pushes ReAct as the default; this paper provides the empirical case.

5. **Platt scaling = log-odds extremization with coefficient d (Appendix G.2).** A clean piece of methodological math the paper proves. Useful for a future calibration-focused issue.

6. **The bivariate simplex regression for ensemble decomposition (Section 5.3).** Methodologically interesting — instead of "do we beat the market," the authors ask "does this forecast carry information the market doesn't already encode?" Generalizable beyond forecasting.

7. **The two-tier supervisor confidence gate.** Only high-confidence updates override the mean; medium/low get discarded. This is a generally useful pattern for any agentic system that wants a "safety reversion" to a simpler aggregation when a smarter component isn't sure.

8. **The 1.65% foreknowledge-bias estimate (Section 5.2).** Worth a meta-issue on evaluation methodology for LLMs over time-series data — leakage is sneakier than train/test splits suggest.

9. **The MarketLiquid construction itself (Appendix F).** A reusable recipe for building benchmarks from public prediction markets — filtering, date-cutoff selection, the rewording prompt verbatim. Companion content to Chapter 24's evaluation/governance material.

10. **The framing of "diversifying information vs. better-than-market":** the paper's strongest *philosophical* contribution. AIA Forecaster doesn't claim to beat liquid-market consensus; it claims to produce information that improves the consensus when combined with it. This reframing — independent calibrated information as the product, not a market-beating signal — is widely applicable to applied-AI work that competes against established human/market baselines.

## 10. Open questions / things this summary cannot verify

- **Specific Brier numbers in Table 2** (the FB-7-21 headline + the FB-Market vs FB-8-14 breakdown) are rendered as image data in the parsed markdown. To quote them in any future issue, fetch them from the paper PDF directly.
- **Specific Brier numbers in Tables 4, 7, 9, 10, 11, 16** likewise.
- **Headline Brier on FB-7-21 specifically** — not extractable from text. The paper only states "indistinguishable from superforecasters" qualitatively in the prose.
- **Where the website's "+15%" comes from.** Not in the paper text. Possibly a calculation Stefan ran from Table 7's leave-one-out ensemble result on MarketLiquid.
