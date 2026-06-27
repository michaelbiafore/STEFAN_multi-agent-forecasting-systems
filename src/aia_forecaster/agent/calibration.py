from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def clamp_prob(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def platt_scale(p: float, a: float, d: float = 1.0) -> float:
    """
    Platt scaling / extremization as described in the report appendix:
    p' = (d * p^a) / (d * p^a + (1 - p)^a)

    a > 1 extremizes away from 0.5. d shifts odds (default 1).
    """
    p = clamp_prob(p)
    num = d * (p**a)
    den = num + ((1.0 - p) ** a)
    return float(num / den)


def logodds_extremize(p: float, a: float) -> float:
    """
    Alternative calibration in log-odds space:
    sigmoid(a * logit(p)).
    """
    p = clamp_prob(p)
    logit = math.log(p / (1.0 - p))
    out = 1.0 / (1.0 + math.exp(-a * logit))
    return float(out)


# =============================================================================
# Neyman Extremization (from forecasting-agent synthesis)
# =============================================================================

# Default calibration strength per model (from AIA paper recommendations)
MODEL_CALIBRATION_D: dict[str, float] = {
    "claude-3-5-sonnet": 1.5,
    "claude-3-5-sonnet-20241022": 1.5,
    "claude-3-5-haiku": 1.6,
    "claude-3-opus": 1.4,
    "gpt-4o": 1.8,
    "gpt-4o-2024-08-06": 1.8,
    "gpt-4o-mini": 1.9,
    "gpt-4-turbo": 1.7,
    "gpt-4.1-mini": 1.8,  # Assume similar to gpt-4o-mini
}

DEFAULT_D = math.sqrt(3)  # ≈ 1.732 (AIA paper recommendation)


def get_model_calibration_d(model: str) -> float:
    """Get recommended calibration d value for a specific model.

    Returns model-specific value if known, otherwise default √3.
    """
    # Try exact match first
    if model in MODEL_CALIBRATION_D:
        return MODEL_CALIBRATION_D[model]

    # Try prefix match for versioned models
    for known_model, d_value in MODEL_CALIBRATION_D.items():
        if model.startswith(known_model.split("-")[0]):
            return d_value

    return DEFAULT_D


def neyman_extremize(
    probabilities: Sequence[float],
    base: float = 0.5,
    d: float | None = None,
    correlation: float = 0.5,
) -> tuple[float, float]:
    """Neyman extremization for aggregating multiple forecasts.

    This accounts for correlation between forecasters and pushes the
    aggregate probability away from the base when forecasters agree.

    Formula: p_extreme = (p_mean - base) * d + base

    Where d is calculated from effective sample size:
    d = sqrt(n / (1 + (n-1) * correlation))

    Args:
        probabilities: List of probability forecasts
        base: Reference point (typically 0.5)
        d: Extremization factor. If None, calculated from n and correlation
        correlation: Assumed correlation between forecasters (0=independent, 1=identical)

    Returns:
        Tuple of (extremized_probability, d_value_used)

    Example:
        >>> probs = [0.6, 0.65, 0.7]
        >>> p, d = neyman_extremize(probs, correlation=0.0)  # Independent
        >>> p  # Should be > mean(0.65) since agents agree above 0.5
        0.760...
    """
    if not probabilities:
        return 0.5, 1.0

    n = len(probabilities)
    p_mean = sum(probabilities) / n

    if d is None:
        # Calculate effective sample size accounting for correlation
        # With correlation=0 (independent), effective_n = n
        # With correlation=1 (identical), effective_n = 1
        effective_n = n / (1 + (n - 1) * correlation)
        d = math.sqrt(effective_n)
        # Clamp d to reasonable range
        d = max(1.0, min(3.0, d))

    # Apply extremization
    p_extreme = (p_mean - base) * d + base

    # Clamp to valid probability range
    p_extreme = max(0.01, min(0.99, p_extreme))

    return float(p_extreme), float(d)


def neyman_extremize_weighted(
    probabilities: Sequence[float],
    weights: Sequence[float],
    base: float = 0.5,
    d: float | None = None,
    correlation: float = 0.5,
) -> tuple[float, float, float]:
    """Weighted Neyman extremization using confidence weights.

    Uses the Herfindahl index to calculate effective sample size
    when forecasters have different weights/confidence levels.

    Args:
        probabilities: List of probability forecasts
        weights: List of weights (e.g., confidence values)
        base: Reference point (typically 0.5)
        d: Extremization factor. If None, calculated from effective n
        correlation: Assumed correlation between forecasters

    Returns:
        Tuple of (extremized_probability, d_value_used, effective_n)

    Example:
        >>> probs = [0.6, 0.7, 0.4]
        >>> weights = [0.9, 0.5, 0.3]  # High confidence in first
        >>> p, d, eff_n = neyman_extremize_weighted(probs, weights)
    """
    if not probabilities or not weights:
        return 0.5, 1.0, 1.0

    if len(probabilities) != len(weights):
        raise ValueError("probabilities and weights must have same length")

    # Normalize weights
    total_weight = sum(weights)
    if total_weight == 0:
        norm_weights = [1.0 / len(weights)] * len(weights)
    else:
        norm_weights = [w / total_weight for w in weights]

    # Calculate weighted mean
    p_mean = sum(p * w for p, w in zip(probabilities, norm_weights, strict=False))

    if d is None:
        # Calculate effective n using Herfindahl index
        # HI = sum(w^2), effective_n = 1 / HI
        herfindahl = sum(w**2 for w in norm_weights)
        effective_n = 1.0 / herfindahl if herfindahl > 0 else 1.0

        # Account for correlation
        effective_n = effective_n / (1 + (effective_n - 1) * correlation)
        d = math.sqrt(effective_n)
        d = max(1.0, min(3.0, d))
    else:
        effective_n = d**2  # Backwards calculate

    # Apply extremization
    p_extreme = (p_mean - base) * d + base
    p_extreme = max(0.01, min(0.99, p_extreme))

    return float(p_extreme), float(d), float(effective_n)


@dataclass
class CalibrationResult:
    """Result of calibration parameter optimization."""

    optimal_d: float
    brier_before: float
    brier_after: float
    improvement_pct: float


def find_optimal_d(
    forecasts: Sequence[float],
    outcomes: Sequence[int | bool],
    d_range: tuple[float, float] = (0.5, 3.0),
    n_steps: int = 50,
) -> CalibrationResult:
    """Find optimal calibration d via grid search on historical data.

    Use this to tune calibration parameters when you have resolved forecasts.

    Args:
        forecasts: Historical probability forecasts
        outcomes: Actual outcomes (1/True = YES, 0/False = NO)
        d_range: Range of d values to search
        n_steps: Number of steps in grid search

    Returns:
        CalibrationResult with optimal d and improvement metrics
    """
    if len(forecasts) != len(outcomes):
        raise ValueError("forecasts and outcomes must have same length")

    def brier_score(p: float, y: int) -> float:
        return (p - y) ** 2

    # Baseline Brier (d=1.0, no calibration effect)
    baseline_preds = [logodds_extremize(p, 1.0) for p in forecasts]
    brier_before = (
        sum(brier_score(p, int(o)) for p, o in zip(baseline_preds, outcomes, strict=False))
        / len(forecasts)
    )

    # Grid search
    best_d = 1.0
    best_brier = brier_before

    step_size = (d_range[1] - d_range[0]) / n_steps
    for i in range(n_steps + 1):
        d = d_range[0] + i * step_size
        calibrated = [logodds_extremize(p, d) for p in forecasts]
        brier = (
            sum(brier_score(p, int(o)) for p, o in zip(calibrated, outcomes, strict=False))
            / len(forecasts)
        )

        if brier < best_brier:
            best_brier = brier
            best_d = d

    improvement = (brier_before - best_brier) / brier_before * 100 if brier_before > 0 else 0

    return CalibrationResult(
        optimal_d=best_d,
        brier_before=brier_before,
        brier_after=best_brier,
        improvement_pct=improvement,
    )
