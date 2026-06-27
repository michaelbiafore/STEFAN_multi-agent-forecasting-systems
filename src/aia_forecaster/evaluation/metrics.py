from __future__ import annotations

import math

from aia_forecaster.agent.calibration import clamp_prob


def brier_score(p: float, y: int) -> float:
    return float((p - float(y)) ** 2)


def log_score(p: float, y: int, eps: float = 1e-12) -> float:
    p = clamp_prob(p, eps=eps)
    if y == 1:
        return float(-math.log(p))
    return float(-math.log(1.0 - p))


def sharpness(p: float) -> float:
    """
    A simple sharpness proxy independent of outcomes.
    Higher means more extreme away from 0.5.
    """
    return float(abs(p - 0.5))


def expected_calibration_error(ps: list[float], ys: list[int], n_bins: int = 10) -> float:
    if not ps:
        return 0.0
    bins = [(i / n_bins, (i + 1) / n_bins) for i in range(n_bins)]
    total = len(ps)
    ece = 0.0
    for lo, hi in bins:
        idx = [i for i, p in enumerate(ps) if (p >= lo and (p < hi or (hi == 1.0 and p <= 1.0)))]
        if not idx:
            continue
        avg_p = sum(ps[i] for i in idx) / len(idx)
        avg_y = sum(ys[i] for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(avg_p - avg_y)
    return float(ece)
