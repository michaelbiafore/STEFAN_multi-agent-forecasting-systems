from __future__ import annotations

from aia_forecaster.evaluation.metrics import (
    brier_score,
    expected_calibration_error,
    log_score,
    sharpness,
)


def test_brier() -> None:
    assert brier_score(1.0, 1) == 0.0
    assert brier_score(0.0, 1) == 1.0


def test_log_score() -> None:
    assert log_score(0.9, 1) < log_score(0.6, 1)


def test_ece_basic() -> None:
    ps = [0.1, 0.9]
    ys = [0, 1]
    ece = expected_calibration_error(ps, ys, n_bins=2)
    assert ece >= 0.0


def test_sharpness() -> None:
    assert sharpness(0.9) > sharpness(0.6)
