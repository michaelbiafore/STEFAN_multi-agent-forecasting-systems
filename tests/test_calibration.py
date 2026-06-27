from __future__ import annotations

from aia_forecaster.agent.calibration import platt_scale


def test_platt_scale_symmetry() -> None:
    a = 1.7320508075688772
    p = 0.3
    p1 = platt_scale(p, a=a, d=1.0)
    p2 = 1.0 - platt_scale(1.0 - p, a=a, d=1.0)
    assert abs(p1 - p2) < 1e-9


def test_platt_scale_extremizes() -> None:
    a = 2.0
    assert platt_scale(0.6, a=a, d=1.0) > 0.6
    assert platt_scale(0.4, a=a, d=1.0) < 0.4
