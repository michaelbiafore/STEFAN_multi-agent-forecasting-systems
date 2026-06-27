"""Tests for Neyman extremization and enhanced calibration."""

from __future__ import annotations

import math

import pytest

from aia_forecaster.agent.calibration import (
    CalibrationResult,
    find_optimal_d,
    get_model_calibration_d,
    neyman_extremize,
    neyman_extremize_weighted,
    platt_scale,
)


class TestNeymanExtremize:
    """Tests for basic Neyman extremization."""

    def test_empty_probabilities_returns_default(self) -> None:
        """Empty input should return 0.5 with d=1.0."""
        p, d = neyman_extremize([])
        assert p == 0.5
        assert d == 1.0

    def test_single_probability_unchanged(self) -> None:
        """Single probability should be close to original (d~1 for n=1)."""
        p, d = neyman_extremize([0.6])
        assert abs(p - 0.6) < 0.01  # Small change due to d=1

    def test_independent_agents_extremize(self) -> None:
        """Independent agents (correlation=0) should strongly extremize."""
        probs = [0.6, 0.65, 0.7]
        p, d = neyman_extremize(probs, correlation=0.0)

        # Mean is 0.65
        mean_p = sum(probs) / len(probs)
        assert abs(mean_p - 0.65) < 0.001

        # With 3 independent agents, d = sqrt(3) ≈ 1.732
        expected_d = math.sqrt(3)
        assert abs(d - expected_d) < 0.01

        # Result should be extremized away from 0.5
        assert p > mean_p
        # Expected: (0.65 - 0.5) * 1.732 + 0.5 ≈ 0.760
        assert abs(p - 0.76) < 0.02

    def test_correlated_agents_less_extremize(self) -> None:
        """Correlated agents should extremize less."""
        probs = [0.6, 0.65, 0.7]

        p_indep, d_indep = neyman_extremize(probs, correlation=0.0)
        p_corr, d_corr = neyman_extremize(probs, correlation=0.5)
        p_high_corr, d_high_corr = neyman_extremize(probs, correlation=0.9)

        # Higher correlation = lower d = less extremization
        assert d_indep > d_corr > d_high_corr
        # More extremization means further from mean
        mean_p = sum(probs) / len(probs)
        assert abs(p_indep - mean_p) > abs(p_corr - mean_p) > abs(p_high_corr - mean_p)

    def test_below_base_extremizes_down(self) -> None:
        """Probabilities below 0.5 should extremize downward."""
        probs = [0.3, 0.35, 0.4]
        p, _ = neyman_extremize(probs, correlation=0.0)

        mean_p = sum(probs) / len(probs)  # 0.35
        assert p < mean_p
        assert p < 0.35

    def test_at_base_no_change(self) -> None:
        """Probabilities averaging to 0.5 should stay at 0.5."""
        probs = [0.4, 0.5, 0.6]
        p, _ = neyman_extremize(probs, correlation=0.0)
        assert abs(p - 0.5) < 0.01

    def test_custom_d_overrides_calculation(self) -> None:
        """Providing explicit d should override correlation-based calculation."""
        probs = [0.6, 0.65, 0.7]
        p, d = neyman_extremize(probs, d=2.0)
        assert d == 2.0

    def test_result_clamped_to_valid_range(self) -> None:
        """Extreme results should be clamped to (0.01, 0.99)."""
        # Very high agreement above 0.5
        probs = [0.95, 0.96, 0.97, 0.98, 0.99]
        p, _ = neyman_extremize(probs, correlation=0.0)
        assert p <= 0.99
        assert p >= 0.01

        # Very high agreement below 0.5
        probs = [0.01, 0.02, 0.03, 0.04, 0.05]
        p, _ = neyman_extremize(probs, correlation=0.0)
        assert p >= 0.01
        assert p <= 0.99


class TestNeymanExtremizeWeighted:
    """Tests for confidence-weighted Neyman extremization."""

    def test_equal_weights_same_as_unweighted(self) -> None:
        """Equal weights should give same result as unweighted."""
        probs = [0.6, 0.65, 0.7]
        weights = [1.0, 1.0, 1.0]

        p_unweighted, d_unweighted = neyman_extremize(probs, correlation=0.5)
        p_weighted, d_weighted, _ = neyman_extremize_weighted(probs, weights, correlation=0.5)

        assert abs(p_unweighted - p_weighted) < 0.01
        assert abs(d_unweighted - d_weighted) < 0.1

    def test_high_weight_dominates(self) -> None:
        """Higher weighted forecast should dominate result."""
        probs = [0.9, 0.3, 0.3]  # One high, two low
        weights = [1.0, 0.1, 0.1]  # High weight on the 0.9

        p, _, _ = neyman_extremize_weighted(probs, weights, correlation=0.5)

        # Result should be closer to 0.9 than simple mean (0.5)
        assert p > 0.6

    def test_zero_weights_handled(self) -> None:
        """Zero total weight should use equal weights."""
        probs = [0.6, 0.7, 0.8]
        weights = [0.0, 0.0, 0.0]

        p, d, eff_n = neyman_extremize_weighted(probs, weights, correlation=0.5)
        assert 0.01 <= p <= 0.99

    def test_effective_n_from_herfindahl(self) -> None:
        """Effective n should be calculated from Herfindahl index."""
        probs = [0.6, 0.6, 0.6]

        # Equal weights: HI = 3 * (1/3)^2 = 1/3, eff_n = 3
        _, _, eff_n_equal = neyman_extremize_weighted(probs, [1.0, 1.0, 1.0], correlation=0.0)

        # Concentrated weight: HI = 1^2 = 1, eff_n = 1
        _, _, eff_n_conc = neyman_extremize_weighted(probs, [1.0, 0.0, 0.0], correlation=0.0)

        assert eff_n_equal > eff_n_conc

    def test_mismatched_lengths_raises(self) -> None:
        """Mismatched probability and weight lengths should raise."""
        with pytest.raises(ValueError):
            neyman_extremize_weighted([0.5, 0.6], [1.0, 1.0, 1.0])


class TestModelCalibration:
    """Tests for model-specific calibration parameters."""

    def test_known_model_returns_specific_d(self) -> None:
        """Known models should return specific d values."""
        assert get_model_calibration_d("claude-3-5-sonnet") == 1.5
        assert get_model_calibration_d("gpt-4o") == 1.8

    def test_unknown_model_returns_default(self) -> None:
        """Unknown models should return default √3."""
        default_d = math.sqrt(3)
        assert abs(get_model_calibration_d("unknown-model") - default_d) < 0.001


class TestFindOptimalD:
    """Tests for optimal d grid search."""

    def test_perfect_calibration_returns_d_near_1(self) -> None:
        """Already calibrated forecasts should prefer d near 1."""
        # Forecasts that match outcomes well
        forecasts = [0.2, 0.8, 0.3, 0.7, 0.5]
        outcomes = [0, 1, 0, 1, 1]

        result = find_optimal_d(forecasts, outcomes)
        # Should be close to 1 if forecasts are well-calibrated
        assert isinstance(result, CalibrationResult)
        assert 0.5 <= result.optimal_d <= 3.0

    def test_underconfident_prefers_higher_d(self) -> None:
        """Underconfident forecasts should prefer higher d."""
        # Forecasts that are always close to 0.5 but outcomes are extreme
        forecasts = [0.55, 0.55, 0.55, 0.45, 0.45]
        outcomes = [1, 1, 1, 0, 0]

        result = find_optimal_d(forecasts, outcomes)
        # Should prefer higher d to extremize
        assert result.optimal_d > 1.0

    def test_improvement_percentage_calculated(self) -> None:
        """Improvement percentage should be calculated correctly."""
        forecasts = [0.6, 0.7, 0.3, 0.4]
        outcomes = [1, 1, 0, 0]

        result = find_optimal_d(forecasts, outcomes)
        assert result.improvement_pct >= 0  # Could be 0 if already optimal


class TestPlattScaleIntegration:
    """Integration tests for Platt scaling with new parameters."""

    def test_platt_scale_symmetric(self) -> None:
        """Platt scale should be symmetric around 0.5."""
        a = math.sqrt(3)
        for p in [0.1, 0.2, 0.3, 0.4]:
            p_low = platt_scale(p, a=a, d=1.0)
            p_high = platt_scale(1.0 - p, a=a, d=1.0)
            assert abs(p_low + p_high - 1.0) < 1e-9

    def test_platt_scale_preserves_0_5(self) -> None:
        """Platt scale should preserve 0.5."""
        p = platt_scale(0.5, a=2.0, d=1.0)
        assert abs(p - 0.5) < 1e-9

    def test_platt_scale_d_shifts_odds(self) -> None:
        """Parameter d should shift odds ratio."""
        # d > 1 should shift probability up
        p_d1 = platt_scale(0.6, a=1.0, d=1.0)
        p_d2 = platt_scale(0.6, a=1.0, d=2.0)
        assert p_d2 > p_d1
