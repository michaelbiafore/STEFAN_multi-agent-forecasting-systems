"""Configuration module for AIA Forecaster."""

from __future__ import annotations

from aia_forecaster.config.loader import (
    create_default_config,
    create_profile,
    load_config,
)
from aia_forecaster.config.schema import (
    AggregationMethod,
    AIAConfig,
    CalibrationMethod,
    LLMProvider,
    MarketPlatform,
    SearchProvider,
)

__all__ = [
    "AIAConfig",
    "AggregationMethod",
    "CalibrationMethod",
    "LLMProvider",
    "MarketPlatform",
    "SearchProvider",
    "create_default_config",
    "create_profile",
    "load_config",
]
