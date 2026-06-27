"""REST API for AIA Forecaster.

Provides endpoints for the website to fetch forecasts, markets, and evaluations.
"""

from aia_forecaster.api.app import create_app

__all__ = ["create_app"]
