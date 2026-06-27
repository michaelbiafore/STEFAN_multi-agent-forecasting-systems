"""Custom exceptions for AIA Forecaster.

Provides specific exception types for better error handling and debugging,
following production-ready patterns from forecasting-agent synthesis.
"""

from __future__ import annotations


class AIAForecasterError(Exception):
    """Base exception for all AIA Forecaster errors."""

    pass


# =============================================================================
# Search Exceptions
# =============================================================================


class SearchError(AIAForecasterError):
    """Base exception for search-related errors."""

    pass


class SearchAPIError(SearchError):
    """Error communicating with search API (Tavily, etc.)."""

    def __init__(self, provider: str, status_code: int | None = None, message: str = ""):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"{provider} API error (status={status_code}): {message}")


class SearchRateLimitError(SearchError):
    """Search API rate limit exceeded."""

    def __init__(self, provider: str, retry_after: int | None = None):
        self.provider = provider
        self.retry_after = retry_after
        msg = f"{provider} rate limit exceeded"
        if retry_after:
            msg += f" (retry after {retry_after}s)"
        super().__init__(msg)


class SearchTimeoutError(SearchError):
    """Search request timed out."""

    def __init__(self, provider: str, timeout_seconds: float):
        self.provider = provider
        self.timeout_seconds = timeout_seconds
        super().__init__(f"{provider} search timed out after {timeout_seconds}s")


# =============================================================================
# LLM Exceptions
# =============================================================================


class LLMError(AIAForecasterError):
    """Base exception for LLM-related errors."""

    pass


class LLMAPIError(LLMError):
    """Error communicating with LLM API."""

    def __init__(self, provider: str, status_code: int | None = None, message: str = ""):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"{provider} API error (status={status_code}): {message}")


class LLMRateLimitError(LLMError):
    """LLM API rate limit exceeded."""

    def __init__(self, provider: str, retry_after: int | None = None):
        self.provider = provider
        self.retry_after = retry_after
        msg = f"{provider} rate limit exceeded"
        if retry_after:
            msg += f" (retry after {retry_after}s)"
        super().__init__(msg)


class LLMContextLengthError(LLMError):
    """Input exceeds LLM context length."""

    def __init__(self, provider: str, max_tokens: int, actual_tokens: int):
        self.provider = provider
        self.max_tokens = max_tokens
        self.actual_tokens = actual_tokens
        super().__init__(
            f"{provider} context length exceeded: {actual_tokens} > {max_tokens} tokens"
        )


class LLMResponseParseError(LLMError):
    """Failed to parse LLM response (JSON, structured output, etc.)."""

    def __init__(self, expected_format: str, raw_response: str):
        self.expected_format = expected_format
        self.raw_response = raw_response[:500]  # Truncate for logging
        super().__init__(f"Failed to parse {expected_format} from LLM response")


# =============================================================================
# Agent Exceptions
# =============================================================================


class AgentError(AIAForecasterError):
    """Base exception for agent-related errors."""

    pass


class AgentTimeoutError(AgentError):
    """Agent exceeded maximum allowed time."""

    def __init__(self, agent_id: str, max_seconds: float):
        self.agent_id = agent_id
        self.max_seconds = max_seconds
        super().__init__(f"Agent {agent_id} timed out after {max_seconds}s")


class AgentMaxStepsError(AgentError):
    """Agent exceeded maximum allowed steps without producing forecast."""

    def __init__(self, agent_id: str, max_steps: int):
        self.agent_id = agent_id
        self.max_steps = max_steps
        super().__init__(f"Agent {agent_id} reached max steps ({max_steps}) without forecast")


class InvalidForecastError(AgentError):
    """Agent produced an invalid forecast value."""

    def __init__(self, agent_id: str, p_yes: float | None, reason: str):
        self.agent_id = agent_id
        self.p_yes = p_yes
        self.reason = reason
        super().__init__(f"Agent {agent_id} invalid forecast (p_yes={p_yes}): {reason}")


# =============================================================================
# Market Connector Exceptions
# =============================================================================


class ConnectorError(AIAForecasterError):
    """Base exception for market connector errors."""

    pass


class ConnectorAPIError(ConnectorError):
    """Error communicating with market platform API."""

    def __init__(self, platform: str, status_code: int | None = None, message: str = ""):
        self.platform = platform
        self.status_code = status_code
        super().__init__(f"{platform} API error (status={status_code}): {message}")


class ConnectorAuthError(ConnectorError):
    """Authentication failed for market platform."""

    def __init__(self, platform: str, reason: str = ""):
        self.platform = platform
        super().__init__(f"{platform} authentication failed: {reason}")


class MarketNotFoundError(ConnectorError):
    """Requested market does not exist."""

    def __init__(self, platform: str, market_id: str):
        self.platform = platform
        self.market_id = market_id
        super().__init__(f"Market not found: {platform}/{market_id}")


class MarketResolutionError(ConnectorError):
    """Error fetching market resolution."""

    def __init__(self, platform: str, market_id: str, reason: str):
        self.platform = platform
        self.market_id = market_id
        self.reason = reason
        super().__init__(f"Resolution error for {platform}/{market_id}: {reason}")


# =============================================================================
# Calibration Exceptions
# =============================================================================


class CalibrationError(AIAForecasterError):
    """Base exception for calibration-related errors."""

    pass


class InsufficientDataError(CalibrationError):
    """Not enough data for calibration optimization."""

    def __init__(self, required: int, actual: int):
        self.required = required
        self.actual = actual
        super().__init__(f"Insufficient data for calibration: {actual} < {required} required")


# =============================================================================
# Configuration Exceptions
# =============================================================================


class ConfigurationError(AIAForecasterError):
    """Invalid or missing configuration."""

    def __init__(self, setting: str, reason: str):
        self.setting = setting
        self.reason = reason
        super().__init__(f"Configuration error for '{setting}': {reason}")
