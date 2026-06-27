"""Configuration schema for AIA Forecaster.

Supports YAML configuration files with environment variable overrides for secrets.
"""

from __future__ import annotations

import math
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator


class LLMProvider(StrEnum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"  # Local LLM support
    MOCK = "mock"  # For testing


class SearchProvider(StrEnum):
    """Supported search providers."""

    TAVILY = "tavily"
    BRAVE = "brave"
    EXA = "exa"
    LINKUP = "linkup"
    NONE = "none"


class AggregationMethod(StrEnum):
    """Probability aggregation methods."""

    MEAN = "mean"
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"
    NEYMAN = "neyman"
    NEYMAN_WEIGHTED = "neyman_weighted"


class CalibrationMethod(StrEnum):
    """Probability calibration methods."""

    PLATT = "platt"
    LOGODDS = "logodds_extremize"
    NONE = "none"


class MarketPlatform(StrEnum):
    """Supported prediction market platforms."""

    MANIFOLD = "manifold"
    POLYMARKET = "polymarket"
    METACULUS = "metaculus"
    KALSHI = "kalshi"


# =============================================================================
# LLM Configuration
# =============================================================================


class OpenAIConfig(BaseModel):
    """OpenAI-specific configuration."""

    api_key: SecretStr | None = Field(default=None, description="OpenAI API key (use env: OPENAI_API_KEY)")
    base_url: str = Field(default="https://api.openai.com/v1", description="API base URL")
    model: str = Field(default="gpt-4o-mini", description="Model to use")
    organization: str | None = Field(default=None, description="OpenAI organization ID")


class AnthropicConfig(BaseModel):
    """Anthropic-specific configuration."""

    api_key: SecretStr | None = Field(default=None, description="Anthropic API key (use env: ANTHROPIC_API_KEY)")
    model: str = Field(default="claude-3-5-sonnet-20241022", description="Model to use")


class OllamaConfig(BaseModel):
    """Ollama (local LLM) configuration."""

    base_url: str = Field(default="http://localhost:11434", description="Ollama server URL")
    model: str = Field(default="llama3.2", description="Model to use")
    timeout: int = Field(default=120, description="Request timeout in seconds")
    think: bool | None = Field(
        default=None,
        description=(
            "Override thinking-mode for models that default to chain-of-thought "
            "(e.g. qwen3). None = let Ollama decide; False = disable thinking; "
            "True = force on. Disabling can cut wall-clock by 5-10x."
        ),
    )


class LLMConfig(BaseModel):
    """LLM provider configuration."""

    provider: LLMProvider = Field(default=LLMProvider.OPENAI, description="LLM provider to use")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=1200, ge=100, le=16000, description="Maximum tokens per response")
    seed: int | None = Field(default=None, description="Random seed for reproducibility")
    cache_enabled: bool = Field(default=True, description="Enable response caching")
    cache_dir: str = Field(default="./var/llm_cache", description="Cache directory")

    # Provider-specific configs
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    anthropic: AnthropicConfig = Field(default_factory=AnthropicConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)


# =============================================================================
# Search Configuration
# =============================================================================


class TavilyConfig(BaseModel):
    """Tavily search configuration."""

    api_key: SecretStr | None = Field(default=None, description="Tavily API key (use env: TAVILY_API_KEY)")
    search_depth: Literal["basic", "advanced"] = Field(default="basic", description="Search depth")


class BraveConfig(BaseModel):
    """Brave Search API configuration (SEARCH-B / snippet engine)."""

    api_key: SecretStr | None = Field(default=None, description="Brave API key (use env: BRAVE_API_KEY)")
    endpoint: str = Field(
        default="https://api.search.brave.com/res/v1/web/search",
        description="Brave Search REST endpoint",
    )
    safesearch: Literal["off", "moderate", "strict"] = Field(default="moderate")


class ExaConfig(BaseModel):
    """Exa search configuration (neural / semantic search).

    Single-call /search with embedded contents.highlights — token-efficient
    excerpts targeted at the query, ~4K chars per result. Mirrors the
    "Compact" content selection in the Exa setup guide.
    """

    api_key: SecretStr | None = Field(default=None, description="Exa API key (use env: EXA_API_KEY)")
    endpoint: str = Field(default="https://api.exa.ai/search", description="Exa search endpoint")
    search_type: Literal["auto", "fast", "instant", "deep-lite", "deep", "deep-reasoning"] = Field(
        default="auto"
    )
    use_highlights: bool = Field(
        default=True,
        description="Use highlights for token-efficient SEARCH-A-style excerpts",
    )
    highlights_max_characters: int = Field(
        default=4000,
        ge=200,
        le=20000,
        description="Total character budget across all highlights per result",
    )
    text_max_characters: int = Field(
        default=20000,
        ge=200,
        le=50000,
        description="Cap when fetching full text (use_highlights=False)",
    )


class LinkupConfig(BaseModel):
    """Linkup search configuration (SEARCH-A / answer engine)."""

    api_key: SecretStr | None = Field(default=None, description="Linkup API key (use env: LINKUP_API_KEY)")
    endpoint: str = Field(default="https://api.linkup.so/v1/search", description="Linkup endpoint")
    depth: Literal["standard", "deep"] = Field(default="standard")
    output_type: Literal["sourcedAnswer", "searchResults"] = Field(
        default="sourcedAnswer",
        description="sourcedAnswer = SEARCH-A synthesized answer with citations; searchResults = raw list",
    )


class SearchConfig(BaseModel):
    """Search provider configuration."""

    provider: SearchProvider = Field(default=SearchProvider.TAVILY, description="Search provider")
    max_results: int = Field(default=6, ge=1, le=20, description="Max results per search")
    cache_enabled: bool = Field(default=True, description="Enable search result caching")
    cache_dir: str = Field(default="./var/search_cache", description="Cache directory")

    # Domain filtering
    allowed_domains: list[str] = Field(default_factory=list, description="Only search these domains")
    blocked_domains: list[str] = Field(default_factory=list, description="Never search these domains")

    # Provider-specific
    tavily: TavilyConfig = Field(default_factory=TavilyConfig)
    brave: BraveConfig = Field(default_factory=BraveConfig)
    exa: ExaConfig = Field(default_factory=ExaConfig)
    linkup: LinkupConfig = Field(default_factory=LinkupConfig)


# =============================================================================
# Agent Configuration
# =============================================================================


class AgentConfig(BaseModel):
    """Research agent configuration."""

    num_agents: int = Field(default=10, ge=1, le=20, description="Number of research agents")
    max_steps: int = Field(default=6, ge=1, le=20, description="Max steps per agent")
    parallel_workers: int = Field(default=8, ge=1, le=16, description="Max parallel agent workers")


class SupervisorConfig(BaseModel):
    """Supervisor agent configuration."""

    enabled: bool = Field(default=True, description="Enable supervisor reconciliation")
    max_queries: int = Field(default=3, ge=0, le=10, description="Max clarifying searches")
    confidence_threshold: Literal["high", "medium", "low"] = Field(
        default="high",
        description="Min confidence to override ensemble (paper recommends 'high')",
    )


class DebateConfig(BaseModel):
    """Debate mechanism configuration."""

    enabled: bool = Field(default=False, description="Enable Bull/Bear debate")
    max_rounds: int = Field(default=3, ge=1, le=10, description="Max debate rounds")
    consensus_threshold: float = Field(
        default=0.05,
        ge=0.01,
        le=0.2,
        description="Probability difference for consensus",
    )


# =============================================================================
# Aggregation & Calibration
# =============================================================================


class AggregationConfig(BaseModel):
    """Probability aggregation configuration."""

    method: AggregationMethod = Field(default=AggregationMethod.MEAN, description="Aggregation method")
    neyman_correlation: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Assumed agent correlation for Neyman (0=independent, 1=identical)",
    )


class CalibrationConfig(BaseModel):
    """Probability calibration configuration."""

    method: CalibrationMethod = Field(default=CalibrationMethod.PLATT, description="Calibration method")
    platt_a: float = Field(
        default=math.sqrt(3),
        ge=0.5,
        le=5.0,
        description="Platt scaling parameter a (√3 per paper)",
    )
    platt_d: float = Field(default=1.0, ge=0.1, le=5.0, description="Platt scaling parameter d")
    use_model_specific: bool = Field(
        default=True,
        description="Use model-specific calibration parameters",
    )


# =============================================================================
# Market Configuration
# =============================================================================


class MarketFilterConfig(BaseModel):
    """Market filtering configuration."""

    platforms: list[MarketPlatform] = Field(
        default_factory=lambda: [MarketPlatform.MANIFOLD],
        description="Platforms to pull markets from",
    )
    min_volume: float | None = Field(default=None, description="Minimum trading volume")
    min_traders: int | None = Field(default=None, description="Minimum number of traders")
    categories: list[str] = Field(default_factory=list, description="Filter to these categories")
    exclude_categories: list[str] = Field(default_factory=list, description="Exclude these categories")
    title_contains: list[str] = Field(default_factory=list, description="Title must contain one of these")
    title_excludes: list[str] = Field(default_factory=list, description="Title must not contain these")


class MarketCredentials(BaseModel):
    """Market platform credentials."""

    # Manifold (public API, no auth needed for read)
    manifold_api_key: SecretStr | None = Field(default=None, description="Manifold API key (optional)")

    # Polymarket (public read API)
    # No credentials needed for read-only

    # Metaculus
    metaculus_token: SecretStr | None = Field(default=None, description="Metaculus API token")

    # Kalshi (requires RSA key)
    kalshi_api_key_id: SecretStr | None = Field(default=None, description="Kalshi API key ID")
    kalshi_private_key_path: str | None = Field(default=None, description="Path to Kalshi private key")


class MarketConfig(BaseModel):
    """Market configuration."""

    filters: MarketFilterConfig = Field(default_factory=MarketFilterConfig)
    credentials: MarketCredentials = Field(default_factory=MarketCredentials)
    pull_limit: int = Field(default=200, ge=1, le=1000, description="Max markets to pull per platform")
    forecast_limit: int = Field(default=20, ge=1, le=100, description="Max markets to forecast per run")


# =============================================================================
# Backtest Configuration
# =============================================================================


class BacktestConfig(BaseModel):
    """Backtesting configuration."""

    enabled: bool = Field(default=False, description="Enable backtesting mode")
    cutoff_date: date | None = Field(default=None, description="Point-in-time cutoff (YYYY-MM-DD)")
    resolved_only: bool = Field(default=True, description="Only backtest on resolved markets")


# =============================================================================
# Storage & Output
# =============================================================================


class StorageConfig(BaseModel):
    """Storage configuration."""

    database_url: str = Field(default="sqlite:///./var/aia.db", description="Database connection URL")
    output_dir: str = Field(default="./var/output", description="Output directory for reports")


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO", description="Log level")
    format: Literal["json", "console"] = Field(default="console", description="Log format")
    file: str | None = Field(default=None, description="Log file path (optional)")


# =============================================================================
# Scheduler Configuration
# =============================================================================


class SchedulerConfig(BaseModel):
    """Scheduler configuration for automated runs."""

    enabled: bool = Field(default=False, description="Enable scheduled runs")
    pull_interval_minutes: int = Field(default=30, ge=5, description="Market pull interval")
    forecast_interval_minutes: int = Field(default=60, ge=10, description="Forecast interval")
    track_interval_minutes: int = Field(default=120, ge=30, description="Resolution tracking interval")


# =============================================================================
# Root Configuration
# =============================================================================


class AIAConfig(BaseModel):
    """Root configuration for AIA Forecaster.

    Can be loaded from YAML file with environment variable overrides.

    Example YAML:
    ```yaml
    profile: production

    llm:
      provider: anthropic
      temperature: 0.5
      anthropic:
        model: claude-3-5-sonnet-20241022

    agents:
      num_agents: 10
      max_steps: 6

    aggregation:
      method: neyman
      neyman_correlation: 0.3

    markets:
      filters:
        platforms: [manifold, polymarket]
        min_traders: 10
    ```
    """

    # Profile name (for loading from profiles/)
    profile: str | None = Field(default=None, description="Configuration profile name")

    # Core components
    llm: LLMConfig = Field(default_factory=LLMConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    agents: AgentConfig = Field(default_factory=AgentConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    debate: DebateConfig = Field(default_factory=DebateConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)

    # Markets
    markets: MarketConfig = Field(default_factory=MarketConfig)

    # Backtesting
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)

    # Infrastructure
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)

    # Feature flags
    include_market_price_in_prompt: bool = Field(
        default=False,
        description="Include current market price in agent prompts",
    )
    rewrite_question: bool = Field(
        default=True,
        description="Run an LLM preprocessor that rewrites templatized market titles into explicit yes/no questions (paper Appendix F).",
    )

    @field_validator("profile")
    @classmethod
    def validate_profile(cls, v: str | None) -> str | None:
        if v is not None:
            # Profile names should be alphanumeric with hyphens/underscores
            import re

            if not re.match(r"^[a-zA-Z0-9_-]+$", v):
                raise ValueError(f"Invalid profile name: {v}")
        return v

    def get_active_llm_config(self) -> OpenAIConfig | AnthropicConfig | OllamaConfig:
        """Get the active LLM provider configuration."""
        if self.llm.provider == LLMProvider.OPENAI:
            return self.llm.openai
        elif self.llm.provider == LLMProvider.ANTHROPIC:
            return self.llm.anthropic
        elif self.llm.provider == LLMProvider.OLLAMA:
            return self.llm.ollama
        raise ValueError(f"Unknown LLM provider: {self.llm.provider}")
