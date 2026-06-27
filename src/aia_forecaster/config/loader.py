"""Configuration loader for AIA Forecaster.

Supports:
- YAML configuration files
- Environment variable overrides for secrets
- Configuration profiles
- Validation via Pydantic
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from aia_forecaster.config.providers import expand_env_presets
from aia_forecaster.config.schema import AIAConfig

# Match ${VAR_NAME} for env-var interpolation in YAML strings.
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")

# Default configuration file locations
DEFAULT_CONFIG_PATHS = [
    Path("aia-config.yaml"),
    Path("aia-config.yml"),
    Path("config/aia-config.yaml"),
    Path(".aia/config.yaml"),
    Path.home() / ".aia" / "config.yaml",
]

# Default profiles directory
DEFAULT_PROFILES_DIR = Path("config/profiles")

# Environment variable prefix
ENV_PREFIX = "AIA_"

# Environment variable mappings for secrets
# Maps config path to environment variable name
SECRET_ENV_MAPPINGS = {
    "llm.openai.api_key": "OPENAI_API_KEY",
    "llm.anthropic.api_key": "ANTHROPIC_API_KEY",
    "search.tavily.api_key": "TAVILY_API_KEY",
    "search.brave.api_key": "BRAVE_API_KEY",
    "search.exa.api_key": "EXA_API_KEY",
    "search.linkup.api_key": "LINKUP_API_KEY",
    "markets.credentials.manifold_api_key": "MANIFOLD_API_KEY",
    "markets.credentials.metaculus_token": "METACULUS_TOKEN",
    "markets.credentials.kalshi_api_key_id": "KALSHI_API_KEY_ID",
    "markets.credentials.kalshi_private_key_path": "KALSHI_PRIVATE_KEY_PATH",
}


def find_config_file(config_path: Path | str | None = None) -> Path | None:
    """Find configuration file.

    Args:
        config_path: Explicit path to config file, or None to search defaults

    Returns:
        Path to config file, or None if not found
    """
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Search default locations
    for path in DEFAULT_CONFIG_PATHS:
        if path.exists():
            return path

    return None


def load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML file."""
    with path.open() as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge two dictionaries.

    Values from override take precedence.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def set_nested(data: dict[str, Any], path: str, value: Any) -> None:
    """Set a nested dictionary value by dot-separated path.

    Args:
        data: Dictionary to modify
        path: Dot-separated path (e.g., "llm.openai.api_key")
        value: Value to set
    """
    keys = path.split(".")
    current = data
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:
    """Get a nested dictionary value by dot-separated path."""
    keys = path.split(".")
    current = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def interpolate_env_vars(data: Any) -> Any:
    """Replace ${VAR} references with environment-variable values.

    Lets profiles point at alternate-provider keys (e.g. ``api_key:
    ${DEEPSEEK_API_KEY}``) without expanding ``SECRET_ENV_MAPPINGS`` for every
    OpenAI-compatible endpoint. Missing vars resolve to None so downstream
    Pydantic / provider code surfaces a clear "API key required" error rather
    than passing a literal ``${...}`` string to the HTTP client.
    """
    if isinstance(data, str):
        match = _ENV_VAR_PATTERN.fullmatch(data)
        if match is not None:
            return os.environ.get(match.group(1))
        # Partial substitution for strings that mix literals and refs.
        return _ENV_VAR_PATTERN.sub(
            lambda m: os.environ.get(m.group(1), ""),
            data,
        )
    if isinstance(data, dict):
        return {k: interpolate_env_vars(v) for k, v in data.items()}
    if isinstance(data, list):
        return [interpolate_env_vars(v) for v in data]
    return data


def load_secrets_from_env(config_data: dict[str, Any]) -> dict[str, Any]:
    """Load secrets from environment variables.

    Only sets values if the config value is None/empty and env var exists.
    """
    for config_path, env_var in SECRET_ENV_MAPPINGS.items():
        env_value = os.environ.get(env_var)
        if env_value:
            # Only set if not already configured
            current = get_nested(config_data, config_path)
            if current is None or current == "":
                set_nested(config_data, config_path, env_value)

    return config_data


def clean_none_values(data: dict[str, Any]) -> dict[str, Any]:
    """Remove None values from nested dict to let Pydantic use defaults.

    This handles YAML files where keys exist but have null/None values.
    """
    result = {}
    for key, value in data.items():
        if value is None:
            # Skip None values - Pydantic will use defaults
            continue
        elif isinstance(value, dict):
            # Recursively clean nested dicts
            cleaned = clean_none_values(value)
            if cleaned:  # Only include non-empty dicts
                result[key] = cleaned
        else:
            result[key] = value
    return result


def load_profile(
    profile_name: str,
    profiles_dir: Path | None = None,
) -> dict[str, Any]:
    """Load a configuration profile.

    Args:
        profile_name: Name of the profile (e.g., "production", "backtest")
        profiles_dir: Directory containing profile YAML files

    Returns:
        Profile configuration dictionary
    """
    profiles_dir = profiles_dir or DEFAULT_PROFILES_DIR

    # Try different extensions
    for ext in [".yaml", ".yml"]:
        profile_path = profiles_dir / f"{profile_name}{ext}"
        if profile_path.exists():
            return load_yaml(profile_path)

    raise FileNotFoundError(f"Profile not found: {profile_name} in {profiles_dir}")


def load_config(
    config_path: Path | str | None = None,
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> AIAConfig:
    """Load configuration from file with optional profile and overrides.

    Loading order (later overrides earlier):
    1. Base config file (if exists)
    2. Profile (if specified)
    3. ${VAR} interpolation (resolves explicit env-var references)
    4. Environment variables (secrets only, fills still-empty fields)
    5. Explicit overrides

    Args:
        config_path: Path to config file, or None for auto-discovery
        profile: Profile name to load and merge
        overrides: Dictionary of overrides to apply

    Returns:
        Validated AIAConfig instance

    Example:
        # Load from default location
        config = load_config()

        # Load specific file with profile
        config = load_config("config/production.yaml", profile="high-accuracy")

        # Load with overrides
        config = load_config(overrides={"agents": {"num_agents": 5}})
    """
    config_data: dict[str, Any] = {}

    # 1. Load base config file
    config_file = find_config_file(config_path)
    if config_file is not None:
        config_data = load_yaml(config_file)

    # 2. Check if config specifies a profile
    profile = profile or config_data.get("profile")

    # 3. Load and merge profile
    if profile is not None:
        try:
            profile_data = load_profile(profile)
            config_data = deep_merge(config_data, profile_data)
        except FileNotFoundError:
            # Profile not found - could be intentional (profile defined in main config)
            pass

    # 4. Resolve ${VAR} refs (profiles may point api_key at alternate env vars)
    config_data = interpolate_env_vars(config_data)

    # 5. Load secrets from environment (only fills fields still empty)
    config_data = load_secrets_from_env(config_data)

    # 5b. Unified LLM_PROVIDER/LLM_API_KEY/LLM_MODEL bridge (the same vars the
    # notebooks read). Applied only when no explicit --profile was chosen, so
    # `--profile deepseek` and friends are never overridden. No-op unless
    # LLM_PROVIDER is set, so default config resolution is unchanged.
    if profile is None:
        preset_overrides = expand_env_presets()
        if preset_overrides:
            config_data = deep_merge(config_data, preset_overrides)

    # 6. Apply explicit overrides
    if overrides:
        config_data = deep_merge(config_data, overrides)

    # 7. Clean None values to let Pydantic use defaults
    config_data = clean_none_values(config_data)

    # 8. Validate and return
    return AIAConfig(**config_data)


def create_default_config(output_path: Path | str = "aia-config.yaml") -> Path:
    """Create a default configuration file with documentation.

    Args:
        output_path: Where to write the config file

    Returns:
        Path to created file
    """
    output_path = Path(output_path)

    default_config = """\
# AIA Forecaster Configuration
# =============================
# See documentation for full configuration options.
# Secrets should be set via environment variables, not in this file.

# Optional: Load a named profile from config/profiles/
# profile: production

# LLM Configuration
llm:
  # Provider: openai, anthropic, ollama, mock
  provider: openai
  temperature: 0.7
  max_tokens: 1200
  cache_enabled: true

  # OpenAI settings (api_key via OPENAI_API_KEY env var)
  openai:
    model: gpt-4o-mini
    # api_key: (use OPENAI_API_KEY environment variable)

  # Anthropic settings (api_key via ANTHROPIC_API_KEY env var)
  anthropic:
    model: claude-3-5-sonnet-20241022

  # Ollama settings (for local LLM)
  ollama:
    base_url: http://localhost:11434
    model: llama3.2

# Search Configuration
search:
  provider: tavily
  max_results: 6
  cache_enabled: true
  # api_key: (use TAVILY_API_KEY environment variable)

  # Domain filtering (optional)
  # allowed_domains: []
  # blocked_domains: [reddit.com, twitter.com]

# Agent Configuration
agents:
  num_agents: 10
  max_steps: 6
  parallel_workers: 8

# Supervisor Configuration
supervisor:
  enabled: true
  max_queries: 3
  # Only override ensemble if confidence is "high" (paper recommendation)
  confidence_threshold: high

# Debate Configuration (experimental)
debate:
  enabled: false
  max_rounds: 3
  consensus_threshold: 0.05

# Aggregation Configuration
aggregation:
  # Method: mean, median, trimmed_mean, neyman, neyman_weighted
  method: mean
  # For Neyman: assumed correlation between agents (0=independent, 1=identical)
  neyman_correlation: 0.5

# Calibration Configuration
calibration:
  # Method: platt, logodds_extremize, none
  method: platt
  # Platt parameters (√3 per paper)
  platt_a: 1.732
  platt_d: 1.0
  # Use model-specific calibration (Claude: 1.5, GPT-4o: 1.8)
  use_model_specific: true

# Market Configuration
markets:
  filters:
    # Platforms to pull from: manifold, polymarket, metaculus, kalshi
    platforms:
      - manifold
    # Optional filters
    # min_volume: 100
    # min_traders: 10
    # categories: [politics, economics]
    # title_contains: ["election", "fed"]
    # title_excludes: ["personal"]

  # Limits
  pull_limit: 200
  forecast_limit: 20

# Backtesting (point-in-time evaluation)
backtest:
  enabled: false
  # cutoff_date: "2024-01-15"
  resolved_only: true

# Storage
storage:
  database_url: sqlite:///./var/aia.db
  output_dir: ./var/output

# Logging
logging:
  level: INFO
  format: console
  # file: ./var/aia.log

# Scheduler (for automated runs)
scheduler:
  enabled: false
  pull_interval_minutes: 30
  forecast_interval_minutes: 60
  track_interval_minutes: 120

# Include market price in agent prompts
# Paper shows 11% improvement but may introduce bias
include_market_price_in_prompt: false
"""

    output_path.write_text(default_config)
    return output_path


def create_profile(
    profile_name: str,
    profile_type: str = "custom",
    profiles_dir: Path | None = None,
) -> Path:
    """Create a configuration profile.

    Args:
        profile_name: Name for the profile
        profile_type: Type of profile (affects defaults)
        profiles_dir: Directory to create profile in

    Returns:
        Path to created profile file
    """
    profiles_dir = profiles_dir or DEFAULT_PROFILES_DIR
    profiles_dir.mkdir(parents=True, exist_ok=True)

    profile_path = profiles_dir / f"{profile_name}.yaml"

    if profile_type == "production":
        content = """\
# Production profile - optimized for accuracy
agents:
  num_agents: 10
  max_steps: 6

aggregation:
  method: neyman
  neyman_correlation: 0.3

calibration:
  method: platt
  use_model_specific: true

logging:
  level: INFO
  format: json
"""
    elif profile_type == "fast":
        content = """\
# Fast profile - optimized for speed/cost
agents:
  num_agents: 3
  max_steps: 4

supervisor:
  max_queries: 1

aggregation:
  method: mean

llm:
  max_tokens: 800
"""
    elif profile_type == "backtest":
        content = """\
# Backtest profile - for evaluation
backtest:
  enabled: true
  resolved_only: true

# Use caching aggressively
llm:
  cache_enabled: true

search:
  cache_enabled: true

# More conservative settings
supervisor:
  confidence_threshold: high
"""
    elif profile_type == "local":
        content = """\
# Local profile - use local LLM via Ollama
llm:
  provider: ollama
  temperature: 0.5
  ollama:
    base_url: http://localhost:11434
    model: llama3.2
    timeout: 180

# Fewer agents for local (slower inference)
agents:
  num_agents: 5
  max_steps: 4
  parallel_workers: 2

# Different calibration for local models
calibration:
  use_model_specific: false
  platt_a: 2.0
"""
    else:
        content = f"""\
# Custom profile: {profile_name}
# Add your configuration overrides here
"""

    profile_path.write_text(content)
    return profile_path
