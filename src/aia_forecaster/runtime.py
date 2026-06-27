from __future__ import annotations

from pathlib import Path
from typing import Any

from aia_forecaster.agent import AIAForecaster
from aia_forecaster.agent.debate_agent import DebateAgent
from aia_forecaster.agent.forecaster import AIAForecasterConfig
from aia_forecaster.agent.llm.anthropic_provider import AnthropicChatClient
from aia_forecaster.agent.llm.cache import FileLLMCache
from aia_forecaster.agent.llm.mock_provider import MockLLMClient
from aia_forecaster.agent.llm.ollama_provider import OllamaChatClient
from aia_forecaster.agent.llm.openai_provider import OpenAIChatClient
from aia_forecaster.agent.research_agent import ResearchAgent
from aia_forecaster.agent.search.brave import BraveSearchClient
from aia_forecaster.agent.search.exa import ExaSearchClient
from aia_forecaster.agent.search.linkup import LinkupSearchClient
from aia_forecaster.agent.search.tavily import TavilySearchClient
from aia_forecaster.agent.supervisor_agent import SupervisorAgent
from aia_forecaster.config.schema import AIAConfig, LLMProvider, SearchProvider
from aia_forecaster.storage import Database


def init_db(config: AIAConfig) -> Database:
    """Initialize and migrate the configured database."""
    db = Database(config.storage.database_url)
    db.create_all()
    return db


def build_llm(config: AIAConfig) -> Any:
    """Build the configured LLM client."""
    cache = FileLLMCache(config.llm.cache_dir) if config.llm.cache_enabled else None

    if config.llm.provider == LLMProvider.MOCK:
        return MockLLMClient()

    if config.llm.provider == LLMProvider.OPENAI:
        api_key = config.llm.openai.api_key
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or configure llm.openai.api_key.")

        return OpenAIChatClient(
            api_key=api_key.get_secret_value(),
            base_url=config.llm.openai.base_url,
            model=config.llm.openai.model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
            cache=cache,
            seed=config.llm.seed,
        )

    if config.llm.provider == LLMProvider.ANTHROPIC:
        api_key = config.llm.anthropic.api_key
        if not api_key:
            raise ValueError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY or configure llm.anthropic.api_key."
            )

        return AnthropicChatClient(
            api_key=api_key.get_secret_value(),
            model=config.llm.anthropic.model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
            cache=cache,
        )

    if config.llm.provider == LLMProvider.OLLAMA:
        return OllamaChatClient(
            base_url=config.llm.ollama.base_url,
            model=config.llm.ollama.model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
            cache=cache,
            timeout=config.llm.ollama.timeout,
            think=config.llm.ollama.think,
        )

    raise ValueError(f"Unknown LLM provider: {config.llm.provider}")


def build_search(config: AIAConfig) -> Any:
    """Build the configured search client."""
    if config.search.provider == SearchProvider.NONE:
        return None

    if config.search.provider == SearchProvider.TAVILY:
        api_key = config.search.tavily.api_key
        if not api_key:
            raise ValueError(
                "Tavily API key required. Set TAVILY_API_KEY or configure search.tavily.api_key."
            )

        return TavilySearchClient(
            api_key=api_key.get_secret_value(),
            allowed_domains=config.search.allowed_domains,
            blocked_domains=config.search.blocked_domains,
            cache_dir=config.search.cache_dir if config.search.cache_enabled else None,
            enable_cache=config.search.cache_enabled,
        )

    if config.search.provider == SearchProvider.BRAVE:
        api_key = config.search.brave.api_key
        if not api_key:
            raise ValueError(
                "Brave API key required. Set BRAVE_API_KEY or configure search.brave.api_key."
            )
        return BraveSearchClient(
            api_key=api_key.get_secret_value(),
            allowed_domains=config.search.allowed_domains,
            blocked_domains=config.search.blocked_domains,
            endpoint=config.search.brave.endpoint,
            safesearch=config.search.brave.safesearch,
            cache_dir=config.search.cache_dir if config.search.cache_enabled else None,
            enable_cache=config.search.cache_enabled,
        )

    if config.search.provider == SearchProvider.EXA:
        api_key = config.search.exa.api_key
        if not api_key:
            raise ValueError(
                "Exa API key required. Set EXA_API_KEY or configure search.exa.api_key."
            )
        return ExaSearchClient(
            api_key=api_key.get_secret_value(),
            allowed_domains=config.search.allowed_domains,
            blocked_domains=config.search.blocked_domains,
            endpoint=config.search.exa.endpoint,
            search_type=config.search.exa.search_type,
            use_highlights=config.search.exa.use_highlights,
            highlights_max_characters=config.search.exa.highlights_max_characters,
            text_max_characters=config.search.exa.text_max_characters,
            cache_dir=config.search.cache_dir if config.search.cache_enabled else None,
            enable_cache=config.search.cache_enabled,
        )

    if config.search.provider == SearchProvider.LINKUP:
        api_key = config.search.linkup.api_key
        if not api_key:
            raise ValueError(
                "Linkup API key required. Set LINKUP_API_KEY or configure search.linkup.api_key."
            )
        return LinkupSearchClient(
            api_key=api_key.get_secret_value(),
            allowed_domains=config.search.allowed_domains,
            blocked_domains=config.search.blocked_domains,
            endpoint=config.search.linkup.endpoint,
            depth=config.search.linkup.depth,
            output_type=config.search.linkup.output_type,
            cache_dir=config.search.cache_dir if config.search.cache_enabled else None,
            enable_cache=config.search.cache_enabled,
        )

    raise ValueError(f"Unknown search provider: {config.search.provider}")


def build_forecaster(config: AIAConfig) -> AIAForecaster:
    """Build a complete forecaster from the unified YAML configuration."""
    llm = build_llm(config)
    search = build_search(config)
    prompts_dir = str(Path(__file__).resolve().parent / "prompts")

    def research_agent_factory() -> ResearchAgent:
        return ResearchAgent(llm=llm, search=search, prompts_dir=prompts_dir)

    supervisor = SupervisorAgent(llm=llm, search=search, prompts_dir=prompts_dir)

    cutoff_date = config.backtest.cutoff_date if config.backtest.enabled else None

    debate_agent = None
    if config.debate.enabled:
        debate_agent = DebateAgent(llm=llm, prompts_dir=prompts_dir)

    question_rewriter = None
    if config.rewrite_question:
        from aia_forecaster.agent.question_rewriter import QuestionRewriter
        question_rewriter = QuestionRewriter(llm=llm, prompts_dir=prompts_dir)

    forecaster_config = AIAForecasterConfig(
        num_agents=config.agents.num_agents,
        agent_max_steps=config.agents.max_steps,
        supervisor_max_queries=config.supervisor.max_queries,
        search_max_results=config.search.max_results,
        aggregation_method=config.aggregation.method.value,
        include_market_price_in_prompt=config.include_market_price_in_prompt,
        calibration_method=config.calibration.method.value,
        platt_a=config.calibration.platt_a,
        platt_d=config.calibration.platt_d,
        neyman_correlation=config.aggregation.neyman_correlation,
        backtest_cutoff_date=cutoff_date,
        enable_debate=config.debate.enabled,
        debate_max_rounds=config.debate.max_rounds,
        debate_consensus_threshold=config.debate.consensus_threshold,
    )

    return AIAForecaster(
        cfg=forecaster_config,
        research_agent_factory=research_agent_factory,
        supervisor=supervisor,
        debate_agent=debate_agent,
        question_rewriter=question_rewriter,
    )
