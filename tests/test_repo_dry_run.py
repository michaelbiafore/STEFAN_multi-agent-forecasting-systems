from __future__ import annotations

from aia_forecaster.agent.forecaster import AIAForecaster, AIAForecasterConfig
from aia_forecaster.agent.llm.mock_provider import MockLLMClient
from aia_forecaster.agent.research_agent import ResearchAgent
from aia_forecaster.agent.supervisor_agent import SupervisorAgent
from aia_forecaster.schemas.markets import Market, MarketStatus, MarketType, Platform
from aia_forecaster.storage.db import Database
from aia_forecaster.storage.repo import Repository


def test_end_to_end_dry_run(tmp_path) -> None:
    db_path = tmp_path / "test.db"
    db = Database(f"sqlite:///{db_path}")
    db.create_all()

    llm = MockLLMClient()
    prompts_dir = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src" / "aia_forecaster" / "prompts")
    search = None

    def research_agent_factory() -> ResearchAgent:
        return ResearchAgent(llm=llm, search=search, prompts_dir=prompts_dir)

    supervisor = SupervisorAgent(llm=llm, search=search, prompts_dir=prompts_dir)

    cfg = AIAForecasterConfig(
        num_agents=2,
        agent_max_steps=3,
        supervisor_max_queries=1,
        search_max_results=2,
        aggregation_method="mean",
        include_market_price_in_prompt=False,
        calibration_method="platt",
        platt_a=1.7320508075688772,
        platt_d=1.0,
    )
    forecaster = AIAForecaster(cfg=cfg, research_agent_factory=research_agent_factory, supervisor=supervisor)

    market = Market(
        platform=Platform.manifold,
        market_id="m1",
        title="Will X happen by Y?",
        description="Rules: resolve YES if X happens by Y.",
        url="https://example.com",
        market_type=MarketType.binary,
        status=MarketStatus.open,
        raw={},
        outcomes=[],
    )

    with db.session() as s:
        repo = Repository(s)
        repo.upsert_market(market)
        fc, rr = forecaster.forecast_market(repo=repo, market=market, price=None, config_snapshot={"test": True})
        repo.insert_run_record(rr)
        repo.insert_forecast(fc)

        forecasts = repo.list_forecasts(limit=10)
        assert len(forecasts) == 1
        assert forecasts[0].p_yes_final > 0.0
