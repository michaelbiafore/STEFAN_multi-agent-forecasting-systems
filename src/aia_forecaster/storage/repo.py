from __future__ import annotations

import uuid

from sqlalchemy import and_, desc, select
from sqlalchemy.orm import Session

from aia_forecaster.schemas.forecasts import Forecast, ForecastEvaluation
from aia_forecaster.schemas.markets import Market, MarketPriceSnapshot, Platform
from aia_forecaster.schemas.runs import ForecastRunRecord
from aia_forecaster.storage.models import (
    EvaluationRow,
    ForecastRow,
    ForecastRunRow,
    MarketRow,
    PriceSnapshotRow,
)


class Repository:
    def __init__(self, session: Session) -> None:
        self._s = session

    def upsert_market(self, market: Market) -> None:
        stmt = select(MarketRow).where(
            and_(MarketRow.platform == market.platform.value, MarketRow.market_id == market.market_id)
        )
        row = self._s.execute(stmt).scalar_one_or_none()
        if row is None:
            row = MarketRow(platform=market.platform.value, market_id=market.market_id, title=market.title)
            self._s.add(row)

        row.title = market.title
        row.description = market.description
        row.url = market.url
        row.market_type = market.market_type.value
        row.status = market.status.value
        row.open_time = market.open_time
        row.close_time = market.close_time
        row.resolution_time = market.resolution_time
        row.resolution = None if market.resolution is None else int(market.resolution)
        row.outcomes_json = {"outcomes": [o.model_dump() for o in market.outcomes]}
        row.raw_json = market.raw

    def insert_price_snapshot(self, snap: MarketPriceSnapshot) -> None:
        row = PriceSnapshotRow(
            platform=snap.platform.value,
            market_id=snap.market_id,
            ts=snap.ts,
            p_yes=snap.p_yes,
            raw_json=snap.raw,
        )
        market_row = self._s.execute(
            select(MarketRow).where(
                and_(MarketRow.platform == snap.platform.value, MarketRow.market_id == snap.market_id)
            )
        ).scalar_one_or_none()
        if market_row is not None:
            row.market_pk = market_row.id
        self._s.add(row)

    def insert_run_record(self, record: ForecastRunRecord) -> None:
        row = ForecastRunRow(
            run_id=record.run_id,
            ts=record.ts,
            app_version=record.app_version,
            platform=record.platform.value,
            market_id=record.market_id,
            record_json=record.model_dump(mode="json"),
        )
        self._s.add(row)

    def insert_forecast(self, forecast: Forecast) -> None:
        row = ForecastRow(
            forecast_id=forecast.forecast_id,
            run_id=forecast.run_id,
            platform=forecast.platform.value,
            market_id=forecast.market_id,
            question=forecast.question,
            created_at=forecast.created_at,
            p_yes_raw=forecast.p_yes_raw,
            p_yes_final=forecast.p_yes_final,
            calibration_method=forecast.calibration_method,
            aggregation_method=forecast.aggregation_method,
            supervisor_used=int(forecast.supervisor_used),
            supervisor_confidence=forecast.supervisor_confidence,
            market_p_yes_at_forecast=forecast.market_p_yes_at_forecast,
            rationale_short=forecast.rationale_short,
            artifacts_json=forecast.artifacts,
        )
        market_row = self._s.execute(
            select(MarketRow).where(
                and_(MarketRow.platform == forecast.platform.value, MarketRow.market_id == forecast.market_id)
            )
        ).scalar_one_or_none()
        if market_row is not None:
            row.market_pk = market_row.id
        self._s.add(row)

    def insert_evaluation(self, evaluation: ForecastEvaluation) -> None:
        row = EvaluationRow(
            evaluation_id=evaluation.evaluation_id,
            forecast_id=evaluation.forecast_id,
            platform=evaluation.platform.value,
            market_id=evaluation.market_id,
            evaluated_at=evaluation.evaluated_at,
            resolved=int(evaluation.resolved),
            outcome=evaluation.outcome,
            brier=evaluation.brier,
            log_score=evaluation.log_score,
            ece=evaluation.ece,
            sharpness=evaluation.sharpness,
            horizon_hours=evaluation.horizon_hours,
        )
        self._s.add(row)

    def list_markets(
        self,
        platform: Platform | None = None,
        status: str | None = None,
        limit: int = 200,
    ) -> list[MarketRow]:
        stmt = select(MarketRow)
        if platform is not None:
            stmt = stmt.where(MarketRow.platform == platform.value)
        if status is not None:
            stmt = stmt.where(MarketRow.status == status)
        stmt = stmt.order_by(desc(MarketRow.close_time.is_(None)), desc(MarketRow.close_time)).limit(limit)
        return list(self._s.execute(stmt).scalars().all())

    def list_markets_in_series(
        self,
        platform: Platform,
        series_prefix: str,
        status: str | None = "open",
    ) -> list[MarketRow]:
        """List markets whose ``market_id`` starts with ``series_prefix``.

        Used by series-based runner selection (e.g. ``KXFED``, ``KXCPIYOY``).
        """
        stmt = select(MarketRow).where(
            and_(
                MarketRow.platform == platform.value,
                MarketRow.market_id.like(f"{series_prefix}%"),
            )
        )
        if status is not None:
            stmt = stmt.where(MarketRow.status == status)
        return list(self._s.execute(stmt).scalars().all())

    def latest_price(self, platform: Platform, market_id: str) -> PriceSnapshotRow | None:
        stmt = (
            select(PriceSnapshotRow)
            .where(and_(PriceSnapshotRow.platform == platform.value, PriceSnapshotRow.market_id == market_id))
            .order_by(desc(PriceSnapshotRow.ts))
            .limit(1)
        )
        return self._s.execute(stmt).scalar_one_or_none()

    def list_forecasts(self, limit: int = 200) -> list[ForecastRow]:
        stmt = select(ForecastRow).order_by(desc(ForecastRow.created_at)).limit(limit)
        return list(self._s.execute(stmt).scalars().all())

    def forecast_history(self, platform: Platform, market_id: str) -> list[ForecastRow]:
        stmt = (
            select(ForecastRow)
            .where(and_(ForecastRow.platform == platform.value, ForecastRow.market_id == market_id))
            .order_by(desc(ForecastRow.created_at))
        )
        return list(self._s.execute(stmt).scalars().all())

    def latest_forecast(self, platform: Platform, market_id: str) -> ForecastRow | None:
        stmt = (
            select(ForecastRow)
            .where(and_(ForecastRow.platform == platform.value, ForecastRow.market_id == market_id))
            .order_by(desc(ForecastRow.created_at))
            .limit(1)
        )
        return self._s.execute(stmt).scalar_one_or_none()

    def get_run_record(self, run_id: str) -> ForecastRunRow | None:
        return self._s.get(ForecastRunRow, run_id)

    def get_market(self, platform: Platform, market_id: str) -> MarketRow | None:
        stmt = select(MarketRow).where(
            and_(MarketRow.platform == platform.value, MarketRow.market_id == market_id)
        )
        return self._s.execute(stmt).scalar_one_or_none()

    def unresolved_forecasts(self, limit: int = 200) -> list[ForecastRow]:
        stmt = (
            select(ForecastRow)
            .join(MarketRow, and_(ForecastRow.platform == MarketRow.platform, ForecastRow.market_id == MarketRow.market_id))
            .where(MarketRow.resolution.is_(None))
            .order_by(desc(ForecastRow.created_at))
            .limit(limit)
        )
        return list(self._s.execute(stmt).scalars().all())

    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:24]}"
