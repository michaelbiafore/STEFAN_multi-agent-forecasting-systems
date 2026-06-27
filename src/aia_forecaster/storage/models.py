from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.sqlite import JSON as SQLITE_JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class MarketRow(Base):
    __tablename__ = "markets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    platform: Mapped[str] = mapped_column(String(32), index=True)
    market_id: Mapped[str] = mapped_column(String(256), index=True)
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)

    market_type: Mapped[str] = mapped_column(String(32), default="binary")
    status: Mapped[str] = mapped_column(String(32), default="unknown")

    open_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    close_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolution_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolution: Mapped[int | None] = mapped_column(Integer, nullable=True)

    outcomes_json: Mapped[dict[str, Any]] = mapped_column(SQLITE_JSON, default=dict)
    raw_json: Mapped[dict[str, Any]] = mapped_column(SQLITE_JSON, default=dict)

    prices: Mapped[list[PriceSnapshotRow]] = relationship(back_populates="market")
    forecasts: Mapped[list[ForecastRow]] = relationship(back_populates="market")


class PriceSnapshotRow(Base):
    __tablename__ = "price_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), index=True)
    market_id: Mapped[str] = mapped_column(String(256), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    p_yes: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_json: Mapped[dict[str, Any]] = mapped_column(SQLITE_JSON, default=dict)

    market_pk: Mapped[int | None] = mapped_column(Integer, ForeignKey("markets.id"), nullable=True)
    market: Mapped[MarketRow | None] = relationship(back_populates="prices")


class ForecastRunRow(Base):
    __tablename__ = "forecast_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    app_version: Mapped[str] = mapped_column(String(32))

    platform: Mapped[str] = mapped_column(String(32), index=True)
    market_id: Mapped[str] = mapped_column(String(256), index=True)

    record_json: Mapped[dict[str, Any]] = mapped_column(SQLITE_JSON, default=dict)


class ForecastRow(Base):
    __tablename__ = "forecasts"

    forecast_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), ForeignKey("forecast_runs.run_id"), index=True)

    platform: Mapped[str] = mapped_column(String(32), index=True)
    market_id: Mapped[str] = mapped_column(String(256), index=True)
    question: Mapped[str] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    p_yes_raw: Mapped[float] = mapped_column(Float)
    p_yes_final: Mapped[float] = mapped_column(Float)

    calibration_method: Mapped[str] = mapped_column(String(32))
    aggregation_method: Mapped[str] = mapped_column(String(32))

    supervisor_used: Mapped[int] = mapped_column(Integer)
    supervisor_confidence: Mapped[str | None] = mapped_column(String(16), nullable=True)

    market_p_yes_at_forecast: Mapped[float | None] = mapped_column(Float, nullable=True)

    rationale_short: Mapped[str] = mapped_column(Text)
    artifacts_json: Mapped[dict[str, Any]] = mapped_column(SQLITE_JSON, default=dict)

    market_pk: Mapped[int | None] = mapped_column(Integer, ForeignKey("markets.id"), nullable=True)
    market: Mapped[MarketRow | None] = relationship(back_populates="forecasts")


class EvaluationRow(Base):
    __tablename__ = "evaluations"

    evaluation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    forecast_id: Mapped[str] = mapped_column(String(64), ForeignKey("forecasts.forecast_id"), index=True)

    platform: Mapped[str] = mapped_column(String(32), index=True)
    market_id: Mapped[str] = mapped_column(String(256), index=True)

    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    resolved: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[int | None] = mapped_column(Integer, nullable=True)

    brier: Mapped[float | None] = mapped_column(Float, nullable=True)
    log_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ece: Mapped[float | None] = mapped_column(Float, nullable=True)
    sharpness: Mapped[float | None] = mapped_column(Float, nullable=True)
    horizon_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
