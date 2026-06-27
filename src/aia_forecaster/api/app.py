"""FastAPI application for AIA Forecaster REST API."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from aia_forecaster.api.schemas import (
    EvaluationResponse,
    ForecastDetailResponse,
    ForecastListResponse,
    ForecastSummary,
    HealthResponse,
    MarketResponse,
    MetricsResponse,
)
from aia_forecaster.config import load_config
from aia_forecaster.storage import Database, Repository
from aia_forecaster.storage.models import EvaluationRow, ForecastRow, MarketRow

# Module-level database instance (set during lifespan)
_db: Database | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize database on startup."""
    global _db
    config = load_config()
    _db = Database(config.storage.database_url)
    _db.create_all()
    yield
    # Cleanup if needed
    _db = None


def create_app(
    cors_origins: list[str] | None = None,
    title: str = "AIA Forecaster API",
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=title,
        description="REST API for AIA Forecaster - prediction market forecasting system",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Configure CORS for website access
    origins = cors_origins or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router)

    return app


def get_db() -> Session:
    """Dependency to get database session."""
    if _db is None:
        raise HTTPException(status_code=503, detail="Database not initialized")
    with _db.session() as session:
        yield session


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", database_connected=_db is not None)


@router.get("/forecasts", response_model=ForecastListResponse)
def list_forecasts(
    limit: int = Query(default=50, le=500),
    offset: int = Query(default=0, ge=0),
    platform: str | None = Query(default=None),
    session: Session = Depends(get_db),
) -> ForecastListResponse:
    """List recent forecasts with pagination."""
    repo = Repository(session)
    rows = repo.list_forecasts(limit=limit + offset)

    # Apply offset (simple approach; could optimize with SQL offset)
    rows = rows[offset : offset + limit]

    # Filter by platform if specified
    if platform:
        rows = [r for r in rows if r.platform == platform]

    forecasts = [_row_to_summary(r) for r in rows]

    return ForecastListResponse(
        forecasts=forecasts,
        total=len(forecasts),
        limit=limit,
        offset=offset,
    )


@router.get("/forecasts/{forecast_id}", response_model=ForecastDetailResponse)
def get_forecast(
    forecast_id: str,
    session: Session = Depends(get_db),
) -> ForecastDetailResponse:
    """Get detailed forecast by ID."""
    from sqlalchemy import select

    from aia_forecaster.storage.models import ForecastRow

    stmt = select(ForecastRow).where(ForecastRow.forecast_id == forecast_id)
    row = session.execute(stmt).scalar_one_or_none()

    if row is None:
        raise HTTPException(status_code=404, detail=f"Forecast {forecast_id} not found")

    return _row_to_detail(row)


@router.get("/markets/{platform}/{market_id}/forecasts", response_model=ForecastListResponse)
def get_market_forecasts(
    platform: str,
    market_id: str,
    session: Session = Depends(get_db),
) -> ForecastListResponse:
    """Get all forecasts for a specific market."""
    from aia_forecaster.schemas.markets import Platform

    try:
        platform_enum = Platform(platform)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid platform: {platform}") from exc

    repo = Repository(session)
    rows = repo.forecast_history(platform=platform_enum, market_id=market_id)

    forecasts = [_row_to_summary(r) for r in rows]

    return ForecastListResponse(
        forecasts=forecasts,
        total=len(forecasts),
        limit=len(forecasts),
        offset=0,
    )


@router.get("/markets", response_model=list[MarketResponse])
def list_markets(
    platform: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=100, le=500),
    session: Session = Depends(get_db),
) -> list[MarketResponse]:
    """List markets with optional filtering."""
    from aia_forecaster.schemas.markets import Platform

    platform_enum = None
    if platform:
        try:
            platform_enum = Platform(platform)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid platform: {platform}") from exc

    repo = Repository(session)
    rows = repo.list_markets(platform=platform_enum, status=status, limit=limit)

    return [_market_row_to_response(r) for r in rows]


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics(
    session: Session = Depends(get_db),
) -> MetricsResponse:
    """Get aggregate evaluation metrics."""
    from sqlalchemy import func, select

    # Count forecasts (primary key is forecast_id, not id)
    forecast_count = session.execute(select(func.count(ForecastRow.forecast_id))).scalar() or 0

    # Count evaluations (primary key is evaluation_id, not id)
    eval_count = session.execute(select(func.count(EvaluationRow.evaluation_id))).scalar() or 0

    # Calculate average Brier score
    avg_brier = session.execute(
        select(func.avg(EvaluationRow.brier)).where(EvaluationRow.brier.isnot(None))
    ).scalar()

    # Calculate average log score
    avg_log = session.execute(
        select(func.avg(EvaluationRow.log_score)).where(EvaluationRow.log_score.isnot(None))
    ).scalar()

    # Count by platform
    platform_counts = {}
    from sqlalchemy import distinct

    platforms = session.execute(select(distinct(ForecastRow.platform))).scalars().all()
    for p in platforms:
        count = session.execute(
            select(func.count(ForecastRow.forecast_id)).where(ForecastRow.platform == p)
        ).scalar()
        platform_counts[p] = count or 0

    return MetricsResponse(
        total_forecasts=forecast_count,
        total_evaluations=eval_count,
        average_brier_score=float(avg_brier) if avg_brier else None,
        average_log_score=float(avg_log) if avg_log else None,
        forecasts_by_platform=platform_counts,
    )


@router.get("/evaluations", response_model=list[EvaluationResponse])
def list_evaluations(
    limit: int = Query(default=100, le=500),
    session: Session = Depends(get_db),
) -> list[EvaluationResponse]:
    """List recent evaluations."""
    from sqlalchemy import desc, select

    stmt = select(EvaluationRow).order_by(desc(EvaluationRow.evaluated_at)).limit(limit)
    rows = session.execute(stmt).scalars().all()

    return [_eval_row_to_response(r) for r in rows]


# Helper functions to convert DB rows to response models


def _row_to_summary(row: ForecastRow) -> ForecastSummary:
    """Convert ForecastRow to ForecastSummary."""
    return ForecastSummary(
        forecast_id=row.forecast_id,
        platform=row.platform,
        market_id=row.market_id,
        question=row.question,
        created_at=row.created_at.isoformat() if row.created_at else None,
        p_yes_final=row.p_yes_final,
        p_yes_raw=row.p_yes_raw,
        market_p_yes=row.market_p_yes_at_forecast,
        supervisor_used=bool(row.supervisor_used),
        calibration_method=row.calibration_method,
    )


def _row_to_detail(row: ForecastRow) -> ForecastDetailResponse:
    """Convert ForecastRow to ForecastDetailResponse."""
    artifacts = row.artifacts_json or {}

    # Extract agent data if available
    agent_outputs = artifacts.get("agent_outputs", [])
    agent_probabilities = artifacts.get("agent_p_yes", [])
    agent_confidences = artifacts.get("agent_confidence", [])

    return ForecastDetailResponse(
        forecast_id=row.forecast_id,
        run_id=row.run_id,
        platform=row.platform,
        market_id=row.market_id,
        question=row.question,
        created_at=row.created_at.isoformat() if row.created_at else None,
        p_yes_final=row.p_yes_final,
        p_yes_raw=row.p_yes_raw,
        market_p_yes=row.market_p_yes_at_forecast,
        supervisor_used=bool(row.supervisor_used),
        supervisor_confidence=row.supervisor_confidence,
        calibration_method=row.calibration_method,
        aggregation_method=row.aggregation_method,
        rationale=row.rationale_short,
        agent_probabilities=agent_probabilities,
        agent_confidences=agent_confidences,
        agent_outputs=agent_outputs,
        aggregation=artifacts.get("aggregation"),
        supervisor=artifacts.get("supervisor"),
    )


def _market_row_to_response(row: MarketRow) -> MarketResponse:
    """Convert MarketRow to MarketResponse."""
    return MarketResponse(
        platform=row.platform,
        market_id=row.market_id,
        title=row.title,
        description=row.description,
        url=row.url,
        status=row.status,
        close_time=row.close_time.isoformat() if row.close_time else None,
        resolution=bool(row.resolution) if row.resolution is not None else None,
    )


def _eval_row_to_response(row: EvaluationRow) -> EvaluationResponse:
    """Convert EvaluationRow to EvaluationResponse."""
    return EvaluationResponse(
        evaluation_id=row.evaluation_id,
        forecast_id=row.forecast_id,
        platform=row.platform,
        market_id=row.market_id,
        evaluated_at=row.evaluated_at.isoformat() if row.evaluated_at else None,
        outcome=row.outcome,
        brier_score=row.brier,
        log_score=row.log_score,
    )
