"""
Health & Diagnostic Endpoints.
Provides service status, API versioning, and documentation links.
"""
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, status
from app.schemas import DetailedHealthResponse, HealthResponse
from app.dependencies import get_triage_engine, get_settings
from src.triage_ml.prioritization.triage_engine import TriageEngine

router = APIRouter(tags=["Health & Diagnostics"])


@router.get(
    "/",
    summary="API Root Information",
    description="Returns service metadata, version, and interactive documentation links."
)
def get_root(settings=Depends(get_settings)):
    """API root landing endpoint."""
    return {
        "title": settings.API_TITLE,
        "version": settings.API_VERSION,
        "description": settings.API_DESCRIPTION,
        "docs_url": "/docs",
        "redoc_url": "/redoc",
        "endpoints": {
            "health": "/health",
            "liveness": "/health/live",
            "readiness": "/health/ready",
            "detailed_health": "/api/v1/health",
            "single_triage": "/api/v1/triage",
            "batch_triage": "/api/v1/triage/batch",
            "model_info": "/api/v1/model/info",
            "github_validate": "/api/v1/github/validate",
            "github_triage": "/api/v1/github/triage",
            "analytics_report": "/api/v1/analytics/report"
        },
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Basic Health Check",
    description="Liveness probe returning basic service operational status."
)
def get_health():
    """Basic health check probe."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat() + "Z"
    )


@router.get(
    "/api/v1/health",
    response_model=DetailedHealthResponse,
    summary="Detailed Diagnostic Health Check",
    description="Deep diagnostic probe reporting model readiness, active classes, and triage engine status."
)
def get_detailed_health(
    engine: TriageEngine = Depends(get_triage_engine),
    settings=Depends(get_settings)
):
    """Deep readiness and health diagnostic check."""
    is_ready = engine.predictor.is_ready()
    status_str = "healthy" if is_ready else "degraded"
    engine_status = "operational" if is_ready else "model_unavailable"

    return DetailedHealthResponse(
        status=status_str,
        api_title=settings.API_TITLE,
        api_version=settings.API_VERSION,
        timestamp=datetime.utcnow().isoformat() + "Z",
        model_loaded=is_ready,
        triage_engine_status=engine_status,
        supported_classes=engine.predictor.classes
    )



@router.get(
    "/health/live",
    response_model=HealthResponse,
    summary="Kubernetes / Container Liveness Probe",
    description="Lightweight liveness check confirming the FastAPI process is responsive."
)
def get_liveness():
    """Liveness probe for container orchestrators."""
    return HealthResponse(
        status="alive",
        timestamp=datetime.utcnow().isoformat() + "Z"
    )


@router.get(
    "/health/ready",
    response_model=DetailedHealthResponse,
    summary="Kubernetes / Container Readiness Probe",
    description="Readiness probe returning HTTP 200 when ML artifacts are loaded, or HTTP 503 if unavailable."
)
def get_readiness(
    engine: TriageEngine = Depends(get_triage_engine),
    settings=Depends(get_settings)
):
    """Readiness probe verifying model and triage engine availability."""
    is_ready = engine.predictor.is_ready()
    if not is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model artifacts are not loaded; service is not ready to accept triage traffic."
        )

    return DetailedHealthResponse(
        status="ready",
        api_title=settings.API_TITLE,
        api_version=settings.API_VERSION,
        timestamp=datetime.utcnow().isoformat() + "Z",
        model_loaded=True,
        triage_engine_status="operational",
        supported_classes=engine.predictor.classes
    )
