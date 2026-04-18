from fastapi import APIRouter

from app.schemas.base import HealthResponse
from app.services.model_loader import models_loaded

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=models_loaded())
