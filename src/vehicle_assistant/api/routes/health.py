from fastapi import APIRouter
from pydantic import BaseModel

from vehicle_assistant.config import settings

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    version: str


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok", version=settings.api_version)
