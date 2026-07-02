from fastapi import APIRouter  # type: ignore[import]
from pydantic import BaseModel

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
    from vehicle_assistant.config import settings
    return HealthResponse(status="ok", version=settings.api_version)