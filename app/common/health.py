"""GET /api/health : route publique (aucun token requis), utilisée par Railway pour surveiller le service."""
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
