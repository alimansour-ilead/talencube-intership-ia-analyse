"""Page d'accueil statique (ancienne interface). Le front Angular la remplace."""
from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.config.paths import STATIC_DIR

router = APIRouter(tags=["web"])


@router.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
