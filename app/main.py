"""Point d'entrée UNIQUE (≈ Application.java) : crée l'application et branche configuration, sécurité et modules.

Lancement : uvicorn app.main:app
Un module = un dossier dans app/ avec son controller et son service (aujourd'hui : cv/).
Pour en ajouter un : créer app/<module>/controller.py (un « router ») et l'ajouter à MODULE_ROUTERS ci-dessous.
"""
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

load_dotenv()

from app.common import health  # noqa: E402
from app.config.paths import STATIC_DIR  # noqa: E402
from app.config.web import configure_web  # noqa: E402
from app.cv import controller as cv_controller  # noqa: E402

MODULE_ROUTERS = [
    health.router,          # public : /api/health
    cv_controller.router,   # module CV
]


def create_app() -> FastAPI:
    application = FastAPI(title="Talencube — services IA", version="1.0.0")
    configure_web(application)                                  # CORS + taille maximale des envois
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    for router in MODULE_ROUTERS:
        application.include_router(router)
    return application


app = create_app()
