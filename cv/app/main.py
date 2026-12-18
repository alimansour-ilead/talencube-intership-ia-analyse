"""Point d'entrée (≈ Application.java) : crée l'application et branche configuration, sécurité et contrôleurs.

Lancement : uvicorn app.main:app
"""
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

load_dotenv()

from app.config.paths import STATIC_DIR  # noqa: E402
from app.config.web import configure_web  # noqa: E402
from app.controllers import ROUTERS  # noqa: E402


def create_app() -> FastAPI:
    application = FastAPI(title="CV Pro — Générateur de CV avec Groq", version="1.0.0")
    configure_web(application)                                  # CORS + taille maximale des envois
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    for router in ROUTERS:
        application.include_router(router)
    return application


app = create_app()
