"""Point d'entrée UNIQUE (≈ Application.java) : crée l'application et branche configuration, sécurité et modules.

Lancement : uvicorn app.main:app
Un module = un dossier dans app/ avec son controller et son service (cv/, face/ …).

Modules actifs (variable ENABLED_MODULES, séparés par des virgules ; défaut : « cv ») :
    ENABLED_MODULES=cv           le CV seul (Railway aujourd'hui)
    ENABLED_MODULES=face         la vérification faciale seule
    ENABLED_MODULES=cv,face      les deux dans le même service
Un module inactif n'est même pas importé : ses dépendances (insightface, groq …) ne sont pas nécessaires.
Pour ajouter un module : créer app/<module>/controller.py (un « router ») et l'ajouter à MODULES ci-dessous.
"""
import importlib
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

load_dotenv()

from app.common import health  # noqa: E402
from app.config.paths import STATIC_DIR  # noqa: E402
from app.config.web import configure_web  # noqa: E402

MODULES = {
    "cv": "app.cv.controller",
    "face": "app.face.controller",
}


def enabled_modules() -> list[str]:
    names = [n.strip().lower() for n in os.getenv("ENABLED_MODULES", "cv").split(",") if n.strip()]
    unknown = [n for n in names if n not in MODULES]
    if unknown or not names:
        raise RuntimeError(f"ENABLED_MODULES invalide {unknown or names} : valeurs possibles = {sorted(MODULES)}")
    return names


def create_app() -> FastAPI:
    controllers = [importlib.import_module(MODULES[name]) for name in enabled_modules()]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for controller in controllers:
            hook = getattr(controller, "startup", None)       # ex. chargement du modèle de visage
            if hook:
                hook()
        yield

    application = FastAPI(title="Talencube — services IA", version="1.0.0", lifespan=lifespan)
    configure_web(application)                                  # CORS + taille maximale des envois
    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    application.include_router(health.router)                   # public : /api/health
    for controller in controllers:
        application.include_router(controller.router)
    return application


app = create_app()
