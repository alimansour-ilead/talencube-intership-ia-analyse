"""Configuration web (≈ WebConfig / WebMvcConfigurer de Spring) : CORS et taille maximale des envois."""
from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


def cors_origins() -> list[str]:
    """Origines autorisées à appeler l'API depuis un navigateur (variable CORS_ORIGINS, séparées par des virgules)."""
    origins = [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    if "*" in origins:
        raise RuntimeError("CORS_ORIGINS ne doit pas contenir « * » : indiquez l'URL exacte du front.")
    return origins


def configure_web(app: FastAPI) -> None:
    # Pas de cookies : l'authentification passe par l'en-tête Authorization (Bearer).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition"],
        max_age=600,
    )

    max_body = int(os.getenv("CV_MAX_UPLOAD_MB", "50")) * 1024 * 1024

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_body:
            return JSONResponse({"detail": "Fichiers trop volumineux."}, status_code=413)
        return await call_next(request)
