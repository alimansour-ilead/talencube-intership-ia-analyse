"""Controller FACE (≈ @RestController) : vérification d'identité (selfie + CIN).

Le controller lit les fichiers et délègue à FaceService. Deux façons d'appeler la route (l'une OU l'autre) :
  * le backend Spring relaie la demande (cas actuel) : en-tête X-API-Key = FACE_API_KEY (clé partagée serveur à serveur) ;
  * un client envoie le token Spring (Authorization: Bearer ...), comme pour le module CV.
Sans l'un ou l'autre : 401. Sans FACE_API_KEY configurée, la clé n'est jamais acceptée (fail closed).
"""
from __future__ import annotations

import os
import secrets

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.face.schemas import VerifyIdentityResponse
from app.face.service import FaceService
from app.face.service.images import MAX_UPLOAD_BYTES
from app.security import AuthUser, require_user

router = APIRouter(tags=["face"])
service = FaceService()


def require_caller(request: Request) -> AuthUser:
    """Backend Spring (clé de service) ou utilisateur muni d'un token Spring."""
    expected = os.getenv("FACE_API_KEY", "")
    given = request.headers.get("x-api-key", "")
    if expected and given and secrets.compare_digest(given.encode(), expected.encode()):
        return AuthUser(id="spring-backend", roles=("service",))
    return require_user(request)


def startup() -> None:
    """Appelé au démarrage de l'application si FACE_PRELOAD=1 : charge le modèle une seule fois."""
    if os.getenv("FACE_PRELOAD", "0") == "1":
        service.preload()


@router.post("/api/face/verify-identity", response_model=VerifyIdentityResponse)
@router.post("/verify_identity", response_model=VerifyIdentityResponse, include_in_schema=False)  # ancienne URL
async def verify_identity(
    selfie: UploadFile = File(...),
    cin: UploadFile = File(...),
    user: AuthUser = Depends(require_caller),
) -> dict:
    """Selfie en direct vs photo de la CIN (JPG, PNG, ou PDF pour la CIN) -> accepted | review | rejected."""
    selfie_bytes = await selfie.read(MAX_UPLOAD_BYTES + 1)
    cin_bytes = await cin.read(MAX_UPLOAD_BYTES + 1)
    return await run_in_threadpool(service.verify_identity, selfie_bytes, cin_bytes)
