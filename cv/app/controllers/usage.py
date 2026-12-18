"""Consommation de tokens IA. Token Spring obligatoire ; chaque utilisateur ne voit que la sienne."""
from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException, Request

from app.security import AuthUser, require_user
from app.services.generator.ai.token_manager import get_manager, sanitize_client_id

router = APIRouter(tags=["usage"])


@router.get("/api/usage")
async def token_usage(request: Request, client: str | None = None, all: bool = False,
                      user: AuthUser = Depends(require_user)) -> dict:
    """Consommation de tokens (jour / mois, par fournisseur) et quota restant, pour l'utilisateur du token.
    `all=true` ou `client=<autre>` : réservé à l'administrateur (en-tête X-Admin-Token = CV_ADMIN_TOKEN)."""
    admin = os.getenv("CV_ADMIN_TOKEN", "")
    if all or client:
        is_admin = bool(admin) and request.headers.get("x-admin-token") == admin
        if not is_admin and (all or sanitize_client_id(client) != sanitize_client_id(user.id)):
            raise HTTPException(status_code=403, detail="Accès réservé à l'administrateur.")
    if all:
        return get_manager().summary()
    return get_manager().summary(sanitize_client_id(client or user.id))
