"""Erreurs de qualité d'image (HTTP 422) : le front sait ainsi renvoyer l'utilisateur à la bonne étape."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import HTTPException

logger = logging.getLogger(__name__)

MESSAGES = {
    "invalid_image": "Image illisible ou format non supporté.",
    "no_face": "Aucun visage détecté.",
    "multiple_faces": "Plusieurs visages détectés. Une seule personne doit être visible.",
    "face_too_small": "Visage trop petit. Rapprochez-vous de la caméra.",
    "blurry": "Image floue. Stabilisez la caméra ou améliorez la mise au point.",
    "too_dark": "Image trop sombre. Améliorez l'éclairage.",
    "too_bright": "Image trop claire ou reflet important. Évitez la lumière directe.",
    "bad_pose": "Visage non frontal. Regardez droit vers la caméra.",
    "low_confidence": "Visage peu net ou partiellement caché.",
    "pdf_unreadable": "PDF illisible, vide ou protégé par un mot de passe.",
}


def quality_error(code: str, metrics: Optional[dict] = None, source: Optional[str] = None) -> HTTPException:
    """source = « selfie » ou « cin » : permet au front de renvoyer à la bonne étape."""
    logger.warning("Vérification refusée — image : %s | raison : %s (%s) | mesures : %s",
                   source, code, MESSAGES[code], metrics or {})
    return HTTPException(422, {"code": code, "message": MESSAGES[code], "metrics": metrics or {}, "source": source})
