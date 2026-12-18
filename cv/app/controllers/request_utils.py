"""Vérifications communes aux contrôleurs (validation des entrées)."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.services.generator.cv.parsers import extract_text_from_file


async def read_cvs(cvs: list[UploadFile]) -> tuple[list[str], bytes | None]:
    """(textes des CV, photo du candidat trouvée dans l'un d'eux ou None)."""
    from app.services.generator.cv.photo import extract_candidate_photo  # noqa: PLC0415
    texts: list[str] = []
    photo: bytes | None = None
    for cv_file in cvs:
        raw = await cv_file.read()
        if photo is None:
            photo = extract_candidate_photo(cv_file.filename or "", raw)
        try:
            text = extract_text_from_file(cv_file.filename or "cv.txt", raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if text:
            texts.append(text)
    if not texts:
        raise HTTPException(status_code=400, detail="Impossible d'extraire du texte depuis les CV fournis.")
    return texts, photo


def client_key(value: str) -> str:
    """Une clé Groq envoyée par le navigateur n'est acceptée que si ALLOW_CLIENT_GROQ_KEY=1 (désactivé par défaut)."""
    return value if os.getenv("ALLOW_CLIENT_GROQ_KEY", "0") == "1" else ""


def check_max_pages(max_pages: int | None) -> int | None:
    if max_pages == 0:
        return None
    if max_pages is not None and not 1 <= max_pages <= 5:
        raise HTTPException(status_code=400, detail="Le nombre maximal de pages doit être compris entre 1 et 5.")
    return max_pages


def require_docx(filename: str | None) -> None:
    if not filename or Path(filename).suffix.lower() not in (".docx", ".pdf"):
        raise HTTPException(status_code=400,
                            detail="Le template de l'entreprise doit être un fichier .docx ou .pdf.")
