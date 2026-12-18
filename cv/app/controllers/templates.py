"""Modèles Word : téléchargement d'un exemple et conversion DOCX -> PDF. Token Spring obligatoire."""
from __future__ import annotations

import base64
import logging
import os

from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import Response

from app.security import AuthUser, require_user
from app.services.template.templating.template_engine import build_sample_template, convert_docx_to_pdf

router = APIRouter(tags=["templates"])
logger = logging.getLogger(__name__)


@router.get("/api/sample-template")
async def download_sample_template(user: AuthUser = Depends(require_user)) -> Response:
    content = build_sample_template()
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="template_entreprise_exemple.docx"'},
    )


@router.post("/api/convert-pdf")
async def convert_pdf(docx_base64: str = Form(...), filename: str = Form("CV.pdf"),
                      user: AuthUser = Depends(require_user)) -> Response:
    """Convertit le DOCX généré en PDF à la demande (utilisé quand le PDF n'a pas été produit à la génération)."""
    try:
        docx = base64.b64decode(docx_base64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="DOCX invalide (base64).") from exc
    if docx[:2] != b"PK":
        raise HTTPException(status_code=400, detail="Le fichier fourni n'est pas un DOCX.")
    try:
        pdf = convert_docx_to_pdf(docx)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Conversion PDF impossible : %s", exc)
        hint = ("Sous Windows avec Microsoft Word : pip install docx2pdf pywin32 (puis redémarrez le serveur). "
                if os.name == "nt" else "")
        raise HTTPException(
            status_code=503,
            detail=f"Conversion PDF indisponible. {hint}Sinon installez LibreOffice, ou ouvrez le .docx et faites "
                   "Fichier > Exporter en PDF.") from exc
    safe = "".join(c for c in filename if c.isalnum() or c in " ._-") or "CV.pdf"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{safe}"'})
