"""CvService (≈ @Service) : toute la logique métier du module CV derrière un seul objet.

Le controller (app/cv/controller.py) ne fait que recevoir la requête et appeler ces méthodes.
Les sous-dossiers de ce package sont les outils internes :
    cvdata/      lire les CV (texte, OCR, photo), valider le résultat
    ai/          appeler Groq, compter les tokens
    generation/  orchestrer : un CV, ou un CV par entreprise
    templating/  remplir le modèle Word          layout/  mise en page Word        pdf/  PDF et nombre de pages
"""
from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.cv.schemas import to_payload
from app.cv.service.ai.groq_service import GroqRateLimitError
from app.cv.service.ai.token_manager import TokenQuotaExceeded, get_manager, sanitize_client_id, set_client
from app.cv.service.cvdata.parsers import extract_text_from_file
from app.cv.service.generation.batch import CompanyTarget, generate_for_companies, generate_one
from app.cv.service.templating.template_engine import build_sample_template, convert_docx_to_pdf
from app.security import AuthUser

logger = logging.getLogger(__name__)


# ── Vérification des entrées ────────────────────────────────────────────────────────────────

async def _read_cvs(cvs: list[UploadFile]) -> tuple[list[str], bytes | None]:
    """(textes des CV, photo du candidat trouvée dans l'un d'eux ou None)."""
    from app.cv.service.cvdata.photo import extract_candidate_photo  # noqa: PLC0415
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


def _client_key(value: str) -> str:
    """Une clé Groq envoyée par le navigateur n'est acceptée que si ALLOW_CLIENT_GROQ_KEY=1 (désactivé par défaut)."""
    return value if os.getenv("ALLOW_CLIENT_GROQ_KEY", "0") == "1" else ""


def _check_max_pages(max_pages: int | None) -> int | None:
    if max_pages == 0:
        return None
    if max_pages is not None and not 1 <= max_pages <= 5:
        raise HTTPException(status_code=400, detail="Le nombre maximal de pages doit être compris entre 1 et 5.")
    return max_pages


def _require_docx(filename: str | None) -> None:
    if not filename or Path(filename).suffix.lower() not in (".docx", ".pdf"):
        raise HTTPException(status_code=400,
                            detail="Le template de l'entreprise doit être un fichier .docx ou .pdf.")


class CvService:
    """Génération de CV dans un template, modèle d'exemple, conversion PDF, consommation de tokens."""

    # ── Un CV ────────────────────────────────────────────────────────────────────────────────
    async def generate(self, user: AuthUser, cvs: list[UploadFile], template: UploadFile, target_role: str,
                       job_description: str = "", groq_api_key: str = "", groq_model: str = "",
                       max_pages: int | None = None, company: str = "", anonymize: bool = False) -> dict:
        set_client(user.id)  # quotas par utilisateur réel (identifiant tiré du token, non falsifiable)
        groq_api_key = _client_key(groq_api_key)
        if not cvs:
            raise HTTPException(status_code=400, detail="Veuillez importer au moins un CV.")
        max_pages = _check_max_pages(max_pages)
        _require_docx(template.filename)
        cv_texts, photo = await _read_cvs(cvs)
        target = CompanyTarget(company, target_role, template.filename or "template.docx",
                               await template.read(), job_description)
        try:
            result = generate_one(cv_texts, target, api_key=groq_api_key or None, model=groq_model or None,
                                  page_limit=max_pages, raise_errors=True, photo=photo, anonymize=anonymize)
        except (GroqRateLimitError, TokenQuotaExceeded) as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            logger.warning("Génération refusée (400) : %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Erreur de génération (500)")
            raise HTTPException(
                status_code=500,
                detail=f"Erreur lors de la génération avec Groq ou le template : {exc}",
            ) from exc
        return to_payload(result, max_pages)

    # ── Un CV par entreprise ─────────────────────────────────────────────────────────────────
    async def generate_batch(self, user: AuthUser, cvs: list[UploadFile], templates: list[UploadFile],
                             companies_json: str, groq_api_key: str = "", groq_model: str = "",
                             max_pages: int | None = None, anonymize: bool = False) -> dict:
        """`companies_json` : [{"company", "role", "template": "<nom du fichier>", "job_description"}].
        Chaque entreprise est associée à SON template par nom de fichier exact."""
        set_client(user.id)
        groq_api_key = _client_key(groq_api_key)
        max_pages = _check_max_pages(max_pages)
        try:
            items = json.loads(companies_json)
            assert isinstance(items, list) and items
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="companies_json doit être une liste JSON non vide.") from exc
        by_name = {}
        for tpl in templates:
            _require_docx(tpl.filename)
            by_name[tpl.filename] = await tpl.read()
        targets = []
        for item in items:
            name = item.get("template")
            if name not in by_name:
                raise HTTPException(status_code=400, detail=f"Template {name!r} introuvable pour {item.get('company')!r}.")
            if not item.get("company") or not item.get("role"):
                raise HTTPException(status_code=400, detail="Chaque entreprise doit avoir « company » et « role ».")
            targets.append(CompanyTarget(item["company"], item["role"], name, by_name[name],
                                         item.get("job_description", "")))
        cv_texts, photo = await _read_cvs(cvs)
        try:
            results = generate_for_companies(cv_texts, targets, api_key=groq_api_key or None,
                                             model=groq_model or None, page_limit=max_pages, photo=photo,
                                             anonymize=anonymize)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"results": [to_payload(r, max_pages) for r in results]}

    # ── Modèles Word ─────────────────────────────────────────────────────────────────────────
    def sample_template(self) -> bytes:
        return build_sample_template()

    def convert_pdf(self, docx_base64: str, filename: str) -> tuple[bytes, str]:
        """DOCX (base64) -> (PDF, nom de fichier sûr)."""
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
        return pdf, safe

    # ── Consommation de tokens ───────────────────────────────────────────────────────────────
    def usage(self, user: AuthUser, client: str | None, all_clients: bool, admin_header: str | None) -> dict:
        """Chaque utilisateur ne voit que sa consommation. `all` ou `client=<autre>` : administrateur
        (en-tête X-Admin-Token = CV_ADMIN_TOKEN)."""
        admin = os.getenv("CV_ADMIN_TOKEN", "")
        if all_clients or client:
            is_admin = bool(admin) and admin_header == admin
            if not is_admin and (all_clients or sanitize_client_id(client) != sanitize_client_id(user.id)):
                raise HTTPException(status_code=403, detail="Accès réservé à l'administrateur.")
        if all_clients:
            return get_manager().summary()
        return get_manager().summary(sanitize_client_id(client or user.id))
