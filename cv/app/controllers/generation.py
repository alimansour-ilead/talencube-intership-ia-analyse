"""Génération de CV : un CV (/api/generate) ou un CV par entreprise (/api/generate-batch). Token Spring obligatoire."""
from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.controllers.request_utils import check_max_pages, client_key, read_cvs, require_docx
from app.schemas.cv_response import to_payload
from app.security import AuthUser, require_user
from app.services.generator.ai.groq_service import GroqRateLimitError
from app.services.generator.ai.token_manager import TokenQuotaExceeded, set_client
from app.services.generator.generation.batch import CompanyTarget, generate_for_companies, generate_one

router = APIRouter(tags=["generation"])
logger = logging.getLogger(__name__)


@router.post("/api/generate")
async def generate_cv(
    cvs: list[UploadFile] = File(...),
    template: UploadFile = File(...),
    target_role: str = Form(...),
    job_description: str = Form(""),
    groq_api_key: str = Form(""),
    groq_model: str = Form(""),
    max_pages: int | None = Form(None),
    company: str = Form(""),
    anonymize: bool = Form(False),
    user: AuthUser = Depends(require_user),
) -> JSONResponse:
    set_client(user.id)  # quotas de tokens par utilisateur réel (identifiant tiré du token, non falsifiable)
    groq_api_key = client_key(groq_api_key)
    if not cvs:
        raise HTTPException(status_code=400, detail="Veuillez importer au moins un CV.")
    max_pages = check_max_pages(max_pages)
    require_docx(template.filename)
    cv_texts, photo = await read_cvs(cvs)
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
    return JSONResponse(to_payload(result, max_pages))


@router.post("/api/generate-batch")
async def generate_batch(
    cvs: list[UploadFile] = File(...),
    templates: list[UploadFile] = File(...),
    companies_json: str = Form(...),
    groq_api_key: str = Form(""),
    groq_model: str = Form(""),
    max_pages: int | None = Form(None),
    anonymize: bool = Form(False),
    user: AuthUser = Depends(require_user),
) -> JSONResponse:
    """Un CV par entreprise. `companies_json` : [{"company", "role", "template": "<nom du fichier>",
    "job_description"}]. Chaque entreprise est associée à SON template par nom de fichier exact."""
    set_client(user.id)
    groq_api_key = client_key(groq_api_key)
    max_pages = check_max_pages(max_pages)
    try:
        items = json.loads(companies_json)
        assert isinstance(items, list) and items
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="companies_json doit être une liste JSON non vide.") from exc
    by_name = {}
    for tpl in templates:
        require_docx(tpl.filename)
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
    cv_texts, photo = await read_cvs(cvs)
    try:
        results = generate_for_companies(cv_texts, targets, api_key=groq_api_key or None,
                                         model=groq_model or None, page_limit=max_pages, photo=photo, anonymize=anonymize)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"results": [to_payload(r, max_pages) for r in results]})
