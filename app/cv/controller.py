"""Controller CV (≈ @RestController) : TOUTES les routes du module CV, en un seul endroit.

Le controller reçoit la requête et délègue à CvService. Chaque route (sauf « / ») exige le token Spring.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from app.config.paths import STATIC_DIR
from app.cv.service import CvService
from app.security import AuthUser, require_user

router = APIRouter(tags=["cv"])
service = CvService()

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@router.get("/")
async def index() -> FileResponse:
    """Ancienne page web (publique). Le front Angular la remplace."""
    return FileResponse(STATIC_DIR / "index.html")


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
    return JSONResponse(await service.generate(user, cvs, template, target_role, job_description, groq_api_key,
                                               groq_model, max_pages, company, anonymize))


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
    return JSONResponse(await service.generate_batch(user, cvs, templates, companies_json, groq_api_key,
                                                     groq_model, max_pages, anonymize))


@router.get("/api/sample-template")
async def sample_template(user: AuthUser = Depends(require_user)) -> Response:
    return Response(
        content=service.sample_template(),
        media_type=DOCX_MIME,
        headers={"Content-Disposition": 'attachment; filename="template_entreprise_exemple.docx"'},
    )


@router.post("/api/convert-pdf")
async def convert_pdf(docx_base64: str = Form(...), filename: str = Form("CV.pdf"),
                      user: AuthUser = Depends(require_user)) -> Response:
    pdf, safe = service.convert_pdf(docx_base64, filename)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{safe}"'})


@router.get("/api/usage")
async def token_usage(request: Request, client: str | None = None, all: bool = False,
                      user: AuthUser = Depends(require_user)) -> dict:
    return service.usage(user, client, all, request.headers.get("x-admin-token"))
