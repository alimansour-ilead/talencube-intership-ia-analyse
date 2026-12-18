"""Format des réponses de l'API (≈ les DTO de Spring)."""
from __future__ import annotations

import base64


def to_payload(result, max_pages: int | None) -> dict:
    """Résultat de génération (objet interne) -> dictionnaire JSON renvoyé au front."""
    return {
        "filename": result.docx_filename,
        "pdf_filename": result.docx_filename.replace(".docx", ".pdf"),
        "company": result.company,
        "role": result.role,
        "template": result.template_filename,
        "status": result.status,
        "page_count": result.page_count,
        "estimated_pages": list(result.estimated_pages) if result.estimated_pages else None,
        "blank_pages": result.blank_pages,
        "max_pages": max_pages,
        "docx_base64": base64.b64encode(result.docx_bytes).decode("ascii") if result.docx_bytes else None,
        "pdf_base64": base64.b64encode(result.pdf_bytes).decode("ascii") if result.pdf_bytes else None,
        "validation": result.validation,
        "render": result.render,
        "notes": result.notes,
        "error": result.error,
        "tailored_cv": result.tailored_cv,
    }
