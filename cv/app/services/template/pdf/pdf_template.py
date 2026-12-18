"""pdf_template.py — accepte un template d'entreprise au format PDF en le convertissant en DOCX.

Un PDF n'a ni styles, ni paragraphes, ni tableaux : la conversion (pdf2docx, sinon LibreOffice) les
RECONSTITUE par analyse de la mise en page. Le résultat est un DOCX éditable fidèle dans l'ensemble, mais
jamais identique pixel pour pixel (polices de substitution, zones de texte, nombre de pages du modèle).
Le CV final suit ensuite les règles habituelles : structure du modèle reconvertie, nombre de pages fixé par le
contenu du candidat. Un PDF scanné (image sans texte) est refusé : il faudrait un OCR.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

logger = logging.getLogger(__name__)

PDF_WARNING = ("Template fourni en PDF : converti automatiquement en DOCX. La mise en page peut différer légèrement "
               "du PDF d'origine ; pour un résultat exact, fournissez le template au format .docx.")


PDF_LAYOUT_NOTE = ("Template PDF : mise en page reconstruite d'après le PDF (bandeau, colonnes, couleurs, polices, rubriques) "
                   "dans un DOCX neuf. Pour un résultat exact au pixel près, fournissez le template au format .docx.")


def is_pdf(filename: str | None, data: bytes | None = None) -> bool:
    return (Path(filename or "").suffix.lower() == ".pdf") or bool(data and data[:5] == b"%PDF-")


def _has_text(pdf: bytes) -> bool:
    from pypdf import PdfReader  # noqa: PLC0415
    reader = PdfReader(BytesIO(pdf))
    return any((p.extract_text() or "").strip() for p in reader.pages[:5])


def _with_pdf2docx(pdf: bytes) -> bytes:
    from pdf2docx import Converter  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "t.pdf"), Path(tmp, "t.docx")
        src.write_bytes(pdf)
        conv = Converter(str(src))
        try:
            conv.convert(str(dst))
        finally:
            conv.close()
        return dst.read_bytes()


def _with_libreoffice(pdf: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "t.pdf")
        src.write_bytes(pdf)
        subprocess.run(["soffice", "--headless", "--infilter=writer_pdf_import", "--convert-to", "docx:MS Word 2007 XML",
                        "--outdir", tmp, str(src)], check=True, capture_output=True, timeout=180)
        return Path(tmp, "t.docx").read_bytes()


def pdf_to_docx(pdf: bytes) -> bytes:
    """PDF → DOCX. ValueError (message affichable) si le PDF est vide, scanné ou illisible."""
    try:
        has_text = _has_text(pdf)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Template PDF illisible : {exc}") from exc
    if not has_text:
        raise ValueError("Ce template PDF ne contient aucun texte (document scanné ?). Fournissez un PDF "
                         "avec texte sélectionnable ou un fichier .docx.")
    errors = []
    for convert in (_with_pdf2docx, _with_libreoffice):
        try:
            out = convert(pdf)
            if out:
                return out
        except Exception as exc:  # noqa: BLE001 — essaie le convertisseur suivant
            errors.append(f"{convert.__name__}: {exc}")
            logger.warning("Conversion PDF→DOCX échouée (%s)", errors[-1])
    raise ValueError("Impossible de convertir le template PDF en DOCX : " + "; ".join(errors))


def load_template(filename: str | None, data: bytes) -> tuple[bytes, str, list[str]]:
    """(docx_bytes, nom .docx, avertissements) pour un template .docx ou .pdf."""
    if is_pdf(filename, data):
        name = Path(filename or "template.pdf").with_suffix(".docx").name
        return pdf_to_docx(data), name, [PDF_WARNING]
    return data, filename or "template.docx", []


def load_layout(filename: str | None, data: bytes):
    """Plan de mise en page d'un template PDF (``pdf_layout.LayoutSpec``) ou None : template .docx, PDF scanné ou
    PDF dont les rubriques ne sont pas reconnues (on retombe alors sur la conversion PDF→DOCX)."""
    if not is_pdf(filename, data):
        return None
    try:
        from app.services.template.pdf.pdf_layout import analyze_pdf  # noqa: PLC0415
        return analyze_pdf(data)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Analyse de mise en page impossible : %s", exc)
        return None
