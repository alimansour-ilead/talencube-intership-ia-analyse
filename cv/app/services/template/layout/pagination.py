"""
pagination.py — pagination : estimation indicative AVANT rendu, contrôle réel APRÈS rendu PDF.

Limites à garder en tête :
- python-docx ne mesure rien : il lit/écrit du XML. Le nombre de pages dépend de la police réellement
  installée, des marges, des tableaux, des zones de texte, du moteur (Word ≠ LibreOffice). Il n'existe
  aucun moyen fiable de le connaître sans rendre le document.
- estimate_pages() est un ordre de grandeur calculé à partir du volume de texte. Il ne garantit rien
  et ne doit servir qu'à (1) détecter une pagination aberrante, (2) informer l'utilisateur.
- Le contrôle de référence est analyze_pdf() / check_docx_layout() sur le PDF rendu.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from io import BytesIO

from docx import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# Hypothèses d'une mise en page de CV courante (corps ≈ 8,5–9 pt, marges ≈ 0,6").
CHARS_PER_LINE = 105
LINES_PER_PAGE = 58
BLANK_INK_RATIO = 0.002  # moins de 0,2 % de pixels non blancs dans la zone de corps


@dataclass
class PageEstimate:
    low: int
    high: int
    lines: int
    basis: str = (
        "Estimation indicative fondée sur le volume de texte (≈105 caractères/ligne, ≈58 lignes/page). "
        "Le nombre réel de pages ne se connaît qu'après rendu PDF."
    )


def _lines(text: str, per_line: int = CHARS_PER_LINE) -> int:
    text = (text or "").strip()
    return max(1, math.ceil(len(text) / per_line)) if text else 0


def estimate_pages(cv, cover_pages: int = 0) -> PageEstimate:
    """Pagination indicative d'après le contenu du candidat (et non d'après le template).

    `cover_pages` : nombre de pages de garde conçues (tableaux) conservées par le template."""
    data = cv.model_dump() if hasattr(cv, "model_dump") else dict(cv)
    n = 4  # titre de section + en-tête
    n += _lines(data.get("summary", ""))
    for exp in data.get("experiences", []):
        n += 3  # entreprise, poste, période/lieu
        n += 1 if exp.get("project") else 0
        n += 1 if exp.get("domain") else 0
        n += sum(_lines(h, 95) for h in exp.get("highlights", []))
        n += _lines(exp.get("environment", ""))
        n += 1  # espace entre expériences
    n += 2 + len(data.get("education", []))
    n += 2 + sum(_lines(f"{c.get('category', '')} {c.get('items', '')}", 80)
                 for c in data.get("skills_by_category", []))
    n += len(data.get("languages", [])) + len(data.get("certifications", []))
    body_pages = n / LINES_PER_PAGE
    low = max(1, math.floor(body_pages * 0.85 + 0.999)) + cover_pages
    high = max(low, math.ceil(body_pages * 1.25)) + cover_pages
    return PageEstimate(low=low, high=high, lines=n)


# --------------------------------------------------------------------------- #
# Analyse du PDF rendu
# --------------------------------------------------------------------------- #
@dataclass
class PdfReport:
    page_count: int
    blank_pages: list[int] = field(default_factory=list)  # numéros de pages, à partir de 1
    body_chars: list[int] = field(default_factory=list)
    method: str = ""
    notes: list[str] = field(default_factory=list)
    pdf: bytes | None = field(default=None, repr=False)  # PDF rendu (réutilisable par l'appelant)


def _margins_pt(docx_bytes: bytes | None) -> tuple[float, float]:
    if not docx_bytes:
        return 36.0, 36.0
    try:
        section = Document(BytesIO(docx_bytes)).sections[0]
        return (float(section.top_margin or 0) / 12700, float(section.bottom_margin or 0) / 12700)
    except Exception:  # noqa: BLE001
        return 36.0, 36.0


def _body_text_chars(page, top_pt: float, bottom_pt: float) -> int:
    """Caractères situés dans la zone de corps (hors marges haute et basse = en-tête / pied de page)."""
    height = float(page.mediabox.height)
    count = 0

    def visitor(text, cm, tm, font_dict, font_size):  # noqa: ANN001
        nonlocal count
        if not text or not text.strip():
            return
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        if bottom_pt + 2 <= y <= height - top_pt - 2:
            count += len(text.strip())

    page.extract_text(visitor_text=visitor)
    return count


def _ink_ratio(pdf_bytes: bytes, index: int, top_pt: float, bottom_pt: float) -> float | None:
    try:
        from pdf2image import convert_from_bytes  # noqa: PLC0415
    except ImportError:
        return None
    try:
        dpi = 40
        img = convert_from_bytes(pdf_bytes, dpi=dpi, first_page=index + 1, last_page=index + 1)[0].convert("L")
    except Exception:  # noqa: BLE001 — poppler absent
        return None
    w, h = img.size
    top = int(top_pt / 72 * dpi)
    bottom = h - int(bottom_pt / 72 * dpi)
    band = img.crop((0, max(0, top), w, max(top + 1, bottom)))
    hist = band.histogram()  # 256 niveaux de gris
    dark = sum(hist[:245])
    return dark / max(1, band.width * band.height)


def analyze_pdf(pdf_bytes: bytes, docx_bytes: bytes | None = None) -> PdfReport:
    """Nombre réel de pages et pages « blanches » (aucun texte ni encre dans la zone de corps).

    Heuristique : l'en-tête et le pied de page se répètent sur chaque page, donc une page ne contenant
    que cela est considérée comme blanche. Une page ne contenant qu'une image ou une forme n'est PAS
    blanche (contrôle par pixels si pdf2image/poppler est disponible)."""
    reader = PdfReader(BytesIO(pdf_bytes))
    top_pt, bottom_pt = _margins_pt(docx_bytes)
    report = PdfReport(page_count=len(reader.pages), method="texte (pypdf)")
    for i, page in enumerate(reader.pages):
        chars = _body_text_chars(page, top_pt, bottom_pt)
        report.body_chars.append(chars)
        if chars > 0:
            continue
        ink = _ink_ratio(pdf_bytes, i, top_pt, bottom_pt)
        if ink is None:
            has_images = False
            try:
                has_images = bool(list(page.images))
            except Exception:  # noqa: BLE001
                pass
            if not has_images:
                report.blank_pages.append(i + 1)
        elif ink < BLANK_INK_RATIO:
            report.blank_pages.append(i + 1)
            report.method = "texte + pixels"
        else:
            report.method = "texte + pixels"
    return report


def check_docx_layout(docx_bytes: bytes) -> PdfReport:
    """Rend le DOCX en PDF (Word/LibreOffice) puis analyse le PDF."""
    from app.services.template.templating.template_engine import convert_docx_to_pdf  # noqa: PLC0415

    pdf = convert_docx_to_pdf(docx_bytes)
    report = analyze_pdf(pdf, docx_bytes)
    report.pdf = pdf
    return report


def repair_blank_pages(docx_bytes: bytes, max_rounds: int = 2) -> tuple[bytes, PdfReport, list[str]]:
    """Contrôle le rendu ; si des pages blanches subsistent, applique une passe plus stricte
    (retrait de tous les sauts de page, section finale continue) puis recontrôle.

    Retourne (docx, rapport PDF final, journal). Ne prétend jamais que c'est réparé : lire
    `rapport.blank_pages`."""
    from app.services.template.layout.docx_layout import LayoutOptions, apply_layout_policy  # noqa: PLC0415

    log: list[str] = []
    current = docx_bytes
    report = check_docx_layout(current)
    for round_no in range(1, max_rounds + 1):
        if not report.blank_pages:
            break
        log.append(f"Tour {round_no} : pages blanches {report.blank_pages} sur {report.page_count} — passe stricte.")
        document = Document(BytesIO(current))
        apply_layout_policy(document, LayoutOptions(page_break_policy="none", max_paragraph_gap_pt=4.0))
        out = BytesIO()
        document.save(out)
        current = out.getvalue()
        report = check_docx_layout(current)
    if report.blank_pages:
        log.append(f"Pages blanches restantes : {report.blank_pages}. Vérification manuelle nécessaire.")
    return current, report, log
