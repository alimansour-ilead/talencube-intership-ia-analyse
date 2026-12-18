"""
parsers.py — extraction de texte des CV (PDF, DOCX, TXT/MD).

Améliorations par rapport à la version précédente :
- DOCX : lecture dans l'ORDRE du document (paragraphes et tableaux mélangés), zones de texte, tableaux
  imbriqués, contrôles de contenu, en-têtes/pieds de page, sans doublons (cellules fusionnées,
  copies mc:Fallback des zones de texte) ; URL des hyperlinks (LinkedIn, GitHub...) ajoutées.
- PDF : PDF chiffré géré, erreur claire pour un PDF scanné (sans texte), tolérance aux pages
  illisibles, liens cliquables récupérés, lignes d'en-tête/pied répétées sur chaque page retirées,
  coupures de mots en fin de ligne recollées, ligatures normalisées.
- TXT/MD : détection de l'encodage (UTF-8, UTF-8 BOM, UTF-16, cp1252).
- Nettoyage commun : puces normalisées, caractères de contrôle supprimés, espaces et lignes vides compactés.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

MAX_FILE_BYTES = 15 * 1024 * 1024
MIN_USEFUL_CHARS = 40
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
MC_ALT = f"{{{MC_NS}}}AlternateContent"
MC_CHOICE = f"{{{MC_NS}}}Choice"
MC_FALLBACK = f"{{{MC_NS}}}Fallback"
W_P, W_TBL, W_TR, W_TC = qn("w:p"), qn("w:tbl"), qn("w:tr"), qn("w:tc")
W_SDT, W_SDT_CONTENT, W_TXBX = qn("w:sdt"), qn("w:sdtContent"), qn("w:txbxContent")

BULLET_RE = re.compile(r"^[ \t]*[•▪■●◦‣∙·➢➤►▸◆○❖✓✔*–—-]+[ \t]+", re.MULTILINE)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\u2060\ufeff]")
CID_RE = re.compile(r"\(cid:\d+\)")
HYPHEN_BREAK_RE = re.compile(r"(?<=[a-zà-öø-ÿ])-\n(?=[a-zà-öø-ÿ])")


# --------------------------------------------------------------------------- #
# Nettoyage commun
# --------------------------------------------------------------------------- #
def _clean_text(text: str, *, fix_hyphens: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures « ﬁ » → « fi », espaces insécables...
    text = CONTROL_RE.sub("", text)
    text = CID_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    if fix_hyphens:
        text = HYPHEN_BREAK_RE.sub("", text)
    text = BULLET_RE.sub("- ", text)
    lines = [re.sub(r"[ \u00a0]{2,}", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def _pdf_links(reader: PdfReader) -> list[str]:
    links: list[str] = []
    for page in reader.pages:
        try:
            for annot in page.get("/Annots") or []:
                obj = annot.get_object()
                action = obj.get("/A")
                uri = action.get_object().get("/URI") if action is not None else None
                if uri:
                    links.append(str(uri))
        except Exception:  # noqa: BLE001 — un lien illisible ne doit jamais bloquer l'extraction
            continue
    return _dedupe_keep_order(links)


def _drop_repeated_page_lines(pages: list[str]) -> list[str]:
    """Retire les lignes courtes répétées sur la plupart des pages (en-têtes, pieds, copyright)
    en les conservant sur la première page."""
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({ln.strip() for ln in page.split("\n") if 3 <= len(ln.strip()) <= 120})
    threshold = max(3, int(len(pages) * 0.6))
    repeated = {ln for ln, n in counts.items() if n >= threshold}
    cleaned = []
    for i, page in enumerate(pages):
        if i == 0:
            cleaned.append(page)
        else:
            cleaned.append("\n".join(ln for ln in page.split("\n") if ln.strip() not in repeated))
    return cleaned


def _ocr_pdf(content: bytes, *, language: str = "fra+eng") -> str:
    """OCR de secours pour un PDF scanné, appelé seulement si l'extraction native échoue."""
    tesseract = shutil.which("tesseract")
    if not tesseract:
        raise ValueError(
            "Ce PDF semble être un scan sans texte sélectionnable. "
            "Installez Tesseract OCR avec la langue française puis réessayez."
        )
    try:
        from pdf2image import convert_from_bytes
    except ImportError as exc:
        raise ValueError(
            "La lecture OCR nécessite pdf2image. Lancez : pip install -r requirements.txt"
        ) from exc
    try:
        pages = convert_from_bytes(content, dpi=220, fmt="png", thread_count=1)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "Impossible de convertir le PDF en images pour l'OCR. Vérifiez que Poppler est installé."
        ) from exc

    chunks: list[str] = []
    with tempfile.TemporaryDirectory(prefix="cv-ocr-") as tmpdir:
        for index, page in enumerate(pages, start=1):
            image_path = Path(tmpdir) / f"page-{index}.png"
            page.save(image_path, "PNG")
            try:
                result = subprocess.run(
                    [tesseract, str(image_path), "stdout", "-l", language, "--psm", "3"],
                    capture_output=True, text=True, timeout=90, check=False,
                )
            except subprocess.TimeoutExpired:
                continue
            if result.returncode == 0 and result.stdout.strip():
                chunks.append(result.stdout)
    text = _clean_text("\n\n".join(chunks), fix_hyphens=True)
    if len(text) < MIN_USEFUL_CHARS:
        raise ValueError(
            "L'OCR n'a pas réussi à récupérer suffisamment de texte dans ce PDF. "
            "Utilisez une meilleure résolution ou un PDF exporté depuis Word."
        )
    return text


def _extract_pdf(filename: str, content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"Le PDF '{filename}' est protégé par un mot de passe.")
        pages: list[str] = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 — une page illisible n'empêche pas les autres
                pages.append("")
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Impossible de lire le PDF '{filename}' : {exc}") from exc

    pages = _drop_repeated_page_lines([_clean_text(p, fix_hyphens=True) for p in pages])
    text = "\n\n".join(p for p in pages if p)
    if len(text) < MIN_USEFUL_CHARS:
        text = _ocr_pdf(content, language=os.getenv("OCR_LANG", "fra+eng").strip() or "fra+eng")
    links = _pdf_links(reader)
    if links:
        text += "\n\nLiens du document :\n" + "\n".join(links[:20])
    return text


# --------------------------------------------------------------------------- #
# DOCX
# --------------------------------------------------------------------------- #
def _paragraph_text(p_el, parent) -> str:
    return Paragraph(p_el, parent).text.strip()


def _walk(el, parent) -> list[str]:
    """Lignes de texte d'un élément, dans l'ordre du document."""
    lines: list[str] = []
    for child in el:
        tag = child.tag
        if tag == W_P:
            text = _paragraph_text(child, parent)
            if text:
                lines.append(text)
            # zones de texte ancrées dans ce paragraphe (hors copies Fallback)
            for box in child.iter(W_TXBX):
                if not any(a.tag == MC_FALLBACK for a in box.iterancestors()):
                    lines.extend(_walk(box, parent))
        elif tag == W_TBL:
            lines.extend(_walk_table(child, parent))
        elif tag == W_SDT:
            content = child.find(W_SDT_CONTENT)
            if content is not None:
                lines.extend(_walk(content, parent))
        elif tag == MC_ALT:
            choice = child.find(MC_CHOICE)
            lines.extend(_walk(choice if choice is not None else child, parent))
        elif tag == MC_FALLBACK:
            continue
        elif tag in (qn("w:ins"), qn("w:smartTag"), qn("w:customXml")):
            lines.extend(_walk(child, parent))
    return lines


def _walk_table(tbl, parent) -> list[str]:
    lines: list[str] = []
    for tr in tbl.findall(W_TR):
        cells = [_walk(tc, parent) for tc in tr.findall(W_TC)]  # w:tc brut : pas de doublon de fusion
        cells = [c for c in cells if c]
        if not cells:
            continue
        if all(len(c) == 1 for c in cells):
            lines.append(" | ".join(c[0] for c in cells))  # ligne de tableau « simple »
        else:
            for c in cells:  # mise en page à colonnes : cellule par cellule
                lines.extend(c)
    return lines


def _docx_hyperlinks(doc: Document) -> list[str]:
    links = []
    for rel in doc.part.rels.values():
        if rel.reltype.endswith("/hyperlink") and rel.is_external:
            links.append(str(rel.target_ref))
    return _dedupe_keep_order(links)


def _extract_docx(filename: str, content: bytes) -> str:
    try:
        doc = Document(BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Impossible de lire le DOCX '{filename}' : {exc}") from exc

    header_lines: list[str] = []
    footer_lines: list[str] = []
    for section in doc.sections:
        for hf, bucket in ((section.header, header_lines), (section.footer, footer_lines)):
            if not hf.is_linked_to_previous:
                bucket.extend(_walk(hf._element, hf))

    body = _walk(doc.element.body, doc)
    all_lines = _dedupe_keep_order(header_lines) + body + _dedupe_keep_order(footer_lines)
    text = _clean_text("\n".join(all_lines))

    links = [u for u in _docx_hyperlinks(doc) if u not in text]
    if links:
        text += "\n\nLiens du document :\n" + "\n".join(links[:20])
    if len(text) < MIN_USEFUL_CHARS:
        raise ValueError(f"Le DOCX '{filename}' ne contient pas de texte exploitable.")
    return text


# --------------------------------------------------------------------------- #
# TXT / MD
# --------------------------------------------------------------------------- #
def _decode_text(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16", errors="replace")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace")


def _extract_text_file(filename: str, content: bytes) -> str:
    text = _clean_text(_decode_text(content))
    if len(text) < MIN_USEFUL_CHARS:
        raise ValueError(f"Le fichier '{filename}' est vide ou trop court pour être un CV.")
    return text


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def extract_text_from_file(filename: str, content: bytes) -> str:
    """Extrait le texte d'un CV (PDF, DOCX, TXT ou MD). Lève ValueError avec un message clair."""
    ext = Path(filename).suffix.lower()

    if ext == ".doc":
        raise ValueError(
            f"Le format .doc n'est pas supporté ('{filename}'). Enregistrez le fichier en .docx ou en PDF."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format de fichier non supporté pour '{filename}'. Utilisez PDF, DOCX, TXT ou MD."
        )
    if not content:
        raise ValueError(f"Le fichier '{filename}' est vide.")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(
            f"Le fichier '{filename}' dépasse {MAX_FILE_BYTES // (1024 * 1024)} Mo."
        )

    if ext == ".pdf":
        return _extract_pdf(filename, content)
    if ext == ".docx":
        return _extract_docx(filename, content)
    return _extract_text_file(filename, content)
