"""
template_engine.py — génération du CV au format DOCX / PDF.

Trois chemins, dans cet ordre :
1. Template avec balises Jinja2 ({{ ... }})  → docxtpl (avec échappement XML, repli si les balises sont cassées) ;
2. Template DOCX sans balises               → remplissage « en place » (app/template_filler.py) ;
3. Pas de template DOCX                      → CV I-Lead généré de zéro (build_ilead_cv).
"""

from __future__ import annotations

from datetime import datetime

import logging
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from io import BytesIO
from dataclasses import dataclass, field
from pathlib import Path

from app.config.paths import SAMPLE_TEMPLATE_FILE
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.text.run import Run

try:
    from docxtpl import DocxTemplate
except ImportError:
    DocxTemplate = None

logger = logging.getLogger(__name__)

OUTPUT = str(SAMPLE_TEMPLATE_FILE)

BLUE = "2998B8"
DARK_BLUE = "1D6F89"
ORANGE = "F2A23A"
LIGHT_GREY = "F1F1F1"
DARK_GREY = "555555"
WHITE = "FFFFFF"


# --------------------------------------------------------------------------- #
# Aides de mise en forme DOCX
# --------------------------------------------------------------------------- #
def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge in kwargs:
            edge_data = kwargs.get(edge)
            tag = f"w:{edge}"
            element = tc_borders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tc_borders.append(element)
            for key in ["val", "sz", "space", "color"]:
                if key in edge_data:
                    element.set(qn("w:" + key), str(edge_data[key]))


def set_cell_margins(cell, top=90, start=100, bottom=90, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    # « left/right » (et non « start/end ») : mieux supporté par Word 2007-2010 et LibreOffice.
    for margin, value in (("top", top), ("left", start), ("bottom", bottom), ("right", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, width_inches):
    cell.width = Inches(width_inches)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_run(run, size=9, color=DARK_GREY, bold=False, italic=False):
    run.font.name = "Arial"
    # Force aussi la police East-Asian / complexe pour que Word n'en substitue pas une autre.
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), "Arial")
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold = bold
    run.italic = italic


def add_text(paragraph, text, size=9, color=DARK_GREY, bold=False, italic=False):
    run = paragraph.add_run(text)
    set_run(run, size, color, bold, italic)
    return run


def add_bullet(cell, text):
    p = cell.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.left_indent = Inches(0.08)
    add_text(p, text, 8.3, DARK_GREY)


def add_sidebar_section(cell, title, lines):
    is_first = len(cell.paragraphs) == 1 and not cell.paragraphs[0].text
    p = cell.paragraphs[0] if is_first else cell.add_paragraph()
    p.paragraph_format.space_before = Pt(0 if is_first else 6)
    p.paragraph_format.space_after = Pt(1)
    add_text(p, title.upper(), 8.5, DARK_BLUE, True)
    for line in lines:
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_text(p, line, 8.2, DARK_GREY)


def add_section_title(doc, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    icon = "💼" if "EXP" in title.upper() else "⚙"
    add_text(p, f" {icon} ", 11, ORANGE, True)
    add_text(p, "  ┃  ", 12, ORANGE, True)
    add_text(p, title.upper(), 12, DARK_BLUE, True)
    return p


def add_experience(doc, company, role, project, domain, bullets, environment):
    """Bloc d'expérience. Les champs vides ne produisent AUCUNE ligne (pas de texte inventé)."""
    header_tbl = doc.add_table(rows=1, cols=1)
    header_tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    header_tbl.autofit = False
    hcell = header_tbl.rows[0].cells[0]
    set_cell_width(hcell, 6.8)
    set_cell_shading(hcell, LIGHT_GREY)
    set_cell_margins(hcell, top=60, start=120, bottom=60, end=100)
    set_cell_border(hcell, left={"val": "single", "sz": 24, "color": ORANGE})
    p = hcell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    add_text(p, (company or role or "").upper(), 10, DARK_BLUE, True)
    if company and role:
        p = hcell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        add_text(p, role, 8.5, DARK_GREY, True)

    if project:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        add_text(p, project, 9, DARK_BLUE, True)
    if domain:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_text(p, f"Domaine : {domain}", 8.2, DARK_GREY, False, True)

    for bullet in bullets:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.first_line_indent = Inches(-0.14)  # retrait suspendu : le texte s'aligne après la puce
        add_text(p, "•  ", 8.3, ORANGE, True)
        add_text(p, bullet, 8.3, DARK_GREY)

    if environment:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(0)
        add_text(p, "Environnement : ", 8.2, DARK_BLUE, True)
        add_text(p, environment, 8.2, DARK_GREY)


def add_header_footer(section, full_name="", phone="", email=""):
    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(p, "I-Lead Consulting", 14, DARK_BLUE, True)
    p = header.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(p, "Au coeur de l'innovation", 8.5, BLUE)
    if full_name or phone:
        p = header.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_text(p, "✆  ", 10, BLUE, True)
        add_text(p, full_name or "", 8.5, DARK_BLUE, True)
        if phone:
            add_text(p, f"   |   Tél : {phone}", 8.5, BLUE)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(fp, email or "contact@i-leadconsulting.com", 8.5, DARK_BLUE)
    fp2 = footer.add_paragraph()
    fp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(
        fp2,
        f"© Copyright I-LEAD Consulting {datetime.now().year}. Reproduction et diffusion interdites sans accord écrit préalable.",
        7.5,
        DARK_GREY,
    )


# --------------------------------------------------------------------------- #
# Conversion DOCX → PDF
# --------------------------------------------------------------------------- #
def _find_libreoffice() -> str | None:
    found = shutil.which("libreoffice") or shutil.which("soffice")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ):
        if Path(candidate).exists():
            return candidate
    return None


def convert_docx_to_pdf(docx_bytes: bytes) -> bytes:
    """DOCX → PDF. Windows : Word (docx2pdf) puis LibreOffice en repli ; Linux/macOS : LibreOffice."""
    with tempfile.TemporaryDirectory() as tmpdir:
        docx_path = Path(tmpdir) / "cv.docx"
        pdf_path = Path(tmpdir) / "cv.pdf"
        docx_path.write_bytes(docx_bytes)
        errors: list[str] = []

        if os.name == "nt":
            com_ready = False
            try:
                # FastAPI exécute les routes synchrones dans des threads : COM doit y être initialisé.
                import pythoncom  # type: ignore

                pythoncom.CoInitialize()
                com_ready = True
            except ImportError:
                pass
            try:
                from docx2pdf import convert

                convert(str(docx_path), str(pdf_path))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Word/docx2pdf : {exc}")
            finally:
                if com_ready:
                    pythoncom.CoUninitialize()

        if not pdf_path.exists():
            libreoffice = _find_libreoffice()
            if libreoffice is None:
                raise RuntimeError(
                    "Conversion PDF impossible : installez Microsoft Word (+ docx2pdf) ou LibreOffice. "
                    + " ".join(errors)
                )
            profile = (Path(tmpdir) / "lo_profile").as_uri()  # profil isolé : évite les verrous entre requêtes
            try:
                subprocess.run(
                    [
                        libreoffice,
                        f"-env:UserInstallation={profile}",
                        "--headless",
                        "--convert-to",
                        "pdf",
                        "--outdir",
                        tmpdir,
                        str(docx_path),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("La conversion LibreOffice a dépassé 120 secondes.") from exc
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Échec de la conversion LibreOffice : {detail}") from exc

        if not pdf_path.exists():
            raise RuntimeError("La conversion DOCX vers PDF n'a pas produit de fichier. " + " ".join(errors))
        return pdf_path.read_bytes()


def _strip_forced_page_breaks(docx_bytes: bytes) -> bytes:
    """Conservé pour compatibilité. L'ancienne version supprimait par expression régulière TOUS les
    sauts de page, keepNext, keepLines et docGrid de tous les fichiers XML (y compris styles.xml) :
    sections et mise en page du template détruites, titres orphelins en bas de page. Elle délègue
    désormais à docx_layout (suppression ciblée des seuls sauts superflus)."""
    return _apply_layout_bytes(docx_bytes)


def _apply_layout_bytes(docx_bytes: bytes, options=None):
    from app.services.template.layout.docx_layout import apply_layout_policy  # noqa: PLC0415

    document = Document(BytesIO(docx_bytes))
    apply_layout_policy(document, options)
    out = BytesIO()
    document.save(out)
    return out.getvalue()


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def _to_dict(cv_data) -> dict:
    if hasattr(cv_data, "model_dump"):
        return cv_data.model_dump()
    if isinstance(cv_data, dict):
        return dict(cv_data)
    return vars(cv_data)


def _s(value) -> str:
    return str(value).strip() if value is not None else ""


def _split_name(full_name: str) -> tuple[str, str]:
    parts = full_name.split()
    if len(parts) < 2:
        return full_name, ""
    return " ".join(parts[:-1]), parts[-1].upper()


def _initials(full_name: str) -> str:
    return "".join(part[0].upper() for part in full_name.replace("-", " ").split()[:3] if part)


# --------------------------------------------------------------------------- #
# CV I-Lead généré de zéro (repli quand il n'y a pas de template .docx)
# --------------------------------------------------------------------------- #
def build_ilead_cv(cv_data) -> bytes:
    """Construit un CV au format I-Lead à partir des données TailoredCV."""
    data = _to_dict(cv_data)
    full_name = _s(data.get("full_name")) or "Candidat"
    target_title = _s(data.get("target_title")) or "Consultant"
    experience_years = _s(data.get("experience_years"))
    sectors = _s(data.get("sectors"))
    email = _s(data.get("email"))
    phone = _s(data.get("phone"))
    location = _s(data.get("location"))
    summary = _s(data.get("summary")).replace("**", "")
    key_figures = data.get("key_figures") or []
    skills = data.get("skills") or []
    key_skills = data.get("key_skills") or skills[:6]
    speciality = _s(data.get("speciality")) or " · ".join(skills[:3])
    skills_by_category = data.get("skills_by_category") or []
    experiences = data.get("experiences") or []
    education = data.get("education") or []
    languages = data.get("languages") or []
    certifications = data.get("certifications") or []

    doc = Document()
    doc.core_properties.title = f"CV - {full_name}"
    doc.core_properties.author = full_name
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)
    add_header_footer(section, full_name=full_name, phone=phone, email=email)

    # Page 1 : bandeau
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    cell = banner.cell(0, 0)
    set_cell_shading(cell, BLUE)
    set_cell_margins(cell, top=120, start=180, bottom=120, end=180)
    add_text(cell.paragraphs[0], _initials(full_name) or "CV", 9, WHITE, True)
    add_text(cell.add_paragraph(), target_title, 15, WHITE, True)
    add_text(
        cell.add_paragraph(),
        f"{experience_years} d'expérience" if experience_years else full_name,
        10,
        WHITE,
    )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(1)
    spacer.add_run().font.size = Pt(1)

    layout = doc.add_table(rows=1, cols=2)
    layout.alignment = WD_TABLE_ALIGNMENT.CENTER
    layout.autofit = False
    left, right = layout.rows[0].cells
    set_cell_width(left, 2.05)
    set_cell_width(right, 4.75)
    set_cell_shading(left, LIGHT_GREY)
    set_cell_margins(left, top=120, start=130, bottom=100, end=130)
    set_cell_margins(right, top=80, start=170, bottom=80, end=80)
    left.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    right.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP

    profil_lines = [f"Rôle : {target_title}"]
    if experience_years:
        profil_lines.append(f"Expérience : {experience_years}")
    if speciality:
        profil_lines.append(f"Spécialité : {speciality}")
    if sectors:
        profil_lines.append(f"Secteurs : {sectors}")
    if location:
        profil_lines.append(f"Localisation : {location}")
    add_sidebar_section(left, "Profil express", profil_lines)

    if key_skills:
        add_sidebar_section(left, "Compétences clés", [f"▪ {k}" for k in key_skills[:8]])

    if education:
        edu_lines = [
            " — ".join(p for p in (_s(e.get("year")), _s(e.get("degree")), _s(e.get("institution"))) if p)
            for e in education[:4]
        ]
        add_sidebar_section(left, "Formation", [ln for ln in edu_lines if ln])

    if languages:
        add_sidebar_section(left, "Langues", languages)

    first_right = True

    def right_title(text, size, space_before):
        nonlocal first_right
        p = right.paragraphs[0] if first_right else right.add_paragraph()
        p.paragraph_format.space_before = Pt(0 if first_right else space_before)
        p.paragraph_format.space_after = Pt(1)
        first_right = False
        add_text(p, text, size, DARK_BLUE, True)

    if summary:
        right_title("SYNTHÈSE", 12, 2)
        p = right.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1)
        add_text(p, summary, 8.8, DARK_GREY)

    figures = [f for f in key_figures[:6] if _s(f.get("value"))]
    if figures:
        right_title("EN CHIFFRES", 10, 6)
        cols = 3
        rows = (len(figures) + cols - 1) // cols
        fig_table = right.add_table(rows=rows, cols=cols)
        fig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        fig_table.autofit = False
        for idx, fig in enumerate(figures):
            r, c = divmod(idx, cols)
            cell_fig = fig_table.cell(r, c)
            set_cell_width(cell_fig, 1.5)
            set_cell_margins(cell_fig, top=60, start=60, bottom=60, end=60)
            set_cell_border(
                cell_fig,
                top={"val": "single", "sz": 6, "color": ORANGE},
                bottom={"val": "single", "sz": 4, "color": "D9D9D9"},
            )
            p_val = cell_fig.paragraphs[0]
            p_val.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_text(p_val, _s(fig.get("value")), 11, DARK_BLUE, True)
            p_lbl = cell_fig.add_paragraph()
            p_lbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_text(p_lbl, _s(fig.get("label")), 7.8, DARK_GREY)

    parcours = [
        (_s(e.get("period")), " — ".join(x for x in (_s(e.get("company")), _s(e.get("role"))) if x))
        for e in experiences[:12]
    ]
    parcours = [(per, desc) for per, desc in parcours if per or desc]
    if parcours:
        right_title("PARCOURS", 11, 6)
        parcours_tbl = right.add_table(rows=0, cols=2)
        parcours_tbl.autofit = False
        for period, desc in parcours:
            row_cells = parcours_tbl.add_row().cells
            set_cell_width(row_cells[0], 1.25)
            set_cell_width(row_cells[1], 3.35)
            set_cell_margins(row_cells[0], top=25, start=0, bottom=25, end=60)
            set_cell_margins(row_cells[1], top=25, start=0, bottom=25, end=0)
            add_text(row_cells[0].paragraphs[0], period, 8.2, DARK_BLUE, True)
            add_text(row_cells[1].paragraphs[0], desc, 8.2, DARK_GREY)

    # Pages d'expériences
    if experiences:
        add_section_title(doc, "Expériences professionnelles")
        for exp in experiences:
            project = " | ".join(
                x for x in (_s(exp.get("project")), _s(exp.get("period")), _s(exp.get("location"))) if x
            )
            add_experience(
                doc,
                _s(exp.get("company")),
                _s(exp.get("role")),
                project,
                _s(exp.get("domain")),
                [_s(h) for h in (exp.get("highlights") or []) if _s(h)],
                _s(exp.get("environment")),
            )

    # Compétences, formation complète et certifications
    rows_data = [
        (_s(item.get("category")), _s(item.get("items")))
        for item in skills_by_category
        if _s(item.get("category")) or _s(item.get("items"))
    ]
    if not rows_data and skills:
        chunk = 5
        rows_data = [
            (f"Compétences {i // chunk + 1}", " • ".join(skills[i : i + chunk]))
            for i in range(0, len(skills), chunk)
        ]
    if rows_data:
        add_section_title(doc, "Compétences")
        skills_table = doc.add_table(rows=0, cols=2)
        skills_table.alignment = WD_TABLE_ALIGNMENT.LEFT
        skills_table.autofit = False
        for cat, vals in rows_data:
            cells = skills_table.add_row().cells
            for idx, c in enumerate(cells):
                set_cell_width(c, 2.25 if idx == 0 else 4.0)
                set_cell_margins(c, top=80, start=100, bottom=80, end=100)
                set_cell_border(c, bottom={"val": "single", "sz": 4, "color": "D9D9D9"})
            set_cell_shading(cells[0], LIGHT_GREY)
            add_text(cells[0].paragraphs[0], cat, 8.3, DARK_BLUE, True)
            add_text(cells[1].paragraphs[0], vals, 8.3, DARK_GREY)

    if len(education) > 4 or certifications:
        if len(education) > 4:
            add_section_title(doc, "Formation")
            for e in education:
                line = " — ".join(p for p in (_s(e.get("year")), _s(e.get("degree")), _s(e.get("institution"))) if p)
                if line:
                    add_text(doc.add_paragraph(style="List Bullet"), line, 8.5, DARK_GREY)
        if certifications:
            add_section_title(doc, "Certifications")
            for cert in certifications:
                add_text(doc.add_paragraph(style="List Bullet"), cert, 8.5, DARK_GREY)

    output = BytesIO()
    doc.save(output)
    return output.getvalue()


# --------------------------------------------------------------------------- #
# Rendu à partir d'un template
# --------------------------------------------------------------------------- #
def _docx_has_jinja_markers(document: Document) -> bool:
    """Cherche {{ ou {% dans le corps (tableaux et zones de texte inclus) et les en-têtes/pieds."""
    roots = [document.element.body]
    for section in document.sections:
        for hf in (section.header, section.footer):
            if not hf.is_linked_to_previous:
                roots.append(hf._element)
    for root in roots:
        for p in root.iter(qn("w:p")):
            text = "".join(t.text or "" for t in p.iter(qn("w:t")))
            if "{{" in text or "{%" in text:
                return True
    return False


def _is_sample_template(document: Document) -> bool:
    """Reconnaît le template exemple téléchargé par l'application."""
    text = "\n".join(
        p.text for p in document.paragraphs
    ) + "\n" + "\n".join(
        cell.text for table in document.tables for row in table.rows for cell in row.cells
    )
    markers = ("[RÉFÉRENCE / CODE DE LA MISSION]", "[DOMAINE 1]", "[NOM PRÉNOM]")
    return sum(marker in text for marker in markers) >= 2


def _fill_in_place(document: Document, cv_data, api_key, model) -> bytes | None:
    try:
        from app.services.template.templating.template_filler import fill_template_in_place
    except ImportError:  # exécution hors du paquet `app`
        from template_filler import fill_template_in_place
    return fill_template_in_place(document, cv_data, api_key=api_key, model=model)


def _build_jinja_context(cv_data) -> dict:
    context = _to_dict(cv_data)
    context["summary"] = _s(context.get("summary")).replace("**", "")
    full_name = _s(context.get("full_name"))
    first, last = _split_name(full_name)
    context.setdefault("first_name", first)
    context.setdefault("last_name", last)
    context.setdefault("initials", _initials(full_name))
    context.setdefault("skills_text", " • ".join(context.get("skills") or []))
    context.setdefault("key_skills_text", " • ".join(context.get("key_skills") or []))
    context.setdefault("languages_text", " • ".join(context.get("languages") or []))
    context.setdefault("certifications_text", " • ".join(context.get("certifications") or []))
    return context


def _compact_docx_spacing(docx_bytes: bytes) -> bytes:
    """Conservé pour compatibilité : plafonne les espacements et retire les paragraphes réellement
    vides (docx_layout). L'ancienne version mettait TOUS les interlignes à 1.0 — ce qui annulait la
    réduction à 1 pt des paragraphes « collapsés » et les rendait de nouveau hauts d'une ligne —,
    supprimait les paragraphes vides entre deux tableaux (qui fusionnent alors dans Word) et ceux
    portant un saut de section."""
    return _apply_layout_bytes(docx_bytes)


def _fit_docx_to_page_limit(docx_bytes: bytes, page_limit: int) -> bytes:
    """Réduit progressivement les caractères et marges jusqu'au nombre de pages demandé."""
    current = docx_bytes
    for attempt in range(10):
        try:
            from pypdf import PdfReader

            page_count = len(PdfReader(BytesIO(convert_docx_to_pdf(current))).pages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Contrôle de pagination indisponible : %s", exc)
            return current
        if page_count <= page_limit:
            return current

        document = Document(BytesIO(current))
        changed = False
        for style in document.styles:
            try:
                style_font = style.font
            except AttributeError:  # Certains styles Word (p. ex. numérotation) n'ont pas de police.
                continue
            style_size = style_font.size
            if style_size is not None and style_size.pt > 7.0:
                style_font.size = Pt(max(7.0, style_size.pt * 0.94))
                changed = True
        roots = [document.element.body]
        for section in document.sections:
            for hf in (section.header, section.footer):
                if not hf.is_linked_to_previous:
                    roots.append(hf._element)
        for root in roots:
            for run_el in root.iter(qn("w:r")):
                run = Run(run_el, document)
                if run.font.size is not None and run.font.size.pt > 7.0:
                    run.font.size = Pt(max(7.0, run.font.size.pt * 0.94))
                    changed = True

        for section in document.sections:
            # marges haute, gauche et droite intactes : les colonnes du template sont calées sur des formes à position
            # fixe (bandeau bleu, panneau gris) ; les déplacer fait recouvrir PROFIL EXPRESS / SYNTHÈSE par le bandeau
            for attr in ("bottom_margin",):
                margin = getattr(section, attr)
                inches = margin.inches if margin is not None else 0.5
                reduced = max(0.35, inches - 0.04)
                if reduced < inches:
                    setattr(section, attr, Inches(reduced))
                    changed = True
        if not changed:
            break
        output = BytesIO()
        document.save(output)
        current = output.getvalue()      # pas de re-compactage : il supprimait les espaceurs qui réservent la place du bandeau
    return current


@dataclass
class RenderReport:
    path: str = ""  # "in_place" | "jinja" | "builtin"
    fill: object | None = None  # template_filler.FillReport
    warnings: list[str] = field(default_factory=list)
    structure_issues: list[str] = field(default_factory=list)  # écarts de structure avec le template


def _render_cv_with_report_impl(
    template_bytes: bytes,
    cv_data,
    template_filename: str = "template.docx",
    api_key: str | None = None,
    model: str | None = None,
    page_limit: int | None = None,
    labeler=None,
    layout_options=None,
    photo: bytes | None = None,
) -> tuple[bytes, RenderReport]:
    """Rend un CV à partir d'un template DOCX et renvoie (docx, rapport).

    Chemins : balises Jinja2 → docxtpl ; sinon remplissage en place (marqueurs [..] étiquetés sans LLM,
    ou LLM d'étiquetage). Le template de l'entreprise est TOUJOURS respecté : l'ancien code le jetait au
    profit de build_ilead_cv dès qu'il contenait 2 des marqueurs du modèle exemple (donc pour tout
    template dérivé du modèle fourni). ``CV_USE_TEMPLATE_LAYOUT=1`` force toujours build_ilead_cv.
    La pagination finale dépend du contenu ; `page_limit` ne sert qu'à réduire la taille du texte."""
    report = RenderReport()
    if not template_filename.lower().endswith(".docx"):
        report.path = "builtin"
        report.warnings.append("Template non DOCX : mise en page I-Lead intégrée (marque I-Lead).")
        rendered = _apply_layout_bytes(build_ilead_cv(cv_data), layout_options)
        return (_fit_docx_to_page_limit(rendered, page_limit) if page_limit else rendered), report

    try:
        document = Document(BytesIO(template_bytes))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Template DOCX illisible ('{template_filename}') : {exc}") from exc

    if os.getenv("CV_USE_TEMPLATE_LAYOUT", "0").strip().lower() in {"1", "true", "yes", "on"}:
        report.path = "builtin"
        report.warnings.append("CV_USE_TEMPLATE_LAYOUT=1 : le template fourni est ignoré (marque I-Lead).")
        rendered = _apply_layout_bytes(build_ilead_cv(cv_data), layout_options)
    elif DocxTemplate is not None and _docx_has_jinja_markers(document):
        try:
            template = DocxTemplate(BytesIO(template_bytes))
            # autoescape : sans lui, « R&D » ou « < » corrompent le XML du DOCX généré.
            template.render(_build_jinja_context(cv_data), autoescape=True)
            output = BytesIO()
            template.save(output)
            report.path = "jinja"
            rendered = _apply_layout_bytes(output.getvalue(), layout_options)
        except Exception as exc:  # noqa: BLE001 — balises coupées en plusieurs runs, syntaxe Jinja invalide...
            logger.warning("Rendu Jinja impossible (%s) : remplissage en place du template.", exc)
            document = Document(BytesIO(template_bytes))
            rendered = None
    else:
        rendered = None

    if rendered is None:
        try:
            from app.services.template.templating.template_filler import fill_template
        except ImportError:  # exécution hors du paquet `app`
            from template_filler import fill_template
        result, fill_report = fill_template(
            document, cv_data, api_key=api_key, model=model, labeler=labeler, layout_options=layout_options,
            photo=photo,
        )
        report.fill = fill_report
        if result is None:
            report.path = "builtin"
            report.warnings.append("Le template ne contient aucun texte : mise en page I-Lead intégrée (marque I-Lead).")
            rendered = _apply_layout_bytes(build_ilead_cv(cv_data), layout_options)
        else:
            report.path = "in_place"
            rendered = result
            try:
                from app.services.template.templating.structure_check import check_structure  # noqa: PLC0415
            except ImportError:  # exécution hors du paquet `app`
                from structure_check import check_structure  # noqa: PLC0415
            try:
                report.structure_issues = check_structure(template_bytes, rendered, fill_report.removed_headings,
                                                           fill_report.template_headings or None)
            except Exception as exc:  # noqa: BLE001 — un contrôle ne doit jamais empêcher la génération
                report.warnings.append(f"Contrôle de structure impossible : {exc}")
            if os.getenv("CV_HEADER_FOOTER", "candidate").strip().lower() == "candidate":
                # en-tête / pied de page volontairement remplacés par les données du candidat
                report.structure_issues = [i for i in report.structure_issues if "en-tête" not in i.lower()
                                           and "pied de page" not in i.lower()]
            report.warnings.extend(report.structure_issues)

    return (_fit_docx_to_page_limit(rendered, page_limit) if page_limit else rendered), report


def render_cv_from_template(
    template_bytes: bytes,
    cv_data,
    template_filename: str = "template.docx",
    api_key: str | None = None,
    model: str | None = None,
    page_limit: int | None = None,
) -> bytes:
    """Interface historique : renvoie uniquement les octets du DOCX (voir render_cv_with_report)."""
    return render_cv_with_report(
        template_bytes, cv_data, template_filename, api_key=api_key, model=model, page_limit=page_limit
    )[0]


# --------------------------------------------------------------------------- #
# Template d'exemple (avec textes entre crochets)
# --------------------------------------------------------------------------- #
def build_sample_template():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)
    add_header_footer(section)

    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    cell = banner.cell(0, 0)
    set_cell_shading(cell, BLUE)
    set_cell_margins(cell, top=120, start=180, bottom=120, end=180)
    add_text(cell.paragraphs[0], "[RÉFÉRENCE / CODE DE LA MISSION]", 9, WHITE, True)
    add_text(cell.add_paragraph(), "[INTITULÉ DU POSTE]", 15, WHITE, True)
    add_text(cell.add_paragraph(), "[NOMBRE] ans d'expérience", 10, WHITE)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(1)
    spacer.add_run().font.size = Pt(1)
    layout = doc.add_table(rows=1, cols=2)
    layout.alignment = WD_TABLE_ALIGNMENT.CENTER
    layout.autofit = False
    left, right = layout.rows[0].cells
    set_cell_width(left, 2.05)
    set_cell_width(right, 4.75)
    set_cell_shading(left, LIGHT_GREY)
    set_cell_margins(left, top=120, start=130, bottom=100, end=130)
    set_cell_margins(right, top=80, start=170, bottom=80, end=80)
    left.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    right.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP

    add_sidebar_section(left, "Profil express", [
        "Rôle : [INTITULÉ DU RÔLE]",
        "Expérience : [NOMBRE] ans",
        "Spécialité : [SPÉCIALITÉS]",
        "Secteurs : [SECTEURS]",
    ])
    add_sidebar_section(left, "Compétences clés", [f"[COMPÉTENCE {i}]" for i in range(1, 6)])
    add_sidebar_section(left, "Formation", ["[ANNÉE] — [DIPLÔME], [ÉTABLISSEMENT]"] * 2)
    add_sidebar_section(left, "Langues", ["[LANGUE] — [NIVEAU]"] * 2)

    add_text(right.paragraphs[0], "[NOM PRÉNOM]", 17, DARK_BLUE, True)
    add_text(right.add_paragraph(), "[INTITULÉ DU POSTE]", 11, DARK_BLUE, True)
    add_text(right.add_paragraph(), "[TÉLÉPHONE]  |  [EMAIL]  |  [LOCALISATION]", 8.5, DARK_GREY)

    p = right.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    add_text(p, "SYNTHÈSE", 12, DARK_BLUE, True)
    add_text(
        right.add_paragraph(),
        "[Résumé professionnel du candidat : expertise, secteurs, réalisations et positionnement.]",
        8.8,
        DARK_GREY,
    )

    p = right.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    add_text(p, "EN CHIFFRES", 11, DARK_BLUE, True)
    for value, label in [
        ("[X ans]", "d'expérience"),
        ("[X projets]", "projets réalisés"),
        ("[X secteurs]", "secteurs couverts"),
    ]:
        p = right.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        add_text(p, f"{value} — ", 9, ORANGE, True)
        add_text(p, label, 8.5, DARK_GREY)

    p = right.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    add_text(p, "PARCOURS", 11, DARK_BLUE, True)
    for _ in range(4):
        p = right.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(1)
        add_text(p, "[PÉRIODE] — [ENTREPRISE] — [POSTE]", 8.4, DARK_GREY)

    def sample_experience(index, bullets=3):
        lines = [
            "[Responsabilité ou réalisation principale]",
            "[Responsabilité ou réalisation principale]",
            "[Résultat, impact ou livrable]",
            "[Méthode de travail, coordination ou pilotage]",
        ][:bullets]
        add_experience(
            doc,
            f"[ENTREPRISE {index}]",
            "[INTITULÉ DU POSTE]",
            "[Nom du projet / périmètre]",
            "[Secteur / domaine]",
            lines,
            "[Technologies, outils, méthodes et environnements]",
        )

    add_section_title(doc, "Expériences professionnelles")
    sample_experience(1, bullets=4)
    sample_experience(2)
    sample_experience(3)

    add_section_title(doc, "Expériences professionnelles — suite")
    sample_experience(4)
    sample_experience(5)

    add_section_title(doc, "Formation et compétences")
    add_section_title(doc, "Formation")
    for _ in range(2):
        p = doc.add_paragraph(style="List Bullet")
        add_text(p, "[ANNÉE–ANNÉE] — [DIPLÔME / FORMATION] — [ÉTABLISSEMENT]", 8.5, DARK_GREY)

    add_section_title(doc, "Compétences")
    skills = doc.add_table(rows=1, cols=2)
    skills.alignment = WD_TABLE_ALIGNMENT.CENTER
    skills.autofit = False
    header_row = skills.rows[0]
    set_repeat_table_header(header_row)
    for i, title in enumerate(("Domaine", "Compétences / outils")):
        head = header_row.cells[i]
        set_cell_shading(head, BLUE)
        set_cell_margins(head, top=100, start=100, bottom=100, end=100)
        set_cell_width(head, 2.25 if i == 0 else 4.0)
        add_text(head.paragraphs[0], title, 8.5, WHITE, True)
    # Une seule ligne d'exemple : le générateur structuré recrée ensuite
    # autant de lignes que de catégories réellement présentes dans le CV.
    cells = skills.add_row().cells
    for c in cells:
        set_cell_margins(c, top=80, start=100, bottom=80, end=100)
        set_cell_border(c, bottom={"val": "single", "sz": 4, "color": "D9D9D9"})
    add_text(cells[0].paragraphs[0], "[DOMAINE]", 8.3, DARK_BLUE, True)
    add_text(cells[1].paragraphs[0], "[Compétences, outils, technologies]", 8.3, DARK_GREY)

    add_section_title(doc, "Informations complémentaires")
    add_section_title(doc, "Méthodes et outils")
    for item in (
        "[Méthode / framework / mode projet]",
        "[Outil de gestion de projet / documentation]",
        "[Méthode de recette / conduite du changement]",
    ):
        add_text(doc.add_paragraph(style="List Bullet"), item, 8.5, DARK_GREY)

    add_section_title(doc, "Domaines métier")
    add_text(
        doc.add_paragraph(),
        "[Domaine métier 1] · [Domaine métier 2] · [Domaine métier 3] · [Domaine métier 4]",
        8.5,
        DARK_GREY,
    )

    add_section_title(doc, "Langues")
    for item in ("[Langue 1] — [Niveau]", "[Langue 2] — [Niveau]"):
        add_text(doc.add_paragraph(style="List Bullet"), item, 8.5, DARK_GREY)

    output = BytesIO()
    doc.save(output)
    return _strip_forced_page_breaks(output.getvalue())


build_template = build_sample_template


if __name__ == "__main__":
    Path(OUTPUT).write_bytes(build_sample_template())
    print(OUTPUT)


_COPYRIGHT_YEAR_RE = re.compile(r"(Copyright\s+I-?LEAD\s+Consulting\s+)(\d{4})", re.IGNORECASE)


def _initials(full_name: str) -> str:
    parts = [w for w in re.split(r"[\s\-]+", (full_name or "").strip()) if w]
    return " ".join(f"{w[0].upper()}." for w in parts[:2])


def refresh_copyright_year(docx_bytes: bytes, year: int | None = None) -> bytes:
    """Met l'année de « © Copyright I-LEAD Consulting AAAA » à jour (corps, en-têtes et pieds de page),
    même quand le texte est coupé en plusieurs runs. Ne modifie rien si la mention est déjà à jour."""
    year = year or datetime.now().year
    try:
        document = Document(BytesIO(docx_bytes))
    except Exception:  # noqa: BLE001
        return docx_bytes
    roots = [document.element.body]
    for section in document.sections:
        for part in (section.header, section.footer, section.first_page_header, section.first_page_footer,
                     section.even_page_header, section.even_page_footer):
            try:
                roots.append(part._element)
            except Exception:  # noqa: BLE001
                continue
    changed = False
    wt = qn("w:t")
    for root in roots:
        for p in root.iter(qn("w:p")):
            ts = list(p.iter(wt))
            full = "".join(t.text or "" for t in ts)
            m = _COPYRIGHT_YEAR_RE.search(full)
            if not m or m.group(2) == str(year):
                continue
            start, end, pos = m.start(2), m.end(2), 0
            first = True
            for t in ts:
                txt = t.text or ""
                a, b = max(start, pos), min(end, pos + len(txt))
                if a < b:
                    new = str(year) if first else ""
                    t.text = txt[:a - pos] + new + txt[b - pos:]
                    first = False
                    changed = True
                pos += len(txt)
    if not changed:
        return docx_bytes
    out = BytesIO()
    document.save(out)
    return out.getvalue()


CODE_VERSION = "2026-12-16 / 12h50 (nom ajouté si absent, 15+ → années calculées)"


def render_cv_with_report(template_bytes, cv_data, *args, anonymize: bool | None = None, layout_spec=None, **kwargs):
    """Point d'entrée public : rendu + année du copyright à jour. ``anonymize=True`` (ou CV_ANONYMIZE=1 par défaut) remplace le nom par ses
    initiales (« M. M. ») et retire téléphone et e-mail (CV transmis sans identité)."""
    if anonymize is None:       # sans choix explicite (case de l'interface), la variable d'environnement décide
        anonymize = os.getenv("CV_ANONYMIZE", "0").strip().lower() in {"1", "true", "yes", "on"}
    if anonymize:
        cv_data = cv_data.model_copy(update={"full_name": _initials(cv_data.full_name), "phone": "", "email": ""})
    if layout_spec is not None:
        # template PDF : mise en page reconstruite depuis la géométrie du PDF (pas de conversion PDF→DOCX)
        from app.services.template.pdf.pdf_layout import render_from_layout  # noqa: PLC0415
        report = RenderReport(path="pdf_layout")
        rendered = render_from_layout(layout_spec, cv_data, kwargs.get("photo"), kwargs.get("page_limit"))
        if layout_spec.ignored:
            report.warnings.append("Rubriques du modèle PDF sans donnée dans le CV, non recréées : "
                                   + ", ".join(layout_spec.ignored) + ".")
    else:
        rendered, report = _render_cv_with_report_impl(template_bytes, cv_data, *args, **kwargs)
    report.warnings.insert(0, f"Version du code CV Pro : {CODE_VERSION} (si ce numéro n'est pas le dernier livré, "
                              "l'ancienne version tourne encore : remplacez le dossier et relancez le serveur).")
    return refresh_copyright_year(rendered), report
