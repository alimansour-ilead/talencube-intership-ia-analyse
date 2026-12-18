"""Fabriques de CV et de templates de test. Les personnes, entreprises et textes sont FICTIFS."""
from __future__ import annotations

import copy
from io import BytesIO

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from app.services.generator.ai.groq_service import TailoredCV

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:v="urn:schemas-microsoft-com:vml"'
)


def make_cv(n_exp=3, n_bullets=3, n_edu=2, n_cat=3, name="Jeanne Exemple") -> TailoredCV:
    exps = []
    for k in range(n_exp):
        exps.append(dict(
            role=f"Consultant Données {k + 1}", company=f"Société Exemple {k + 1}",
            period=f"{2024 - 2 * k} - {2025 - 2 * k}", project=f"Projet Atlas {k + 1}", location="Paris",
            domain="Banque", environment="Python, SQL, Airflow",
            highlights=[f"Mission {k + 1}.{j + 1} : pilotage d'un chantier de migration de données."
                        for j in range(n_bullets)],
        ))
    return TailoredCV(
        full_name=name, target_title="Data Engineer Senior", experience_years="12 ans",
        sectors="Banque, Assurance", email="jeanne.exemple@example.org", phone="06 00 00 00 00",
        location="Lyon", summary="Ingénieure données avec une longue pratique des plateformes analytiques.",
        key_figures=[dict(value="12 ans", label="d'expérience")],
        skills=["Python", "SQL", "Airflow", "Spark"], speciality="Python, SQL, Airflow",
        key_skills=["Python", "SQL", "Airflow"],
        skills_by_category=[dict(category=f"Domaine {c + 1}", items=f"Outil {c + 1}a, Outil {c + 1}b")
                            for c in range(n_cat)],
        experiences=exps,
        education=[dict(degree=f"Master {e + 1}", institution=f"Université {e + 1}", year=str(2005 + e))
                   for e in range(n_edu)],
        languages=["Français (natif)", "Anglais (courant)"], certifications=[],
    )


def source_text_for(cv: TailoredCV) -> str:
    """CV source en texte brut contenant exactement les faits de `cv` (pour tester la validation)."""
    lines = [cv.full_name, cv.target_title, "12 ans d'expérience", cv.email, cv.phone, cv.location,
             cv.summary, "COMPÉTENCES", "Python, SQL, Airflow, Spark"]
    for c in cv.skills_by_category:
        lines.append(f"{c.category} : {c.items}")
    lines.append("EXPÉRIENCES")
    for e in cv.experiences:
        lines += [f"{e.company} — {e.role}", e.period, e.project, f"Domaine : {e.domain}"]
        lines += [f"- {h}" for h in e.highlights]
        lines.append(f"Environnement : {e.environment}")
    lines.append("FORMATION")
    lines += [f"{e.year} {e.degree} {e.institution}" for e in cv.education]
    lines.append("LANGUES")
    lines += cv.languages
    lines.append("Banque, Assurance")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #
def _bytes(doc) -> bytes:
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def _page_break(doc):
    p = doc.add_paragraph()
    p.add_run().add_break(__import__("docx").enum.text.WD_BREAK.PAGE)
    return p


def make_flow_template(brand="ACME CONSULTING", n_exp_slots=2, n_bullets=2, page_breaks=True,
                       blank_spacers=True) -> bytes:
    """Template à marqueurs [..] : texte au fil de l'eau, sauts de page entre sections, paragraphes
    vides de séparation, marque fixe en en-tête."""
    doc = Document()
    doc.sections[0].header.paragraphs[0].text = brand
    doc.add_paragraph("[NOM PRÉNOM]")
    doc.add_paragraph("[INTITULÉ DU POSTE]")
    doc.add_paragraph("SYNTHÈSE")
    doc.add_paragraph("[Résumé professionnel du candidat : expertise, secteurs.]")
    if page_breaks:
        _page_break(doc)
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    for n in range(n_exp_slots):
        doc.add_paragraph(f"[ENTREPRISE {n + 1}] — [PÉRIODE]")
        doc.add_paragraph("[INTITULÉ DU POSTE]")
        doc.add_paragraph("Domaine : [Secteur / domaine]")
        for _ in range(n_bullets):
            doc.add_paragraph("[Responsabilité ou réalisation principale]", style="List Bullet")
        doc.add_paragraph("Environnement : [Technologies, outils, méthodes et environnements]")
        if blank_spacers:
            doc.add_paragraph("")
            doc.add_paragraph("")
    if page_breaks:
        _page_break(doc)
    doc.add_paragraph("FORMATION")
    for _ in range(1):
        doc.add_paragraph("[ANNÉE] — [DIPLÔME], [ÉTABLISSEMENT]")
    if blank_spacers:
        doc.add_paragraph("")
    if page_breaks:
        _page_break(doc)
    doc.add_paragraph("LANGUES")
    doc.add_paragraph("[LANGUE] — [NIVEAU]")
    return _bytes(doc)


TEXTBOX_XML = """<w:r {ns}><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>
<wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="251659264" behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1">
<wp:simplePos x="0" y="0"/><wp:positionH relativeFrom="page"><wp:posOffset>{x}</wp:posOffset></wp:positionH>
<wp:positionV relativeFrom="page"><wp:posOffset>{y}</wp:posOffset></wp:positionV>
<wp:extent cx="2800000" cy="500000"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/>
<wp:docPr id="{id}" name="Zone {id}"/><wp:cNvGraphicFramePr/>
<a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"><wps:wsp>
<wps:cNvSpPr txBox="1"/><wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="2800000" cy="500000"/></a:xfrm>
<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></wps:spPr>
<wps:txbx><w:txbxContent>{paras}</w:txbxContent></wps:txbx><wps:bodyPr/></wps:wsp></a:graphicData></a:graphic>
</wp:anchor></w:drawing></mc:Choice><mc:Fallback><w:pict><v:shape id="fb{id}" type="#_x0000_t202" style="position:absolute;width:220pt;height:40pt">
<v:textbox><w:txbxContent>{paras}</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback></mc:AlternateContent></w:r>"""


def _textbox_run(texts: list[str], x: int, y: int, box_id: int):
    paras = "".join(f'<w:p><w:r><w:t xml:space="preserve">{t}</w:t></w:r></w:p>' for t in texts)
    return parse_xml(TEXTBOX_XML.format(ns=NS, x=x, y=y, id=box_id, paras=paras))


def make_table_textbox_template(brand="BETA CONSEIL", with_icon=True, with_education=True) -> bytes:
    """Template à tableau (colonne latérale + colonne principale), zones de texte flottantes
    (une pleine, une qui doit disparaître si [SECTEURS] est vide) et icône dans le même run que le texte."""
    doc = Document()
    doc.sections[0].footer.paragraphs[0].text = brand
    host = doc.add_paragraph("")
    host._p.append(_textbox_run(["[INTITULÉ DU POSTE]", "[NOMBRE] ans d'expérience"], 3600000, 360000, 101))
    host._p.append(_textbox_run(["Secteurs : [SECTEURS]"], 3600000, 1200000, 102))

    table = doc.add_table(rows=1, cols=2)
    left, right = table.rows[0].cells
    if with_icon:
        buf = BytesIO()
        Image.new("RGB", (24, 24), (200, 30, 30)).save(buf, "PNG")
        buf.seek(0)
        p = left.paragraphs[0]
        run = p.add_run("[NOM PRÉNOM]")
        run.add_picture(buf, width=Inches(0.2))  # icône ET texte dans le même run
    else:
        left.paragraphs[0].text = "[NOM PRÉNOM]"
    left.add_paragraph("COMPÉTENCES CLÉS")
    for n in range(1, 5):
        left.add_paragraph(f"[COMPÉTENCE {n}]")
    if with_education:
        left.add_paragraph("FORMATION")
        left.add_paragraph("[ANNÉE] — [DIPLÔME], [ÉTABLISSEMENT]")
    left.add_paragraph("")
    right.paragraphs[0].text = "SYNTHÈSE"
    right.add_paragraph("[Résumé professionnel du candidat : expertise, secteurs.]")
    right.add_paragraph("")
    right.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    for n in range(2):
        right.add_paragraph(f"[ENTREPRISE {n + 1}] — [PÉRIODE]")
        right.add_paragraph("[INTITULÉ DU POSTE]")
        for _ in range(2):
            right.add_paragraph("[Responsabilité ou réalisation principale]")
        right.add_paragraph("")
    # tableau de compétences
    doc.add_paragraph("COMPÉTENCES")
    skills = doc.add_table(rows=3, cols=2)
    skills.rows[0].cells[0].text = "Domaine"
    skills.rows[0].cells[1].text = "Compétences / outils"
    for r in (1, 2):
        skills.rows[r].cells[0].text = f"[DOMAINE {r}]"
        skills.rows[r].cells[1].text = "[Compétences, outils, technologies]"
    return _bytes(doc)


def make_two_adjacent_tables_template() -> bytes:
    """Deux tableaux séparés par un paragraphe vide : le supprimer les fusionnerait dans Word."""
    doc = Document()
    t1 = doc.add_table(rows=1, cols=1)
    t1.rows[0].cells[0].text = "[NOM PRÉNOM]"
    doc.add_paragraph("")
    t2 = doc.add_table(rows=1, cols=1)
    t2.rows[0].cells[0].text = "[INTITULÉ DU POSTE]"
    return _bytes(doc)


def body_paragraphs(docx_bytes: bytes):
    doc = Document(BytesIO(docx_bytes))
    return doc, list(doc.element.body.iter(qn("w:p")))


def count_tags(docx_bytes: bytes, tag: str) -> int:
    doc = Document(BytesIO(docx_bytes))
    return sum(1 for _ in doc.element.body.iter(qn(tag)))


def visible_text(docx_bytes: bytes) -> str:
    from app.services.generator.cv.cv_validation import docx_visible_text
    return docx_visible_text(docx_bytes)


def pdf_pages(docx_bytes: bytes):
    from app.services.template.layout.pagination import check_docx_layout
    return check_docx_layout(docx_bytes)
