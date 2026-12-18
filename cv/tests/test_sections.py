"""Régressions : template à sections « une page par section » (cas I-Lead réel) — sections vidées,
sections de suite, en-têtes conservés, mise en forme des puces, titres de colonne, espaceurs."""
from io import BytesIO

from docx import Document
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from app.services.template.layout.docx_layout import is_blank_paragraph, split_sections
from app.services.generator.ai.groq_service import TailoredCV
from app.services.template.templating.template_engine import render_cv_with_report
from conftest import needs_office
from helpers import make_cv, pdf_pages, visible_text
from test_filler import assert_all_content_present, render


def make_page_per_section_template(exp_per_page=2, exp_pages=3) -> bytes:
    """Une section NEW_PAGE par page, expériences réparties sur plusieurs pages du template, en-tête du
    cabinet avec un contact. Les expériences d'une page de suite ne commencent PAS par un titre."""
    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "Contact cabinet : Marc Dupont 01 02 03 04 05"
    doc.sections[0].footer.paragraphs[0].text = "marc.dupont@cabinet.example"
    doc.add_paragraph("[NOM PRÉNOM]")
    doc.add_paragraph("[INTITULÉ DU POSTE]")
    doc.add_paragraph("SYNTHÈSE")
    doc.add_paragraph("[Résumé professionnel du candidat : expertise, secteurs.]")
    n = 0
    for page in range(exp_pages):
        doc.add_section(WD_SECTION.NEW_PAGE)
        if page == 0:
            doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
        for _ in range(exp_per_page):
            n += 1
            doc.add_paragraph(f"[ENTREPRISE {n}] — [PÉRIODE]")
            doc.add_paragraph("[INTITULÉ DU POSTE]")
            doc.add_paragraph("Domaine : [Secteur / domaine]")
            for _ in range(2):
                doc.add_paragraph("[Responsabilité ou réalisation principale]", style="List Bullet")
            doc.add_paragraph("Environnement : [Technologies, outils, méthodes et environnements]")
    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_paragraph("FORMATION")
    doc.add_paragraph("[ANNÉE] — [DIPLÔME], [ÉTABLISSEMENT]")
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def body_then_keep_labeler(overrides=None):
    """Étiquetage des blocs du corps par marqueurs [..] ; en-têtes et pieds de page : KEEP (ou `overrides`)."""
    from app.services.generator.ai.placeholder_labeler import label_by_placeholders

    def labeler(payload, **kw):
        body = [b for b in payload if b.get("zone") == "body"]
        labels = label_by_placeholders(body)
        assert labels is not None, "template de test non reconnu"
        out = {str(b["id"]): labels[str(b["id"])] if str(b["id"]) in labels else labels.get(b["id"], "KEEP")
               for b in body}
        for b in payload:
            if b.get("zone") != "body":
                out[str(b["id"])] = (overrides or {}).get(b["text"], "KEEP")
        return out
    return labeler


def section_texts(docx: bytes) -> list[str]:
    d = Document(BytesIO(docx))
    return [" ".join((t.text or "") for b in s.blocks for t in b.iter(qn("w:t"))) for s in split_sections(d)]


def test_emptied_sections_are_removed_not_left_as_blank_pages():
    tpl = make_page_per_section_template(exp_per_page=2, exp_pages=3)   # 6 emplacements sur 3 pages
    cv = make_cv(n_exp=2, n_bullets=2, n_edu=1)
    docx, report = render(tpl, cv, labeler=body_then_keep_labeler())
    texts = section_texts(docx)
    assert all(t.strip() for t in texts), f"section sans texte conservée : {texts}"
    assert report.fill.layout.removed_sections >= 2
    assert_all_content_present(cv, docx)


@needs_office
def test_page_count_depends_on_content_not_on_template_pages():
    tpl = make_page_per_section_template(exp_per_page=2, exp_pages=3)
    pages = {}
    for name, n in (("court", 1), ("moyen", 3), ("long", 8)):
        docx, _ = render(tpl, make_cv(n_exp=n, n_bullets=3, n_edu=1), labeler=body_then_keep_labeler())
        r = pdf_pages(docx)
        assert r.blank_pages == [], f"{name}: pages blanches {r.blank_pages}"
        pages[name] = r.page_count
    assert pages["court"] <= pages["moyen"] <= pages["long"], pages
    assert pages["court"] < 5 and pages["long"] > pages["court"], pages


def test_continuation_sections_flow_on_the_same_page():
    tpl = make_page_per_section_template(exp_per_page=2, exp_pages=3)
    docx, _ = render(tpl, make_cv(n_exp=6, n_bullets=2, n_edu=1), labeler=body_then_keep_labeler())
    d = Document(BytesIO(docx))
    secs = split_sections(d)
    types = []
    for s in secs:
        sect = s.holder.find(qn("w:pPr")).find(qn("w:sectPr")) if s.holder is not None else d.element.body.find(qn("w:sectPr"))
        t = sect.find(qn("w:type"))
        types.append(t.get(qn("w:val")) if t is not None else "nextPage")
    # 0 = synthèse, 1 = titre « EXPÉRIENCES » (nouvelle page), 2 et 3 = suite (continu), dernière = formation
    assert types[1] == "nextPage" and types[2] == "continuous" and types[3] == "continuous", types


def test_header_and_footer_of_the_template_are_never_rewritten():
    tpl = make_page_per_section_template()
    cv = make_cv(n_exp=2)

    base = body_then_keep_labeler()

    def labeler(payload, **kw):
        # étiquetage « maladroit » : le LLM prend le contact du cabinet pour le candidat
        out = base(payload)
        for b in payload:
            if "Marc Dupont" in b["text"]:
                out[str(b["id"])] = "NAME"
            elif "marc.dupont" in b["text"]:
                out[str(b["id"])] = "EMAIL"
        return out

    from app.services.template.templating.template_filler import fill_template
    document = Document(BytesIO(tpl))
    data, rep = fill_template(document, cv, labeler=labeler)
    d = Document(BytesIO(data))
    assert "Marc Dupont 01 02 03 04 05" in d.sections[0].header.paragraphs[0].text
    assert d.sections[0].footer.paragraphs[0].text == "marc.dupont@cabinet.example"
    assert any("conservés tels quels" in w for w in rep.warnings)
    assert "Jeanne Exemple" not in d.sections[0].header.paragraphs[0].text


def test_bullets_share_one_formatting_even_if_template_bullets_alternate_bold():
    doc = Document()
    doc.add_paragraph("[NOM PRÉNOM]")
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    doc.add_paragraph("[ENTREPRISE 1] — [PÉRIODE]")
    doc.add_paragraph("[INTITULÉ DU POSTE]")
    for k in range(4):
        p = doc.add_paragraph(style="List Bullet")
        r1 = p.add_run("[Responsabilité ou")
        r2 = p.add_run(" réalisation principale]")
        if k % 2 == 0:
            r1.bold = True
            r2.bold = True           # puce « tout en gras » : le défaut observé
    out = BytesIO()
    doc.save(out)
    docx, _ = render(out.getvalue(), make_cv(n_exp=1, n_bullets=4, n_edu=0, n_cat=0))
    d = Document(BytesIO(docx))
    bullets = [p for p in d.paragraphs if p.text.startswith("Mission 1.")]
    assert len(bullets) == 4
    styles = {bool(next(r for r in p.runs if r.text.strip()).bold) for p in bullets}
    assert len(styles) == 1, "puces en gras une sur deux"


def test_cell_heading_without_data_is_removed_with_its_empty_rows():
    doc = Document()
    doc.add_paragraph("[NOM PRÉNOM]")
    t = doc.add_table(rows=4, cols=2)
    t.cell(0, 0).text = "FORMATION"
    t.cell(1, 0).text = "[ANNÉE] — [DIPLÔME], [ÉTABLISSEMENT]"
    t.cell(2, 0).text = "LANGUES"
    t.cell(3, 0).text = "[LANGUE] — [NIVEAU]"
    t.cell(0, 1).text = "PARCOURS"
    t.cell(1, 1).text = "[ENTREPRISE 1] — [PÉRIODE]"
    out = BytesIO()
    doc.save(out)
    cv = make_cv(n_exp=1, n_edu=0, n_cat=0)
    cv.languages = []
    docx, rep = render(out.getvalue(), cv)
    text = visible_text(docx)
    assert "FORMATION" not in text and "LANGUES" not in text
    assert "PARCOURS" in text and "Société Exemple 1" in text
    d = Document(BytesIO(docx))
    for row in d.tables[0].rows:
        assert any(c.text.strip() for c in row.cells), "ligne de tableau vide conservée"


def test_single_spacer_between_blocks_is_kept_but_stacked_blanks_are_not():
    doc = Document()
    doc.add_paragraph("[NOM PRÉNOM]")
    doc.add_paragraph("")                       # espaceur voulu entre deux blocs de texte
    doc.add_paragraph("")                       # ligne vide empilée en trop
    doc.add_paragraph("")
    doc.add_paragraph("SYNTHÈSE")
    doc.add_paragraph("[Résumé professionnel du candidat : expertise, secteurs.]")
    out = BytesIO()
    doc.save(out)
    docx, _ = render(out.getvalue(), make_cv(n_exp=0, n_edu=0, n_cat=0))
    body = [p for p in Document(BytesIO(docx)).element.body if p.tag == qn("w:p")]
    blanks = [is_blank_paragraph(p) for p in body]
    assert sum(blanks[:-1]) == 1, blanks


def test_title_and_years_label_renders_two_lines():
    from app.services.generator.ai.groq_service import resolve_replacements
    cv = make_cv(n_exp=1)
    payload = [{"id": 0, "text": "Data Engineer BI Senior – Databricks 14 ans d'expérience"}]
    out = resolve_replacements(payload, {"0": "TITLE_YEARS"}, cv)
    assert out["0"] == "Data Engineer Senior\n12 ans d'expérience"
