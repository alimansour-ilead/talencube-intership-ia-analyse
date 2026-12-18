"""Un CV par template d'entreprise : structure du template respectée, pagination selon le contenu,
aucune page blanche, rien d'omis — vérifié sur plusieurs templates de formes différentes."""
import pytest

from app.services.template.templating.structure_check import check_structure
from conftest import needs_office
from helpers import (
    make_cv,
    make_flow_template,
    make_table_textbox_template,
    pdf_pages,
    visible_text,
)
from test_filler import assert_all_content_present, render
from test_sections import body_then_keep_labeler, make_page_per_section_template

TEMPLATES = {
    "flux_sauts_de_page": lambda: make_flow_template(brand="ALPHA CONSEIL", n_exp_slots=2),
    "tableaux_et_zones_de_texte": lambda: make_table_textbox_template(brand="BETA CONSEIL"),
    "une_page_par_section": lambda: make_page_per_section_template(exp_per_page=2, exp_pages=3),
}


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_each_company_template_is_followed_and_nothing_is_lost(name):
    tpl = TEMPLATES[name]()
    for n_exp in (1, 4, 8):
        cv = make_cv(n_exp=n_exp, n_bullets=3, n_edu=2, n_cat=3)
        docx, rep = render(tpl, cv, labeler=body_then_keep_labeler())
        assert rep.structure_issues == [], f"{name}/{n_exp} exp : {rep.structure_issues}"
        assert_all_content_present(cv, docx)
        assert check_structure(tpl, docx, rep.fill.removed_headings, rep.fill.template_headings) == []


@needs_office
@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_page_count_follows_cv_content_for_every_template(name):
    tpl = TEMPLATES[name]()
    pages = []
    for n_exp in (1, 4, 8):
        docx, _ = render(tpl, make_cv(n_exp=n_exp, n_bullets=3, n_edu=2, n_cat=3), labeler=body_then_keep_labeler())
        r = pdf_pages(docx)
        assert r.blank_pages == [], f"{name}/{n_exp} exp : pages blanches {r.blank_pages}"
        pages.append(r.page_count)
    assert pages == sorted(pages) and pages[-1] > pages[0], f"{name} : {pages}"


def test_structure_check_detects_changed_order_missing_title_and_modified_header():
    from io import BytesIO
    from docx import Document
    tpl = make_flow_template(brand="ALPHA CONSEIL")
    good, rep = render(tpl, make_cv(n_exp=2), labeler=body_then_keep_labeler())
    assert check_structure(tpl, good, rep.fill.removed_headings) == []

    d = Document(BytesIO(good))
    d.sections[0].header.paragraphs[0].text = "AUTRE MARQUE"
    for p in d.paragraphs:
        if p.text.strip() == "LANGUES":
            p._p.getparent().remove(p._p)
    out = BytesIO()
    d.save(out)
    msgs = check_structure(tpl, out.getvalue(), rep.fill.removed_headings, rep.fill.template_headings)
    assert any("manquant" in m and "LANGUES" in m for m in msgs)
    assert any("En-tête" in m for m in msgs)

    d = Document(BytesIO(good))
    heads = [p for p in d.paragraphs if p.text.strip() in ("FORMATION", "SYNTHÈSE")]
    heads[0].text, heads[1].text = heads[1].text, heads[0].text      # ordre inversé
    out = BytesIO()
    d.save(out)
    assert any("Ordre" in m for m in check_structure(tpl, out.getvalue(), rep.fill.removed_headings, rep.fill.template_headings))
