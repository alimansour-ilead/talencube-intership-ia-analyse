"""Régressions : formation / langues perdues par troncature, tableau « En chiffres », en-tête candidat."""
from io import BytesIO

from docx import Document

from app.services.generator.cv.cv_validation import validate_against_source
from app.services.generator.cv.derived_figures import MAX_FIGURES, derive_key_figures, with_derived_key_figures
from app.services.generator.ai.groq_service import KeyFigure, _fit_to_budget, source_budget
from helpers import make_cv, visible_text
from test_filler import render
from test_sections import body_then_keep_labeler, make_page_per_section_template


def _long_source(n=400):
    exp = "\n".join(f"Mission {i} : développement et maintenance d'un pipeline de données en production." for i in range(n))
    return (f"Jeanne Exemple\nIngénieur BI\n\nEXPÉRIENCES PROFESSIONNELLES\n{exp}\n\n"
            "FORMATION\nMaster Informatique 2015 - Université de Lyon\n\n"
            "LANGUES\nFrançais : natif\nAnglais : courant\n")


def test_truncation_keeps_education_and_languages():
    src = _long_source()
    assert len(src) > 6000
    fitted = _fit_to_budget(src, 3000)
    assert len(fitted) <= 3100
    assert "Master Informatique 2015" in fitted and "Anglais : courant" in fitted


def test_truncation_without_headings_is_plain_head_cut():
    assert _fit_to_budget("x" * 500, 100) == "x" * 100


def test_source_budget_reports_truncation_but_keeps_tail():
    text, truncated = source_budget([_long_source()], max_chars_per_cv=3000)
    assert truncated and "Anglais : courant" in text


def test_missing_education_and_languages_are_errors():
    cv = make_cv(n_edu=0)
    cv.languages = []
    codes = {i.code for i in validate_against_source(_long_source(5), cv)}
    assert {"education_omitted", "languages_omitted"} <= codes


def test_no_omission_error_when_present():
    cv = make_cv(n_edu=1)
    cv.languages = ["Français", "Anglais"]
    codes = {i.code for i in validate_against_source("x", cv)}
    assert not {"education_omitted", "languages_omitted"} & codes


def test_derived_figures_are_counts_of_the_cv():
    cv = make_cv(n_exp=4, n_edu=2)
    cv.languages = ["Français", "Anglais"]
    figs = derive_key_figures(cv)
    pairs = {(f["value"], f["label"]) for f in figs}
    assert ("4", "expériences professionnelles") in pairs and ("2", "formations") in pairs
    assert ("2", "langues") in pairs and all(f["value"].isdigit() or "an" in f["value"] for f in figs)


def test_derived_figures_respect_max_and_explicit_figures():
    cv = make_cv(n_exp=3)
    cv.key_figures = [KeyFigure(value="12 ans", label="d'expérience")]
    new, n = with_derived_key_figures(cv)
    assert new.key_figures[0].value == "12 ans" and len(new.key_figures) <= MAX_FIGURES
    assert len(cv.key_figures) == 1                     # l'original n'est pas modifié
    assert not any("expérience" in f["label"] and f["label"].startswith("d'") for f in derive_key_figures(cv))


def test_candidate_header_mode(monkeypatch):
    monkeypatch.setenv("CV_HEADER_FOOTER", "candidate")
    tpl = make_page_per_section_template()
    cv = make_cv(n_exp=2)
    cv.email, cv.phone = "jeanne@example.com", "06 11 22 33 44"
    docx, _ = render(tpl, cv, labeler=body_then_keep_labeler())
    d = Document(BytesIO(docx))
    head = " ".join(p.text for s in d.sections for p in s.header.paragraphs)
    foot = " ".join(p.text for s in d.sections for p in s.footer.paragraphs)
    assert "Marc Dupont" not in head + foot and "cabinet.example" not in foot
    assert "jeanne@example.com" in foot


def test_keep_header_mode_keeps_cabinet(monkeypatch):
    monkeypatch.setenv("CV_HEADER_FOOTER", "keep")
    docx, _ = render(make_page_per_section_template(), make_cv(n_exp=2), labeler=body_then_keep_labeler())
    d = Document(BytesIO(docx))
    assert "Marc Dupont" in " ".join(p.text for s in d.sections for p in s.header.paragraphs)


def test_default_header_mode_is_candidate(monkeypatch):
    monkeypatch.delenv("CV_HEADER_FOOTER", raising=False)
    cv = make_cv(n_exp=2)
    cv.email, cv.phone = "jeanne@example.com", "06 11 22 33 44"
    docx, _ = render(make_page_per_section_template(), cv, labeler=body_then_keep_labeler())
    d = Document(BytesIO(docx))
    assert "jeanne@example.com" in " ".join(p.text for s in d.sections for p in s.footer.paragraphs)


# ---------------------------------------------------------------- mise en forme des lignes de formation / parcours
def _two_run_template():
    """Formation : « année » en gras dans un 1er run, diplôme dans un 2e. Parcours : entreprise en gras + poste."""
    from docx import Document as D
    d = D()
    d.add_paragraph("[NOM PRÉNOM]")
    d.add_paragraph("FORMATION")
    p = d.add_paragraph()
    r = p.add_run("2008 - 2011"); r.bold = True
    p.add_run("  Diplôme d'ingénieur, EMIAE")
    p = d.add_paragraph()
    r = p.add_run("2005 - 2007"); r.bold = True
    p.add_run("  DEUG Sciences, Université")
    out = BytesIO(); d.save(out)
    return out.getvalue()


def _edu_labeler(payload, **kw):
    labels, k = {}, 0
    for b in payload:
        t = b["text"]
        if t.startswith("[NOM"):
            labels[str(b["id"])] = "NAME"
        elif t[:4].isdigit():
            labels[str(b["id"])] = f"EDU_LINE:{k}"; k += 1
        else:
            labels[str(b["id"])] = "KEEP"
    return labels


def test_education_line_keeps_year_in_its_own_bold_run():
    cv = make_cv(n_exp=1, n_edu=3)
    cv.education[0].degree, cv.education[0].institution, cv.education[0].year = "Master Data", "Université X", "2019-2021"
    docx, _ = render(_two_run_template(), cv, labeler=_edu_labeler)
    d = Document(BytesIO(docx))
    p = next(p for p in d.paragraphs if "Master Data" in p.text)
    assert p.text.strip().startswith("2019-2021") and "Université X" in p.text
    runs = [r for r in p.runs if r.text.strip()]
    assert len(runs) == 2 and runs[0].bold and runs[0].text.strip() == "2019-2021" and not runs[1].bold
    assert len([q for q in d.paragraphs if q.text.strip()[:2] == "20"]) == 3      # 3 formations, toutes même format
    for q in d.paragraphs:
        if q.text.strip()[:2] == "20":
            assert [bool(r.bold) for r in q.runs if r.text.strip()] == [True, False]


def test_year_first_line_and_header_helpers():
    from app.services.generator.ai.groq_service import SPLIT_MARK, _experience_header_for, _year_first_line
    from app.services.generator.ai.groq_service import ExperienceItem
    assert _year_first_line("Doctorat en TIC | Université de Carthage | 2023-2026") == \
        f"2023-2026{SPLIT_MARK}  Doctorat en TIC, Université de Carthage"
    exp = ExperienceItem(company="Stäubli", role="Data Engineer", period="2025 – Auj.")
    assert _experience_header_for("Stäubli – Data Engineer senior", exp).replace(SPLIT_MARK, "") == "Stäubli  –  Data Engineer"
    assert "2025" not in _experience_header_for("Stäubli – Data Engineer senior", exp)   # la date a sa colonne
    assert "2025" in _experience_header_for("Data Engineer | Stäubli | 2025", exp)


def test_row_alignment_spacer_is_protected_and_figure_cells_centered():
    from docx import Document as D
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from app.services.template.templating.template_filler import _row_alignment_spacers
    d = D()
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).paragraphs[0].text = "PARCOURS"
    t.cell(0, 0).add_paragraph("2025 – Auj.")
    t.cell(0, 1).paragraphs[0].text = ""                      # ligne vide en face du titre PARCOURS
    t.cell(0, 1).add_paragraph("Stäubli – Data Engineer")
    spacers = _row_alignment_spacers(d)
    assert len(spacers) == 1 and next(iter(spacers)).getparent() is t.cell(0, 1)._tc
