"""Remplissage en place : CV court / long, sauts de page, tableaux, zones de texte, blocs vides."""
from io import BytesIO

import pytest
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

from app.services.generator.cv.cv_validation import check_render_fidelity, docx_visible_text, norm
from app.services.template.layout.docx_layout import is_blank_paragraph
from app.services.template.templating.template_engine import render_cv_with_report
from conftest import needs_office
from helpers import (
    count_tags,
    make_cv,
    make_flow_template,
    make_table_textbox_template,
    pdf_pages,
    visible_text,
)


def render(template, cv, **kw):
    return render_cv_with_report(template, cv, "tpl.docx", **kw)


def assert_all_content_present(cv, docx):
    # erreurs seulement : un template sans section « compétences » donne un avertissement, pas une perte d'expérience
    issues = [i for i in check_render_fidelity(cv, docx) if i.severity == "error"]
    assert issues == [], [i.to_dict() for i in issues]


# ------------------------------------------------------------------ CV court / long, template réel
def test_real_template_is_used_not_replaced_by_builtin_layout(ilead_template):
    """Régression : tout template dérivé du modèle fourni était jeté au profit de build_ilead_cv."""
    docx, report = render(ilead_template, make_cv())
    assert report.path == "in_place"
    assert "PROFIL EXPRESS" in visible_text(docx)  # titre du template de l'entreprise


def test_long_cv_keeps_every_experience_education_and_bullet(ilead_template):
    cv = make_cv(n_exp=8, n_bullets=6, n_edu=5, n_cat=8)  # bien au-delà des 5 / 3 / 2 / 5 emplacements du template
    docx, report = render(ilead_template, cv)
    assert_all_content_present(cv, docx)
    assert report.fill.unplaced == {}
    assert report.fill.expanded["experiences"] == 3
    assert report.fill.expanded["formations"] >= 3


def test_short_cv_has_no_leftover_slots(ilead_template):
    cv = make_cv(n_exp=1, n_bullets=1, n_edu=1, n_cat=1)
    docx, _ = render(ilead_template, cv)
    text = visible_text(docx)
    assert "Société Exemple 1" in text and "Société Exemple 2" not in text
    assert "[ENTREPRISE" not in text and "[Responsabilité" not in text and "[DOMAINE" not in text
    assert "SUITE" not in text and "MÉTHODES ET OUTILS" not in text  # titres vidés retirés


@needs_office
def test_page_count_follows_content_not_template(ilead_template):
    """Le template fait 5 pages ; le CV final dépend du contenu réel, sans page blanche."""
    pages = {}
    for name, cv in (("court", make_cv(1, 1, 1, 1)), ("moyen", make_cv(3, 3, 2, 3)), ("long", make_cv(8, 6, 5, 8))):
        docx, _ = render(ilead_template, cv)
        r = pdf_pages(docx)
        assert r.blank_pages == [], f"{name}: pages blanches {r.blank_pages}"
        pages[name] = r.page_count
    assert pages["court"] < 5, pages
    assert pages["court"] <= pages["moyen"] <= pages["long"], pages
    assert pages["long"] > pages["court"], pages


# ------------------------------------------------------------------ template avec sauts de page
def test_flow_template_breaks_and_spacers_removed():
    tpl = make_flow_template(page_breaks=True, blank_spacers=True)
    cv = make_cv(n_exp=2, n_bullets=2, n_edu=1)
    docx, report = render(tpl, cv)
    d = Document(BytesIO(docx))
    assert not [b for b in d.element.body.iter(qn("w:br")) if b.get(qn("w:type")) == "page"]
    assert report.fill.layout.removed_page_breaks >= 3
    body_paras = [p for p in d.element.body if p.tag == qn("w:p")]
    # un espaceur entre deux blocs de texte est conservé, mais jamais deux lignes vides empilées
    for a, b in zip(body_paras, body_paras[1:]):
        assert not (is_blank_paragraph(a) and is_blank_paragraph(b)), "lignes vides empilées"
    assert not is_blank_paragraph(body_paras[-1]) or len(body_paras) == 1 or not is_blank_paragraph(body_paras[-2])
    assert_all_content_present(cv, docx)


def test_flow_template_overflow_clones_experience_block_in_its_own_section():
    tpl = make_flow_template(n_exp_slots=2)
    cv = make_cv(n_exp=5, n_bullets=4)
    docx, report = render(tpl, cv)
    text = visible_text(docx)
    assert report.fill.expanded["experiences"] == 3
    assert report.fill.expanded["puces"] == 5 * 2  # 2 puces par emplacement → 4 demandées
    # ordre conservé et tout est AVANT la section FORMATION (rien ajouté hors de sa section)
    order = [text.index(f"Société Exemple {k}") for k in range(1, 6)]
    assert order == sorted(order)
    assert order[-1] < text.index("FORMATION")
    assert_all_content_present(cv, docx)


def test_unused_experience_slots_are_removed():
    tpl = make_flow_template(n_exp_slots=4)
    docx, _ = render(tpl, make_cv(n_exp=1))
    text = visible_text(docx)
    assert "Société Exemple 1" in text and "[ENTREPRISE" not in text


@needs_office
def test_flow_template_renders_without_blank_page_and_fewer_pages_than_template():
    tpl = make_flow_template(page_breaks=True, blank_spacers=True)
    template_pages = pdf_pages(tpl).page_count
    docx, _ = render(tpl, make_cv(n_exp=2, n_bullets=2, n_edu=1))
    r = pdf_pages(docx)
    assert template_pages >= 4 and r.page_count < template_pages and r.blank_pages == []


# ------------------------------------------------------------------ tableaux et zones de texte
def test_table_and_textbox_template_is_filled_and_structure_kept():
    tpl = make_table_textbox_template()
    cv = make_cv(n_exp=2, n_bullets=2, n_cat=2)
    docx, report = render(tpl, cv)
    text = visible_text(docx)
    assert "Data Engineer Senior" in text and "12 ans d'expérience" in text   # contenu des zones de texte
    assert "Jeanne Exemple" in text and "Python" in text
    assert "[" not in text
    d = Document(BytesIO(docx))
    assert len(d.tables) == 2                                              # tableaux conservés
    assert count_tags(docx, "w:txbxContent") >= 2                          # zones de texte conservées


def test_icon_in_same_run_as_replaced_text_is_preserved():
    """Régression : `run.text = ...` supprimait aussi le <w:drawing> du run."""
    tpl = make_table_textbox_template(with_icon=True)
    before = count_tags(tpl, "w:drawing")
    docx, _ = render(tpl, make_cv())
    assert count_tags(docx, "w:drawing") >= before - 0  # icône + zones de texte
    d = Document(BytesIO(docx))
    pics = [e for e in d.element.body.iter() if e.tag.endswith("}pic")]
    assert len(pics) == 1, "l'icône doit survivre au remplacement du texte"


def test_empty_textbox_and_empty_table_rows_are_removed():
    tpl = make_table_textbox_template()
    cv = make_cv(n_exp=1, n_cat=1)
    cv.sectors = ""                       # la zone « Secteurs : [SECTEURS] » doit disparaître
    docx, _ = render(tpl, cv)
    text = visible_text(docx)
    assert "Secteurs" not in text
    assert count_tags(docx, "w:txbxContent") == 2     # 1 boîte restante × (mc:Choice + mc:Fallback)
    d = Document(BytesIO(docx))
    assert len(d.tables[-1].rows) == 2                # en-tête + 1 ligne de compétences (2 lignes vides retirées)


def test_skills_table_without_any_category_is_removed_with_its_heading():
    tpl = make_table_textbox_template()
    cv = make_cv(n_exp=1, n_cat=0)
    docx, _ = render(tpl, cv)
    text = visible_text(docx)
    assert "Compétences / outils" not in text and "[DOMAINE" not in text


def test_skills_table_grows_by_cloning_rows():
    tpl = make_table_textbox_template()
    cv = make_cv(n_exp=1, n_cat=6)
    docx, report = render(tpl, cv)
    d = Document(BytesIO(docx))
    assert len(d.tables[-1].rows) == 7 and report.fill.expanded["competences"] == 4
    assert "Outil 6a" in visible_text(docx)


def test_no_duplicate_drawing_ids_after_cloning():
    tpl = make_flow_template()
    docx, _ = render(tpl, make_cv(n_exp=4))
    ids = [e.get("id") for e in Document(BytesIO(docx)).element.body.iter() if e.tag.endswith("}docPr")]
    assert len(ids) == len(set(ids))


def test_brand_in_header_is_never_removed_even_without_data():
    tpl = make_flow_template(brand="ACME CONSULTING")
    cv = make_cv(n_exp=1)
    cv.email = ""
    docx, _ = render(tpl, cv)
    assert "ACME CONSULTING" in visible_text(docx)


def test_legacy_mapper_interface_still_works():
    tpl = make_flow_template()
    from app.services.template.templating.template_filler import fill_template_in_place

    def mapper(payload, cv, api_key=None, model=None):
        return {str(b["id"]): "X" for b in payload if "NOM" in b["text"]}

    out = fill_template_in_place(Document(BytesIO(tpl)), make_cv(), mapper=mapper)
    assert out and "X" in docx_visible_text(out)


def test_education_cloned_inside_table_cell_of_the_template():
    tpl = make_table_textbox_template(with_education=True)
    cv = make_cv(n_exp=1, n_edu=4)
    docx, report = render(tpl, cv)
    assert report.fill.expanded["formations"] == 3
    d = Document(BytesIO(docx))
    left_text = "\n".join(p.text for p in d.tables[0].rows[0].cells[0].paragraphs)
    assert all(f"Master {k}" in left_text for k in range(1, 5))     # reste dans la colonne et la section FORMATION


def test_template_without_education_slot_is_reported_never_silent():
    tpl = make_table_textbox_template(with_education=False)
    cv = make_cv(n_exp=1, n_edu=2)
    docx, report = render(tpl, cv)
    assert report.fill.unplaced.get("formations") == 2
    issues = check_render_fidelity(cv, docx, report.fill.unplaced)
    assert any(i.code == "education_missing" and i.severity == "error" for i in issues)


def _assert_each_role_follows_its_company(text, n):
    pos = [(text.index(f"Société Exemple {k}"), text.index(f"Consultant Données {k}")) for k in range(1, n + 1)]
    for k, (company, role) in enumerate(pos):
        assert company < role, f"poste {k + 1} avant son entreprise"
        if k + 1 < n:
            assert role < pos[k + 1][0], f"le poste {k + 1} est passé après l'entreprise {k + 2} (bloc mal cloné)"


def test_cloned_experience_blocks_stay_whole_in_flow_template():
    docx, _ = render(make_flow_template(n_exp_slots=2), make_cv(n_exp=5, n_bullets=3))
    _assert_each_role_follows_its_company(visible_text(docx), 5)


def test_cloned_experience_blocks_stay_whole_inside_table_cell():
    docx, _ = render(make_table_textbox_template(), make_cv(n_exp=4, n_bullets=3))
    _assert_each_role_follows_its_company(visible_text(docx), 4)


def test_llm_labels_are_cached_so_second_run_costs_no_call(monkeypatch, tmp_path):
    from app.services.generator.ai import groq_service as g
    monkeypatch.setenv("CV_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CV_LABELER", "auto")
    blocks = [{"id": "b1", "text": "Texte libre sans marqueur"}, {"id": "b2", "text": "Autre ligne"}]
    calls = []
    monkeypatch.setattr(g, "_get_client", lambda k: object())
    monkeypatch.setattr(g, "_get_model", lambda m: "m")
    monkeypatch.setattr(g, "_label_blocks", lambda c, m, b: (calls.append(1), {"b1": "SUMMARY", "b2": "KEEP"})[1])
    monkeypatch.setattr(g, "_relabel_suspicious", lambda c, m, by_id, labels, bb: labels)
    assert g.label_template_blocks(blocks) == {"b1": "SUMMARY", "b2": "KEEP"}
    assert g.label_template_blocks(blocks) == {"b1": "SUMMARY", "b2": "KEEP"}
    assert len(calls) == 1
    monkeypatch.setenv("CV_LABELER", "strict")           # avec cache : accepté, sans LLM
    assert g.label_template_blocks(blocks)["b1"] == "SUMMARY"
    other = [{"id": "b1", "text": "Un autre template"}]
    import pytest
    with pytest.raises(ValueError, match="CV_LABELER=auto"):
        g.label_template_blocks(other)
    monkeypatch.setenv("CV_LABELER", "heuristic")        # heuristic : un seul appel LLM puis cache
    assert g.label_template_blocks(other) == {"b1": "SUMMARY", "b2": "KEEP"} or len(calls) == 2


# ------------------------------------------------------------------ titre sur deux lignes dans un paragraphe justifié
def test_line_break_in_justified_paragraph_is_left_aligned():
    """Régression : « Data Scientist⏎3 ans » dans un paragraphe justifié s'affichait « Data ……… Scientist »."""
    from docx.oxml import OxmlElement
    from app.services.template.templating.template_filler import _write_run_text

    doc = Document()
    par = doc.add_paragraph("x")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = par.runs[0]._r
    for t in run.findall(qn("w:t")):
        run.remove(t)
    _write_run_text(run, "Data Scientist\n3 ans d'expérience")
    assert par.alignment == WD_ALIGN_PARAGRAPH.LEFT

    single = doc.add_paragraph("y")
    single.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r2 = single.runs[0]._r
    for t in r2.findall(qn("w:t")):
        r2.remove(t)
    _write_run_text(r2, "Un seul paragraphe de résumé")
    assert single.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY   # sans retour à la ligne : inchangé


# ------------------------------------------------------------------ parcours : dates en face de leurs entreprises
def _parcours_template():
    doc = Document()
    t = doc.add_table(rows=5, cols=2)
    rows = [("", "Alpha – Role A"), ("", "Beta – Role B"), ("2020 – 2021", "Gamma – Role C"),
            ("2019 – 2020", "Delta – Role D"), ("2018 – 2019", "Epsilon – Role E")]
    for r, (d, c) in zip(t.rows, rows):
        r.cells[0].paragraphs[0].text = d
        r.cells[1].paragraphs[0].text = c
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def test_parcours_period_stays_on_the_row_of_its_company():
    """Régression : étiquettes mémorisées EXP_HEADER:0/1 sur des lignes sans date, EXP_PERIOD:0 en face de
    EXP_HEADER:2 → dates décalées de deux lignes sous leurs entreprises."""
    from app.services.template.templating.template_filler import fill_template
    from helpers import make_cv

    labels_by_text = {"Alpha – Role A": "EXP_HEADER:0", "Beta – Role B": "EXP_HEADER:1",
                      "2020 – 2021": "EXP_PERIOD:0", "Gamma – Role C": "EXP_HEADER:2",
                      "2019 – 2020": "EXP_PERIOD:1", "Delta – Role D": "EXP_HEADER:3",
                      "2018 – 2019": "EXP_PERIOD:2", "Epsilon – Role E": "EXP_HEADER:4"}

    def labeler(payload, api_key=None, model=None):
        return {str(b["id"]): labels_by_text.get(b["text"].strip(), "KEEP") for b in payload}

    cv = make_cv(n_exp=2)
    docx_bytes, report = fill_template(Document(BytesIO(_parcours_template())), cv, labeler=labeler)
    out = Document(BytesIO(docx_bytes))
    rows = [(r.cells[0].text.strip(), r.cells[1].text.strip()) for r in out.tables[0].rows
            if r.cells[0].text.strip() or r.cells[1].text.strip()]
    assert len(rows) == 2, rows
    for (date, company), exp in zip(rows, cv.experiences):
        assert exp.period.replace(" ", "") in date.replace(" ", "").replace("–", "-") or exp.period in date, rows
        assert exp.company in company, rows


def test_language_line_splits_name_and_level():
    from app.services.generator.ai.groq_service import SPLIT_MARK, _language_line
    assert _language_line("Arabe (langue maternelle)") == f"Arabe{SPLIT_MARK} (langue maternelle)"
    assert _language_line("Anglais - B2") == f"Anglais{SPLIT_MARK} B2"
    assert _language_line("Français") == "Français"


def test_single_bold_run_line_keeps_name_bold_and_level_regular():
    from app.services.generator.ai.groq_service import SPLIT_MARK
    from app.services.template.templating.template_filler import _set_text

    doc = Document()
    par = doc.add_paragraph()
    par.add_run("[LANGUE] — [NIVEAU]").bold = True
    assert _set_text(par, f"Arabe{SPLIT_MARK} (langue maternelle)") is True
    assert par.text == "Arabe (langue maternelle)"
    assert [r.bold for r in par.runs] == [True, None]


def test_key_skills_beyond_template_slots_get_their_own_lines():
    from app.services.template.templating.template_filler import fill_template
    from helpers import make_cv

    doc = Document()
    for k in range(3):
        doc.add_paragraph(f"[COMPÉTENCE {k + 1}]")
    labels = {f"[COMPÉTENCE {k + 1}]": f"KEY_SKILL:{k}" for k in range(3)}

    def labeler(payload, api_key=None, model=None):
        return {str(b["id"]): labels.get(b["text"].strip(), "KEEP") for b in payload}

    cv = make_cv()
    cv.key_skills = ["Python", "SQL", "Machine Learning", "MLOps", "Power BI"]
    data, _ = fill_template(doc, cv, labeler=labeler)
    texts = [p.text for p in Document(BytesIO(data)).paragraphs if p.text.strip()]
    assert texts == cv.key_skills, texts


# ------------------------------------------------------------------ section Expériences reconstruite
def _irregular_experience_template() -> bytes:
    """Exemple irrégulier : 2e expérience sans « Domaine », en-têtes ombrés (entreprise puis poste)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")

    def shaded(text):
        p = doc.add_paragraph(text)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        p._p.get_or_add_pPr().append(shd)

    for k, with_domain in ((1, True), (2, False)):
        shaded(f"Entreprise exemple {k}")
        shaded(f"Poste exemple {k}")
        if with_domain:
            doc.add_paragraph("Domaine : banque")
        doc.add_paragraph("• Mission exemple A")
        doc.add_paragraph("• Mission exemple B")
        doc.add_paragraph("Environnement : Linux")
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_irregular_experience_labels_are_rebuilt_in_the_right_order():
    cv = make_cv(n_exp=3, n_bullets=2, n_edu=1, n_cat=1)

    def labeler(payload, api_key=None, model=None):          # étiquettes volontairement fausses
        labels, n = {}, 0
        for b in payload:
            t = b["text"]
            if t.startswith("EXPÉRIENCES"):
                labels[str(b["id"])] = "KEEP"
                continue
            n += 1
            labels[str(b["id"])] = ("EXP_COMPANY:0" if n == 1 else "EXP_BULLET:0.5" if n % 2 else "EXP_ENV:0")
        return labels

    from app.services.template.templating.template_filler import fill_template
    data, report = fill_template(Document(BytesIO(_irregular_experience_template())), cv, labeler=labeler)
    paragraphs = [p.text for p in Document(BytesIO(data)).paragraphs if p.text.strip()]
    assert any("reconstruite" in w for w in report.warnings)
    for k in range(3):
        company = next(i for i, x in enumerate(paragraphs) if x.split("\t")[0] == cv.experiences[k].company)
        assert paragraphs[company + 1] == cv.experiences[k].role
        bullets = paragraphs[company + 2: company + 2 + 6]
        assert any(cv.experiences[k].highlights[0][:20] in b for b in bullets)


def test_copyright_year_is_refreshed_in_split_footer_runs():
    from datetime import datetime

    from app.services.template.templating.template_engine import refresh_copyright_year

    doc = Document()
    p = doc.sections[0].footer.paragraphs[0]
    for part in ("© Copyright I-LEAD Consulting 20", "17", ". Reproduction et diffusion interdites."):
        p.add_run(part)
    buf = BytesIO()
    doc.save(buf)
    out = Document(BytesIO(refresh_copyright_year(buf.getvalue())))
    assert f"Consulting {datetime.now().year}. Reproduction" in out.sections[0].footer.paragraphs[0].text


def test_anonymize_option_uses_initials(monkeypatch, ilead_template):
    monkeypatch.setenv("CV_ANONYMIZE", "1")
    cv = make_cv(1, 1, 1, 1, name="Mohamed MARIKO")
    docx, _ = render(ilead_template, cv)
    text = visible_text(docx)
    assert "M. M." in text and "MARIKO" not in text and cv.email not in text


def test_bold_markers_in_summary_become_bold_runs_without_asterisks(ilead_template):
    cv = make_cv(1, 1, 1, 1)
    cv.summary = "Ingénieur spécialisé en **intégration continue** et **Kubernetes**, solide culture ITIL."
    docx, _ = render(ilead_template, cv)
    doc = Document(BytesIO(docx))
    assert "**" not in visible_text(docx)
    runs = [(r.xpath("string(.)"), bool(r.xpath("./w:rPr/w:b"))) for r in doc.element.body.iter(qn("w:r"))]
    assert ("intégration continue", True) in runs and ("Kubernetes", True) in runs
    assert (" et ", False) in runs
    assert "solide culture ITIL." in visible_text(docx)


def test_synthese_subtitle_lines_are_removed():
    doc = Document()
    doc.add_paragraph("SYNTHÈSE")
    doc.add_paragraph("[INTITULÉ DU POSTE]")
    doc.add_paragraph("[ANNÉES] d'expérience")
    doc.add_paragraph("[Résumé du profil en quelques lignes]")
    from app.services.template.templating.template_filler import fill_template
    cv = make_cv(1, 1, 1, 1)

    def labeler(payload, api_key=None, model=None):
        names = {"SYNTHÈSE": "KEEP", "[INTITULÉ DU POSTE]": "TITLE", "[ANNÉES] d'expérience": "YEARS"}
        return {str(b["id"]): names.get(b["text"], "SUMMARY") for b in payload}

    data, _ = fill_template(doc, cv, labeler=labeler)
    paras = [p.text for p in Document(BytesIO(data)).paragraphs if p.text.strip()]
    assert paras[0] == "SYNTHÈSE" and paras[1].startswith(cv.summary[:20]) and len(paras) == 2


def test_anonymize_argument_overrides_environment(monkeypatch, ilead_template):
    from app.services.template.templating.template_engine import render_cv_with_report as rcv

    cv = make_cv(1, 1, 1, 1, name="Mohamed MARIKO")
    monkeypatch.setenv("CV_ANONYMIZE", "1")
    kept, _ = rcv(ilead_template, cv, "tpl.docx", anonymize=False)
    assert "MARIKO" in visible_text(kept)
    anon, _ = rcv(ilead_template, cv, "tpl.docx", anonymize=True)
    assert "MARIKO" not in visible_text(anon) and "M. M." in visible_text(anon)


def test_skills_grid_with_wrong_labels_is_relabelled_from_its_structure():
    from app.services.template.templating.template_filler import fill_template

    doc = Document()
    doc.add_paragraph("COMPETENCES")
    table = doc.add_table(rows=4, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Domaine", "Outils"
    for r in range(1, 4):
        table.cell(r, 0).text, table.cell(r, 1).text = f"Catégorie exemple {r}", f"outil exemple {r}"
    cv = make_cv(1, 1, 1, 3)

    def labeler(payload, api_key=None, model=None):          # numérotation volontairement fausse
        names = {}
        for b in payload:
            t = b["text"]
            names[str(b["id"])] = "KEEP" if t in ("COMPETENCES", "Domaine", "Outils") else "SKILLS_ALL"
        return names

    data, report = fill_template(doc, cv, labeler=labeler)
    out = Document(BytesIO(data))
    cells = [[c.text for c in row.cells] for row in out.tables[0].rows]
    assert [row[0] for row in cells[1:]] == [c.category for c in cv.skills_by_category]
    assert [row[1] for row in cells[1:]] == [c.items for c in cv.skills_by_category]


def _band_table_template() -> bytes:
    """Chaque expérience : bandeau = tableau grisé (entreprise + poste), puis Domaine / puces / Environnement."""
    from docx.oxml import OxmlElement

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    for k, with_domain in ((1, True), (2, False), (3, True)):
        table = doc.add_table(rows=1, cols=1)
        cell = table.cell(0, 0)
        cell.paragraphs[0].text = f"Entreprise exemple {k}"
        cell.add_paragraph(f"Poste exemple {k}")
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        cell._tc.get_or_add_tcPr().append(shd)
        if with_domain:
            doc.add_paragraph("Domaine : banque")
        doc.add_paragraph("• Mission exemple A")
        doc.add_paragraph("• Mission exemple B")
        doc.add_paragraph("Environnement : Linux")
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_experience_bands_in_tables_are_rebuilt_in_the_right_order():
    from app.services.template.templating.template_filler import fill_template

    cv = make_cv(n_exp=4, n_bullets=2, n_edu=1, n_cat=1)

    def labeler(payload, api_key=None, model=None):          # étiquettes décalées, comme dans le template réel
        labels, n = {}, 0
        for b in payload:
            t = b["text"]
            if t.startswith("EXPÉRIENCES"):
                labels[str(b["id"])] = "KEEP"
                continue
            n += 1
            labels[str(b["id"])] = (f"EXP_COMPANY:{n // 7}" if t.startswith("Entreprise") else
                                    f"EXP_ROLE:{n // 7}" if t.startswith("Poste") else
                                    "EXP_DOMAIN:11" if t.startswith("Domaine") else
                                    "EXP_ENV:2" if t.startswith("Environnement") else f"EXP_BULLET:2.{n}")
        return labels

    data, report = fill_template(Document(BytesIO(_band_table_template())), cv, labeler=labeler)
    out = Document(BytesIO(data))
    assert any("reconstruite" in w for w in report.warnings)
    # ordre du corps : tableau (entreprise, poste) puis Domaine, puces, Environnement de LA MÊME expérience
    seq = []
    for el in out.element.body:
        tag = el.tag.split("}")[1]
        if tag == "tbl":
            seq.append("T:" + "|".join(t.text or "" for t in el.iter(qn("w:t"))))
        elif tag == "p":
            txt = "".join(t.text or "" for t in el.iter(qn("w:t")))
            if txt.strip():
                seq.append("P:" + txt)
    for k, exp in enumerate(cv.experiences):
        i = next(n for n, x in enumerate(seq) if x.startswith("T:") and exp.company in x)
        assert exp.role in seq[i]
        assert exp.highlights[0][:15] in seq[i + 1] + seq[i + 2] + seq[i + 3]
        assert exp.environment[:10] in seq[i + 3] + seq[i + 4]


def test_band_table_with_company_period_and_role_is_rebuilt():
    from docx.oxml import OxmlElement

    from app.services.template.templating.template_filler import fill_template

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    for k, with_domain in ((1, True), (2, False)):
        table = doc.add_table(rows=1, cols=1)
        cell = table.cell(0, 0)
        cell.paragraphs[0].text = f"Entreprise exemple {k}"
        cell.add_paragraph(f"Janvier 20{k}0 - Mars 20{k}2")
        cell.add_paragraph(f"Poste exemple {k}")
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        cell._tc.get_or_add_tcPr().append(shd)
        if with_domain:
            doc.add_paragraph("Domaine : banque")
        doc.add_paragraph("• Mission exemple A")
        doc.add_paragraph("Environnement : Linux")
    buf = BytesIO()
    doc.save(buf)
    cv = make_cv(n_exp=3, n_bullets=2, n_edu=1, n_cat=1)

    def labeler(payload, api_key=None, model=None):
        out = {}
        for b in payload:
            t = b["text"]
            out[str(b["id"])] = ("KEEP" if t.startswith("EXPÉRIENCES") else
                                 "EXP_COMPANY:0" if t.startswith("Entreprise") else
                                 "EXP_PERIOD:0" if t.startswith("Janvier") else
                                 "EXP_ROLE:0" if t.startswith("Poste") else
                                 "EXP_DOMAIN:9" if t.startswith("Domaine") else
                                 "EXP_ENV:9" if t.startswith("Environnement") else "EXP_BULLET:9.9")
        return out

    data, report = fill_template(Document(BytesIO(buf.getvalue())), cv, labeler=labeler)
    out = Document(BytesIO(data))
    texts = ["|".join(t.text or "" for t in tbl.iter(qn("w:t"))) for tbl in out.element.body.iter(qn("w:tbl"))]
    assert len(texts) == 3
    for k, exp in enumerate(cv.experiences):
        assert exp.company in texts[k] and exp.period in texts[k] and exp.role in texts[k]


def test_bullet_lead_in_is_bold(ilead_template):
    cv = make_cv(1, 1, 1, 1)
    cv.experiences[0].highlights = ["Support N2/N3 : traitement des incidents complexes."]
    docx, _ = render(ilead_template, cv)
    doc = Document(BytesIO(docx))
    runs = [(r.xpath("string(.)"), bool(r.xpath("./w:rPr/w:b"))) for r in doc.element.body.iter(qn("w:r"))]
    assert ("Support N2/N3 :", True) in runs
    assert "Support N2/N3 : traitement des incidents complexes." in visible_text(docx)


def _textbox_period_template() -> bytes:
    """Bandeau = paragraphe grisé « Entreprise » + zone de texte ancrée (période) avec copie mc:Fallback ;
    poste dans un paragraphe grisé suivant."""
    from docx.oxml import OxmlElement, parse_xml

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")

    def shade(par):
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        par._p.get_or_add_pPr().append(shd)

    box = ('<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
           'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
           'xmlns:v="urn:schemas-microsoft-com:vml"><mc:AlternateContent>'
           '<mc:Choice Requires="wps"><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:t>{t}</w:t></w:r></w:p>'
           '</w:txbxContent></v:textbox></v:shape></w:pict></mc:Choice>'
           '<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:t>{t}</w:t></w:r></w:p>'
           '</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback></mc:AlternateContent></w:r>')
    for k in (1, 2):
        company = doc.add_paragraph(f"Entreprise exemple {k}")
        shade(company)
        company._p.append(parse_xml(box.format(t=f"Janvier 20{k}0 - Mars 20{k}2")))
        role = doc.add_paragraph(f"Poste exemple {k}")
        shade(role)
        doc.add_paragraph("Domaine : banque")
        doc.add_paragraph("• Mission exemple A")
        doc.add_paragraph("Environnement : Linux")
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_header_band_with_period_in_text_box_gets_every_experience_and_period():
    from app.services.template.templating.template_filler import fill_template

    cv = make_cv(n_exp=3, n_bullets=2, n_edu=1, n_cat=1)

    def labeler(payload, api_key=None, model=None):
        out = {}
        for b in payload:
            t = b["text"]
            out[str(b["id"])] = ("KEEP" if t.startswith("EXPÉRIENCES") else
                                 "EXP_COMPANY:0" if t.startswith("Entreprise") else
                                 "BLANK" if t.startswith("Janvier") else      # période mal étiquetée
                                 "EXP_ROLE:0" if t.startswith("Poste") else
                                 "EXP_DOMAIN:9" if t.startswith("Domaine") else
                                 "EXP_ENV:9" if t.startswith("Environnement") else "EXP_BULLET:9.9")
        return out

    data, report = fill_template(Document(BytesIO(_textbox_period_template())), cv, labeler=labeler)
    xml = Document(BytesIO(data)).element.xml
    for exp in cv.experiences:
        assert exp.company in xml and exp.role in xml and exp.period in xml, exp.company


def test_band_period_uses_full_month_names_when_the_example_does():
    from app.services.template.templating.template_filler import fill_template

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    doc.add_paragraph("Entreprise exemple\tJanvier 2020 - Mars 2022")
    doc.add_paragraph("Poste exemple")
    cv = make_cv(n_exp=1, n_bullets=1, n_edu=1, n_cat=1)
    cv.experiences[0].period = "Janv. 2011 – Déc. 2013"

    def labeler(payload, api_key=None, model=None):
        return {str(b["id"]): ("KEEP" if b["text"].startswith("EXPÉ") else
                               "EXP_COMPANY:0" if b["text"].startswith("Entreprise") else "EXP_ROLE:0")
                for b in payload}

    data, _ = fill_template(doc, cv, labeler=labeler)
    assert "Janvier 2011 - Décembre 2013" in "\n".join(p.text for p in Document(BytesIO(data)).paragraphs)


def test_floating_text_box_bands_with_wrong_labels_are_rebuilt():
    from docx.oxml import parse_xml

    from app.services.template.templating.template_filler import fill_template

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    box = ('<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
           'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
           'xmlns:v="urn:schemas-microsoft-com:vml"><mc:AlternateContent>'
           '<mc:Choice Requires="wps"><w:pict><v:shape><v:textbox><w:txbxContent>{c}</w:txbxContent></v:textbox></v:shape></w:pict></mc:Choice>'
           '<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>{c}</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback>'
           '</mc:AlternateContent></w:r>')
    for k, with_domain in ((1, True), (2, False)):
        host = doc.add_paragraph()
        inner = (f"<w:p><w:r><w:t>Entreprise exemple {k}</w:t></w:r></w:p>"
                 f"<w:p><w:r><w:t>Poste exemple {k}</w:t></w:r></w:p>")
        host._p.append(parse_xml(box.format(c=inner)))
        if with_domain:
            doc.add_paragraph("Domaine : banque")
        doc.add_paragraph("• Mission exemple A")
        doc.add_paragraph("Environnement : Linux")
    buf = BytesIO()
    doc.save(buf)
    cv = make_cv(n_exp=3, n_bullets=2, n_edu=1, n_cat=1)

    def labeler(payload, api_key=None, model=None):          # les deux lignes du bandeau : même étiquette
        out = {}
        for b in payload:
            t = b["text"]
            out[str(b["id"])] = ("KEEP" if t.startswith("EXPÉRIENCES") else
                                 "EXP_COMPANY:0" if t.startswith(("Entreprise", "Poste")) else
                                 "EXP_DOMAIN:9" if t.startswith("Domaine") else
                                 "EXP_ENV:9" if t.startswith("Environnement") else "EXP_BULLET:9.9")
        return out

    data, report = fill_template(Document(BytesIO(buf.getvalue())), cv, labeler=labeler)
    xml = Document(BytesIO(data)).element.xml
    assert any("reconstruite" in w for w in report.warnings), report.warnings
    pos = [xml.index(exp.company) for exp in cv.experiences]
    assert pos == sorted(pos)
    for exp in cv.experiences:
        assert exp.role in xml


def test_band_anchored_in_the_domain_paragraph_is_cloned_for_every_experience():
    from docx.oxml import parse_xml

    from app.services.template.templating.template_filler import fill_template

    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    box = ('<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
           'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
           'xmlns:v="urn:schemas-microsoft-com:vml"><mc:AlternateContent>'
           '<mc:Choice Requires="wps"><w:pict><v:shape><v:textbox><w:txbxContent>{c}</w:txbxContent></v:textbox></v:shape></w:pict></mc:Choice>'
           '<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>{c}</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback>'
           '</mc:AlternateContent></w:r>')
    for k in (1, 2):                                   # 2 expériences dans l'exemple, bandeau ancré dans « Domaine »
        host = doc.add_paragraph("Domaine : banque")
        inner = (f"<w:p><w:r><w:t>Entreprise exemple {k}</w:t></w:r></w:p>"
                 f"<w:p><w:r><w:t>Janvier 20{k}0 - Mars 20{k}2</w:t></w:r></w:p>"
                 f"<w:p><w:r><w:t>Poste exemple {k}</w:t></w:r></w:p>")
        host._p.append(parse_xml(box.format(c=inner)))
        doc.add_paragraph("• Mission exemple A")
        doc.add_paragraph("Environnement : Linux")
    buf = BytesIO()
    doc.save(buf)
    cv = make_cv(n_exp=4, n_bullets=2, n_edu=1, n_cat=1)
    cv.experiences[1].domain = ""                      # une expérience sans domaine garde pourtant son bandeau

    def labeler(payload, api_key=None, model=None):
        out = {}
        for b in payload:
            t = b["text"]
            out[str(b["id"])] = ("KEEP" if t.startswith("EXPÉRIENCES") else
                                 "EXP_COMPANY:0" if t.startswith(("Entreprise", "Poste")) else
                                 "EXP_PERIOD:0" if t.startswith("Janvier") else
                                 "EXP_DOMAIN:3" if t.startswith("Domaine") else
                                 "EXP_ENV:3" if t.startswith("Environnement") else "EXP_BULLET:3.3")
        return out

    data, report = fill_template(Document(BytesIO(buf.getvalue())), cv, labeler=labeler)
    xml = Document(BytesIO(data)).element.xml
    assert any("reconstruite" in w for w in report.warnings), report.warnings
    for exp in cv.experiences:
        assert xml.count(exp.company) >= 1 and exp.role in xml and exp.period in xml, exp.company
    pos = [xml.index(exp.company) for exp in cv.experiences]
    assert pos == sorted(pos)


def test_band_without_period_slot_gets_the_period_on_the_right_in_orange():
    from app.services.template.templating.template_filler import fill_template

    cv = make_cv(n_exp=3, n_bullets=2, n_edu=1, n_cat=1)

    def labeler(payload, api_key=None, model=None):
        labels, n = {}, 0
        for b in payload:
            t = b["text"]
            if t.startswith("EXPÉRIENCES"):
                labels[str(b["id"])] = "KEEP"
                continue
            n += 1
            labels[str(b["id"])] = ("EXP_COMPANY:0" if n == 1 else "EXP_BULLET:0.5" if n % 2 else "EXP_ENV:0")
        return labels

    data, _ = fill_template(Document(BytesIO(_irregular_experience_template())), cv, labeler=labeler)
    out = Document(BytesIO(data))
    for exp in cv.experiences:
        par = next(p for p in out.paragraphs if p.text.startswith(exp.company))
        assert par.text == f"{exp.company}\t{exp.period}", par.text
        assert par._p.find(qn("w:pPr")).find(qn("w:tabs")) is not None
        orange = [r for r in par._p.findall(qn("w:r")) if r.find(".//" + qn("w:color")) is not None
                  and r.find(".//" + qn("w:color")).get(qn("w:val")) == "F89633"]
        assert orange and "".join(t.text for t in orange[0].iter(qn("w:t"))) == exp.period
