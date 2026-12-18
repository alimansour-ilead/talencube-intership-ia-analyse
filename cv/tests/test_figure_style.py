from docx import Document
from docx.oxml.ns import qn

from app.services.template.layout.figure_style import style_key_figures, widen_parcours_periods


def _doc_with_figures():
    d = Document()
    d.add_paragraph("EN CHIFFRES")
    t = d.add_table(rows=2, cols=3)
    for i, c in enumerate(t.rows[0].cells + t.rows[1].cells):
        c.paragraphs[0].add_run(f"V{i}")
        c.add_paragraph("label")
    return d, t


def test_key_figures_become_separate_cards():
    d, t = _doc_with_figures()
    assert style_key_figures(d) == 1
    pr = t._tbl.tblPr
    assert pr.find(qn("w:tblCellSpacing")) is not None
    cell = t.rows[0].cells[0]._tc.tcPr
    top = cell.find(qn("w:tcBorders")).find(qn("w:top"))
    assert top.get(qn("w:sz")) == "18" and cell.find(qn("w:shd")).get(qn("w:fill")) == "FFFFFF"
    assert [e.tag.split("}")[1] for e in cell] == ["tcW", "tcBorders", "shd", "tcMar", "vAlign"] or "tcBorders" in [e.tag.split("}")[1] for e in cell]


def test_table_without_chiffres_title_untouched():
    d = Document()
    d.add_paragraph("AUTRE")
    d.add_table(rows=1, cols=3)
    assert style_key_figures(d) == 0


def test_parcours_period_column_is_widened():
    d = Document()
    t = d.add_table(rows=2, cols=3)
    t.rows[0].cells[1].paragraphs[0].add_run("PARCOURS")
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), (2900, 2000, 5000)):
        gc.set(qn("w:w"), str(w))
    assert widen_parcours_periods(d) == 1
    ws = [int(g.get(qn("w:w"))) for g in t._tbl.tblGrid.findall(qn("w:gridCol"))]
    assert ws[1] > 2000 and sum(ws) == 9900


def test_parcours_periods_use_hyphen_and_auj():
    d = Document()
    t = d.add_table(rows=2, cols=3)
    t.rows[0].cells[1].paragraphs[0].add_run("PARCOURS")
    t.rows[1].cells[1].paragraphs[0].add_run("Août 2023 – Présent")
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), (2900, 2000, 5000)):
        gc.set(qn("w:w"), str(w))
    widen_parcours_periods(d)
    assert t.rows[1].cells[1].text == "Août 2023 - auj."
