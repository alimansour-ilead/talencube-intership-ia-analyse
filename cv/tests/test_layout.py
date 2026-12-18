"""docx_layout : paragraphes vides, sauts de page, sections, espacements."""
from io import BytesIO

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Pt

from app.services.template.layout.docx_layout import LayoutOptions, apply_layout_policy, is_blank_paragraph
from conftest import needs_office
from helpers import count_tags, make_two_adjacent_tables_template


def _doc_with(*items):
    doc = Document()
    for it in items:
        if it == "BR":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        else:
            doc.add_paragraph(it)
    return doc


def _texts(doc):
    return [p.text for p in doc.paragraphs]


def test_removes_blank_paragraphs_but_keeps_text():
    doc = _doc_with("A", "", "", "B", "")
    report = apply_layout_policy(doc)
    assert [t for t in _texts(doc) if t] == ["A", "B"]
    assert report.removed_blank_paragraphs >= 3
    assert not any(is_blank_paragraph(p._p) for p in doc.paragraphs[:-1])


def test_keeps_horizontal_rule_paragraph_with_border():
    doc = _doc_with("A", "", "B")
    ppr = doc.paragraphs[1]._p.get_or_add_pPr()
    ppr.append(ppr.makeelement(qn("w:pBdr"), {}))  # filet horizontal : paragraphe vide mais visuel
    apply_layout_policy(doc)
    assert len(doc.paragraphs) == 3


def test_blank_paragraph_between_tables_is_collapsed_not_removed():
    doc = Document(BytesIO(make_two_adjacent_tables_template()))
    apply_layout_policy(doc)
    kinds = [c.tag.split("}")[1] for c in doc.element.body if not c.tag.endswith("sectPr")]
    assert kinds[:3] == ["tbl", "p", "tbl"], "deux tableaux collés fusionneraient dans Word"
    spacing = doc.element.body[1].find(qn("w:pPr")).find(qn("w:spacing"))
    assert spacing.get(qn("w:line")) == "20" and spacing.get(qn("w:lineRule")) == "exact"


def test_document_ending_with_table_keeps_a_tiny_final_paragraph():
    doc = Document()
    doc.add_table(rows=1, cols=1).rows[0].cells[0].text = "X"
    apply_layout_policy(doc)
    last = [c for c in doc.element.body if not c.tag.endswith("sectPr")][-1]
    assert last.tag == qn("w:p")
    assert last.find(qn("w:pPr")).find(qn("w:spacing")).get(qn("w:line")) == "20"


def test_inline_picture_paragraph_is_not_blank(tmp_path):
    from io import BytesIO as B
    from PIL import Image
    buf = B()
    Image.new("RGB", (10, 10), "red").save(buf, "PNG")
    buf.seek(0)
    doc = Document()
    doc.add_paragraph("A")
    doc.add_paragraph().add_run().add_picture(buf)
    apply_layout_policy(doc)
    assert count_tags_doc(doc, "w:drawing") == 1


def count_breaks(doc):
    """Sauts de page effectifs : <w:br type=page> + <w:pageBreakBefore>."""
    brs = [b for b in doc.element.body.iter(qn("w:br")) if b.get(qn("w:type")) == "page"]
    return len(brs) + sum(1 for _ in doc.element.body.iter(qn("w:pageBreakBefore")))


def count_tags_doc(doc, tag):
    return sum(1 for _ in doc.element.body.iter(qn(tag)))


def test_smart_policy_removes_template_pagination_breaks():
    doc = _doc_with("Titre", "texte", "BR", "Suite A", "BR", "Suite B", "BR", "Fin")
    report = apply_layout_policy(doc)
    assert count_tags_doc(doc, "w:br") == 0
    assert report.removed_page_breaks == 3 and report.kept_page_breaks == 0


def test_cover_page_break_is_kept_and_moved_to_next_paragraph():
    doc = Document()
    doc.add_table(rows=1, cols=1).rows[0].cells[0].text = "Page de garde"
    doc.add_paragraph("").add_run().add_break(WD_BREAK.PAGE)
    doc.add_paragraph("Page 2")
    doc.add_paragraph("").add_run().add_break(WD_BREAK.PAGE)
    doc.add_paragraph("Page 3")
    report = apply_layout_policy(doc)
    assert report.kept_page_breaks == 1 and report.removed_page_breaks == 1
    page2 = next(p for p in doc.paragraphs if p.text == "Page 2")
    assert page2._p.find(qn("w:pPr")).find(qn("w:pageBreakBefore")) is not None
    assert count_tags_doc(doc, "w:br") == 0  # plus de ligne vide en haut de page 2


def test_break_with_nothing_after_is_removed_even_after_cover():
    doc = Document()
    doc.add_table(rows=1, cols=1).rows[0].cells[0].text = "Garde"
    doc.add_paragraph("").add_run().add_break(WD_BREAK.PAGE)
    doc.add_paragraph("")
    report = apply_layout_policy(doc)
    assert report.kept_page_breaks == 0


def test_policy_all_keeps_everything_and_none_removes_everything():
    doc = _doc_with("A", "BR", "B", "BR", "C")
    apply_layout_policy(doc, LayoutOptions(page_break_policy="all"))
    assert count_breaks(doc) == 2
    apply_layout_policy(doc, LayoutOptions(page_break_policy="none"))
    assert count_breaks(doc) == 0


def test_continuation_heading_removed_with_its_break():
    doc = _doc_with("EXPÉRIENCES PROFESSIONNELLES", "exp 1", "BR", "EXPÉRIENCES PROFESSIONNELLES — SUITE", "exp 2")
    report = apply_layout_policy(doc)
    assert "EXPÉRIENCES PROFESSIONNELLES — SUITE" not in _texts(doc)
    assert report.removed_headings == ["EXPÉRIENCES PROFESSIONNELLES — SUITE"]
    assert "exp 2" in _texts(doc)


def test_spacing_is_capped_not_zeroed():
    doc = _doc_with("Titre", "Corps")
    doc.paragraphs[0].paragraph_format.space_after = Pt(30)
    doc.paragraphs[1].paragraph_format.space_after = Pt(3)
    apply_layout_policy(doc, LayoutOptions(max_paragraph_gap_pt=6))
    assert doc.paragraphs[0].paragraph_format.space_after == Pt(6)
    assert doc.paragraphs[1].paragraph_format.space_after == Pt(3)  # déjà sous le plafond : intact


def test_empty_trailing_section_with_same_properties_is_merged():
    doc = Document()
    doc.add_paragraph("Contenu")
    from docx.enum.section import WD_SECTION
    doc.add_section(WD_SECTION.NEW_PAGE)  # section finale vide, mêmes propriétés
    before = len(doc.sections)
    report = apply_layout_policy(doc)
    assert len(doc.sections) < before and report.removed_sections == 1


@needs_office
def test_rendered_result_has_no_blank_page():
    from helpers import pdf_pages
    doc = _doc_with("A", "BR", "", "BR", "", "BR", "B")
    out = BytesIO()
    doc.save(out)
    raw = pdf_pages(out.getvalue())
    assert raw.page_count >= 3 and raw.blank_pages  # avant : des pages blanches
    doc2 = Document(BytesIO(out.getvalue()))
    apply_layout_policy(doc2)
    out2 = BytesIO()
    doc2.save(out2)
    cleaned = pdf_pages(out2.getvalue())
    assert cleaned.page_count == 1 and cleaned.blank_pages == []
