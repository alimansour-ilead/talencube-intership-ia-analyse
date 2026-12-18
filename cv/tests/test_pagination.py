from io import BytesIO

from docx import Document
from docx.enum.text import WD_BREAK

from app.services.template.layout.pagination import analyze_pdf, estimate_pages, repair_blank_pages
from conftest import needs_office
from helpers import make_cv, pdf_pages


def test_estimate_depends_on_content_not_on_template():
    short, long_ = estimate_pages(make_cv(1, 1, 1, 1)), estimate_pages(make_cv(10, 6, 5, 8))
    assert long_.low > short.low and long_.high > short.high
    assert short.low >= 1 and short.low <= short.high
    assert "indicative" in short.basis and "rendu PDF" in short.basis   # ne promet pas un nombre exact


def test_estimate_adds_cover_pages():
    cv = make_cv(2)
    assert estimate_pages(cv, cover_pages=1).low == estimate_pages(cv).low + 1


def _blank_page_docx() -> bytes:
    doc = Document()
    doc.add_paragraph("Page un")
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)   # page 2 entièrement vide
    doc.add_paragraph("Page trois")
    doc.sections[0].header.paragraphs[0].text = "EN-TÊTE RÉPÉTÉ"   # présent aussi sur la page vide
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


@needs_office
def test_blank_page_is_detected_even_with_repeated_header():
    r = pdf_pages(_blank_page_docx())
    assert r.page_count == 3 and r.blank_pages == [2]


@needs_office
def test_repair_blank_pages_reports_honestly():
    fixed, report, log = repair_blank_pages(_blank_page_docx())
    assert report.blank_pages == [] and report.page_count == 1
    assert any("pages blanches" in line for line in log)


@needs_office
def test_page_with_only_a_picture_is_not_blank():
    from PIL import Image
    buf = BytesIO()
    Image.new("RGB", (400, 400), (20, 20, 20)).save(buf, "PNG")
    buf.seek(0)
    doc = Document()
    doc.add_paragraph("Page un")
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_paragraph().add_run().add_picture(buf)
    out = BytesIO()
    doc.save(out)
    r = pdf_pages(out.getvalue())
    assert r.page_count == 2 and r.blank_pages == []
