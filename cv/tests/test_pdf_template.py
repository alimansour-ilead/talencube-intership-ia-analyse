"""Templates fournis en PDF : conversion en DOCX, CV final complet, refus d'un PDF sans texte."""
import subprocess

import pytest

from app.services.generator.generation.batch import CompanyTarget, generate_one
from app.services.generator.cv.cv_validation import docx_visible_text
from app.services.template.pdf.pdf_template import is_pdf, load_template, pdf_to_docx
from conftest import needs_office
from helpers import make_cv, make_flow_template, source_text_for
from test_batch import fake_tailor_factory


def docx_to_pdf_bytes(docx: bytes, tmp_path) -> bytes:
    src = tmp_path / "tpl.docx"
    src.write_bytes(docx)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp_path), str(src)],
                   check=True, capture_output=True, timeout=180)
    return (tmp_path / "tpl.pdf").read_bytes()


def test_is_pdf():
    assert is_pdf("a.PDF") and is_pdf("x", b"%PDF-1.7") and not is_pdf("a.docx", b"PK")


def test_docx_passthrough_has_no_warning():
    data, name, notes = load_template("a.docx", b"PKdata")
    assert (data, name, notes) == (b"PKdata", "a.docx", [])


def test_pdf_without_text_is_refused_cleanly(tmp_path):
    from pypdf import PdfWriter
    from io import BytesIO
    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = BytesIO()
    w.write(buf)
    with pytest.raises(ValueError, match="aucun texte"):
        pdf_to_docx(buf.getvalue())


@needs_office
def test_pdf_template_gives_complete_cv_without_blank_pages(tmp_path):
    pdf = docx_to_pdf_bytes(make_flow_template("ACME CONSULTING", page_breaks=False), tmp_path)
    cv = make_cv(n_exp=4, n_bullets=3)
    result = generate_one([source_text_for(cv)], CompanyTarget("Acme", "Architecte", "acme.pdf", pdf),
                          tailor=fake_tailor_factory(cv), use_llm_validation=False, check_pdf=True,
                          raise_errors=True)
    text = docx_visible_text(result.docx_bytes)
    for exp in cv.experiences:
        assert exp.company in text
    assert result.blank_pages == []
    assert any("PDF" in n for n in result.notes)


@needs_office
def test_convert_pdf_endpoint_returns_a_pdf(tmp_path, auth_headers):
    import base64
    from fastapi.testclient import TestClient
    from app.main import app
    from helpers import make_flow_template
    docx = make_flow_template("ACME CONSULTING")
    c = TestClient(app)
    r = c.post("/api/convert-pdf", data={"docx_base64": base64.b64encode(docx).decode(), "filename": "CV x.pdf"}, headers=auth_headers())
    assert r.status_code == 200 and r.content[:5] == b"%PDF-"
    assert c.post("/api/convert-pdf", data={"docx_base64": "!!"}, headers=auth_headers()).status_code == 400
    bad = base64.b64encode(b"not a docx").decode()
    assert c.post("/api/convert-pdf", data={"docx_base64": bad}, headers=auth_headers()).status_code == 400
