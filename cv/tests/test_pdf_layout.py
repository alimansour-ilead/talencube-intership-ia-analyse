"""Templates PDF : le plan de mise en page est lu dans le PDF puis un DOCX neuf est généré (PDF synthétique, sans donnée réelle)."""
from io import BytesIO

import pymupdf
import pytest
from docx import Document

from app.services.generator.ai.groq_service import TailoredCV
from app.services.template.pdf.pdf_layout import analyze_pdf, build_docx, section_key
from app.services.template.pdf.pdf_template import load_layout
from app.services.template.templating.template_engine import render_cv_with_report


def _pdf(heads=("PROFIL", "EXPERIENCES", "FORMATION", "COMPETENCES", "LANGUES"), banner=True, side=True) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if banner:
        page.draw_rect(pymupdf.Rect(0, 0, 595, 150), color=None, fill=(0.0, 0.2, 0.5))
    if side:
        page.draw_rect(pymupdf.Rect(0, 150, 190, 842), color=None, fill=(0.95, 0.97, 0.99))
    page.insert_text((210, 60), "PRENOM NOM", fontsize=30, color=(1, 1, 1))
    page.insert_text((210, 100), "Titre du poste", fontsize=14, color=(1, 1, 1))
    ys = {"PROFIL": (210, 200), "EXPERIENCES": (210, 320), "FORMATION": (20, 200), "COMPETENCES": (20, 400), "LANGUES": (20, 600)}
    for h in heads:
        x, y = ys[h]
        page.insert_text((x, y), h, fontsize=14, color=(0.02, 0.26, 0.58))
        page.insert_text((x, y + 20), "texte courant", fontsize=10, color=(0.15, 0.15, 0.15))
    return doc.tobytes()


CV = TailoredCV(full_name="Jean Dupont", target_title="Chef de projet", email="j@x.fr", phone="0102030405",
                summary="Profil **solide**.", skills=["Python"], languages=["Anglais (B2)", "Français (langue maternelle)"],
                education=[dict(degree="Master", institution="Univ", year="2010")],
                experiences=[dict(role="Chef de projet", company="ACME", period="2015 - 2020", highlights=["Pilotage"])])


def test_section_key_recognises_labels():
    assert section_key("EXPÉRIENCES PROFESSIONNELLES") == "experiences"
    assert section_key("Compétences clés") == "skills"
    assert section_key("CENTRES D'INTÉRÊT") == ""


def test_analyze_reads_banner_sidebar_and_columns():
    spec = analyze_pdf(_pdf())
    assert spec and spec.banner and abs(spec.banner_h - 150) < 2
    assert len(spec.columns) == 2 and spec.columns[0].fill and not spec.columns[1].fill
    left = [k for k, _ in spec.columns[0].sections]
    right = [k for k, _ in spec.columns[1].sections]
    assert set(left) == {"education", "skills", "languages"} and right == ["summary", "experiences"]
    assert spec.accent == "054294"


def test_pdf_without_recognised_sections_is_not_rebuilt():
    assert analyze_pdf(_pdf(heads=("PROFIL", "EXPERIENCES"))) is None
    assert load_layout("t.docx", b"x") is None


def test_build_has_all_data_and_no_template_text():
    docx = build_docx(analyze_pdf(_pdf()), CV)
    doc = Document(BytesIO(docx))
    text = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    for expected in ("JEAN", "DUPONT", "CHEF DE PROJET", "ACME", "2015 - 2020", "Pilotage", "MASTER", "Anglais", "Français",
                     "EXPERIENCES", "COMPETENCES"):
        assert expected in text
    assert "texte courant" not in text and "PRENOM" not in text


def test_anonymous_hides_contact_and_photo():
    anon = CV.model_copy(update={"full_name": "J. D."})
    docx, rep = render_cv_with_report(b"", anon, "t.docx", layout_spec=analyze_pdf(_pdf()), photo=b"not-an-image")
    text = "\n".join(c.text for t in Document(BytesIO(docx)).tables for r in t.rows for c in r.cells)
    assert "J. D." in text and "0102030405" not in text and rep.path == "pdf_layout"
    assert "Jean" not in text


def test_no_banner_single_header_in_main_column():
    spec = analyze_pdf(_pdf(banner=False, side=False))
    assert spec and not spec.banner
    text = "\n".join(c.text for t in Document(BytesIO(build_docx(spec, CV))).tables for r in t.rows for c in r.cells)
    assert "JEAN DUPONT" in text and "ACME" in text


def test_layout_from_docx_template(monkeypatch):
    import app.services.template.templating.template_engine as te
    from app.services.template.pdf.pdf_layout import layout_from_docx
    monkeypatch.setattr(te, "convert_docx_to_pdf", lambda b: _pdf())
    spec = layout_from_docx(b"docx")
    assert spec and len(spec.columns) == 2
    monkeypatch.setattr(te, "convert_docx_to_pdf", lambda b: (_ for _ in ()).throw(RuntimeError("no soffice")))
    assert layout_from_docx(b"docx") is None


def test_cells_have_single_ordered_margin_so_word_keeps_padding():
    from docx.oxml.ns import qn
    doc = Document(BytesIO(build_docx(analyze_pdf(_pdf()), CV)))
    order = ["tcW", "shd", "tcMar", "vAlign"]
    for t in doc.tables:
        for c in t.rows[0].cells:
            pr = c._tc.tcPr
            assert len(pr.findall(qn("w:tcMar"))) == 1
            names = [e.tag.split("}")[1] for e in pr]
            assert names == sorted(names, key=order.index)
    # le retrait gauche vient des paragraphes (Word décale un tableau de la marge de sa première cellule)
    cell = doc.tables[1].rows[0].cells[1]
    assert all(p.paragraph_format.left_indent is not None and p.paragraph_format.left_indent.pt >= 14 for p in cell.paragraphs)
    left = cell._tc.tcPr.find(qn("w:tcMar")).find(qn("w:left"))
    assert int(left.get(qn("w:w"))) == 0
