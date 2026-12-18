"""Photo du candidat : insérée dans l'emplacement photo du template, sinon emplacement vide."""
from io import BytesIO

import pytest
from docx import Document
from docx.shared import Mm
from PIL import Image, ImageDraw

from app.services.generator.cv.photo import (apply_photo, crop_to_aspect, extract_candidate_photo, find_photo_placeholders,
                       _photo_like)
from helpers import make_cv
from test_filler import render
from test_sections import body_then_keep_labeler


def _img(color, size=(300, 400), noise=True):
    im = Image.new("RGB", size, color)
    d = ImageDraw.Draw(im)
    if noise:
        for k in range(0, size[0], 20):
            d.line([(k, 0), (size[0] - k, size[1])], fill=(k % 255, 120, 255 - k % 255), width=6)
    out = BytesIO(); im.save(out, "PNG")
    return out.getvalue()


def _template_with_photo(size_mm=(30, 40), name="Photo candidat") -> bytes:
    doc = Document()
    doc.add_paragraph("[NOM PRÉNOM]")
    pic = doc.add_paragraph().add_run().add_picture(BytesIO(_img((200, 30, 30))), width=Mm(size_mm[0]), height=Mm(size_mm[1]))
    pic._inline.docPr.set("name", name)
    doc.add_paragraph("[INTITULÉ DU POSTE]")
    out = BytesIO(); doc.save(out)
    return out.getvalue()


def _template_with_logo_and_icon() -> bytes:
    doc = Document()
    doc.add_paragraph("[NOM PRÉNOM]")
    doc.add_paragraph().add_run().add_picture(BytesIO(_img((0, 0, 200), (600, 150))), width=Mm(60), height=Mm(15))   # logo large
    doc.add_paragraph().add_run().add_picture(BytesIO(_img((0, 200, 0), (64, 64))), width=Mm(5), height=Mm(5))      # pictogramme
    out = BytesIO(); doc.save(out)
    return out.getvalue()


def _blips(docx: bytes):
    d = Document(BytesIO(docx))
    return [(rid, d.part.related_parts[rid].blob) for rid in
            [b.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
             for b in d.element.body.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip")]]


def test_detects_photo_placeholder_but_not_logo_or_icon():
    assert len(find_photo_placeholders(Document(BytesIO(_template_with_photo())))) == 1
    assert find_photo_placeholders(Document(BytesIO(_template_with_logo_and_icon()))) == []


def test_named_photo_is_detected_even_when_small():
    doc = Document(BytesIO(_template_with_photo((16, 16), "Portrait")))
    assert len(find_photo_placeholders(doc)) == 1


def test_photo_inserted_cropped_to_placeholder_shape():
    photo = _img((10, 150, 200), (800, 600))
    docx, rep = render(_template_with_photo((30, 40)), make_cv(n_exp=1), labeler=body_then_keep_labeler(), photo=photo)
    assert rep.fill.photo == "inserted"
    (_, blob), = _blips(docx)
    w, h = Image.open(BytesIO(blob)).size
    assert abs(w / h - 30 / 40) < 0.02


def test_empty_placeholder_when_no_photo_and_sample_photo_removed():
    tpl = _template_with_photo()
    docx, rep = render(tpl, make_cv(n_exp=1), labeler=body_then_keep_labeler(), photo=None)
    assert rep.fill.photo == "empty"
    (_, blob), = _blips(docx)
    im = Image.open(BytesIO(blob)).convert("RGBA")
    assert im.getpixel((0, 0))[3] == 0                      # transparent : plus la photo d'exemple du template
    assert blob != _blips(tpl)[0][1]


def test_template_without_photo_slot_reports_it():
    docx, rep = render(_template_with_logo_and_icon(), make_cv(n_exp=1), labeler=body_then_keep_labeler(),
                       photo=_img((1, 2, 3)))
    assert rep.fill.photo == "no_placeholder"


def test_extract_photo_from_docx_ignores_wide_logo_and_tiny_icon():
    doc = Document()
    doc.add_paragraph("Jeanne Exemple")
    doc.add_paragraph().add_run().add_picture(BytesIO(_img((0, 0, 200), (600, 150))))
    doc.add_paragraph().add_run().add_picture(BytesIO(_img((0, 200, 0), (64, 64))))
    out = BytesIO(); doc.save(out)
    assert extract_candidate_photo("cv.docx", out.getvalue()) is None


def test_photo_like_rules():
    assert not _photo_like(Image.new("RGB", (400, 400), (10, 10, 10)))             # unie
    assert not _photo_like(Image.open(BytesIO(_img((1, 1, 1), (1000, 200)))))      # trop large
    assert extract_candidate_photo("cv.txt", b"x") is None


def test_batch_notes_photo_status(tmp_path):
    from app.services.generator.generation.batch import CompanyTarget, generate_one
    from helpers import source_text_for
    from test_batch import fake_tailor_factory
    cv = make_cv(n_exp=2)
    t = CompanyTarget("Acme", "Data", "t.docx", _template_with_photo())
    r = generate_one([source_text_for(cv)], t, tailor=fake_tailor_factory(cv), use_llm_validation=False,
                     check_pdf=False, raise_errors=True, labeler=body_then_keep_labeler(), photo=None)
    assert any("laissé vide" in n for n in r.notes)
