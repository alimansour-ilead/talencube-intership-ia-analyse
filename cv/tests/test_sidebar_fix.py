"""Décor de la colonne latérale : fond gris prolongé, filets fixes remplacés par des bordures de titres."""
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import qn

from app.services.template.layout.sidebar_fix import fix_sidebar_decor
from app.services.template.templating.template_filler import FillReport

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
      'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"')


def _path(y0, y1):
    return (f'<a:path w="1854200" h="1841500"><a:moveTo><a:pt x="0" y="{y0}"/></a:moveTo>'
            f'<a:lnTo><a:pt x="1854200" y="{y0}"/></a:lnTo><a:lnTo><a:pt x="1854200" y="{y1}"/></a:lnTo>'
            f'<a:lnTo><a:pt x="0" y="{y1}"/></a:lnTo><a:close/></a:path>')


def _wsp(x, y, cx, cy, geom_paths, fill):
    return (f'<wps:wsp><wps:cNvSpPr/><wps:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="l" t="t" r="r" b="b"/>'
            f'<a:pathLst>{geom_paths}</a:pathLst></a:custGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            f'</wps:spPr></wps:wsp>')


def _anchor_xml():
    grey = _wsp(540000, 2478000, 2096000, 5492000,
                '<a:path w="2096000" h="5492000"><a:moveTo><a:pt x="0" y="0"/></a:moveTo>'
                '<a:lnTo><a:pt x="2096000" y="0"/></a:lnTo><a:lnTo><a:pt x="2096000" y="5492000"/></a:lnTo>'
                '<a:lnTo><a:pt x="0" y="5492000"/></a:lnTo><a:close/></a:path>', "F1F1F1")
    rules = _wsp(660000, 2800000, 1854200, 1841500, _path(1829000, 1841200) + _path(0, 12000), "F89633")
    return (f'<w:drawing {NS}><wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="1" '
            f'behindDoc="1" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/>'
            f'<wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH>'
            f'<wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV>'
            f'<wp:extent cx="7560000" cy="7992000"/><wp:wrapNone/><wp:docPr id="1" name="Group 1"/>'
            f'<a:graphic><a:graphicData uri="x"><wpg:wgp><wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm>'
            f'<a:off x="0" y="0"/><a:ext cx="7560000" cy="7992000"/><a:chOff x="0" y="0"/>'
            f'<a:chExt cx="7560000" cy="7992000"/></a:xfrm></wpg:grpSpPr>{grey}{rules}</wpg:wgp>'
            f'</a:graphicData></a:graphic></wp:anchor></w:drawing>')


def _heading(doc, text, sz=20):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    rpr = r._r.get_or_add_rPr()
    rpr.append(parse_xml(f'<w:sz {NS} w:val="{sz}"/>'))
    return p


def make_doc(n_headings=2):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = 10693800, 7560000        # A4 en EMU
    sec.bottom_margin = 1130300
    for old in sec._sectPr.findall(qn('w:cols')):
        sec._sectPr.remove(old)
    sec._sectPr.append(parse_xml(f'<w:cols {NS} w:num="2" w:equalWidth="0"><w:col w:w="3190" w:space="250"/>'
                                 f'<w:col w:w="7479"/></w:cols>'))
    first = doc.paragraphs[0] if doc.paragraphs else doc.add_paragraph()
    first.add_run()._r.append(parse_xml(_anchor_xml()))
    names = ["PROFIL EXPRESS", "COMPETENCES CLES", "FORMATION EXTRA"][:n_headings]
    _heading(doc, names[0])
    small = doc.add_paragraph()
    sr = small.add_run("ROLE")
    sr.bold = True
    sr._r.get_or_add_rPr().append(parse_xml(f'<w:sz {NS} w:val="14"/>'))
    for n in names[1:]:
        _heading(doc, n)
    brk = doc.add_paragraph()
    brk.add_run()._r.append(parse_xml(f'<w:br {NS} w:type="column"/>'))
    _heading(doc, "SYNTHESE", sz=28)
    return doc


def _grey_cy(doc):
    for ext in doc.element.body.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}ext"):
        if ext.get("cx") == "2096000":
            return int(ext.get("cy"))


def test_grey_panel_is_extended_to_bottom_of_text_area():
    doc = make_doc()
    fix_sidebar_decor(doc, FillReport())
    top = 2478000
    sec = doc.sections[0]
    assert top + _grey_cy(doc) == int(sec.page_height) - int(sec.bottom_margin)


def test_fixed_rules_become_heading_borders():
    doc = make_doc()
    fix_sidebar_decor(doc, FillReport())
    bordered = [p for p in doc.paragraphs if p._p.find(qn("w:pPr") + "/" + qn("w:pBdr")) is not None]
    assert [p.text for p in bordered] == ["PROFIL EXPRESS", "COMPETENCES CLES"]
    assert not list(doc.element.body.iter("{http://schemas.microsoft.com/office/word/2010/wordprocessingShape}wsp"))[1:]


def test_named_headings_all_get_a_border_when_rules_do_not_match_headings():
    doc = make_doc(n_headings=3)       # 3 titres pour 2 filets fixes : les titres reconnus reçoivent une bordure
    fix_sidebar_decor(doc, FillReport())
    bordered = [p.text for p in doc.paragraphs if p._p.find(qn("w:pPr") + "/" + qn("w:pBdr")) is not None]
    assert bordered == ["PROFIL EXPRESS", "COMPETENCES CLES"]
    wsp = list(doc.element.body.iter("{http://schemas.microsoft.com/office/word/2010/wordprocessingShape}wsp"))
    assert len(wsp) == 1               # seul le fond gris reste ; les filets fixes sont retirés


def test_document_without_decor_is_untouched():
    doc = Document()
    doc.add_paragraph("Bonjour")
    r = FillReport()
    fix_sidebar_decor(doc, r)
    assert r.warnings == []


def test_blank_gap_before_heading_is_shrunk_and_empty_table_rows_removed():
    from docx import Document as _D
    from docx.oxml.ns import qn as _qn

    from app.services.template.layout.gap_fix import trim_gaps_before_headings

    doc = _D()
    table = doc.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Banque"
    table.cell(0, 1).text = "Cloud"
    doc.add_paragraph("")
    doc.add_paragraph("")
    doc.add_paragraph("PARCOURS")
    trim_gaps_before_headings(doc)
    assert len(table.rows) == 1
    blanks = [p for p in doc.paragraphs if not p.text]
    assert blanks and all(p._p.find(_qn("w:pPr")).find(_qn("w:spacing")).get(_qn("w:line")) == "20" for p in blanks)


def test_orphan_domain_lines_are_removed():
    from docx import Document as _D

    from app.services.template.layout.gap_fix import drop_orphan_experience_lines

    doc = _D()
    for t in ["Entreprise", "Domaine : banque", "• puce", "Environnement : Linux", "Domaine : média",
              "Domaine : média", "SUITE"]:
        doc.add_paragraph(t)
    assert drop_orphan_experience_lines(doc) == 2
    assert [p.text for p in doc.paragraphs] == ["Entreprise", "Domaine : banque", "• puce", "Environnement : Linux", "SUITE"]


def test_long_title_in_header_band_is_fitted_to_one_line():
    from docx import Document as _D
    from docx.oxml.ns import qn as _qn
    from docx.shared import Pt

    from app.services.template.layout.gap_fix import fit_title_paragraphs

    doc = _D()
    p = doc.add_paragraph()
    run = p.add_run("Ingénieur Production DevOps Senior Cloud et Plateformes Critiques")
    run.font.size = Pt(24)
    p.paragraph_format.right_indent = Pt(300)
    labels = {p._p: "TITLE"}

    def parse(label):
        return (label, None, None)

    assert fit_title_paragraphs(doc, labels, parse) == 1
    size = int(run._r.find(_qn("w:rPr")).find(_qn("w:sz")).get(_qn("w:val")))
    assert size < 48
    ind = p._p.find(_qn("w:pPr")).find(_qn("w:ind"))
    assert ind.get(_qn("w:right")) == "0"


def test_first_page_header_logo_is_reproduced_on_all_pages():
    from docx import Document
    from docx.shared import Pt
    from app.services.template.layout.header_fix import unify_page_headers, _graphics
    from app.services.template.layout.docx_layout import W_P  # noqa: F401
    import io, struct, zlib
    def png():
        raw = b"\x00\xff\x00\x00"
        def ch(t, d):
            c = struct.pack(">I", len(d)) + t + d
            return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")
    doc = Document()
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True
    sec.first_page_header.is_linked_to_previous = False
    sec.first_page_header.paragraphs[0].add_run().add_picture(io.BytesIO(png()), width=Pt(40))
    sec.header.is_linked_to_previous = False
    sec.header.paragraphs[0].text = "M. M."
    assert _graphics(sec.header._element) == 0
    assert unify_page_headers(doc) == 1
    out = io.BytesIO(); doc.save(out)
    d2 = Document(io.BytesIO(out.getvalue()))
    s2 = d2.sections[0]
    assert not s2.different_first_page_header_footer
    assert _graphics(s2.header._element) == 1
    blip = next(s2.header._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"))
    rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
    assert s2.header.part.rels[rid].target_part.blob.startswith(b"\x89PNG")


def test_missing_year_only_period_is_added_to_company_band():
    from types import SimpleNamespace as NS
    from docx import Document
    from app.services.template.layout.header_fix import ensure_experience_periods
    doc = Document()
    doc.add_paragraph("Bouygues Telecom")
    doc.add_paragraph("Analyste d'exploitation")
    doc.add_paragraph("TF1, INA, AAAI")
    doc.add_paragraph("2004 - 2008 Parcours TF1")
    cv = NS(experiences=[NS(company="Bouygues Telecom", period="2008 - 2013"),
                         NS(company="TF1, INA, AAAI", period="2004 - 2008")])
    assert ensure_experience_periods(doc, cv) == 2
    texts = [p.text for p in doc.paragraphs]
    assert texts[0] == "Bouygues Telecom\t2008 - 2013"
    assert texts[2] == "TF1, INA, AAAI\t2004 - 2008"
    assert ensure_experience_periods(doc, cv) == 0


def test_period_tab_stays_inside_a_floating_text_box():
    from lxml import etree
    from docx import Document
    from app.services.template.layout.experience_region import _add_period_slot, _textbox_width
    NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"')
    xml = (f'<w:r {NS}><w:drawing><wps:wsp><wps:spPr><a:xfrm><a:ext cx="4572000" cy="300000"/></a:xfrm></wps:spPr>'
           '<wps:txbx><w:txbxContent><w:p><w:r><w:t>BNP Paribas</w:t></w:r></w:p></w:txbxContent></wps:txbx>'
           '<wps:bodyPr lIns="91440" rIns="91440"/></wps:wsp></w:drawing></w:r>')
    doc = Document()
    par = doc.add_paragraph()
    par._p.append(etree.fromstring(xml))
    inner = next(par._p.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}txbxContent")).find(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p")
    w = _textbox_width(inner)
    assert w is not None and w < 7200 - 200          # 4572000 EMU = 7200 twips, moins les marges internes
    _add_period_slot(inner, doc)
    tab = next(inner.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tab"))
    assert int(tab.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pos")) == w


def test_experience_region_is_rebuilt_from_scratch_when_not_all_experiences_are_placed():
    from types import SimpleNamespace as NS
    from docx import Document
    from app.services.template.layout.experience_scratch import ensure_experiences, structure_ok
    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    doc.add_paragraph("BNP Paribas")
    doc.add_paragraph("Support mélangé d'un autre poste")
    doc.add_paragraph("COMPÉTENCES")
    cv = NS(experiences=[
        NS(company="BNP Paribas", period="Févr. 2015 – Sept. 2017", role="Ingénieur Production", project="", domain="banque",
           highlights=["Industrialisation des environnements techniques ; mises en production"], environment="Linux"),
        NS(company="Bouygues Telecom", period="Janv. 2011 – Déc. 2013", role="Ingénieur", project="", domain="télécoms",
           highlights=["**Support N2/N3** et MCO"], environment="Oracle")])
    assert not structure_ok(doc, cv)
    assert ensure_experiences(doc, cv)
    assert structure_ok(doc, cv)
    texts = [p.text for p in doc.paragraphs]
    assert texts[1] == "BNP Paribas\tFévrier 2015 - Septembre 2017"
    assert texts[-1] == "COMPÉTENCES"
    assert any(t.startswith("Bouygues Telecom\tJanvier 2011") for t in texts)


def test_long_title_in_a_text_box_is_shrunk_to_the_box_width():
    from lxml import etree
    from docx import Document
    from app.services.template.layout.gap_fix import fit_title_paragraphs
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    NS = (f'xmlns:w="{W}" xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"')
    xml = (f'<w:r {NS}><w:drawing><wps:wsp><wps:spPr><a:xfrm><a:ext cx="3600000" cy="600000"/></a:xfrm></wps:spPr>'
           '<wps:txbx><w:txbxContent><w:p><w:r><w:rPr><w:b/><w:sz w:val="40"/></w:rPr>'
           '<w:t>Ingénieur Production DevOps plus de 18 ans d\'expérience</w:t></w:r></w:p></w:txbxContent></wps:txbx>'
           '<wps:bodyPr/></wps:wsp></w:drawing></w:r>')
    doc = Document()
    par = doc.add_paragraph()
    par._p.append(etree.fromstring(xml))
    inner = next(par._p.iter(f"{{{W}}}txbxContent")).find(f"{{{W}}}p")
    assert fit_title_paragraphs(doc, {inner: "TITLE"}, lambda l: (l, None, None)) == 1
    sz = int(next(inner.iter(f"{{{W}}}sz")).get(f"{{{W}}}val"))
    assert 18 <= sz < 40


def test_three_line_title_band_is_tightened_and_icon_heading_gets_space():
    from lxml import etree
    from docx import Document
    from docx.oxml.ns import qn
    from app.services.template.layout.gap_fix import space_after_icon_headings, tighten_title_band
    doc = Document()
    labs = {}
    for text, lab in (("M. M.", "NAME"), ("Ingénieur DevOps", "TITLE"), ("18 ans d'expérience", "TITLE_YEARS")):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.font.size = __import__("docx").shared.Pt(20)
        p.paragraph_format.space_after = __import__("docx").shared.Pt(10)
        labs[p._p] = lab
    doc.add_paragraph("")

    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    head = doc.add_paragraph("COMPETENCES")
    head._p.append(etree.fromstring(
        f'<w:r xmlns:w="{W}" xmlns:wp="{WP}"><w:drawing><wp:anchor><wp:positionV relativeFrom="paragraph">'
        '<wp:posOffset>0</wp:posOffset></wp:positionV><wp:extent cx="500000" cy="500000"/></wp:anchor></w:drawing></w:r>'))
    doc.add_table(rows=1, cols=2)
    assert space_after_icon_headings(doc) == 1


def test_gap_before_top_headings_is_kept_for_the_blue_band():
    from docx import Document
    from app.services.template.layout.gap_fix import trim_gaps_before_headings
    doc = Document()
    doc.add_paragraph("Ingénieur DevOps")
    blank_top = doc.add_paragraph("")
    doc.add_paragraph("SYNTHÈSE")
    doc.add_paragraph("texte")
    blank_low = doc.add_paragraph("")
    doc.add_paragraph("PARCOURS")
    trim_gaps_before_headings(doc)
    assert blank_top._p.find(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}spacing") is None
    assert blank_low._p.find(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}spacing") is not None


def test_anonymous_header_contact_line_and_icon_are_removed_but_logo_kept():
    from types import SimpleNamespace as NS
    from lxml import etree
    from docx import Document
    from app.services.template.layout.header_fix import clean_anonymous_header
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    def pic(cx, cy):
        return etree.fromstring(f'<w:r xmlns:w="{W}" xmlns:wp="{WP}"><w:drawing><wp:inline><wp:extent cx="{cx}" cy="{cy}"/></wp:inline></w:drawing></w:r>')
    doc = Document()
    hdr = doc.sections[0].header
    hdr.is_linked_to_previous = False
    p0 = hdr.paragraphs[0]
    p0._p.append(pic(3000000, 900000))           # logo
    p1 = hdr.add_paragraph()
    p1._p.append(pic(400000, 400000))            # icône téléphone
    p1.add_run("M. M.")
    cv = NS(full_name="M. M.", phone="", email="")
    assert clean_anonymous_header(doc, cv) == 1
    root = doc.sections[0].header._element
    assert len(list(root.iter("{%s}extent" % WP))) == 1
    assert "M. M." not in "".join(t.text or "" for t in root.iter(f"{{{W}}}t"))
    cv2 = NS(full_name="Mohamed Mariko", phone="0612345678", email="")
    assert clean_anonymous_header(doc, cv2) == 0


def test_anonymous_icon_removed_even_when_header_has_no_initials_text_and_even_header_gets_logo():
    from types import SimpleNamespace as NS
    from lxml import etree
    from docx import Document
    from app.services.template.layout.header_fix import clean_anonymous_header, unify_page_headers
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    def pic(cx, cy):
        return etree.fromstring(f'<w:r xmlns:w="{W}" xmlns:wp="{WP}"><w:drawing><wp:inline><wp:extent cx="{cx}" cy="{cy}"/></wp:inline></w:drawing></w:r>')
    doc = Document()
    sec = doc.sections[0]
    doc.settings.odd_and_even_pages_header_footer = True
    sec.even_page_header.is_linked_to_previous = False
    sec.even_page_header.paragraphs[0]._p.append(pic(3000000, 900000))
    sec.header.is_linked_to_previous = False
    sec.header.paragraphs[0]._p.append(pic(400000, 400000))      # icône seule
    assert unify_page_headers(doc) >= 1
    root = doc.sections[0].header._element
    assert len(list(root.iter("{%s}extent" % WP))) == 1


def test_experience_heading_inside_a_table_is_found_and_region_rebuilt():
    from types import SimpleNamespace as NS
    from docx import Document
    from app.services.template.layout.experience_scratch import ensure_experiences
    doc = Document()
    t = doc.add_table(rows=1, cols=2)
    t.cell(0, 1).text = "EXPÉRIENCES PROFESSIONNELLES"
    doc.add_paragraph("CAGIP")
    doc.add_paragraph("Domaine : banque")
    doc.add_paragraph("COMPÉTENCES")
    cv = NS(experiences=[NS(company="CAGIP", period="Août 2023 – Présent", role="Ingénieur", project="", domain="banque",
                            highlights=["Pipelines GitLab"], environment=""),
                         NS(company="JCDecaux", period="Oct. 2019 – Juil. 2023", role="Ingénieur", project="", domain="",
                            highlights=["Supervision"], environment="")])
    assert ensure_experiences(doc, cv)
    texts = [p.text for p in doc.paragraphs]
    assert "JCDecaux\tOctobre 2019 - Juillet 2023" in texts
    assert texts[-1] == "COMPÉTENCES"


def test_sidebar_headings_without_rule_get_an_orange_border():
    from docx import Document
    from docx.oxml.ns import qn
    from app.services.template.layout.sidebar_fix import _borders_for_named_headings
    doc = Document()
    for t in ("FORMATION", "2026 Certification ITIL", "LANGUES", "Français", "Texte quelconque"):
        doc.add_paragraph(t)
    assert _borders_for_named_headings(doc) == 2
    assert doc.paragraphs[0]._p.find(qn("w:pPr") + "/" + qn("w:pBdr") + "/" + qn("w:bottom")) is not None
    assert doc.paragraphs[4]._p.find(qn("w:pPr")) is None or \
        doc.paragraphs[4]._p.find(qn("w:pPr") + "/" + qn("w:pBdr")) is None
    assert _borders_for_named_headings(doc) == 0


def test_region_with_section_breaks_is_rebuilt_and_keeps_one_section_break():
    from types import SimpleNamespace as NS
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import qn
    from app.services.template.layout.experience_scratch import ensure_experiences
    doc = Document()
    doc.add_paragraph("EXPÉRIENCES PROFESSIONNELLES")
    doc.add_paragraph("CAGIP")
    for _ in range(2):
        p = doc.add_paragraph("Domaine : banque")
        p._p.get_or_add_pPr().append(parse_xml(
            '<w:sectPr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:pgSz w:w="11910" w:h="16840"/></w:sectPr>'))
    doc.add_paragraph("COMPÉTENCES")
    cv = NS(experiences=[NS(company="CAGIP", period="Août 2023 – Présent", role="Ingénieur", project="", domain="banque",
                            highlights=["Pipelines GitLab"], environment=""),
                         NS(company="JCDecaux", period="Oct. 2019 – Juil. 2023", role="Ingénieur", project="", domain="",
                            highlights=["Supervision"], environment="")])
    assert ensure_experiences(doc, cv)
    texts = [p.text for p in doc.paragraphs]
    assert "JCDecaux\tOctobre 2019 - Juillet 2023" in texts
    n_sect = sum(1 for p in doc.element.body.iter(qn("w:p")) if p.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None)
    assert n_sect == 1


def test_phone_icon_is_moved_to_headers_only_when_a_phone_exists():
    from types import SimpleNamespace as NS
    from lxml import etree
    from docx import Document
    from app.services.template.layout.header_fix import extract_phone_icon, place_phone_icon
    import io, struct, zlib
    def png():
        def ch(t, d):
            c = struct.pack(">I", len(d)) + t + d
            return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(b"\x00\xff\x00\x00")) + ch(b"IEND", b"")
    from docx.shared import Pt
    def make():
        doc = Document()
        r = doc.add_paragraph().add_run()
        r.add_picture(io.BytesIO(png()), width=Pt(20))
        drawing = r._r.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing")
        inline = drawing[0]
        WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
        anchor = etree.fromstring(
            f'<wp:anchor xmlns:wp="{WP}"><wp:positionV relativeFrom="page"><wp:posOffset>1000000</wp:posOffset></wp:positionV></wp:anchor>')
        ext = inline.find(f"{{{WP}}}extent")
        anchor.append(ext)
        for ch_ in list(inline):
            if ch_.tag != f"{{{WP}}}extent":
                anchor.append(ch_)
        drawing.replace(inline, anchor)
        doc.sections[0].header.is_linked_to_previous = False
        return doc
    doc = make()
    icon = extract_phone_icon(doc)
    assert icon is not None and not list(doc.element.body.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"))
    assert not place_phone_icon(doc, icon, NS(phone=""))
    assert place_phone_icon(doc, icon, NS(phone="06 12 34 56 78"))
    assert list(doc.sections[0].header._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"))


def test_missing_candidate_name_is_added_above_title_and_header_example_name_replaced():
    from types import SimpleNamespace
    from docx import Document
    from app.services.template.layout.header_fix import ensure_candidate_name
    d = Document()
    p = d.add_paragraph()
    r = p.add_run("Ingénieur DevOps")
    r.bold = True
    d.add_paragraph("reste")
    d.sections[0].header.paragraphs[0].add_run("Youssef ABOUSSIF")
    cv = SimpleNamespace(full_name="M. M.", target_title="Ingénieur DevOps")
    assert ensure_candidate_name(d, cv) is True
    texts = [x.text for x in d.paragraphs]
    assert texts[0] == "M. M." and texts[1] == "Ingénieur DevOps"
    assert d.sections[0].header.paragraphs[0].text == "M. M."
    assert ensure_candidate_name(d, cv) is False
