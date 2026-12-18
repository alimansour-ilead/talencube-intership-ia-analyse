"""pdf_layout.py — reconstruit un CV propre à partir de la MISE EN PAGE d'un template PDF.

Convertir un PDF en DOCX (pdf2docx / LibreOffice) donne des textes qui se chevauchent, des formes déplacées et des
pages en trop dès que le modèle est graphique (bandeau, colonne latérale, photo, pastilles). Ce module n'essaie pas
de « réparer » cette conversion : il LIT la géométrie du PDF (PyMuPDF) pour en déduire un plan de mise en page
(``LayoutSpec``) puis génère un DOCX neuf, propre et éditable, qui reprend :

* la taille de page, le bandeau d'en-tête (couleurs, hauteur, découpage en blocs, emplacement de la photo) ;
* la colonne latérale (côté, largeur, couleur de fond) et la colonne principale ;
* la couleur d'accent, les polices, les tailles, le style des titres (couleur, filet de soulignement) ;
* l'ordre et le libellé des rubriques de chaque colonne (PROFIL, EXPERIENCES, FORMATION, COMPÉTENCES, LANGUES…).

Rien du contenu personnel du PDF (nom, adresse, expériences…) n'est repris : seuls les libellés de rubriques,
les couleurs et les dimensions le sont. Les données viennent du CV du candidat.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO

logger = logging.getLogger(__name__)

SECTION_KEYWORDS = (          # (clé, fragments du libellé normalisé)
    ("summary", ("profil", "resume", "summary", "synthese", "a propos", "presentation", "objectif")),
    ("experiences", ("experience", "parcours", "carriere", "emploi")),
    ("education", ("formation", "education", "diplome", "etudes", "cursus")),
    ("skills", ("competence", "skills", "savoir", "expertise", "outils", "technolog")),
    ("languages", ("langue", "language")),
    ("certifications", ("certification", "habilitation")),
)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text or "")
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower().strip()


def section_key(label: str) -> str:
    n = _norm(label)
    for key, frags in SECTION_KEYWORDS:
        if any(f in n for f in frags):
            return key
    return ""


def _hex(color) -> str:
    if isinstance(color, int):
        return f"{color & 0xFFFFFF:06X}"
    if isinstance(color, (tuple, list)) and len(color) >= 3:
        return "".join(f"{max(0, min(255, round(float(c) * 255))):02X}" for c in color[:3])
    return "000000"


def _lum(hexcolor: str) -> float:
    r, g, b = (int(hexcolor[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _font_family(name: str) -> str:
    base = re.split(r"[-,]", name or "")[0]
    base = re.sub(r"(MT|PS|Std|Regular|Bold|Italic)$", "", base).strip()
    return base or "Calibri"


@dataclass
class Segment:                     # bloc coloré du bandeau
    x0: float
    x1: float
    color: str


@dataclass
class Column:
    x0: float
    x1: float
    fill: str = ""                 # fond de la colonne ("" = aucun)
    sections: list[tuple[str, str]] = field(default_factory=list)   # (clé, libellé du template)
    pad_left: float = 12
    pad_right: float = 12


@dataclass
class LayoutSpec:
    page_w: float = 595.3
    page_h: float = 841.9
    banner_h: float = 0
    banner: list[Segment] = field(default_factory=list)
    photo_box: tuple[float, float, float, float] | None = None      # x0, y0, x1, y1 dans le bandeau
    name_colors: list[str] = field(default_factory=list)            # une couleur par ligne de nom
    name_size: float = 28
    name_lines: int = 1
    title_size: float = 14
    title_color: str = "FFFFFF"
    contact_size: float = 10
    contact_color: str = "FFFFFF"
    name_top: float = 30
    accent: str = "1F4E79"
    rule_color: str = ""
    heading_size: float = 14
    heading_font: str = "Calibri"
    body_font: str = "Calibri"
    body_size: float = 10
    body_color: str = "262626"
    columns: list[Column] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)                # rubriques du modèle sans données (loisirs…)

    @property
    def known(self) -> int:
        return sum(len(c.sections) for c in self.columns)


# --------------------------------------------------------------------------- #
# Analyse
# --------------------------------------------------------------------------- #
def analyze_pdf(pdf: bytes) -> LayoutSpec | None:
    """Plan de mise en page du PDF, ou None si le PDF n'est pas exploitable (scanné, < 3 rubriques reconnues)."""
    try:
        import pymupdf  # noqa: PLC0415
    except ImportError:
        return None
    try:
        doc = pymupdf.open(stream=pdf, filetype="pdf")
        page = doc[0]
        spec = LayoutSpec(page_w=float(page.rect.width), page_h=float(page.rect.height))
        draws = page.get_drawings()
        blocks = page.get_text("dict")["blocks"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Analyse du PDF impossible : %s", exc)
        return None

    W, H = spec.page_w, spec.page_h
    fills = []
    for d in draws:
        fill = d.get("fill")
        r = d.get("rect")
        if fill is None or r is None or (d.get("fill_opacity") not in (None, 1, 1.0) and d.get("fill_opacity", 1) < 0.9):
            continue
        fills.append((r, _hex(fill)))

    # bandeau : aplats collés au haut de la page, hauteur < 40 % de la page, pas noirs (ombres)
    top = [(r, c) for r, c in fills if r.y0 <= 3 and r.height >= 30 and r.y1 < H * 0.4 and r.width >= 40 and c != "000000"]
    if top:
        spec.banner_h = max(r.y1 for r, _ in top)
        # un aplat qui s'arrête à moins de 60 pt du bord de page est étendu jusqu'au bord (marge de page du modèle)
        top = [(pymupdf.Rect(0 if r.x0 < 60 else r.x0, r.y0, W if r.x1 > W - 60 else r.x1, r.y1), c) for r, c in top]
        xs = sorted({round(r.x0) for r, _ in top} | {round(r.x1) for r, _ in top} | {0, round(W)})
        merged: list[Segment] = []
        for a, b in zip(xs, xs[1:]):
            if b - a < 6:
                continue
            mid = (a + b) / 2
            color = ""
            for r, c in top:                       # le dernier dessiné recouvre les précédents
                if r.x0 <= mid <= r.x1:
                    color = c
            if not color:
                continue
            if merged and merged[-1].color == color:
                merged[-1].x1 = b
            else:
                merged.append(Segment(a, b, color))
        spec.banner = merged

    # colonne latérale : grand aplat clair collé à un bord, sous le bandeau
    side = None
    for r, c in fills:
        if r.height > H * 0.5 and r.width < W * 0.45 and (r.x0 <= 4 or r.x1 >= W - 4) and _lum(c) > 0.6:
            if side is None or r.width > side[0].width:
                side = (r, c)

    # texte
    lines = []
    for b in blocks:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            s0 = max(spans, key=lambda s: len(s["text"]))
            lines.append({"bbox": ln["bbox"], "text": "".join(s["text"] for s in spans).strip(), "size": s0["size"],
                          "font": s0["font"], "color": _hex(s0["color"]), "n": sum(len(s["text"]) for s in spans)})
    if not lines:
        return None

    banner_lines = [l for l in lines if l["bbox"][3] <= spec.banner_h + 2] if spec.banner_h else []
    body_lines = [l for l in lines if l not in banner_lines]
    sizes = Counter()
    for l in body_lines:
        if not (section_key(l["text"]) and len(l["text"]) <= 40):      # les titres ne doivent pas fixer la taille du corps
            sizes[round(l["size"], 1)] += l["n"]
    spec.body_size = sizes.most_common(1)[0][0] if sizes else 10.0
    fonts = Counter()
    colors = Counter()
    for l in body_lines:
        if abs(l["size"] - spec.body_size) < 0.6:
            fonts[_font_family(l["font"])] += l["n"]
            colors[l["color"]] += l["n"]
    if fonts:
        spec.body_font = fonts.most_common(1)[0][0]
    dark = [(c, n) for c, n in colors.most_common() if _lum(c) < 0.5]
    if dark:
        spec.body_color = dark[0][0]

    # rubriques
    heads = []
    for l in body_lines:
        key = section_key(l["text"])
        if key and len(l["text"]) <= 40 and l["size"] >= spec.body_size + 1.5:
            heads.append((l, key))
    if len({k for _, k in heads}) < 3:
        # rubriques en corps de texte : même taille mais en gras et majuscules
        heads = [(l, section_key(l["text"])) for l in body_lines
                 if section_key(l["text"]) and l["text"].isupper() and len(l["text"]) <= 40 and "Bold" in l["font"]]
    if len({k for _, k in heads}) < 3:
        return None
    # une seule rubrique par type : le texte principal (colonne la plus à droite) pour profil/expériences, sinon la première
    best: dict[str, tuple] = {}
    for l, key in heads:
        cur = best.get(key)
        if cur is None:
            best[key] = (l, key)
        elif key in ("summary", "experiences"):
            if l["bbox"][0] > cur[0]["bbox"][0] + 20:
                best[key] = (l, key)
    heads = list(best.values())
    hcol = Counter(l["color"] for l, _ in heads).most_common(1)[0][0]
    spec.accent = hcol if _lum(hcol) < 0.8 else (dark[0][0] if dark else "1F4E79")
    spec.heading_size = round(sum(l["size"] for l, _ in heads) / len(heads), 1)
    spec.heading_font = _font_family(heads[0][0]["font"])

    # filet sous les titres : trait horizontal fin proche sous un titre
    for d in draws:
        if d.get("fill") is None and d.get("color") and d["rect"].height < 1.5 and d["rect"].width > 40:
            for l, _ in heads:
                if 0 <= d["rect"].y0 - l["bbox"][3] <= 14 and abs(d["rect"].x0 - l["bbox"][0]) < 40:
                    spec.rule_color = _hex(d["color"])
                    break
        if spec.rule_color:
            break

    # colonnes
    if side:
        r, c = side
        left_side = r.x0 <= 4
        spec.columns = ([Column(0, r.x1, c), Column(r.x1, W)] if left_side else [Column(0, r.x0), Column(r.x0, W, "")])
        if not left_side:
            spec.columns[1].fill = c
        edge = r.x1 if left_side else r.x0
        for l, key in heads:
            idx = (0 if l["bbox"][0] < edge else 1) if left_side else (0 if l["bbox"][0] < edge else 1)
            spec.columns[idx].sections.append((key, l["text"]))
    else:
        xs = sorted({round(l["bbox"][0]) for l, _ in heads})
        if len(xs) > 1 and xs[-1] - xs[0] > W * 0.25:
            edge = (xs[0] + xs[-1]) / 2
            first = max(l["bbox"][2] for l, _ in heads if l["bbox"][0] < edge) if any(l["bbox"][0] < edge for l, _ in heads) else edge
            split = max(first + 8, W * 0.33) if first < W * 0.5 else edge
            spec.columns = [Column(0, split), Column(split, W)]
            for l, key in heads:
                spec.columns[0 if l["bbox"][0] < split else 1].sections.append((key, l["text"]))
        else:
            spec.columns = [Column(0, W)]
            for l, key in heads:
                spec.columns[0].sections.append((key, l["text"]))
    for col in spec.columns:
        ys = {l["text"]: l["bbox"][1] for l, _ in heads}
        col.sections.sort(key=lambda s: ys.get(s[1], 0))
    spec.columns = [c for c in spec.columns if c.sections] or spec.columns[:1]
    # marges internes déduites des textes de la colonne
    for col in spec.columns:
        inside = [l for l in body_lines if col.x0 - 1 <= l["bbox"][0] < col.x1]
        if inside:
            col.pad_left = max(6.0, min(l["bbox"][0] for l in inside) - col.x0)
            col.pad_right = max(6.0, col.x1 - max(l["bbox"][2] for l in inside))
        # une colonne sans fond collée au bord de page garde une vraie marge (texte jamais au ras de la page)
        floor = 14.0 if col.fill else 34.0
        col.pad_left = min(max(col.pad_left, floor), 70.0)
        col.pad_right = min(max(col.pad_right, floor), 60.0)
    # rubriques sans données possibles (loisirs, personnalités…) : signalées, non recréées
    for l in body_lines:
        t = l["text"]
        if len(t) <= 40 and t.isupper() and l["size"] >= spec.body_size + 1.5 and not section_key(t):
            spec.ignored.append(t.title())

    # bandeau : nom, titre, contact, photo
    if banner_lines:
        biggest = max(l["size"] for l in banner_lines)
        names = sorted([l for l in banner_lines if l["size"] >= biggest * 0.8 and l["size"] >= 18], key=lambda l: l["bbox"][1])
        rest = [l for l in banner_lines if l not in names]
        if names:
            spec.name_size = names[0]["size"]
            spec.name_lines = len(names)
            spec.name_colors = [l["color"] for l in names]
            spec.name_top = names[0]["bbox"][1]
        if rest:
            t = max(rest, key=lambda l: l["size"])
            spec.title_size, spec.title_color = t["size"], t["color"]
            small = [l for l in rest if l["size"] <= spec.body_size + 1]
            if small:
                spec.contact_size, spec.contact_color = small[0]["size"], small[0]["color"]
    if spec.banner and _lum(spec.banner[-1].color) > 0.6:       # bandeau clair : jamais de texte blanc par défaut
        if _lum(spec.contact_color) > 0.8:
            spec.contact_color = spec.body_color
        if _lum(spec.title_color) > 0.8:
            spec.title_color = spec.body_color
    for b in blocks:
        if b["type"] == 1 and spec.banner_h and b["bbox"][3] <= spec.banner_h and (b["bbox"][2] - b["bbox"][0]) > 60 \
                and (b["bbox"][3] - b["bbox"][1]) > 60:
            spec.photo_box = tuple(b["bbox"])
            break
    return spec


# --------------------------------------------------------------------------- #
# Génération
# --------------------------------------------------------------------------- #
def _twips(pt: float) -> int:
    return int(round(pt * 20))


def _md_runs(paragraph, text, size, color, font, bold=False, italic=False):
    from docx.shared import Pt, RGBColor  # noqa: PLC0415
    parts = re.split(r"(\*\*.+?\*\*)", text or "")
    for part in parts:
        if not part:
            continue
        is_b = part.startswith("**") and part.endswith("**") and len(part) > 4
        run = paragraph.add_run(part[2:-2] if is_b else part)
        _style_run(run, size, color, font, bold or is_b, italic)


def _style_run(run, size, color, font, bold=False, italic=False):
    from docx.oxml import OxmlElement  # noqa: PLC0415
    from docx.oxml.ns import qn  # noqa: PLC0415
    from docx.shared import Pt, RGBColor  # noqa: PLC0415
    run.font.size = Pt(round(size * 2) / 2)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold = bold
    run.italic = italic
    r_pr = run._r.get_or_add_rPr()
    fonts = r_pr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), font)


def _fmt(p, before=0, after=0, line=None, left=0, hanging=0, keep_next=False):
    from docx.shared import Pt, Twips  # noqa: PLC0415
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if line:
        from docx.enum.text import WD_LINE_SPACING  # noqa: PLC0415
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(line)
    if left:
        pf.left_indent = Twips(_twips(left))
    if hanging:
        pf.first_line_indent = Twips(-_twips(hanging))
    pf.keep_with_next = keep_next


def _border_bottom(p, color, sz=8, space=2):
    from docx.oxml import OxmlElement  # noqa: PLC0415
    from docx.oxml.ns import qn  # noqa: PLC0415
    p_pr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", str(sz)), ("space", str(space)), ("color", color)):
        b.set(qn(f"w:{k}"), v)
    bdr.append(b)
    p_pr.append(bdr)


def _shade(cell, fill):
    from docx.oxml import OxmlElement  # noqa: PLC0415
    from docx.oxml.ns import qn  # noqa: PLC0415
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _cell_box(cell, width_pt, top=0, left=0, bottom=0, right=0, valign=None):
    from docx.oxml import OxmlElement  # noqa: PLC0415
    from docx.oxml.ns import qn  # noqa: PLC0415
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:tcW")):
        tc_pr.remove(old)
    w = OxmlElement("w:tcW")
    w.set(qn("w:w"), str(_twips(width_pt)))
    w.set(qn("w:type"), "dxa")
    tc_pr.insert(0, w)
    for old_tag in ("w:tcMar", "w:vAlign"):          # un seul tcMar : Word lit le premier, LibreOffice le dernier
        for old_el in tc_pr.findall(qn(old_tag)):
            tc_pr.remove(old_el)
    mar = OxmlElement("w:tcMar")
    for edge, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:w"), str(_twips(val)))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tc_pr.append(mar)
    if valign:
        v = OxmlElement("w:vAlign")
        v.set(qn("w:val"), valign)
        tc_pr.append(v)


def _table(doc, widths_pt, row_h_pt=0, exact=False):
    from docx.oxml import OxmlElement  # noqa: PLC0415
    from docx.oxml.ns import qn  # noqa: PLC0415
    from docx.shared import Twips  # noqa: PLC0415
    t = doc.add_table(rows=1, cols=len(widths_pt))
    t.autofit = False
    tbl_pr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblInd", "w:tblCellMar"):
        for old in tbl_pr.findall(qn(tag)):
            tbl_pr.remove(old)
    w = OxmlElement("w:tblW")
    w.set(qn("w:w"), str(_twips(sum(widths_pt))))
    w.set(qn("w:type"), "dxa")
    tbl_pr.append(w)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tbl_pr.append(lay)
    ind = OxmlElement("w:tblInd")
    ind.set(qn("w:w"), "0")
    ind.set(qn("w:type"), "dxa")
    tbl_pr.append(ind)
    cm = OxmlElement("w:tblCellMar")                 # marges de cellule par défaut nulles : pas de décalage à gauche dans Word
    for edge in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:w"), "0")
        e.set(qn("w:type"), "dxa")
        cm.append(e)
    tbl_pr.append(cm)
    order = ("tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
             "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook")
    kids = sorted(list(tbl_pr), key=lambda e: order.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in order else 99)
    for k in kids:
        tbl_pr.remove(k)
    for k in kids:
        tbl_pr.append(k)
    grid = t._tbl.tblGrid
    for gc, wd in zip(grid.findall(qn("w:gridCol")), widths_pt):
        gc.set(qn("w:w"), str(_twips(wd)))
    if row_h_pt:
        tr_pr = t.rows[0]._tr.get_or_add_trPr()
        h = OxmlElement("w:trHeight")
        h.set(qn("w:val"), str(_twips(row_h_pt)))
        h.set(qn("w:hRule"), "exact" if exact else "atLeast")
        tr_pr.append(h)
        cs = OxmlElement("w:cantSplit")
        if exact:
            tr_pr.append(cs)
    for cell, wd in zip(t.rows[0].cells, widths_pt):
        _cell_box(cell, wd)
    return t


def _tiny_paragraph(doc):
    p = doc.add_paragraph()
    _fmt(p, 0, 0, line=1)
    r = p.add_run("")
    r.font.size = None
    from docx.shared import Pt  # noqa: PLC0415
    r.font.size = Pt(1)
    return p


_TCPR_ORDER = ("cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap", "tcMar", "textDirection",
               "tcFitText", "vAlign", "hideMark")


def _sort_tcpr(doc) -> None:
    """Remet les enfants de chaque w:tcPr dans l'ordre exigé par le schéma OOXML (Word est strict, LibreOffice non)."""
    from docx.oxml.ns import qn  # noqa: PLC0415
    for tc_pr in doc.element.body.iter(qn("w:tcPr")):
        kids = list(tc_pr)
        kids.sort(key=lambda e: _TCPR_ORDER.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in _TCPR_ORDER else 99)
        for k in kids:
            tc_pr.remove(k)
        for k in kids:
            tc_pr.append(k)


def _compat_mode_15(doc) -> None:
    """Mode de compatibilité Word 2013+ : un tableau s'aligne par son bord (et non décalé de sa marge de cellule)."""
    from docx.oxml import OxmlElement  # noqa: PLC0415
    from docx.oxml.ns import qn  # noqa: PLC0415
    settings = doc.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    for cs in compat.findall(qn("w:compatSetting")):
        if cs.get(qn("w:name")) == "compatibilityMode":
            compat.remove(cs)
    cs = OxmlElement("w:compatSetting")
    for k, v in (("name", "compatibilityMode"), ("uri", "http://schemas.microsoft.com/office/word"), ("val", "15")):
        cs.set(qn(f"w:{k}"), v)
    compat.append(cs)


def _initials_like(name: str) -> bool:
    return bool(re.fullmatch(r"(?:[A-ZÀ-Ý]\.\s*)+", (name or "").strip()))


def build_docx(spec: LayoutSpec, cv, photo: bytes | None = None, scale: float = 1.0) -> bytes:
    """DOCX du CV, mise en page déduite du PDF. ``scale`` réduit les tailles de texte (ajustement au nombre de pages)."""
    from docx import Document  # noqa: PLC0415
    from docx.enum.text import WD_TAB_ALIGNMENT  # noqa: PLC0415
    from docx.shared import Emu, Pt, Twips  # noqa: PLC0415

    data = cv.model_dump() if hasattr(cv, "model_dump") else dict(cv)
    S = lambda v: str(v or "").strip()  # noqa: E731
    sc = lambda v: max(6.0, v * scale)  # noqa: E731
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Twips(_twips(spec.page_w)), Twips(_twips(spec.page_h))
    sec.top_margin = sec.left_margin = sec.right_margin = Twips(0)
    sec.bottom_margin = Twips(0)
    sec.header_distance = sec.footer_distance = Twips(0)
    normal = doc.styles["Normal"]
    normal.font.name = spec.body_font
    normal.font.size = Pt(sc(spec.body_size))
    full_name = S(data.get("full_name")) or "Candidat"
    anonymous = _initials_like(full_name)
    doc.core_properties.title = f"CV - {full_name}"
    doc.core_properties.author = full_name

    W, H = spec.page_w, spec.page_h
    body, font, accent = sc(spec.body_size), spec.body_font, spec.accent
    cols = spec.columns
    pad_top_body = 14.0

    # pages suivantes : petit espace en haut (le contenu d'une cellule qui continue sur la page 2 n'a pas de marge)
    sec.different_first_page_header_footer = True
    hp = sec.header.paragraphs[0]
    _fmt(hp, 0, 0, line=16)
    _fmt(sec.first_page_header.paragraphs[0], 0, 0, line=1)

    # ---- bandeau --------------------------------------------------------------------------------------------
    pads: list = []            # marges gauche/droite en retraits de paragraphe : Word décale les tableaux des marges de cellule
    main_col_idx = max(range(len(cols)), key=lambda i: cols[i].x1 - cols[i].x0)
    top_block: list = []        # nom/titre à placer dans la colonne principale quand il n'y a pas de bandeau
    if spec.banner and spec.banner_h:
        widths = [s.x1 - s.x0 for s in spec.banner]
        widths[-1] += W - sum(widths)
        t = _table(doc, widths, spec.banner_h)
        # texte dans le segment le plus large (le bloc de droite) ; photo dans celui qui la contient
        text_i = max(range(len(widths)), key=lambda i: widths[i])
        for i, (cell, seg) in enumerate(zip(t.rows[0].cells, spec.banner)):
            _shade(cell, seg.color)
            _cell_box(cell, widths[i], 0, 0, 0, 0)
            if cell.paragraphs and not (photo and spec.photo_box and not anonymous and seg is spec.banner[0]):
                _fmt(cell.paragraphs[0], 0, 0, line=1)
        if photo and spec.photo_box and not anonymous:
            x0, y0, x1, y1 = spec.photo_box
            pi = next((i for i, s in enumerate(spec.banner) if s.x0 - 2 <= x0 and x1 <= s.x1 + 2), 0)
            cell = t.rows[0].cells[pi]
            _cell_box(cell, widths[pi], y0, 0, 0, 0)
            pads.append((cell, max(0, x0 - spec.banner[pi].x0), 0))
            p = cell.paragraphs[0]
            _fmt(p, 0, 0)
            try:
                p.add_run().add_picture(BytesIO(photo), width=Emu(int((x1 - x0) * 12700)), height=Emu(int((y1 - y0) * 12700)))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Photo non insérée : %s", exc)
        cell = t.rows[0].cells[text_i]
        seg = spec.banner[text_i]
        text_x = max(14.0, (cols[main_col_idx].x0 + cols[main_col_idx].pad_left) - seg.x0) if cols else 14.0
        _cell_box(cell, widths[text_i], max(4.0, spec.name_top - spec.name_size * 0.2), 0, 6, 0)
        pads.append((cell, text_x, 14))
        avail = widths[text_i] - text_x - 14
        name = full_name.upper() if spec.name_size >= 24 else full_name
        parts = name.split()
        if spec.name_lines >= 2 and len(parts) >= 2 and not anonymous:
            lines = [" ".join(parts[:-1]), parts[-1]]
        else:
            lines = [name]
        size = spec.name_size
        longest = max(len(l) for l in lines)
        size = min(size, avail / (longest * 0.62)) if longest else size
        size = sc(size)
        first = True
        used = size * 1.15 * len(lines)
        for i, ln in enumerate(lines):
            p = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            _fmt(p, 0, 0, line=size * 1.15)
            color = spec.name_colors[min(i, len(spec.name_colors) - 1)] if spec.name_colors else "FFFFFF"
            _md_runs(p, ln, size, color, font, bold=i > 0 or len(spec.name_colors) < 2)
        title = S(data.get("target_title"))
        if title:
            p = cell.add_paragraph()
            tsize = sc(spec.title_size)
            tsize = min(tsize, avail / (max(len(title), 1) * 0.55) * 1.6) if len(title) * tsize * 0.55 > avail * 1.6 else tsize
            _fmt(p, 6, 0)
            _md_runs(p, title.upper(), tsize, spec.title_color, font, bold=True)
            used += 6 + tsize * 1.2 * (2 if len(title) * tsize * 0.55 > avail else 1)
        contact = [S(data.get(k)) for k in ("phone", "email", "location")]
        contact = [c for c in contact if c]
        if contact and not anonymous:
            p = cell.add_paragraph()
            free = spec.banner_h - (spec.name_top - spec.name_size * 0.2) - used - 6
            _fmt(p, max(4.0, free - sc(spec.contact_size) * 1.3), 0)
            _md_runs(p, "      ".join(contact), sc(spec.contact_size), spec.contact_color, font)
        _tiny_paragraph(doc)
        body_h = H - spec.banner_h - 4
    else:
        body_h = H - 4
        pad_top_body = 30.0
        top_block = [full_name]

    # ---- corps : colonnes --------------------------------------------------------------------------------------
    widths = [c.x1 - c.x0 for c in cols]
    widths[-1] += W - sum(widths)
    t = _table(doc, widths, 0)
    row = t.rows[0]
    for i, (cell, col) in enumerate(zip(row.cells, cols)):
        if col.fill:
            _shade(cell, col.fill)
        _cell_box(cell, widths[i], pad_top_body, 0, 10, 0)
        pads.append((cell, col.pad_left, col.pad_right))
        cell.paragraphs[0]._p.getparent().remove(cell.paragraphs[0]._p)
        _fill_column(cell, col, i == main_col_idx, spec, data, top_block if i == main_col_idx else [], sc, widths[i], anonymous)
    fin = _tiny_paragraph(doc)
    for cell, left, right in pads:
        for para in cell.paragraphs:
            pf = para.paragraph_format
            pf.left_indent = Twips(_twips(left) + (int(pf.left_indent.twips) if pf.left_indent is not None else 0))
            pf.right_indent = Twips(_twips(right))
    _sort_tcpr(doc)
    _compat_mode_15(doc)
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def _fill_column(cell, col, is_main, spec, data, top_block, sc, width_pt, anonymous):
    from docx.enum.text import WD_TAB_ALIGNMENT  # noqa: PLC0415
    from docx.shared import Twips  # noqa: PLC0415

    S = lambda v: str(v or "").strip()  # noqa: E731
    font, accent = spec.body_font, spec.accent
    body, color = sc(spec.body_size), spec.body_color
    inner = width_pt - col.pad_right
    rule = spec.rule_color or accent
    started = False

    def para():
        return cell.add_paragraph()

    if top_block:
        p = para()
        _fmt(p, 0, 2)
        _md_runs(p, top_block[0].upper(), sc(26), accent, spec.heading_font, bold=True)
        title = S(data.get("target_title"))
        if title:
            p = para()
            _fmt(p, 0, 8)
            _md_runs(p, title, sc(spec.title_size), color, font, bold=True)

    for key, label in col.sections:
        if key == "summary" and not S(data.get("summary")):
            continue
        items = _section_items(key, data)
        if not items:
            continue
        h = para()
        _fmt(h, 0 if not started else 12, 6, keep_next=False)
        started = True
        _md_runs(h, label.upper(), sc(spec.heading_size), accent, spec.heading_font, bold=True)
        _border_bottom(h, rule)
        for kind, payload in items:
            if kind == "text":
                p = para()
                _fmt(p, 0, 4)
                _md_runs(p, payload, body, color, font)
            elif kind == "bullet":
                p = para()
                _fmt(p, 0, 2, left=10, hanging=10)
                _md_runs(p, "•  ", body, accent, font, bold=True)
                _md_runs(p, payload, body, color, font)
            elif kind == "line":
                text, bold, italic, col_ = payload
                p = para()
                _fmt(p, 0, 1)
                _md_runs(p, text, body, accent if col_ == "ACCENT" else (col_ or color), font, bold=bold, italic=italic)
            elif kind == "head":                      # (gauche, droite) : poste + période alignée à droite
                left, right = payload
                p = para()
                _fmt(p, 8, 1, keep_next=False)
                if right:
                    p.paragraph_format.tab_stops.add_tab_stop(Twips(_twips(inner)), WD_TAB_ALIGNMENT.RIGHT)
                _md_runs(p, left, body, accent, font, bold=True)
                if right:
                    _md_runs(p, "\t" + right, body, accent, font, bold=True)
            elif kind == "gap":
                p = para()
                _fmt(p, 0, 0, line=4)
    if not cell.paragraphs:
        cell.add_paragraph()
    else:
        _fmt(cell.add_paragraph(), 0, 0, line=1)


def _section_items(key: str, data: dict) -> list[tuple[str, object]]:
    S = lambda v: str(v or "").strip()  # noqa: E731
    out: list[tuple[str, object]] = []
    if key == "summary":
        for chunk in re.split(r"\n\s*\n|\n", S(data.get("summary"))):
            if chunk.strip():
                out.append(("text", chunk.strip()))
    elif key == "experiences":
        for e in data.get("experiences") or []:
            role, company, period = S(e.get("role")), S(e.get("company")), S(e.get("period"))
            out.append(("head", ((role or company).upper(), period)))
            sub = " – ".join(x for x in (company if role else "", S(e.get("location"))) if x)
            if sub:
                out.append(("line", (sub, True, False, None)))
            if S(e.get("project")):
                out.append(("line", (f"Projet : {S(e.get('project'))}", False, True, None)))
            if S(e.get("domain")):
                out.append(("line", (f"Domaine : {S(e.get('domain'))}", False, False, None)))
            for hl in e.get("highlights") or []:
                if S(hl):
                    out.append(("bullet", S(hl)))
            if S(e.get("environment")):
                out.append(("line", (f"Environnement : {S(e.get('environment'))}", False, True, None)))
    elif key == "education":
        for ed in data.get("education") or []:
            if S(ed.get("year")):
                out.append(("line", (S(ed.get("year")), True, False, "000000")))
            out.append(("line", (S(ed.get("degree")).upper(), True, False, "ACCENT")))
            if S(ed.get("institution")):
                out.append(("line", (S(ed.get("institution")), False, False, None)))
            out.append(("gap", None))
    elif key == "skills":
        cats = data.get("skills_by_category") or []
        if cats:
            for c in cats:
                if S(c.get("category")):
                    out.append(("line", (S(c.get("category")), True, False, "ACCENT")))
                if S(c.get("items")):
                    out.append(("text", S(c.get("items"))))
        else:
            for s in (data.get("key_skills") or []) + [x for x in (data.get("skills") or []) if x not in (data.get("key_skills") or [])]:
                out.append(("bullet", S(s)))
    elif key == "languages":
        for lang in data.get("languages") or []:
            m = re.match(r"^\s*([^()\-–:]+?)\s*[\(\-–:]\s*(.+?)\)?\s*$", S(lang))
            if m:
                out.append(("line", (m.group(1), True, False, "000000")))
                out.append(("line", (m.group(2).strip(" )"), False, False, None)))
            else:
                out.append(("line", (S(lang), True, False, "000000")))
    elif key == "certifications":
        for c in data.get("certifications") or []:
            out.append(("bullet", S(c)))
    return out


def render_from_layout(spec: LayoutSpec, cv, photo: bytes | None = None, page_limit: int | None = None) -> bytes:
    """DOCX final : réduit progressivement la taille du texte si le nombre de pages dépasse ``page_limit``."""
    best = build_docx(spec, cv, photo)
    if not page_limit:
        return best
    try:
        from pypdf import PdfReader  # noqa: PLC0415
        from app.services.template.templating.template_engine import convert_docx_to_pdf  # noqa: PLC0415
    except ImportError:
        return best
    for scale in (1.0, 0.95, 0.9, 0.86, 0.82, 0.78):
        out = build_docx(spec, cv, photo, scale)
        best = out
        try:
            if len(PdfReader(BytesIO(convert_docx_to_pdf(out))).pages) <= page_limit:
                return out
        except Exception as exc:  # noqa: BLE001 — contrôle de pagination indisponible
            logger.warning("Contrôle de pagination indisponible : %s", exc)
            return out
    return best


def layout_from_docx(docx_bytes: bytes) -> LayoutSpec | None:
    """Plan de mise en page d'un template DOCX (rendu en PDF puis analysé) : repli universel quand le remplissage
    en place du template ne peut pas accueillir tout le CV. None si le rendu ou l'analyse échoue."""
    try:
        from app.services.template.templating.template_engine import convert_docx_to_pdf  # noqa: PLC0415
        return analyze_pdf(convert_docx_to_pdf(docx_bytes))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Plan de mise en page du template DOCX indisponible : %s", exc)
        return None
