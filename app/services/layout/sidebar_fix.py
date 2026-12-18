"""Décor de la colonne latérale : formes à position FIXE qui ne suivent pas le texte.

Dans les templates à colonne latérale grise (« PROFIL EXPRESS », « COMPÉTENCES CLÉS », « FORMATION », « LANGUES »),
le fond gris est un rectangle de hauteur fixe dessiné derrière la page et les filets orange sous les titres sont
des traits fins d'une forme fixe. Dès que le texte du CV est plus long que celui de l'exemple (synthèse de 8 lignes,
4 formations…), le contenu dépasse le rectangle (fond blanc en bas de colonne) et un filet traverse une ligne de texte.

Deux corrections, appliquées après le remplissage et sans appel LLM :
- le rectangle gris est prolongé jusqu'au bas de la zone de texte de la page ;
- chaque filet fin est remplacé par une bordure inférieure du titre qui le précédait (elle suit le titre), à condition
  que le nombre de titres de la colonne gauche soit exactement celui des filets (sinon on ne touche à rien).
"""
from __future__ import annotations

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
WPS = "{http://schemas.microsoft.com/office/word/2010/wordprocessingShape}"
WPG = "{http://schemas.microsoft.com/office/word/2010/wordprocessingGroup}"
W_P, W_TBL, W_BR = qn("w:p"), qn("w:tbl"), qn("w:br")

THIN_BAR_MAX_EMU = 25000            # ≈ 0,07 cm : un « filet » dessiné comme un rectangle plat
EMU_PER_TWIP = 635
# Un titre doit précéder l'élément de pPr suivant dans l'ordre du schéma OOXML
_AFTER_PBDR = ("shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap", "overflowPunct", "topLinePunct",
               "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind",
               "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment",
               "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange")


def _int(el, attr, default=0) -> int:
    try:
        return int(el.get(attr)) if el is not None and el.get(attr) is not None else default
    except ValueError:
        return default


def _group_transform(grp):
    """(décalage y, échelle y, chOff y) d'un groupe DrawingML ; échelle 1 si le groupe est dégénéré."""
    xfrm = grp.find(f"{WPG}grpSpPr/{A}xfrm")
    if xfrm is None:
        return 0, 1.0, 0
    off, ext, ch_off, ch_ext = (xfrm.find(f"{A}{n}") for n in ("off", "ext", "chOff", "chExt"))
    cy, chcy = _int(ext, "cy"), _int(ch_ext, "cy")
    scale = (cy / chcy) if cy and chcy else 1.0
    return _int(off, "y"), scale, _int(ch_off, "y")


def _anchor_page_y(anchor):
    pv = anchor.find(f"{WP}positionV")
    if pv is None or pv.get("relativeFrom") != "page":
        return None
    off = pv.find(f"{WP}posOffset")
    return int(off.text) if off is not None and (off.text or "").lstrip("-").isdigit() else None


def _fill_color(spPr) -> str | None:
    c = spPr.find(f"{A}solidFill/{A}srgbClr")
    return c.get("val") if c is not None else None


def _shapes(document):
    """(ancre, groupe | None, wsp) pour chaque forme posée derrière le texte, positionnée par rapport à la page."""
    body = document.element.body
    for anchor in body.iter(f"{WP}anchor"):
        if anchor.get("behindDoc") != "1" or _anchor_page_y(anchor) is None:
            continue
        for wsp in anchor.iter(f"{WPS}wsp"):
            grp = next((a for a in wsp.iterancestors() if a.tag == f"{WPG}wgp"), None)
            yield anchor, grp, wsp


def _abs_top(anchor, grp, wsp) -> int:
    xfrm = wsp.find(f"{WPS}spPr/{A}xfrm")
    y = _int(xfrm.find(f"{A}off"), "y") if xfrm is not None else 0
    base = _anchor_page_y(anchor) or 0
    if grp is None:
        return base + y
    g_off, scale, ch_off = _group_transform(grp)
    return base + int(round((y - ch_off) * scale))


def _page_geometry(document):
    sec = document.sections[0]
    return int(sec.page_width), int(sec.page_height), int(sec.bottom_margin), int(sec.left_margin)


# --------------------------------------------------------------------------- #
# 1. Fond gris prolongé
# --------------------------------------------------------------------------- #
def _extend_sidebar_background(document) -> bool:
    page_w, page_h, bottom_margin, _left = _page_geometry(document)
    target_bottom = page_h - bottom_margin
    done = False
    for anchor, grp, wsp in _shapes(document):
        spPr = wsp.find(f"{WPS}spPr")
        xfrm = spPr.find(f"{A}xfrm") if spPr is not None else None
        if xfrm is None or _fill_color(spPr) is None or spPr.find(f"{A}ln") is not None:
            continue
        ext, off = xfrm.find(f"{A}ext"), xfrm.find(f"{A}off")
        cx, cy, x = _int(ext, "cx"), _int(ext, "cy"), _int(off, "x")
        g_off, scale, ch_off = _group_transform(grp) if grp is not None else (0, 1.0, 0)
        # panneau latéral : étroit, haut, plaqué à gauche
        if not (0.03 * page_w <= cx * scale <= 0.45 * page_w and cy * scale >= 0.25 * page_h and x * scale < 0.35 * page_w):
            continue
        top = _abs_top(anchor, grp, wsp)
        new_cy = int((target_bottom - top) / scale)
        if new_cy <= cy:
            continue
        ext.set("cy", str(new_cy))
        if grp is not None:
            child_bottom = _int(off, "y") + new_cy
            g = grp.find(f"{WPG}grpSpPr/{A}xfrm")
            g_ext, g_chext = g.find(f"{A}ext"), g.find(f"{A}chExt")
            need_ch = child_bottom - _int(g.find(f"{A}chOff"), "y")
            if need_ch > _int(g_chext, "cy"):
                g_chext.set("cy", str(need_ch))
                g_ext.set("cy", str(int(round(need_ch * scale))))
                anchor_ext = anchor.find(f"{WP}extent")
                if anchor_ext is not None:
                    anchor_ext.set("cy", g_ext.get("cy"))
        done = True
    return done


# --------------------------------------------------------------------------- #
# 2. Filets fixes → bordures de titres
# --------------------------------------------------------------------------- #
def _thin_bars(document):
    """Filets fins (chemins plats) des formes de fond : liste de (y absolu, épaisseur EMU, couleur, wsp, chemin)."""
    out = []
    for anchor, grp, wsp in _shapes(document):
        spPr = wsp.find(f"{WPS}spPr")
        color = _fill_color(spPr) if spPr is not None else None
        paths = spPr.findall(f"{A}custGeom/{A}pathLst/{A}path") if spPr is not None else []
        xfrm = spPr.find(f"{A}xfrm") if spPr is not None else None
        if not paths or color is None or xfrm is None:
            continue
        ext = xfrm.find(f"{A}ext")
        cx, cy = _int(ext, "cx"), _int(ext, "cy")
        bars = []
        for path in paths:
            ys = [_int(pt, "y") for pt in path.iter(f"{A}pt")]
            xs = [_int(pt, "x") for pt in path.iter(f"{A}pt")]
            ph, pw = _int(path, "h", cy) or cy, _int(path, "w", cx) or cx
            if not ys or not ph:
                bars = []
                break
            height = (max(ys) - min(ys)) * cy / ph
            width = (max(xs) - min(xs)) * cx / pw if pw else 0
            if height > THIN_BAR_MAX_EMU or width < 0.5 * cx:
                bars = []        # la forme contient autre chose que des filets : on n'y touche pas
                break
            bars.append((_abs_top(anchor, grp, wsp) + int(min(ys) * cy / ph), max(int(height), 1), color, wsp, path))
        out.extend(bars)
    return sorted(out, key=lambda b: b[0])


def _column_break_status(p) -> str | None:
    """None : pas de saut de colonne ; « before_text » : le saut précède le texte du paragraphe ;
    « after_text » : le paragraphe a du texte avant le saut."""
    seen_text = False
    for el in p.iter():
        if el.tag == qn("w:t") and (el.text or "").strip():
            seen_text = True
        elif el.tag == W_BR and el.get(qn("w:type")) == "column":
            return "after_text" if seen_text else "before_text"
    return None


def _first_column_paragraphs(document) -> list:
    """Paragraphes du corps situés dans la 1re colonne d'une section à deux colonnes (avant le saut de colonne)."""
    result: list = []
    pending: list = []

    def close(sect_pr):
        nonlocal pending
        cols = sect_pr.find(qn("w:cols")) if sect_pr is not None else None
        if cols is not None and _int(cols, qn("w:num"), 1) >= 2:
            for p in pending:
                if p.tag == W_P:
                    status = _column_break_status(p)
                    if status == "before_text":      # le paragraphe commence la 2e colonne
                        break
                    result.append(p)
                    if status == "after_text":       # le paragraphe termine la 1re colonne
                        break
        pending = []

    for child in document.element.body:
        if child.tag == W_P:
            pending.append(child)
            sp = child.find(qn("w:pPr") + "/" + qn("w:sectPr"))
            if sp is not None:
                close(sp)
        elif child.tag == W_TBL:
            pending.append(child)
        elif child.tag == qn("w:sectPr"):
            close(child)
    return result


def _is_sidebar_heading(p) -> bool:
    text = "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()
    if len(text) < 6 or text != text.upper() or not any(c.isalpha() for c in text):
        return False
    runs = [r for r in p.findall(qn("w:r")) if "".join(t.text or "" for t in r.iter(qn("w:t"))).strip()]
    if not runs:
        return False
    for r in runs:
        rpr = r.find(qn("w:rPr"))
        if rpr is None or rpr.find(qn("w:b")) is None:
            return False
        sz = rpr.find(qn("w:sz"))
        if sz is None or _int(sz, qn("w:val")) < 20:
            return False
    return True


def _add_bottom_border(p, color: str, thickness_emu: int) -> None:
    ppr = p.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p.insert(0, ppr)
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(max(4, round(thickness_emu / 12700 * 8))))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    bdr.append(bottom)
    nxt = next((c for c in ppr if c.tag in {qn(f"w:{n}") for n in _AFTER_PBDR}), None)
    (nxt.addprevious(bdr) if nxt is not None else ppr.append(bdr))


def _rules_to_heading_borders(document) -> int:
    bars = _thin_bars(document)
    if not bars:
        return 0
    headings = [p for p in _first_column_paragraphs(document) if _is_sidebar_heading(p)]
    if len(headings) != len(bars) or any(h.find(qn("w:pPr") + "/" + qn("w:pBdr")) is not None for h in headings):
        return 0     # correspondance incertaine : on laisse le template tel quel
    for (_y, thickness, color, wsp, path), heading in zip(bars, headings):
        _add_bottom_border(heading, color, thickness)
        path.getparent().remove(path)
    for _y, _t, _c, wsp, _path in bars:
        paths = wsp.findall(f"{WPS}spPr/{A}custGeom/{A}pathLst/{A}path")
        if not paths and wsp.getparent() is not None:
            wsp.getparent().remove(wsp)
    return len(bars)


_NAMED_HEADINGS = ("profilexpress", "competencescles", "formation", "langues", "certifications")


def _borders_for_named_headings(document) -> int:
    """Filet orange sous chaque titre de colonne latérale (PROFIL EXPRESS, COMPÉTENCES CLÉS, FORMATION, LANGUES) qui n'en
    a pas : les filets d'origine sont des formes à position fixe qui ne suivent pas le titre quand le contenu s'allonge ;
    ils sont retirés et remplacés par une bordure qui suit le titre. Retourne le nombre de bordures ajoutées."""
    import re as _re  # noqa: PLC0415
    import unicodedata as _ud  # noqa: PLC0415
    heads = []
    for p in document.element.iter(W_P):
        text = "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()
        if not text or len(text) > 30:
            continue
        name = _re.sub(r"[^a-z]", "", _ud.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode())
        if name in _NAMED_HEADINGS and text == text.upper():
            heads.append(p)
    if not heads:
        return 0
    bars = _thin_bars(document)
    color = bars[0][2] if bars else "F89733"
    for _y, _t, _c, wsp, path in bars:
        path.getparent().remove(path)
    for _y, _t, _c, wsp, _path in bars:
        if not wsp.findall(f"{WPS}spPr/{A}custGeom/{A}pathLst/{A}path") and wsp.getparent() is not None:
            wsp.getparent().remove(wsp)
    added = 0
    for p in heads:
        ppr = p.find(qn("w:pPr"))
        bdr = ppr.find(qn("w:pBdr")) if ppr is not None else None
        if bdr is not None and bdr.find(qn("w:bottom")) is not None:
            continue
        _add_bottom_border(p, color, 12700)
        added += 1
    return added


def fix_sidebar_decor(document, report) -> None:
    """Point d'entrée : ne lève jamais (un décor non corrigé ne doit pas empêcher la génération)."""
    try:
        extended = _extend_sidebar_background(document)
        rules = _rules_to_heading_borders(document)
        rules += _borders_for_named_headings(document)
    except Exception as exc:  # noqa: BLE001
        report.warnings.append(f"Décor de la colonne latérale non ajusté : {exc}")
        return
    if extended:
        report.warnings.append("Fond de la colonne latérale prolongé jusqu'au bas de la page.")
    if rules:
        report.warnings.append(f"{rules} filet(s) fixe(s) remplacé(s) par une bordure qui suit son titre.")
