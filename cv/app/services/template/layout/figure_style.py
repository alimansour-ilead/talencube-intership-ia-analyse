"""figure_style.py — « EN CHIFFRES » en cartes et « PARCOURS » sans retour à la ligne des périodes.

Deux défauts visibles sur les templates de type I-Lead rempli par le modèle :
* le tableau des chiffres clés est encadré d'un grand filet orange (cadre + filet au milieu) au lieu de cartes séparées
  (filet orange épais en haut de chaque carte, fin contour gris, fond blanc, petit espace entre les cartes) ;
* la colonne des périodes du PARCOURS est trop étroite (« Sept. 2017 – Oct. 2019 » passe sur 2 lignes) et la ligne du
  titre PARCOURS laisse un grand vide avant la première entrée.
Les deux corrections sont structurelles (elles reconnaissent le titre « EN CHIFFRES » / « PARCOURS ») et sans effet
sur un template qui n'en a pas.
"""

from __future__ import annotations

import re
import unicodedata

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ORANGE_DEFAULT = "F89733"
GAP = 110           # espace entre cartes (twips)


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t or "")
    return re.sub(r"\s+", " ", "".join(c for c in t if unicodedata.category(c) != "Mn")).strip().lower()


def _text(el) -> str:
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def _set(parent, tag, **attrs):
    el = parent.find(qn(tag))
    if el is None:
        el = OxmlElement(tag)
        parent.append(el)
    for k, v in attrs.items():
        el.set(qn(f"w:{k}"), str(v))
    return el


_TCPR_ORDER = ("cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap", "tcMar", "textDirection",
               "tcFitText", "vAlign", "hideMark")
_TBLPR_ORDER = ("tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
                "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook")
_TRPR_ORDER = ("cnfStyle", "divId", "gridBefore", "gridAfter", "wBefore", "wAfter", "cantSplit", "trHeight", "tblHeader",
               "tblCellSpacing", "jc", "hidden")


def _sort(el, order):
    kids = sorted(list(el), key=lambda e: order.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in order else 99)
    for k in kids:
        el.remove(k)
    for k in kids:
        el.append(k)


def _heading_table(body, label_fragments):
    """Premier tableau précédé (paragraphe non vide précédent) par un titre contenant l'un des fragments."""
    for tbl in body.iter(qn("w:tbl")):
        prev = tbl.getprevious()
        while prev is not None and prev.tag == qn("w:p") and not _text(prev).strip():
            prev = prev.getprevious()
        if prev is not None and prev.tag == qn("w:p") and any(f in _norm(_text(prev)) for f in label_fragments):
            yield tbl


def style_key_figures(document) -> int:
    """Transforme le tableau « EN CHIFFRES » en cartes. Retourne le nombre de tableaux modifiés."""
    n = 0
    for tbl in list(_heading_table(document.element.body, ("en chiffres", "key figures", "chiffres cles"))):
        cells = list(tbl.iter(qn("w:tc")))
        if len(cells) < 2:
            continue
        tbl_pr = tbl.find(qn("w:tblPr"))
        orange = ORANGE_DEFAULT
        top = tbl_pr.find(qn("w:tblBorders") + "/" + qn("w:top")) if tbl_pr is not None and tbl_pr.find(qn("w:tblBorders")) is not None else None
        if top is not None and top.get(qn("w:color")) not in (None, "auto"):
            orange = top.get(qn("w:color"))
        borders = tbl_pr.find(qn("w:tblBorders"))
        if borders is not None:
            tbl_pr.remove(borders)
        nb = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "nil")
            nb.append(e)
        tbl_pr.append(nb)
        _set(tbl_pr, "w:tblCellSpacing", w=GAP, type="dxa")
        cols = len(tbl.find(qn("w:tblGrid")).findall(qn("w:gridCol")))
        shrink = int(GAP * (cols + 1) / max(cols, 1))
        for gc in tbl.find(qn("w:tblGrid")).findall(qn("w:gridCol")):
            gc.set(qn("w:w"), str(max(600, int(gc.get(qn("w:w"))) - shrink)))
        _sort(tbl_pr, _TBLPR_ORDER)
        for tr in tbl.findall(qn("w:tr")):
            tr_pr = tr.find(qn("w:trPr"))
            if tr_pr is None:
                tr_pr = OxmlElement("w:trPr")
                tr.insert(0, tr_pr)
            _set(tr_pr, "w:cantSplit")
            _set(tr_pr, "w:tblCellSpacing", w=GAP, type="dxa")
            _sort(tr_pr, _TRPR_ORDER)
            for tc in tr.findall(qn("w:tc")):
                tc_pr = tc.find(qn("w:tcPr"))
                if tc_pr is None:
                    tc_pr = OxmlElement("w:tcPr")
                    tc.insert(0, tc_pr)
                tw = tc_pr.find(qn("w:tcW"))
                if tw is not None and tw.get(qn("w:w")):
                    tw.set(qn("w:w"), str(max(600, int(tw.get(qn("w:w"))) - shrink)))
                old = tc_pr.find(qn("w:tcBorders"))
                if old is not None:
                    tc_pr.remove(old)
                tb = OxmlElement("w:tcBorders")
                for edge, (sz, col) in (("top", (18, orange)), ("left", (4, "D9D9D9")), ("bottom", (4, "D9D9D9")),
                                        ("right", (4, "D9D9D9"))):
                    e = OxmlElement(f"w:{edge}")
                    for k, v in (("val", "single"), ("sz", sz), ("space", 0), ("color", col)):
                        e.set(qn(f"w:{k}"), str(v))
                    tb.append(e)
                tc_pr.append(tb)
                for old_tag in ("w:shd", "w:tcMar", "w:vAlign"):
                    for o in tc_pr.findall(qn(old_tag)):
                        tc_pr.remove(o)
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "FFFFFF")
                tc_pr.append(shd)
                mar = OxmlElement("w:tcMar")
                for edge, v in (("top", 60), ("left", 60), ("bottom", 60), ("right", 60)):
                    e = OxmlElement(f"w:{edge}")
                    e.set(qn("w:w"), str(v))
                    e.set(qn("w:type"), "dxa")
                    mar.append(e)
                tc_pr.append(mar)
                va = OxmlElement("w:vAlign")
                va.set(qn("w:val"), "center")
                tc_pr.append(va)
                _sort(tc_pr, _TCPR_ORDER)
                for p in tc.findall(qn("w:p")):          # le décalage « avant » du modèle d'origine est inutile avec vAlign
                    sp = p.find(qn("w:pPr") + "/" + qn("w:spacing"))
                    if sp is not None and sp.get(qn("w:before")) and int(sp.get(qn("w:before"))) > 40:
                        sp.set(qn("w:before"), "20")
        n += 1
    return n


def widen_parcours_periods(document, extra: int = 520) -> int:
    """Colonne des périodes du PARCOURS plus large (plus de retour à la ligne) et titre sans grand vide."""
    n = 0
    for tbl in document.element.body.iter(qn("w:tbl")):
        rows = tbl.findall(qn("w:tr"))
        title_row = next((r for r in rows[:3] if any(_norm(_text(p)) == "parcours" for p in r.iter(qn("w:p")))), None)
        grid = tbl.find(qn("w:tblGrid"))
        if title_row is None or grid is None or len(grid.findall(qn("w:gridCol"))) != 3:
            continue
        gcs = grid.findall(qn("w:gridCol"))
        w2, w3 = int(gcs[1].get(qn("w:w"))), int(gcs[2].get(qn("w:w")))
        extra = min(extra, w3 - 2200)
        if extra <= 0:
            continue
        gcs[1].set(qn("w:w"), str(w2 + extra))
        gcs[2].set(qn("w:w"), str(w3 - extra))
        for tr in rows:
            tcs = tr.findall(qn("w:tc"))
            if len(tcs) != 3:
                continue
            for tc, delta in ((tcs[1], extra), (tcs[2], -extra)):
                tw = tc.find(qn("w:tcPr") + "/" + qn("w:tcW"))
                if tw is not None and tw.get(qn("w:w")):
                    tw.set(qn("w:w"), str(int(tw.get(qn("w:w"))) + delta))
            for t_el in tcs[1].iter(qn("w:t")):           # style des périodes du modèle : « Août 2023 - auj. »
                t_el.text = re.sub(r"\s*[–—]\s*", " - ", re.sub(r"(?i)\bpr[ée]sent\b", "auj.", t_el.text or ""))
            for p in tcs[2].findall(qn("w:p")):          # retrait de la description : proche de la colonne des périodes
                ind = p.find(qn("w:pPr") + "/" + qn("w:ind"))
                if ind is not None and ind.get(qn("w:left")) and int(ind.get(qn("w:left"))) > 200:
                    ind.set(qn("w:left"), "120")
        # ligne du titre : hauteur minimale réduite (le vide vient de sa hauteur fixée pour le modèle d'origine)
        th = title_row.find(qn("w:trPr") + "/" + qn("w:trHeight"))
        if th is not None and th.get(qn("w:val")) and int(th.get(qn("w:val"))) > 420:
            th.set(qn("w:val"), "420")
        n += 1
    return n
