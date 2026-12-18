"""Dernier recours indépendant de la structure du template : si la section « Expériences professionnelles » du
document rempli ne contient pas toutes les expériences (bandeau, période, contenu dans l'ordre), elle est
reconstruite de zéro, dans le style du modèle I-Lead (bandeau gris à barre orange, entreprise en bleu, période
orange à droite, rôle en gras, Domaine, puces orange, Environnement)."""
from __future__ import annotations

import re
import unicodedata

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

W_P, W_T, W_TBL, W_R = qn("w:p"), qn("w:t"), qn("w:tbl"), qn("w:r")
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_FALLBACK = _MC + "Fallback"
_XML_SPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}space"
_BLUE, _ORANGE, _GREY_FILL, _DARK, _TEXT = "1F8EB8", "F89733", "F2F2F2", "404040", "595959"
_STOP = re.compile(r"^(competences|formation|certification|langue|loisir|education|diplome|centresdinteret|"
                   r"parcours|synthese|profil|references|projets)")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return re.sub(r"[^a-z0-9]+", "", "".join(c for c in s if not unicodedata.combining(c)).lower())


def _own_text(el) -> str:
    return "".join(t.text or "" for t in el.iter(W_T) if not any(a.tag == _FALLBACK for a in t.iterancestors()))


def _find_region(document, companies=()):
    body = document.element.body
    kids = list(body)
    def _is_heading_el(k) -> bool:
        n = _norm(_own_text(k))          # le titre peut être dans un tableau (icône + barre + texte)
        return k.tag in (W_P, W_TBL) and len(n) < 40 and n.startswith(("experiencesprofessionnelles", "experiencesprofessionelles"))

    start = next((i for i, k in enumerate(kids) if _is_heading_el(k)), None)
    if start is None:
        return None
    end = len(kids)
    for j in range(start + 1, len(kids)):
        k = kids[j]
        if k.tag == qn("w:sectPr"):
            end = j
            break
        n = _norm(_own_text(k))
        if _STOP.match(n) and len(n) < 40:
            end = j
            break
        if k.tag == W_P and n and _own_text(k).strip().isupper() and 5 <= len(n) <= 40 \
                and not n.startswith(("environnement", "domaine")) and n not in companies:
            # un titre en capitales n'est pas un bandeau d'expérience (le bandeau est en capitales dans certains styles,
            # mais jamais accompagné d'une période : on le laisse à la reconnaissance par entreprise)
            if not re.search(r"\d", n):
                end = j
                break
    return start, end, kids


def _is_band(text: str, company: str) -> bool:
    n = _norm(text)
    if not company or not n.startswith(company):
        return False
    rest = n[len(company):]
    return len(rest) <= 45 and (not rest or bool(re.search(r"\d|aujourd|present", rest)))


def structure_ok(document, cv) -> bool:
    """Chaque expérience a son bandeau (entreprise + période) dans l'ordre, suivi de sa première puce."""
    region = _find_region(document, {_norm(e.company) for e in cv.experiences})
    if region is None:
        return True                    # rien à vérifier ni à reconstruire
    start, _end, kids = region
    paras = [p for p in kids[start + 1:_end + 1 if _end < len(kids) else None] for p in
             ([p for p in p.iter(W_P) if not any(a.tag == _FALLBACK for a in p.iterancestors())])]
    texts = [_own_text(p) for p in paras]
    pos = -1
    marks = []
    for e in cv.experiences:
        company = _norm(e.company)
        idx = next((i for i in range(pos + 1, len(texts)) if _is_band(texts[i], company)), None)
        if idx is None:
            return False
        marks.append(idx)
        pos = idx
    marks.append(len(texts))
    for k, e in enumerate(cv.experiences):
        if e.highlights:
            seg = _norm(" ".join(texts[marks[k] + 1:marks[k + 1]]))
            if _norm(re.sub(r"\*\*", "", e.highlights[0]))[:25] not in seg:
                return False
    return True


# --------------------------------------------------------------------------- #
def _rpr(color=None, bold=False, size=None, caps=False):
    rpr = OxmlElement("w:rPr")
    f = OxmlElement("w:rFonts")
    f.set(qn("w:cs"), "Times New Roman")
    rpr.append(f)
    if bold:
        rpr.append(OxmlElement("w:b"))
        rpr.append(OxmlElement("w:bCs"))
    if caps:
        rpr.append(OxmlElement("w:caps"))
    if color:
        c = OxmlElement("w:color")
        c.set(qn("w:val"), color)
        rpr.append(c)
    if size:
        for tag in ("w:sz", "w:szCs"):
            s = OxmlElement(tag)
            s.set(qn("w:val"), str(size))
            rpr.append(s)
    return rpr


def _run(text, **kw):
    r = OxmlElement("w:r")
    r.append(_rpr(**kw))
    parts = text.split("\t")
    for i, part in enumerate(parts):
        if i:
            r.append(OxmlElement("w:tab"))
        t = OxmlElement("w:t")
        t.text = part
        t.set(_XML_SPACE, "preserve")
        r.append(t)
    return r


def _bold_runs(text, size, color=_TEXT, bold_color=_DARK):
    out = []
    for k, seg in enumerate(re.split(r"\*\*", text)):
        if seg:
            out.append(_run(seg, color=bold_color if k % 2 else color, bold=bool(k % 2), size=size))
    return out


def _para(runs, *, left=0, right=0, hanging=0, before=0, after=40, shade=False, keep=False, tab=None):
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    if keep:
        ppr.append(OxmlElement("w:keepNext"))
    if shade:
        bd = OxmlElement("w:pBdr")
        l_ = OxmlElement("w:left")
        for k, v in (("val", "single"), ("sz", "36"), ("space", "8"), ("color", _ORANGE)):
            l_.set(qn(f"w:{k}"), v)
        bd.append(l_)
        ppr.append(bd)
        shd = OxmlElement("w:shd")
        for k, v in (("val", "clear"), ("color", "auto"), ("fill", _GREY_FILL)):
            shd.set(qn(f"w:{k}"), v)
        ppr.append(shd)
    if tab:
        tabs = OxmlElement("w:tabs")
        t = OxmlElement("w:tab")
        t.set(qn("w:val"), "right")
        t.set(qn("w:pos"), str(tab))
        tabs.append(t)
        ppr.append(tabs)
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), str(before))
    sp.set(qn("w:after"), str(after))
    sp.set(qn("w:line"), "250")
    sp.set(qn("w:lineRule"), "auto")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), str(left))
    ind.set(qn("w:right"), str(right))
    if hanging:
        ind.set(qn("w:hanging"), str(hanging))
    ppr.append(ind)
    p.append(ppr)
    for r in runs:
        p.append(r)
    return p


def _is_big_picture(r) -> bool:
    """Seules les grandes images (logo, bannière) sont conservées ; les formes décoratives des bandeaux supprimés
    (barres orange, rectangles gris) sont retirées avec eux, sinon elles resteraient en barres isolées sur la page."""
    WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
    if r.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip") is None:
        return False
    ext = next(r.iter(WP + "extent"), None)
    try:
        return ext is not None and int(ext.get("cx")) >= 600000 and int(ext.get("cy")) >= 600000
    except (TypeError, ValueError):
        return False


def _is_band_graphic(el) -> bool:
    """Un dessin / une forme qui porte du texte d'expérience (bandeau flottant) : à supprimer avec la section."""
    return any((t.text or "").strip() for t in el.iter(W_T))


def reflow_experiences(document, cv, report=None) -> bool:
    from app.services.generator.cv.derived_figures import format_period_long  # noqa: PLC0415
    region = _find_region(document, {_norm(e.company) for e in cv.experiences})
    if region is None or not cv.experiences:
        return False
    start, end, kids = region
    old = kids[start + 1:end]
    if any(k.tag == qn("w:sectPr") for k in old):
        return False
    sect_paras = [k for k in old if k.tag == W_P and k.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None]
    carrier = sect_paras[0] if sect_paras else None      # sa section (marges, en-tête) est celle des pages d'expériences
    heading = kids[start]
    hind = heading.find(qn("w:pPr") + "/" + qn("w:ind"))
    L = int(hind.get(qn("w:left")) or 0) if hind is not None and (hind.get(qn("w:left")) or "-").lstrip("-").isdigit() else 0
    R = int(hind.get(qn("w:right")) or 0) if hind is not None and (hind.get(qn("w:right")) or "-").lstrip("-").isdigit() else 0
    sec = document.sections[0]
    try:
        text_w = (int(sec.page_width) - int(sec.left_margin) - int(sec.right_margin)) // 635
    except (TypeError, ValueError):
        text_w = 9000
    tab = max(text_w - R - 480, 3000)          # la période garde une marge intérieure à droite, comme dans le modèle
    band_l = L + 167 + 240                     # barre orange à la marge, texte du bandeau 0,17 po plus loin

    new = []
    for k, e in enumerate(cv.experiences):
        period = format_period_long(e.period.strip()) if e.period.strip() else ""
        runs = [_run(e.company.strip(), color=_BLUE, bold=True, size=24, caps=True)]
        if period:
            runs += [_run("\t"), _run(period, color=_ORANGE, bold=True, size=20)]
        new.append(_para(runs, left=band_l, right=R, before=200 if k else 480, after=0, shade=True, keep=True, tab=tab))
        if e.role.strip():
            new.append(_para([_run(e.role.strip(), color=_DARK, bold=True, size=20)], left=band_l, right=R,
                             after=60, shade=True, keep=True))
        if (e.project or "").strip():
            new.append(_para(_bold_runs(e.project.strip(), 19), left=L, right=R, after=40, keep=True))
        if (e.domain or "").strip():
            new.append(_para([_run("Domaine : ", color=_BLUE, bold=True, size=17),
                              _run(e.domain.strip(), color=_TEXT, size=17)], left=L, right=R, after=60, keep=True))
        for h in e.highlights:
            if h.strip():
                new.append(_para([_run("▪\t", color=_ORANGE, size=19)] + _bold_runs(h.strip(), 19),
                                 left=L + 200, right=R, hanging=200, after=20))
        if (e.environment or "").strip():
            new.append(_para([_run("Environnement : ", color=_BLUE, bold=True, size=17),
                              _run(e.environment.strip(), color=_TEXT, size=17)], left=L, right=R, before=60, after=20))

    # les formes sans texte d'expérience (logo, panneau latéral…) accrochées à un paragraphe supprimé sont conservées
    keep_runs = []
    for k in old:
        for r in k.iter(W_R):
            if any(c.tag in (qn("w:drawing"), qn("w:pict"), _MC + "AlternateContent") for c in r) \
                    and not _is_band_graphic(r) and _is_big_picture(r):
                keep_runs.append(r)
    for k in old:
        body = k.getparent()
        if body is not None and k is not carrier:
            body.remove(k)
    if carrier is not None:                  # saut de section conservé, vidé de son contenu, placé après les expériences
        for ch in list(carrier):
            if ch.tag != qn("w:pPr"):
                carrier.remove(ch)
        ppr = carrier.find(qn("w:pPr"))
        for tag in ("w:pStyle", "w:numPr", "w:pBdr", "w:shd", "w:ind", "w:keepNext"):
            for el in ppr.findall(qn(tag)):
                ppr.remove(el)
        for el in ppr.findall(qn("w:spacing")):
            ppr.remove(el)
        sp = OxmlElement("w:spacing")
        for k_, v_ in (("before", "0"), ("after", "0"), ("line", "20"), ("lineRule", "exact")):
            sp.set(qn("w:" + k_), v_)
        ppr.insert(0, sp)
        carrier.getparent().remove(carrier)
    # bandeaux flottants d'expérience accrochés AVANT le titre (paragraphe précédent) : supprimés aussi, sinon ils
    # resteraient en double au-dessus de la section reconstruite
    companies = [_norm(e.company) for e in cv.experiences if e.company.strip()]
    for r in list(document.element.body.iter(W_R)):
        if not any(c.tag in (qn("w:drawing"), qn("w:pict"), _MC + "AlternateContent") for c in r):
            continue
        txt = _norm(_own_text(r))
        if txt and any(txt.startswith(c) and len(txt) <= len(c) + 120 for c in companies):
            if r.getparent() is not None:
                r.getparent().remove(r)
    anchor = heading
    for p in new:
        anchor.addnext(p)
        anchor = p
    if carrier is not None:
        anchor.addnext(carrier)
    for r in keep_runs:
        if r.getparent() is not None:
            r.getparent().remove(r)
        heading.append(r)
    if report is not None:
        report.warnings.append(
            f"Section « Expériences » reconstruite de zéro dans le style I-Lead ({len(cv.experiences)} expérience(s)) : "
            "la structure du template ne permettait pas de les placer toutes.")
    return True


def ensure_experiences(document, cv, report=None) -> bool:
    try:
        if structure_ok(document, cv):
            return False
        return reflow_experiences(document, cv, report)
    except Exception:  # noqa: BLE001 - jamais bloquant
        return False
