"""Reconstruction de la section « EXPÉRIENCES PROFESSIONNELLES » à partir de blocs-types du template.

Un template d'exemple est étiqueté (LLM, mis en cache) paragraphe par paragraphe : EXP_COMPANY:2, EXP_BULLET:2.4…
Quand l'exemple est irrégulier (une expérience sans « Domaine », deux « Environnement » consécutifs, un en-tête
non reconnu), les indices sont faux : les en-têtes se décalent par rapport à leur contenu et des puces se
retrouvent sous la mauvaise entreprise.

Ici, les INDICES sont ignorés. Seuls comptent la nature de chaque paragraphe (en-tête, intitulé, contexte, domaine,
puce, environnement) et sa mise en forme, reconnues sur des signaux fiables du template :
  « Environnement : … » → environnement ; « Domaine : … » → domaine ; paragraphe à puces → puce ;
  deux paragraphes ombrés consécutifs → entreprise puis intitulé du poste.
Le bloc-type le plus complet du template sert de modèle ; la section est régénérée pour chaque expérience du CV,
sans jamais dépendre du nombre d'expériences de l'exemple. Si la section n'est pas reconstructible sans risque
(paragraphes dans des tableaux différents, tableau au milieu…), on ne touche à rien.
"""
from __future__ import annotations

import copy
import re

from docx.oxml.ns import qn

W_P, W_T, W_TBL, W_TC = qn("w:p"), qn("w:t"), qn("w:tbl"), qn("w:tc")

DETAIL_KINDS = ("EXP_COMPANY", "EXP_ROLE", "EXP_PROJECT", "EXP_LOCATION", "EXP_DOMAIN", "EXP_BULLET", "EXP_ENV")
RANK = {"TABLE_HEADER": 0, "EXP_COMPANY": 0, "EXP_ROLE": 1, "EXP_PROJECT": 2, "EXP_LOCATION": 2, "EXP_DOMAIN": 3, "EXP_BULLET": 4,
        "EXP_ENV": 5}
ENV_RE = re.compile(r"^\s*(environnement|environment|technologies?|outils|stack)\b", re.IGNORECASE)
DOMAIN_RE = re.compile(r"^\s*(domaine|secteur)\b", re.IGNORECASE)
BULLET_CHARS = "•▪■●·-–—*"


def _text(p) -> str:
    return "".join(t.text or "" for t in p.iter(W_T)).strip()


def _is_shaded(p) -> bool:
    shd = p.find(qn("w:pPr") + "/" + qn("w:shd"))
    if shd is None:
        return False
    fill = (shd.get(qn("w:fill")) or "").lower()
    return fill not in ("", "auto", "ffffff") and shd.get(qn("w:val")) not in ("nil",)


def _is_list(p) -> bool:
    if p.find(qn("w:pPr") + "/" + qn("w:numPr")) is not None:
        return True
    text = _text(p)
    return bool(text) and text[0] in BULLET_CHARS and len(text) > 1 and text[1] == " "


def _rule_kind(p) -> str | None:
    text = _own_text(p) if p.find(".//" + qn("w:txbxContent")) is not None else _text(p)
    if not text:
        return None
    if ENV_RE.match(text):
        return "EXP_ENV"
    if DOMAIN_RE.match(text):
        return "EXP_DOMAIN"
    if _is_list(p):
        return "EXP_BULLET"
    return None


_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_PERIOD_LIKE = re.compile(r"(?:19|20)\d{2}|pr[ée]sent|aujourd|en cours|current", re.IGNORECASE)


def _in_fallback(p) -> bool:
    return any(a.tag == _MC_FALLBACK for a in p.iterancestors())


def _own_text(p) -> str:
    """Texte propre du paragraphe : sans celui des zones de texte qu'il porte (paragraphes imbriqués)."""
    out = []
    for t in p.iter(W_T):
        if any(a.tag == qn("w:txbxContent") for a in t.iterancestors() if a is not p and p in a.iterancestors()):
            continue
        if any(a.tag == _MC_FALLBACK for a in t.iterancestors()):
            continue
        out.append(t.text or "")
    return "".join(out).strip()


def _unit_paragraphs(el) -> list:
    paras = [el] if el.tag == W_P else []
    paras += [p for p in el.iter(W_P) if p is not el]
    return [p for p in paras if not _in_fallback(p) and _own_text(p)]


class _Unit:
    """Élément du corps (paragraphe ou tableau) de la section, avec les paragraphes de texte qu'il contient
    (zones de texte comprises, copies mc:Fallback exclues).
    Un paragraphe qui a son propre texte ET porte une zone de texte flottante (le bandeau de l'expérience ancré dans
    « Domaine : … » ou dans une puce) est un « porteur » : `paras` = [le paragraphe], `inner` = paragraphes du bandeau."""

    def __init__(self, el):
        self.el = el
        everything = _unit_paragraphs(el)
        self.inner: list = []
        self.inner_kinds: list[str] = []
        if el.tag == W_P and everything and everything[0] is el and len(everything) > 1:
            self.paras = [el]
            self.inner = everything[1:]
        else:
            self.paras = everything
        self.kind: str | None = None
        self.kinds: list[str] = []        # en-tête composite : nature de chaque paragraphe de texte


def _unit_shaded(u: _Unit) -> bool:
    if u.el.tag == W_P:
        return _is_shaded(u.el)
    tc_shd = u.el.find(".//" + qn("w:tcPr") + "/" + qn("w:shd"))
    fill = ((tc_shd.get(qn("w:fill")) if tc_shd is not None else "") or "").lower()
    return fill not in ("", "auto", "ffffff") or any(_is_shaded(p) for p in u.paras)


_HEADER_KINDS = ("EXP_COMPANY", "EXP_ROLE", "EXP_PERIOD", "EXP_PROJECT")


def _composite_kinds(u: _Unit, existing: dict, parse) -> list[str] | None:
    """Nature de chaque paragraphe d'un bandeau composite. Les étiquettes du template sont ignorées (elles sont
    souvent fausses) : une date → période ; sinon, dans l'ordre du document, entreprise puis poste puis projet."""
    order = ["EXP_COMPANY", "EXP_ROLE", "EXP_PROJECT"]
    kinds: list[str] = []
    for p in u.paras:
        text = _own_text(p)
        if "EXP_PERIOD" not in kinds and _PERIOD_LIKE.search(text) and len(text) <= 45:
            kinds.append("EXP_PERIOD")
        elif order:
            kinds.append(order.pop(0))
        else:
            return None
    return kinds


def _looks_like_heading(p) -> bool:
    text = _own_text(p)
    letters = re.sub(r"[^A-Za-zÀ-ÿ]", "", text)
    return len(letters) >= 3 and len(text) <= 45 and letters == letters.upper()


def _classify(region: list, existing: dict, parse) -> list[_Unit] | None:
    """Une nature par élément de la section ; None si la section n'est pas reconstructible sans risque."""
    units = [_Unit(el) for el in region]
    for u in units:
        if u.el.tag == W_TBL and u.el.find(".//" + W_TBL + "/..") is not None and u.el.find(".//" + W_TBL) is not None:
            return None
        if u.inner:                              # porteur de bandeau flottant
            if len(u.inner) > 4 or any(_rule_kind(p) for p in u.inner):
                return None
            holder = _Unit(u.el)
            holder.paras, holder.inner = list(u.inner), []
            inner_kinds = _composite_kinds(holder, existing, parse)
            if inner_kinds is None:
                return None
            u.inner_kinds = inner_kinds
            continue
        if len(u.paras) >= 2 or (u.el.tag == W_TBL and u.paras):
            if len(u.paras) > 4 or any(_rule_kind(p) for p in u.paras):
                return None                      # tableau / bloc qui contient puces, domaine ou environnement
            kinds = _composite_kinds(u, existing, parse)
            if kinds is None:
                return None
            u.kinds = kinds
    any_shaded = any(_unit_shaded(u) and u.paras and (u.el.tag == W_TBL or _rule_kind(u.el) is None) for u in units)
    prev_header = None
    for u in units:
        if not u.paras:
            u.kind = None
            continue
        if u.kinds and len(u.paras) >= 2:
            u.kind = "TABLE_HEADER"
            prev_header = "EXP_COMPANY" if "EXP_ROLE" not in u.kinds else None   # le poste suit dans son propre bandeau
            continue
        p = u.paras[0]
        kind = _rule_kind(p) if u.el.tag == W_P else None
        if kind is None:
            llm = parse(existing.get(p, ""))
            llm_kind = llm[0] if llm else ""
            if any_shaded and _unit_shaded(u):
                kind = "EXP_ROLE" if prev_header == "EXP_COMPANY" else "EXP_COMPANY"
            elif llm_kind in DETAIL_KINDS:
                kind = llm_kind
            elif llm_kind == "BLANK":
                kind = "DROP"                    # reste de l'exemple sans équivalent : supprimé
            elif _looks_like_heading(p):
                return None                      # titre de section au milieu : on ne touche à rien
            else:
                kind = "EXP_PROJECT"             # phrase de contexte non reconnue par le template
        prev_header = kind if (any_shaded and _unit_shaded(u) and kind in ("EXP_COMPANY", "EXP_ROLE")) else None
        u.kind = kind
    return units


def _segment(units: list[_Unit]) -> list[list[_Unit]]:
    """Découpe en blocs d'expérience : un nouveau bloc commence à chaque en-tête, ou quand l'ordre des natures
    revient en arrière (hors puces consécutives)."""
    blocks: list[list[_Unit]] = []
    cur: list[_Unit] = []
    last_rank = -1
    for u in units:
        if u.kind == "DROP":
            continue
        if u.kind is None:
            if cur:
                cur.append(u)
            continue
        r = RANK[u.kind]
        starts = u.kind in ("EXP_COMPANY", "TABLE_HEADER") or (
            cur and (r < last_rank or (r == last_rank and u.kind != "EXP_BULLET")))
        if starts and cur:
            blocks.append(cur)
            cur = []
        cur.append(u)
        last_rank = r
    if cur:
        blocks.append(cur)
    return blocks


def _labels_for(u: _Unit, k: int, j: int | None = None) -> dict:
    """Étiquettes des paragraphes de texte d'un élément pour l'expérience k (puce j)."""
    if u.kind == "TABLE_HEADER":
        return {p: f"{kind}:{k}" for p, kind in zip(u.paras, u.kinds)}
    out = {}
    if u.kind == "EXP_BULLET":
        out[u.paras[0]] = f"EXP_BULLET:{k}.{j}"
    else:
        out[u.paras[0]] = f"{u.kind}:{k}"
    for p, kind in zip(u.inner, u.inner_kinds):
        out[p] = f"{kind}:{k}"
    return out


def _expected_labels(blocks: list[list[_Unit]]) -> dict:
    exp: dict = {}
    for k, block in enumerate(blocks):
        j = 0
        for u in block:
            if u.kind is None:
                continue
            exp.update(_labels_for(u, k, j))
            if u.kind == "EXP_BULLET":
                j += 1
    return exp


def _top_unit(el, body):
    while el is not None and el.getparent() is not body:
        el = el.getparent()
    return el


def rebuild_experience_region(document, elabel: dict, cv, report, parse_label, ordered_labeled,
                              sanitize_clone, max_drawing_id) -> bool:
    """Régénère la section d'expériences détaillées si les étiquettes du template sont incohérentes.
    Les en-têtes peuvent être des paragraphes ou des tableaux (bandeaux). Retourne True si reconstruite."""
    if not getattr(cv, "experiences", None):
        return False
    body = document.element.body
    entries = []
    for p in ordered_labeled(document, elabel):
        parsed = parse_label(elabel[p])
        if parsed and parsed[0] in DETAIL_KINDS and parsed[1] is not None:
            entries.append(p)
    if len(entries) < 2:
        return False
    try:
        from app.config.paths import cache_dir  # noqa: PLC0415
        dump_region_structure(document, elabel, parse_label, cache_dir() / "experience_region_debug.txt")
    except Exception:  # noqa: BLE001
        pass
    tops = [_top_unit(p, body) for p in entries]
    if any(t is None for t in tops):
        return _bail(report, "paragraphes hors du corps du document")
    children = list(body)
    idx = [children.index(t) for t in tops]
    lo, hi = min(idx), max(idx)
    region = children[lo:hi + 1]
    ignorable = {qn("w:bookmarkStart"), qn("w:bookmarkEnd"), qn("w:proofErr"), qn("w:permStart"), qn("w:permEnd")}
    odd = [el.tag.split("}")[1] for el in region if el.tag not in (W_P, W_TBL) and el.tag not in ignorable]
    if odd:
        return _bail(report, f"élément « {odd[0]} » au milieu de la section")
    region = [el for el in region if el.tag in (W_P, W_TBL)]
    if any(el.find(".//" + qn("w:sectPr")) is not None for el in region):
        return _bail(report, "saut de section au milieu de la section")

    units = _classify(region, elabel, parse_label)
    if units is None:
        return _bail(report, "structure des bandeaux ou titre intermédiaire non reconnu")
    blocks = _segment(units)
    if not blocks:
        return _bail(report, "aucun bloc d'expérience détecté")
    expected = _expected_labels(blocks)
    dropped = [u for u in units if u.kind == "DROP"]
    if not dropped and all(_same(elabel.get(p), lab) for p, lab in expected.items()):
        return False        # étiquettes déjà cohérentes : le clonage habituel s'en charge

    def kinds_of(b):
        return {u.kind for u in b if u.kind}
    template_block = max(blocks, key=lambda b: (len(kinds_of(b)), -blocks.index(b)))
    protos: dict[str, _Unit] = {}
    carrier: _Unit | None = None
    for block in [template_block] + blocks:
        for u in block:
            if not u.kind:
                continue
            if u.inner:
                carrier = carrier or u
            elif u.kind not in protos:
                protos[u.kind] = u
    header_kind = "TABLE_HEADER" if "TABLE_HEADER" in protos else "EXP_COMPANY"
    if header_kind not in protos and carrier is None:
        return _bail(report, "aucun en-tête d'expérience détecté")
    separators: list[_Unit] = []
    if len(blocks) >= 2:
        for u in reversed(blocks[0]):
            if u.kind is not None:
                break
            separators.insert(0, u)

    next_id = [max_drawing_id(document) + 1]
    new_elements: list = []
    new_labels: dict = {}
    anchor_tags = (qn("w:drawing"), qn("w:pict"), qn("w:object"),
                   "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent")

    def emit(kind: str, k: int, j: int | None = None, use_carrier: bool = False):
        if use_carrier and carrier is not None:
            proto = carrier
        elif kind in protos:
            proto = protos[kind]
        else:
            proto = carrier                      # aucun paragraphe simple de cette nature : copie sans bandeau
        clone = copy.deepcopy(proto.el)
        sanitize_clone(clone, next_id)
        keep_band = use_carrier and proto is carrier
        if proto is carrier and not keep_band:
            for r in list(clone.findall(qn("w:r"))):
                if any(r.find(".//" + t) is not None for t in anchor_tags):
                    clone.remove(r)
        clone_unit = _Unit(clone)
        clone_unit.kind = kind
        clone_unit.kinds = list(proto.kinds)
        if keep_band:
            clone_unit.inner_kinds = list(carrier.inner_kinds)
        new_elements.append(clone)
        labels = _labels_for(clone_unit, k, j)
        new_labels.update(labels)
        if period_missing and kind in ("EXP_COMPANY", "TABLE_HEADER"):
            company_p = next((q for q, lab in labels.items() if lab.startswith("EXP_COMPANY")), None)
            if company_p is not None:
                _add_period_slot(company_p, document)

    ck = carrier.kind if carrier is not None else None
    n = len(cv.experiences)

    def _header_text_has_tab(u: _Unit | None) -> bool:
        return u is not None and any("\t" in "".join(t.text or "" for t in q.iter(W_T)) for q in u.paras[:1])

    period_missing = False
    if "TABLE_HEADER" in protos:
        period_missing = "EXP_PERIOD" not in protos["TABLE_HEADER"].kinds
    elif "EXP_COMPANY" in protos:
        period_missing = not _header_text_has_tab(protos["EXP_COMPANY"]) and not any(
            "EXP_PERIOD" in u.inner_kinds or u.kind == "EXP_PERIOD" for b in blocks for u in b)
    elif carrier is not None and ck == "EXP_COMPANY":
        period_missing = "EXP_PERIOD" not in carrier.inner_kinds and not _header_text_has_tab(carrier)
    for k, exp in enumerate(cv.experiences):
        slots: list[tuple[str, int | None]] = []
        if header_kind in protos or ck == header_kind:
            slots.append((header_kind, None))
        composite_has_role = header_kind == "TABLE_HEADER" and header_kind in protos and \
            "EXP_ROLE" in protos[header_kind].kinds
        if not composite_has_role and ("EXP_ROLE" in protos or ck == "EXP_ROLE") and exp.role.strip():
            slots.append(("EXP_ROLE", None))
        for kind, value in (("EXP_PROJECT", exp.project), ("EXP_LOCATION", exp.location), ("EXP_DOMAIN", exp.domain)):
            if (kind in protos or kind == ck) and value.strip():
                slots.append((kind, None))
        if "EXP_BULLET" in protos or ck == "EXP_BULLET":
            slots += [("EXP_BULLET", j) for j in range(len(exp.highlights))]
        if ("EXP_ENV" in protos or ck == "EXP_ENV") and exp.environment.strip():
            slots.append(("EXP_ENV", None))
        if ck is not None and not any(kind == ck for kind, _ in slots):
            pos = next((i for i, (kind, _) in enumerate(slots) if RANK[kind] > RANK[ck]), len(slots))
            slots.insert(pos, (ck, 0 if ck == "EXP_BULLET" else None))      # le bandeau voyage avec ce paragraphe
        used_carrier = False
        for kind, j in slots:
            if ck is not None and kind == ck and not used_carrier:
                emit(kind, k, j, use_carrier=True)
                used_carrier = True
            else:
                emit(kind, k, j)
        if k < n - 1:
            for sep in separators:
                clone = copy.deepcopy(sep.el)
                sanitize_clone(clone, next_id)
                new_elements.append(clone)

    first = region[0]
    for el in new_elements:
        first.addprevious(el)
    for el in region:
        for q in ([el] if el.tag == W_P else list(el.iter(W_P))):
            elabel.pop(q, None)
        body.remove(el)
    elabel.update(new_labels)
    report.warnings.append(
        f"Section « Expériences » reconstruite à partir du bloc-type du template ({n} expérience(s)) : "
        "les étiquettes de l'exemple étaient irrégulières.")
    report.expanded["experiences_rebuilt"] = n
    return True


def _textbox_width(p) -> int | None:
    """Largeur utile (en twips) de la zone de texte flottante qui contient le paragraphe, sinon None : un taquet
    placé au-delà ferait sortir la période du bandeau (texte coupé)."""
    A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
    box = next((a for a in p.iterancestors() if a.tag == qn("w:txbxContent")), None)
    if box is None:
        return None
    cx = None
    found = None
    shape = box.getparent()
    while shape is not None and cx is None:
        ext = shape.find(f"{{*}}spPr/{A}xfrm/{A}ext")
        if ext is not None and (ext.get("cx") or "").isdigit():
            cx = int(ext.get("cx"))
            found = shape
        elif shape.tag.endswith("}drawing") or shape.tag == qn("w:drawing"):
            e = shape.find(f".//{WP}extent")
            if e is not None and (e.get("cx") or "").isdigit():
                cx = int(e.get("cx"))
        shape = shape.getparent()
    ins = 0
    if cx is not None:
        body = next((x for x in (found if found is not None else box.getparent()).iter() if x.tag.endswith("}bodyPr")), None)
        l_ = int(body.get("lIns", 91440)) if body is not None else 91440
        r_ = int(body.get("rIns", 91440)) if body is not None else 91440
        ins = l_ + r_
        return max(int((cx - ins) / 635) - 60, 1500)
    for a in box.iterancestors():
        st = a.get("style") or ""
        m = re.search(r"(?<![-\w])width:\s*([\d.]+)pt", st)
        if m:
            return max(int(float(m.group(1)) * 20) - 280, 1500)
    return None


def _add_period_slot(p, document) -> None:
    """Le bandeau n'a pas de place pour la période : une tabulation de fin de ligne est ajoutée après l'entreprise
    (avec un taquet à droite) ; le texte de la période y est écrit au remplissage, en orange comme dans le modèle."""
    texts = [t for t in p.iter(W_T) if not any(a.tag == _MC_FALLBACK for a in t.iterancestors())]
    if not texts or "\t" in "".join(t.text or "" for t in texts):
        return
    texts[-1].text = (texts[-1].text or "") + "\t–"      # le « – » évite que la tabulation finale soit supprimée
    texts[-1].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    ppr = p.find(qn("w:pPr"))
    if ppr is None:
        from docx.oxml import OxmlElement  # noqa: PLC0415
        ppr = OxmlElement("w:pPr")
        p.insert(0, ppr)
    box_w = _textbox_width(p)
    if ppr.find(qn("w:tabs")) is not None and any(
            t.get(qn("w:val")) == "right" for t in ppr.find(qn("w:tabs")).findall(qn("w:tab"))):
        if box_w:
            for t in ppr.find(qn("w:tabs")).findall(qn("w:tab")):
                if t.get(qn("w:val")) == "right" and int(t.get(qn("w:pos")) or 0) > box_w:
                    t.set(qn("w:pos"), str(box_w))
        return
    try:
        sec = document.sections[0]
        page_w = int(sec.page_width) // 635
        avail = page_w - int(sec.left_margin) // 635 - int(sec.right_margin) // 635
        ind = ppr.find(qn("w:ind"))
        if ind is not None:
            avail -= int(ind.get(qn("w:left")) or 0) + int(ind.get(qn("w:right")) or 0)
        tc = next((a for a in p.iterancestors() if a.tag == W_TC), None)
        if tc is not None:
            w = tc.find(qn("w:tcPr") + "/" + qn("w:tcW"))
            if w is not None and (w.get(qn("w:w")) or "").isdigit():
                avail = int(w.get(qn("w:w"))) - 216
        if box_w:
            avail = box_w
        from docx.oxml import OxmlElement  # noqa: PLC0415
        tabs = ppr.find(qn("w:tabs"))
        if tabs is None:
            tabs = OxmlElement("w:tabs")
            later = {qn("w:suppressAutoHyphens"), qn("w:kinsoku"), qn("w:wordWrap"), qn("w:overflowPunct"),
                     qn("w:topLinePunct"), qn("w:autoSpaceDE"), qn("w:autoSpaceDN"), qn("w:bidi"),
                     qn("w:adjustRightInd"), qn("w:snapToGrid"), qn("w:spacing"), qn("w:ind"),
                     qn("w:contextualSpacing"), qn("w:mirrorIndents"), qn("w:suppressOverlap"), qn("w:jc"),
                     qn("w:textDirection"), qn("w:textAlignment"), qn("w:textboxTightWrap"), qn("w:outlineLvl"),
                     qn("w:divId"), qn("w:cnfStyle"), qn("w:rPr"), qn("w:sectPr"), qn("w:pPrChange")}
            idx = next((i for i, ch in enumerate(ppr) if ch.tag in later), len(ppr))
            ppr.insert(idx, tabs)
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), "right")
        tab.set(qn("w:pos"), str(max(avail, 2000)))
        tabs.append(tab)
    except Exception:  # noqa: BLE001
        return


def _bail(report, reason: str) -> bool:
    """Reconstruction non appliquée : la raison est notée dans le rapport pour pouvoir diagnostiquer le template."""
    try:
        report.warnings.append(f"Section Expériences : reconstruction non appliquée ({reason}). Structure détaillée : .cache/experience_region_debug.txt")
    except Exception:  # noqa: BLE001
        pass
    return False


def _same(a, b) -> bool:
    return re.sub(r"\s+", "", a or "").upper() == b.upper()


def dump_region_structure(document, elabel: dict, parse_label, path) -> None:
    """Écrit un résumé lisible de la structure de la section d'expériences (balises, zones de texte, tableaux,
    ombrages, étiquettes, début de chaque texte) pour diagnostiquer un template. Ne lève jamais d'exception."""
    try:
        from pathlib import Path  # noqa: PLC0415
        body = document.element.body
        children = list(body)
        labeled = [p for p in elabel
                   if (parse_label(elabel[p]) or ("", None))[0] in set(DETAIL_KINDS) | {"EXP_HEADER", "EXP_PERIOD"}]
        tops = [t for t in (_top_unit(p, body) for p in labeled) if t is not None]
        if tops:
            idx = [children.index(t) for t in tops]
            lo, hi = max(0, min(idx) - 2), min(len(children), max(idx) + 3)
        else:
            lo, hi = 0, len(children)
        lines = ["# Structure de la section Expériences (exemple du template)",
                 f"# éléments du corps affichés : {lo}..{hi - 1} sur {len(children)}"]
        for i in range(lo, hi):
            el = children[i]
            tag = el.tag.split("}")[1]
            flags = []
            for name, xp in (("sectPr", "w:sectPr"), ("txbx", "w:txbxContent"), ("drawing", "w:drawing"),
                             ("pict", "w:pict"), ("numPr", "w:numPr"), ("framePr", "w:framePr"),
                             ("tbl", "w:tbl"), ("sdt", "w:sdt")):
                if el.find(".//" + qn(xp)) is not None:
                    flags.append(name)
            lines.append(f"[{i}] <{tag}> {' '.join(flags)}")
            for p in _unit_paragraphs(el)[:8]:
                label = elabel.get(p, "-")
                where = "txbx" if any(a.tag == qn("w:txbxContent") for a in p.iterancestors()) else \
                        "cell" if any(a.tag == W_TC for a in p.iterancestors()) else "body"
                lines.append(f"     {where:5} {'shaded' if _is_shaded(p) else '      '} {label:16} {_own_text(p)[:50]!r}")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:  # noqa: BLE001
        return
