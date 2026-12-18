"""gap_fix.py — supprime les grands vides avant un titre de section (ex. entre « EN CHIFFRES » et « PARCOURS »).

Les vides viennent de paragraphes vides ou de lignes de tableau vides laissés par le template quand le CV a moins
de contenu que l'exemple (cases de chiffres clés non remplies, interlignes de grande taille). Sont traités
uniquement les éléments situés ENTRE un contenu et un titre en majuscules :
  - lignes de tableau entièrement vides (sans texte, sans image, sans fusion verticale) ;
  - paragraphes vides sans ancre : réduits à un espaceur minimal (les sauts de colonne / de section, images et
    sauts de page sont conservés tels quels).
Ne lève jamais d'exception.
"""
from __future__ import annotations

import re
import unicodedata

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

W_P, W_TBL, W_TR, W_T = qn("w:p"), qn("w:tbl"), qn("w:tr"), qn("w:t")
_DRAWING_TAGS = (qn("w:drawing"), qn("w:pict"), qn("w:object"),
                 "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent")


def _text(el) -> str:
    return "".join(t.text or "" for t in el.iter(W_T)).strip()


def _has_special(el) -> bool:
    if el.find(".//" + qn("w:sectPr")) is not None or el.find(".//" + qn("w:br")) is not None:
        return True
    if el.find(".//" + qn("w:lastRenderedPageBreak")) is not None:
        return False
    if el.find(".//" + qn("w:pageBreakBefore")) is not None:
        return True
    return any(el.find(".//" + tag) is not None for tag in _DRAWING_TAGS)


def _is_heading(el) -> bool:
    if el.tag != W_P:
        return False
    text = _text(el)
    letters = re.sub(r"[^A-Za-zÀ-ÿ]", "", text)
    return 3 <= len(letters) and len(text) <= 45 and letters == letters.upper()


def _shrink(p) -> None:
    ppr = p.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p.insert(0, ppr)
    for tag in ("w:spacing",):
        for old in ppr.findall(qn(tag)):
            ppr.remove(old)
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:before"), "0")
    spacing.set(qn("w:after"), "0")
    spacing.set(qn("w:line"), "20")
    spacing.set(qn("w:lineRule"), "exact")
    # w:spacing doit précéder w:ind / w:jc / w:rPr dans pPr
    later = {qn("w:ind"), qn("w:contextualSpacing"), qn("w:mirrorIndents"), qn("w:jc"), qn("w:textDirection"),
             qn("w:textAlignment"), qn("w:outlineLvl"), qn("w:rPr"), qn("w:sectPr")}
    idx = next((i for i, ch in enumerate(ppr) if ch.tag in later), len(ppr))
    ppr.insert(idx, spacing)
    rpr = ppr.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        ppr.append(rpr)
    for tag in ("w:sz", "w:szCs"):
        for old in rpr.findall(qn(tag)):
            rpr.remove(old)
        el = OxmlElement(tag)
        el.set(qn("w:val"), "2")
        rpr.append(el)
    for r in p.findall(qn("w:r")):
        rp = r.find(qn("w:rPr"))
        if rp is not None:
            for tag in ("w:sz", "w:szCs"):
                for old in rp.findall(qn(tag)):
                    rp.remove(old)


def _drop_empty_rows(tbl) -> int:
    rows = tbl.findall(W_TR)
    removed = 0
    for tr in rows[1:]:
        if len(tbl.findall(W_TR)) <= 1:
            break
        if _text(tr) or _has_special(tr) or tr.find(".//" + qn("w:vMerge")) is not None:
            continue
        tbl.remove(tr)
        removed += 1
    return removed


def trim_gaps_before_headings(document, report=None) -> None:
    try:
        body = document.element.body
        children = list(body)
        changed = 0
        for k, el in enumerate(children):
            if not _is_heading(el):
                continue
            # Seuls les titres des sections du bas de page sont concernés : les vides avant PROFIL EXPRESS / SYNTHÈSE
            # réservent la place du bandeau bleu (forme flottante) et ne doivent surtout pas être réduits.
            name = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", _text(el).lower()).encode("ascii", "ignore").decode())
            if not name.startswith(("parcours", "experience", "competences", "certification", "projets", "references")) \
                    or name.startswith("competencescles"):
                continue
            j = k - 1
            blanks = []
            while j >= 0 and children[j].tag == W_P and not _text(children[j]) and not _has_special(children[j]):
                blanks.append(children[j])
                j -= 1
            # sauts de section / colonne intercalés : on ne regarde que le vide contigu au titre
            if j >= 0 and children[j].tag == W_TBL:
                changed += _drop_empty_rows(children[j])
            for p in blanks:
                _shrink(p)
                changed += 1
        if changed and report is not None:
            report.warnings.append("Mise en page : vides avant les titres de section réduits.")
    except Exception:  # noqa: BLE001 — correction cosmétique, jamais bloquante
        return


_DOMAIN_LINE = re.compile(r"^\s*(domaine|secteur)\s*:", re.IGNORECASE)
_ENV_LINE = re.compile(r"^\s*(environnement|environment|technologies?)\s*:", re.IGNORECASE)


def drop_orphan_experience_lines(document, report=None) -> int:
    """Retire les lignes « Domaine : … » orphelines laissées par l'exemple du template : une ligne Domaine qui
    suit directement une autre ligne Domaine ou une ligne Environnement (sans en-tête d'expérience ni puce entre
    les deux) n'appartient à aucune expérience. Elles créaient une page presque vide. Ne lève jamais d'exception."""
    removed = 0
    try:
        prev_kind = None
        for el in list(document.element.body):
            if el.tag != W_P:
                prev_kind = None
                continue
            text = _text(el)
            if not text:
                continue                           # les paragraphes vides ne coupent pas la suite
            kind = "domain" if _DOMAIN_LINE.match(text) else "env" if _ENV_LINE.match(text) else "other"
            if kind == "domain" and prev_kind in ("domain", "env") and not _has_special(el):
                el.getparent().remove(el)
                removed += 1
                continue
            prev_kind = kind
        if removed and report is not None:
            report.warnings.append(f"{removed} ligne(s) « Domaine » orpheline(s) de l'exemple du template retirée(s).")
    except Exception:  # noqa: BLE001
        return removed
    return removed


_TITLE_KINDS = {"NAME", "TITLE", "TITLE_YEARS", "YEARS"}
_CHAR_WIDTH = 0.6          # largeur moyenne d'un caractère gras, en fraction de la taille de police


def _para_lines(p) -> list[str]:
    lines, cur = [], ""
    for node in p.iter():
        if node.tag == W_T:
            cur += node.text or ""
        elif node.tag == qn("w:br"):
            lines.append(cur)
            cur = ""
    lines.append(cur)
    return lines


def _run_size(p) -> int | None:
    for el in list(p.iter(qn("w:r"))) + [p.find(qn("w:pPr"))]:
        if el is None:
            continue
        sz = el.find(qn("w:rPr") + "/" + qn("w:sz"))
        if sz is not None and sz.get(qn("w:val")):
            try:
                return int(sz.get(qn("w:val")))
            except ValueError:
                return None
    return None


def fit_title_paragraphs(document, elabel: dict, parse_label, report=None) -> int:
    """Le titre et la ligne d'années du bandeau d'en-tête sont posés dans une zone de hauteur fixe. Un intitulé plus
    long que celui de l'exemple passe à la ligne et le bandeau recouvre les titres de la colonne. Chaque ligne est
    ramenée à la largeur disponible : marge droite du paragraphe supprimée au besoin, puis police réduite.
    Seuls les paragraphes du corps (pas les zones de texte) sont traités. Ne lève jamais d'exception."""
    fixed = 0
    try:
        section = document.sections[0]
        page_w = int(section.page_width.twips) if hasattr(section.page_width, "twips") else int(section.page_width) // 635
        left_m = int(section.left_margin.twips) if hasattr(section.left_margin, "twips") else int(section.left_margin) // 635
        right_m = int(section.right_margin.twips) if hasattr(section.right_margin, "twips") else int(section.right_margin) // 635
        body = document.element.body
        for p, label in list(elabel.items()):
            parsed = parse_label(label or "")
            if not parsed or parsed[0] not in _TITLE_KINDS:
                continue
            from app.services.template.layout.experience_region import _textbox_width  # noqa: PLC0415
            box_w = _textbox_width(p)
            if box_w is None and p.getparent() is not body:
                continue
            longest = max((len(x) for x in _para_lines(p)), default=0)
            size = _run_size(p)
            if not longest or not size:
                continue
            ppr = p.find(qn("w:pPr"))
            ind = ppr.find(qn("w:ind")) if ppr is not None else None
            ind_left = int(ind.get(qn("w:left")) or 0) if ind is not None else 0
            ind_right = int(ind.get(qn("w:right")) or 0) if ind is not None else 0

            def needed_twips(sz):
                return longest * _CHAR_WIDTH * (sz / 2) * 20

            avail = (box_w if box_w else page_w - left_m - right_m) - ind_left - ind_right
            if needed_twips(size) <= avail:
                continue
            if ind is not None and ind_right:
                ind.set(qn("w:right"), "0")
                avail += ind_right
            if needed_twips(size) > avail:
                new_size = max(18, int(size * avail / needed_twips(size)))
                for el in list(p.iter(qn("w:rPr"))):
                    for tag in ("w:sz", "w:szCs"):
                        e = el.find(qn(tag))
                        if e is not None:
                            e.set(qn("w:val"), str(new_size))
            fixed += 1
        if fixed and report is not None:
            report.warnings.append("Bandeau d'en-tête : titre ajusté à la largeur disponible (évite le chevauchement).")
    except Exception:  # noqa: BLE001
        return fixed
    return fixed


def tighten_title_band(document, elabel: dict, parse_label, report=None) -> bool:
    """Le bandeau bleu grandit avec son contenu alors que les colonnes en dessous sont à position fixe : avec nom + titre
    + ligne d'années (3 lignes), il recouvre « PROFIL EXPRESS » / « SYNTHÈSE ». Les espacements de ces lignes sont
    supprimés, leur police est réduite de 10 % et le paragraphe vide qui suit est écrasé. Ne lève jamais d'exception."""
    try:
        body = document.element.body
        paras = []
        for p, label in elabel.items():
            parsed = parse_label(label or "")
            if parsed and parsed[0] in _TITLE_KINDS and p.getparent() is not None \
                    and "".join(t.text or "" for t in p.iter(qn("w:t"))).strip():
                from app.services.template.layout.experience_region import _textbox_width  # noqa: PLC0415
                if _textbox_width(p) is None:
                    paras.append(p)
        kinds = {parse_label(elabel[p])[0] for p in paras}
        if len(paras) < 3 or not ({"NAME"} & kinds):
            return False
        for p in paras:
            ppr = p.find(qn("w:pPr"))
            if ppr is not None:
                sp = ppr.find(qn("w:spacing"))
                if sp is not None:
                    sp.set(qn("w:before"), "0")
                    sp.set(qn("w:after"), "0")
            for rpr in p.iter(qn("w:rPr")):
                for tag in ("w:sz", "w:szCs"):
                    e = rpr.find(qn(tag))
                    if e is not None and (e.get(qn("w:val")) or "").isdigit():
                        e.set(qn("w:val"), str(max(18, int(int(e.get(qn("w:val"))) * 0.9))))
        last = max(paras, key=lambda q: list(body.iter(qn("w:p"))).index(q))
        nxt = last.getnext()
        if nxt is not None and nxt.tag == qn("w:p") and not "".join(t.text or "" for t in nxt.iter(qn("w:t"))).strip() \
                and next(nxt.iter(qn("w:drawing")), None) is None and next(nxt.iter(qn("w:pict")), None) is None:
            ppr = nxt.find(qn("w:pPr"))
            if ppr is None:
                ppr = OxmlElement("w:pPr")
                nxt.insert(0, ppr)
            for old in ppr.findall(qn("w:spacing")):
                ppr.remove(old)
            sp = OxmlElement("w:spacing")
            for k, v in (("before", "0"), ("after", "0"), ("line", "40"), ("lineRule", "exact")):
                sp.set(qn(f"w:{k}"), v)
            ppr.append(sp)
        if report is not None:
            report.warnings.append("Bandeau d'en-tête resserré (évite le chevauchement avec PROFIL EXPRESS / SYNTHÈSE).")
        return True
    except Exception:  # noqa: BLE001
        return False


def space_after_icon_headings(document, report=None) -> int:
    """Un titre de section qui porte une icône ancrée plus haute que sa ligne (ex. « COMPÉTENCES ») laisse l'icône
    déborder sur le tableau qui le suit : l'espacement après le titre est augmenté."""
    done = 0
    try:
        WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
        for p in list(document.element.body.iter(W_P)):
            if p.getparent() is not document.element.body:
                continue
            nxt = p.getnext()
            if nxt is None or nxt.tag != W_TBL:
                continue
            text = "".join(t.text or "" for t in p.iter(W_T)).strip()
            if not text or not text.isupper():
                continue
            bottom = 0
            for anc in p.iter(WP + "anchor"):
                pv = anc.find(WP + "positionV")
                ext = anc.find(WP + "extent")
                if ext is None or not (ext.get("cy") or "").isdigit():
                    continue
                off = pv.find(WP + "posOffset") if pv is not None else None
                rel = pv.get("relativeFrom") if pv is not None else "paragraph"
                if rel not in ("paragraph", "line"):
                    continue
                o = int(off.text) if off is not None and (off.text or "").lstrip("-").isdigit() else 0
                bottom = max(bottom, (o + int(ext.get("cy"))) // 635)
            if bottom <= 480:
                continue
            ppr = p.find(qn("w:pPr"))
            if ppr is None:
                ppr = OxmlElement("w:pPr")
                p.insert(0, ppr)
            sp = ppr.find(qn("w:spacing"))
            if sp is None:
                sp = OxmlElement("w:spacing")
                later = {qn("w:ind"), qn("w:jc"), qn("w:rPr"), qn("w:sectPr"), qn("w:outlineLvl"), qn("w:contextualSpacing")}
                idx = next((i for i, ch in enumerate(ppr) if ch.tag in later), len(ppr))
                ppr.insert(idx, sp)
            cur = int(sp.get(qn("w:after")) or 0)
            want = min(bottom - 380, 900)
            if want > cur:
                sp.set(qn("w:after"), str(want))
                done += 1
        if done and report is not None:
            report.warnings.append("Espace ajouté sous un titre de section dont l'icône recouvrait le tableau.")
    except Exception:  # noqa: BLE001
        return done
    return done
