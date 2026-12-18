"""Corrections de fin de remplissage : en-tête identique sur toutes les pages, période présente sur chaque bandeau."""
from __future__ import annotations

import copy
import re
import unicodedata

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

W_P, W_T, W_R, W_TC = qn("w:p"), qn("w:t"), qn("w:r"), qn("w:tc")
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PERIOD_COLOR = "F89633"


def _graphics(el) -> int:
    return sum(1 for _ in el.iter(qn("w:drawing"))) + sum(1 for _ in el.iter(qn("w:pict")))


def _richness(el) -> int:
    """Surface cumulée des dessins (le logo et le bandeau pèsent plus qu'une icône) ; à défaut, leur nombre."""
    area = 0
    for e in el.iter():
        tag = e.tag if isinstance(e.tag, str) else ""
        if tag.endswith("}extent"):
            try:
                area += int(e.get("cx")) * int(e.get("cy"))
            except (TypeError, ValueError):
                pass
    return area or _graphics(el)


def _copy_header(src, dst) -> None:
    dst.is_linked_to_previous = False
    src_part, dst_part = src.part, dst.part
    new_root = copy.deepcopy(src._element)
    mapping = {}
    for el in new_root.iter():
        for attr, rid in list(el.attrib.items()):
            if not attr.startswith(_R_NS) or rid not in src_part.rels:
                continue
            if rid not in mapping:
                rel = src_part.rels[rid]
                if rel.is_external:
                    mapping[rid] = dst_part.relate_to(rel.target_ref, rel.reltype, is_external=True)
                else:
                    mapping[rid] = dst_part.relate_to(rel.target_part, rel.reltype)
            el.set(attr, mapping[rid])
    root = dst._element
    for child in list(root):
        root.remove(child)
    for child in list(new_root):
        root.append(child)


def unify_page_headers(document, report=None) -> int:
    """Le logo / bandeau d'en-tête doit figurer sur TOUTES les pages. Certains templates ont un en-tête riche en
    page 1 seulement (« 1re page différente », pages paires, ou sections suivantes avec un en-tête vide) : le plus
    riche de tous les en-têtes du document est reproduit dans chaque section et les modes « 1re page différente » /
    « pages paires et impaires différentes » sont désactivés."""
    try:
        even_odd = bool(document.settings.odd_and_even_pages_header_footer)
    except Exception:  # noqa: BLE001
        even_odd = False
    candidates = []
    for sec in document.sections:
        for flag, hf in ((True, sec.header), (bool(sec.different_first_page_header_footer), sec.first_page_header),
                         (even_odd, sec.even_page_header)):
            try:
                if flag and not hf.is_linked_to_previous:
                    candidates.append(hf)
            except Exception:  # noqa: BLE001
                continue
    if not candidates:
        return 0
    best = max(candidates, key=lambda h: _richness(h._element))
    if _richness(best._element) == 0:
        return 0
    done = 0
    # hauteur du bandeau d'en-tête (formes ancrées à la page) : les sections suivantes doivent commencer dessous,
    # sinon le filet de l'en-tête traverse le titre (ex. « COMPÉTENCES » dont la marge haute était plus courte)
    banner_twips = 0
    for anc in best._element.iter(_WP + "anchor"):
        pv, ext = anc.find(_WP + "positionV"), anc.find(_WP + "extent")
        off = pv.find(_WP + "posOffset") if pv is not None else None
        try:
            if pv is not None and pv.get("relativeFrom") == "page":
                banner_twips = max(banner_twips, (int(off.text) + int(ext.get("cy"))) // 635)
        except (AttributeError, TypeError, ValueError):
            continue
    for k_sec, sec in enumerate(document.sections):
        try:
            if k_sec >= 1 and banner_twips and not sec.header.is_linked_to_previous or (k_sec >= 1 and banner_twips):
                from docx.shared import Twips  # noqa: PLC0415
                if sec.top_margin is not None and int(sec.top_margin) // 635 < banner_twips:
                    sec.top_margin = Twips(banner_twips)
        except Exception:  # noqa: BLE001
            pass
        try:
            changed = bool(sec.different_first_page_header_footer)
            if not sec.header.is_linked_to_previous and sec.header is not best \
                    and sec.header._element is not best._element \
                    and _richness(sec.header._element) < _richness(best._element):
                _copy_header(best, sec.header)
                changed = True
            if sec.different_first_page_header_footer:
                sec.different_first_page_header_footer = False
            if changed:
                done += 1
        except Exception:  # noqa: BLE001 - jamais bloquant
            continue
    if even_odd:
        try:
            document.settings.odd_and_even_pages_header_footer = False
            done += 1
        except Exception:  # noqa: BLE001
            pass
    if done and report is not None:
        report.warnings.append("En-tête (logo) reproduit sur toutes les pages.")
    return done


_ICON_TOP_MAX = 1700000          # EMU depuis le haut de la page : l'icône téléphone est à côté du nom, sous le logo


def _is_phone_icon_run(r) -> bool:
    for d in r.findall(qn("w:drawing")):
        anc = d.find(_WP + "anchor")
        if anc is None:
            continue
        pv, ext = anc.find(_WP + "positionV"), anc.find(_WP + "extent")
        if pv is None or ext is None or pv.get("relativeFrom") != "page":
            continue
        off = pv.find(_WP + "posOffset")
        try:
            top, cx, cy = int(off.text), int(ext.get("cx")), int(ext.get("cy"))
        except (AttributeError, TypeError, ValueError):
            continue
        if 0 <= top <= _ICON_TOP_MAX and cx <= 400000 and cy <= 400000 and d.find(".//{*}blip") is not None:
            return True
    return False


def extract_phone_icon(document):
    """Retire du corps toutes les petites images ancrées en haut de page (icône téléphone répétée à chaque page /
    section du template). Retourne la première (détachée) ou None."""
    first = None
    for r in list(document.element.body.iter(W_R)):
        if _is_phone_icon_run(r):
            r.getparent().remove(r)
            if first is None:
                first = r
    return first


def place_phone_icon(document, icon_run, cv, report=None) -> bool:
    """Replace l'icône téléphone dans l'en-tête (donc sur toutes les pages) seulement si le CV a un numéro."""
    if icon_run is None or not (getattr(cv, "phone", "") or "").strip():
        return False
    try:
        from docx.opc.constants import RELATIONSHIP_TYPE as RT  # noqa: PLC0415
        headers, seen = [], set()
        for sec in document.sections:
            hf = sec.header
            if hf.is_linked_to_previous or id(hf._element) in seen:
                continue
            seen.add(id(hf._element))
            headers.append(hf)
        if not headers:
            hdr = document.sections[0].header
            hdr.is_linked_to_previous = False
            headers = [hdr]
        for k_h, hdr in enumerate(headers):
            icon = copy.deepcopy(icon_run)
            blip = next(icon.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"))
            rid = blip.get(_R_NS + "embed")
            image_part = document.part.related_parts[rid]
            blip.set(_R_NS + "embed", hdr.part.relate_to(image_part, RT.IMAGE))
            for k, dp in enumerate(icon.iter(_WP + "docPr")):
                dp.set("id", str(9100 + 10 * k_h + k))
            for k, el in enumerate(icon.iter("{http://schemas.openxmlformats.org/drawingml/2006/picture}cNvPr")):
                el.set("id", str(9300 + 10 * k_h + k))
            paras = hdr._element.findall(W_P)
            target = paras[0] if paras else hdr.add_paragraph()._p
            target.append(icon)
        return True
    except Exception:  # noqa: BLE001
        return False


def scrub_stale_fallbacks(document) -> int:
    """Les zones de texte flottantes ont une copie de repli (mc:Fallback) lue seulement par d'anciens lecteurs : elle garde
    le texte d'EXEMPLE du template (nom et téléphone d'une autre personne). Tout texte de repli absent de la version
    principale est effacé."""
    blanked = 0
    parts = [document.element]
    for sec in document.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer, sec.even_page_header,
                   sec.even_page_footer):
            try:
                if not hf.is_linked_to_previous:
                    parts.append(hf._element)
            except Exception:  # noqa: BLE001
                continue
    seen = set()
    for root in parts:
        if id(root) in seen:
            continue
        seen.add(id(root))
        for ac in root.iter(_MC + "AlternateContent"):
            choice = ac.find(_MC + "Choice")
            fb = ac.find(_MC + "Fallback")
            if choice is None or fb is None:
                continue
            ctext = _norm("".join(t.text or "" for t in choice.iter(W_T)))
            for t in fb.iter(W_T):
                if (t.text or "").strip() and _norm(t.text) not in ctext:
                    t.text = ""
                    blanked += 1
    return blanked


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def _own_texts(p):
    return [t for t in p.iter(W_T) if not any(a.tag == _MC_FALLBACK for a in t.iterancestors())]


def ensure_experience_periods(document, cv, report=None) -> int:
    """Filet de sécurité : un paragraphe de bandeau qui ne contient que le nom de l'entreprise reçoit la période
    (orange, gras, alignée à droite). Ne touche ni aux lignes du Parcours (qui contiennent déjà dates et poste)
    ni aux bandeaux qui ont déjà leur période."""
    from app.services.generator.cv.derived_figures import format_period_long  # noqa: PLC0415
    from app.services.template.layout.experience_region import _add_period_slot  # noqa: PLC0415
    todo = [(_norm(e.company), e.period.strip()) for e in cv.experiences if e.company.strip() and e.period.strip()]
    if not todo:
        return 0
    added = 0
    paragraphs = list(document.element.body.iter(W_P))
    used: set[int] = set()
    for p in paragraphs:
        if len(used) >= len(todo):
            break
        texts = _own_texts(p)
        full = "".join(t.text or "" for t in texts)
        if "\t" in full or not full.strip():
            continue
        k = next((i for i, (c, _) in enumerate(todo) if i not in used and c == _norm(full)), None)
        if k is None:
            continue
        used.add(k)
        period = todo[k][1]
        long_period = format_period_long(period)
        if _norm(long_period) in _norm(full):
            continue
        _add_period_slot(p, document)
        texts = _own_texts(p)
        if not texts or not (texts[-1].text or "").endswith("\t–"):
            continue
        run = next((a for a in texts[-1].iterancestors() if a.tag == W_R), None)
        if run is None:
            continue
        texts[-1].text = texts[-1].text[:-1]            # retire le « – » provisoire, la tabulation reste
        texts[-1].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        sib = copy.deepcopy(run)
        for child in list(sib):
            if child.tag != qn("w:rPr"):
                sib.remove(child)
        rpr = sib.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            sib.insert(0, rpr)
        for tag in ("w:caps", "w:smallCaps", "w:color"):
            for el in rpr.findall(qn(tag)):
                rpr.remove(el)
        color = OxmlElement("w:color")
        color.set(qn("w:val"), _PERIOD_COLOR)
        rpr.append(color)
        t = OxmlElement("w:t")
        t.text = long_period
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        sib.append(t)
        run.addnext(sib)
        added += 1
    if added and report is not None:
        report.warnings.append(f"Période ajoutée au bandeau de {added} expérience(s) qui n'en affichaient pas.")
    return added


_INITIALS_RE = re.compile(r"^\s*(?:[^\W\d_]\.\s*){2,4}$")
_ICON_MAX = 900000          # EMU : en dessous, un dessin est une icône (téléphone, e-mail), pas le logo ni le bandeau


def _small_icon(run) -> bool:
    """Dessin de petite taille (extent DrawingML, a:ext ou style VML) : icône, pas logo ni bandeau."""
    sizes = []
    for el in run.iter():
        tag = el.tag if isinstance(el.tag, str) else ""
        if tag.endswith("}extent") or tag.endswith("}ext"):
            try:
                sizes.append((int(el.get("cx")), int(el.get("cy"))))
            except (TypeError, ValueError):
                continue
        elif tag.endswith("}shape") or tag.endswith("}rect") or tag.endswith("}oval") or tag.endswith("}group"):
            style = el.get("style") or ""
            mw = re.search(r"(?<![-\w])width:\s*([\d.]+)(pt|px|in|cm)", style)
            mh = re.search(r"(?<![-\w])height:\s*([\d.]+)(pt|px|in|cm)", style)
            if mw and mh:
                def emu(m):
                    v = float(m.group(1))
                    return int(v * {"pt": 12700, "px": 9525, "in": 914400, "cm": 360000}[m.group(2)])
                sizes.append((emu(mw), emu(mh)))
    return bool(sizes) and all(cx <= _ICON_MAX and cy <= _ICON_MAX for cx, cy in sizes)


def clean_anonymous_header(document, cv, report=None) -> int:
    """L'icône téléphone de l'en-tête n'est affichée que si le CV a un numéro (sinon elle flotte seule, comme sur un CV
    anonyme) : sans téléphone, les petites icônes et les initiales isolées sont retirées (logo et bandeau conservés)."""
    try:
        if (getattr(cv, "phone", "") or "").strip():
            return 0                 # un téléphone existe : l'icône reste affichée
    except Exception:  # noqa: BLE001
        return 0
    cleaned = 0
    seen = set()
    for sec in document.sections:
        for hf in (sec.header, sec.first_page_header):
            if hf.is_linked_to_previous or id(hf._element) in seen:
                continue
            seen.add(id(hf._element))
            try:
                root = hf._element
                targets = [p for p in root.iter(W_P) if _INITIALS_RE.match("".join(t.text or "" for t in p.iter(W_T)))]
                if not targets and not any(_small_icon(r) for r in root.iter(W_R)):
                    continue
                for p in targets:
                    for t in list(p.iter(W_T)):
                        t.text = ""
                for r in [r for r in root.iter(W_R) if _small_icon(r)]:
                    r.getparent().remove(r)
                for p in targets:
                    ppr = p.find(qn("w:pPr"))
                    if ppr is None:
                        ppr = OxmlElement("w:pPr")
                        p.insert(0, ppr)
                    for old in ppr.findall(qn("w:spacing")):
                        ppr.remove(old)
                    sp = OxmlElement("w:spacing")
                    for k, v in (("before", "0"), ("after", "0"), ("line", "20"), ("lineRule", "exact")):
                        sp.set(qn(f"w:{k}"), v)
                    later = {qn("w:ind"), qn("w:jc"), qn("w:rPr"), qn("w:sectPr"), qn("w:contextualSpacing")}
                    idx = next((i for i, ch in enumerate(ppr) if ch.tag in later), len(ppr))
                    ppr.insert(idx, sp)
                cleaned += 1
            except Exception:  # noqa: BLE001
                continue
    if cleaned and report is not None:
        report.warnings.append("CV anonyme : ligne de contact de l'en-tête (icône téléphone + initiales) retirée.")
    return cleaned


_NAME_LIKE = re.compile(r"^[A-ZÀ-Ý][a-zà-ÿ'’-]+(?: [A-ZÀ-Ý][a-zà-ÿ'’-]+)* [A-ZÀ-Ý'’-]{3,}(?: [A-ZÀ-Ý'’-]{2,})*$")


def _header_parts(document):
    for part in document.part.package.iter_parts():
        if str(part.partname).startswith("/word/header") and hasattr(part, "_element"):
            yield part


def ensure_candidate_name(document, cv, report=None) -> bool:
    """Filet de sécurité : si ni le nom ni les initiales du candidat n'apparaissent dans le CV (bloc « nom » non classé
    par le modèle), le nom est ajouté juste au-dessus de la ligne du titre dans le bandeau. Remplace aussi, dans les
    en-têtes, un nom d'exemple du template (« Prénom NOM ») par celui du candidat : plus aucune donnée du template."""
    name = (getattr(cv, "full_name", "") or "").strip()
    if not name:
        return False
    body_text = "".join(t.text or "" for t in document.element.body.iter(W_T))
    head_text = "".join("".join(t.text or "" for t in part._element.iter(W_T)) for part in _header_parts(document))
    # 1. noms d'exemple restés dans les en-têtes (y compris les copies de repli)
    for part in _header_parts(document):
        for t in part._element.iter(W_T):
            txt = (t.text or "").strip()
            if txt and txt != name and _NAME_LIKE.match(txt):
                t.text = name
    if name in body_text or name in head_text:
        return False
    title = (getattr(cv, "target_title", "") or "").strip()
    if not title:
        return False
    for p in list(document.element.body.iter(W_P))[:25]:
        text = "".join(t.text or "" for t in p.iter(W_T))
        if title in text and len(text) < len(title) + 80:
            break
    else:
        return False
    runs = p.findall(qn("w:r"))
    with_text = [r for r in runs if r.find(W_T) is not None]
    if not with_text:
        return False
    new = copy.deepcopy(p)
    for r in new.findall(qn("w:r")):
        new.remove(r)
    run = copy.deepcopy(with_text[-1])
    for child in list(run):
        if child.tag != qn("w:rPr"):
            run.remove(child)
    r_pr = run.find(qn("w:rPr"))
    if r_pr is not None:
        sz = r_pr.find(qn("w:sz"))
        if sz is not None:
            sz.set(qn("w:val"), str(max(int(sz.get(qn("w:val")) or 28) + 8, 36)))
        for tag in ("w:spacing",):
            for el in r_pr.findall(qn(tag)):
                r_pr.remove(el)
    t = OxmlElement("w:t")
    t.text = name
    run.append(t)
    new.append(run)
    p_pr = new.find(qn("w:pPr"))
    if p_pr is None:
        p_pr = OxmlElement("w:pPr")
        new.insert(0, p_pr)
    for sect in p_pr.findall(qn("w:sectPr")):
        p_pr.remove(sect)
    spacing = p_pr.find(qn("w:spacing"))
    if spacing is None:
        spacing = OxmlElement("w:spacing")
        p_pr.append(spacing)
    spacing.set(qn("w:before"), "300")
    spacing.set(qn("w:after"), "0")
    p.addprevious(new)
    # la ligne du titre ne garde plus l'espace avant du modèle d'origine
    sp = p.find(qn("w:pPr") + "/" + qn("w:spacing"))
    if sp is not None:
        sp.set(qn("w:before"), "0")
    if report is not None and hasattr(report, "warnings"):
        report.warnings.append("Le nom du candidat n'avait pas été placé par le modèle : ajouté au bandeau.")
    return True
