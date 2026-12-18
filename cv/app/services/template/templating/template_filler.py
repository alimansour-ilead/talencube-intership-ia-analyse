"""
template_filler.py — remplissage « en place » d'un template DOCX sans balises Jinja.

Ce que ce module garantit (et que l'ancienne version ne garantissait pas) :
1. Aucune donnée n'est abandonnée en silence : si le CV compte plus d'expériences, de puces, de
   formations ou de lignes de compétences que le template n'a d'emplacements, le bloc modèle (le
   dernier de la liste) est CLONÉ — dans sa propre section, avec sa mise en forme. Si le clonage est
   impossible (blocs entrelacés, aucun emplacement), le manque est consigné dans FillReport.unplaced
   au lieu d'être ignoré ; le contrôle de fidélité (cv_validation.check_render_fidelity) le signale.
2. Le nombre de pages ne vient plus du template : les emplacements inutilisés sont retirés, les
   emplacements manquants sont créés ; les sauts de page qui ne font que reproduire le découpage du
   template sont supprimés (voir docx_layout.py) ; la pagination réelle se mesure sur le PDF rendu
   (voir pagination.py).
3. Les images, icônes, formes et champs ne sont plus détruits : remplacer le texte d'un paragraphe
   n'efface que ses éléments de texte (python-docx `Run.text = ...` supprimait aussi les <w:drawing>,
   <w:pict> et <mc:AlternateContent> du run).
4. Ordre des blocs = ordre réel du document ; copies mc:Fallback des zones de texte non envoyées à
   l'étiquetage et recopiées depuis mc:Choice ; lignes de tableau / zones de texte vidées supprimées ;
   titres de section dont toutes les données sont vides supprimés.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from io import BytesIO

from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

from app.services.template.layout.docx_layout import (
    LayoutOptions,
    LayoutReport,
    _must_keep_paragraph,
    apply_layout_policy,
    collapse_paragraph,
    has_page_break_before,
    has_section_break,
    has_visual,
    is_blank_block,
    is_blank_paragraph,
    make_sections_continuous,
    page_break_runs,
    remove_emptied_sections,
    snapshot_section_text,
)

logger = logging.getLogger(__name__)

MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
MC_ALT = f"{{{MC_NS}}}AlternateContent"
MC_CHOICE = f"{{{MC_NS}}}Choice"
MC_FALLBACK = f"{{{MC_NS}}}Fallback"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
W14_NS = "http://schemas.microsoft.com/office/word/2010/wordml"

W_P, W_R, W_T = qn("w:p"), qn("w:r"), qn("w:t")
W_TC, W_TR, W_TBL = qn("w:tc"), qn("w:tr"), qn("w:tbl")
W_TXBX = qn("w:txbxContent")
W_BODY = qn("w:body")
TEXT_TAGS = {W_T, qn("w:tab"), qn("w:cr"), qn("w:noBreakHyphen"), qn("w:softHyphen"), qn("w:delText")}

LABEL_RE = re.compile(r"^([A-Z_]+)(?::(\d+))?(?:\.(\d+))?$")

# Familles de blocs répétés qu'on peut agrandir par clonage → nombre d'éléments requis dans le CV.
FAMILIES: dict[str, tuple[set[str], str]] = {
    "experiences": ({"EXP_ROLE", "EXP_COMPANY", "EXP_PERIOD", "EXP_PROJECT", "EXP_LOCATION",
                     "EXP_DOMAIN", "EXP_ENV", "EXP_BULLET", "EXP_LINE"}, "experiences"),
    "parcours": ({"EXP_HEADER"}, "experiences"),
    "formations": ({"EDU_DEGREE", "EDU_INSTITUTION", "EDU_YEAR", "EDU_LINE"}, "education"),
    "competences": ({"SKILL_CAT", "SKILL_ITEMS", "SKILL_LINE"}, "skills_by_category"),
    "competences_cles": ({"KEY_SKILL"}, "key_skills"),
    "langues": ({"LANG"}, "languages"),
    "certifications": ({"CERT"}, "certifications"),
}


@dataclass
class FillReport:
    expanded: dict[str, int] = field(default_factory=dict)   # blocs ajoutés par clonage
    unplaced: dict[str, int] = field(default_factory=dict)   # éléments du CV sans emplacement
    removed_headings: list[str] = field(default_factory=list)
    unresolved_placeholders: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    layout: LayoutReport = field(default_factory=LayoutReport)
    template_headings: list[str] = field(default_factory=list)  # titres fixes du template, dans l'ordre
    photo: str = ""                                             # inserted | empty | no_placeholder
    decoupled_rows: list = field(default_factory=list)          # lignes dont la 1re cellule a été fusionnée


# --------------------------------------------------------------------------- #
# Utilitaires XML
# --------------------------------------------------------------------------- #
def _in_fallback(el) -> bool:
    return any(a.tag == MC_FALLBACK for a in el.iterancestors())


def _direct_text(p_el) -> str:
    return Paragraph(p_el, None).text


def _deep_text(el) -> str:
    return "".join(t.text or "" for t in el.iter(W_T)).strip()


def _remove_num_pr(p_el) -> None:
    p_pr = p_el.find(qn("w:pPr"))
    if p_pr is not None:
        num_pr = p_pr.find(qn("w:numPr"))
        if num_pr is not None:
            p_pr.remove(num_pr)


def _text_runs(p_el) -> list:
    """Runs portant le texte du paragraphe (directs ou dans un lien hypertexte)."""
    return p_el.xpath("./w:r | ./w:hyperlink/w:r")


def _run_text(run_el) -> str:
    return "".join(t.text or "" for t in run_el.findall(W_T))


def _clear_run_text(run_el) -> None:
    """Efface le TEXTE d'un run, jamais ses dessins, formes, champs ou zones de texte."""
    for child in list(run_el):
        if child.tag in TEXT_TAGS or (child.tag == qn("w:br") and child.get(qn("w:type")) in (None, "textWrapping")):
            run_el.remove(child)


SPLIT_MARK = "\x1f"


_BOLD_MARK_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)


def _write_run_text(run_el, text: str) -> None:
    """Écrit le texte dans le run. ``**mot**`` met le mot en gras (mots-clés du résumé) : les segments gras
    sont écrits dans des runs frères copiés du run d'origine."""
    if "**" in text and _BOLD_MARK_RE.search(text):
        segments, pos = [], 0
        for m in _BOLD_MARK_RE.finditer(text):
            if m.start() > pos:
                segments.append((text[pos:m.start()], False))
            segments.append((m.group(1), True))
            pos = m.end()
        if pos < len(text):
            segments.append((text[pos:], False))
        segments = [(t.replace("**", ""), b) for t, b in segments if t]
        anchor = run_el
        for k, (seg, bold) in enumerate(segments):
            target = run_el if k == 0 else copy.deepcopy(run_el)
            if k:
                for child in list(target):
                    if child.tag != qn("w:rPr"):
                        target.remove(child)
                anchor.addnext(target)
                anchor = target
            _write_run_text_plain(target, seg)
            if bold:
                rpr = target.find(qn("w:rPr"))
                if rpr is None:
                    rpr = OxmlElement("w:rPr")
                    target.insert(0, rpr)
                if rpr.find(qn("w:b")) is None:
                    rpr.insert(0, OxmlElement("w:b"))
            else:
                rpr = target.find(qn("w:rPr"))
                if rpr is not None:
                    for tag in ("w:b", "w:bCs"):
                        for el in rpr.findall(qn(tag)):
                            rpr.remove(el)
        return
    _write_run_text_plain(run_el, text.replace("**", ""))


_PERIOD_COLOR = "F89633"          # orange de la période, comme dans le modèle I-Lead


def _write_run_text_plain(run_el, text: str) -> None:
    text = text.replace(SPLIT_MARK, "")
    head, tab, tail = text.partition("\t")
    if tab and "\n" not in text and head.strip() and tail.strip() and "\t" not in tail:
        # « ENTREPRISE ⇥ période » dans un seul run : la période passe dans un run frère orange, en gras
        _write_run_text_raw(run_el, head + "\t")
        sibling = copy.deepcopy(run_el)
        for child in list(sibling):
            if child.tag != qn("w:rPr"):
                sibling.remove(child)
        rpr = sibling.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            sibling.insert(0, rpr)
        for tag in ("w:caps", "w:smallCaps"):
            for el in rpr.findall(qn(tag)):
                rpr.remove(el)
        color = rpr.find(qn("w:color"))
        if color is None:
            color = OxmlElement("w:color")
            rpr.append(color)
        for attr in list(color.attrib):
            del color.attrib[attr]
        color.set(qn("w:val"), _PERIOD_COLOR)
        _write_run_text_raw(sibling, tail)
        run_el.addnext(sibling)
        return
    _write_run_text_raw(run_el, text)


def _write_run_text_raw(run_el, text: str) -> None:
    parts = text.split("\n")
    for k, part in enumerate(parts):
        if k:
            run_el.append(OxmlElement("w:br"))
        for m, piece in enumerate(part.split("\t")):
            if m:
                run_el.append(OxmlElement("w:tab"))
            t = OxmlElement("w:t")
            t.text = piece
            t.set(XML_SPACE, "preserve")
            run_el.append(t)
    if len(parts) > 1:
        _unjustify_before_breaks(run_el)


def _unjustify_before_breaks(run_el) -> None:
    """Un retour à la ligne (« Data Scientist⏎3 ans d'expérience ») dans un paragraphe justifié étire la ligne qui
    précède le retour sur toute la largeur : « Data ………… Scientist ». Le paragraphe passe en alignement à gauche
    (même lorsque le style du paragraphe est justifié)."""
    anc = run_el.xpath("ancestor::w:p[1]")
    if not anc:
        return
    p_el = anc[0]
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    jc = ppr.find(qn("w:jc"))
    if jc is None:
        # le style peut imposer « justifié » : on pose explicitement « à gauche »
        jc = OxmlElement("w:jc")
        rpr = ppr.find(qn("w:rPr"))
        (rpr.addprevious(jc) if rpr is not None else ppr.append(jc))
        jc.set(qn("w:val"), "left")
    elif jc.get(qn("w:val")) in ("both", "distribute", "thaiDistribute", "lowKashida", "mediumKashida", "highKashida"):
        jc.set(qn("w:val"), "left")


def _clear_paragraph_text(p_el) -> None:
    for run_el in _text_runs(p_el):
        _clear_run_text(run_el)


# Éléments d'une liste répétée : même mise en forme pour tous (celle qui porte le plus de texte)
UNIFORM_KINDS = {"EXP_BULLET", "EXP_HEADER", "EDU_LINE", "KEY_SKILL", "LANG", "CERT"}


def _canonical_rpr(paragraphs: list):
    """Mise en forme de référence d'une série de puces : celle qui porte le plus de caractères.
    Dans un template, une puce sur deux est souvent en gras « pour l'exemple » ; sans cela, les puces
    du CV final alternaient gras / normal selon l'emplacement qui les recevait."""
    weight: dict[str, tuple[int, object]] = {}
    for p_el in paragraphs:
        for r in _text_runs(p_el):
            n = len(_run_text(r).strip())
            if not n:
                continue
            rpr = r.find(qn("w:rPr"))
            key = str(rpr.xml) if rpr is not None else ""
            total, _ = weight.get(key, (0, None))
            weight[key] = (total + n, rpr)
    if not weight:
        return None
    return max(weight.values(), key=lambda t: t[0])[1]


def _apply_rpr(p_el, rpr) -> None:
    """Applique `rpr` au(x) run(s) texte du paragraphe (None = mise en forme par défaut)."""
    for r in _text_runs(p_el):
        if not _run_text(r):
            continue
        old = r.find(qn("w:rPr"))
        if old is not None:
            r.remove(old)
        if rpr is not None:
            r.insert(0, copy.deepcopy(rpr))


def _split_single_bold_run(run_el, head: str, tail: str) -> bool:
    """Ligne du template en UN seul run gras (« [LANGUE] — [NIVEAU] ») : le nom reste en gras, le niveau / le reste
    passe dans un run identique sans le gras (au lieu d'une ligne entière en gras)."""
    rpr = run_el.find(qn("w:rPr"))
    if rpr is None or rpr.find(qn("w:b")) is None:
        return False
    if run_el.find(qn("w:drawing")) is not None or run_el.find(qn("w:pict")) is not None:
        return False
    tail_run = copy.deepcopy(run_el)
    tail_rpr = tail_run.find(qn("w:rPr"))
    for tag in ("w:b", "w:bCs"):
        for el in tail_rpr.findall(qn(tag)):
            tail_rpr.remove(el)
    _clear_run_text(run_el)
    _write_run_text(run_el, head)
    _clear_run_text(tail_run)
    _write_run_text(tail_run, tail)
    run_el.addnext(tail_run)
    return True


def _set_text(par: Paragraph, new_text: str) -> bool:
    """Remplace le texte en gardant la mise en forme du run principal et tout élément visuel.
    Si le texte commence par le libellé du 1er run (« Environnement : »), ce run est conservé.
    Texte « tête␟reste » (année + diplôme, entreprise + poste) : la tête va dans le 1er run et le reste dans le
    run le plus long des suivants, ce qui conserve l'année en gras / couleur du template.
    Retourne True si les deux runs d'origine ont été conservés (la mise en forme ne doit pas être uniformisée)."""
    p_el = par._p
    runs = _text_runs(p_el)
    if not runs:
        run = OxmlElement("w:r")
        p_el.append(run)
        _write_run_text(run, new_text)
        return False
    with_text = [r for r in runs if _run_text(r)]
    ordered = with_text or runs
    if SPLIT_MARK in new_text:
        head, _, tail = new_text.partition(SPLIT_MARK)
        if len(ordered) >= 2 and _run_text(ordered[0]).strip() and head.strip():
            carrier = max(ordered[1:], key=lambda r: len(_run_text(r)))
            for r in ordered:
                _clear_run_text(r)
            _write_run_text(ordered[0], head)
            _write_run_text(carrier, tail)
            return True
        if len(ordered) == 1 and head.strip() and tail.strip() and _split_single_bold_run(ordered[0], head, tail):
            return True
        new_text = head + tail
    first = _run_text(ordered[0])
    if len(ordered) >= 2 and first.strip() and new_text.startswith(first) and new_text != first:
        for r in ordered[2:]:
            _clear_run_text(r)
        _clear_run_text(ordered[1])
        _write_run_text(ordered[1], new_text[len(first):])
        return False
    # Le texte va dans le run le plus long : c'est la mise en forme « courante » du paragraphe. Le premier
    # run n'est souvent qu'un mot en gras (« Cartographie du système… ») qui mettait toute la puce en gras.
    carrier = max(ordered, key=lambda r: len(_run_text(r)))
    for r in ordered:
        if r is not carrier:
            _clear_run_text(r)
    _clear_run_text(carrier)
    _write_run_text(carrier, new_text)
    return False


def _has_anchor(p_el) -> bool:
    return has_visual(p_el) or has_section_break(p_el) or bool(page_break_runs(p_el)) or has_page_break_before(p_el)


def _remove_or_collapse(p_el) -> None:
    parent = p_el.getparent()
    if parent is None:
        return
    if _has_anchor(p_el) or _must_keep_paragraph(p_el):
        _clear_paragraph_text(p_el)
        _remove_num_pr(p_el)
        collapse_paragraph(p_el)
        return
    parent.remove(p_el)


# --------------------------------------------------------------------------- #
# Extraction des blocs (ordre du document)
# --------------------------------------------------------------------------- #
@dataclass
class _Block:
    id: int
    para: Paragraph
    text: str
    meta: dict = field(default_factory=dict)


def _format_meta(par: Paragraph) -> dict:
    meta: dict = {}
    try:
        name = par.style.name if par.style is not None else ""
        if name and name != "Normal":
            meta["style"] = name
    except Exception:  # noqa: BLE001
        pass
    run = next((r for r in par.runs if r.text.strip()), None)
    if run is not None:
        try:
            meta["bold"] = bool(run.bold)
            if run.font.size:
                meta["size"] = round(run.font.size.pt, 1)
            rgb = run.font.color.rgb if run.font.color is not None else None
            if rgb is not None:
                meta["color"] = str(rgb)
        except Exception:  # noqa: BLE001
            pass
    return meta


def _structure_meta(p_el, indexes: dict) -> dict:
    """Position du paragraphe : tableau/ligne/colonne ou zone de texte la plus proche."""
    for anc in p_el.iterancestors():
        if anc.tag == W_TC:
            tr = anc.getparent()
            tbl = tr.getparent()
            t_idx = indexes["tables"].setdefault(tbl, len(indexes["tables"]))
            return {
                "table": t_idx,
                "row": tbl.findall(W_TR).index(tr),
                "col": tr.findall(W_TC).index(anc),
            }
        if anc.tag == W_TXBX:
            return {"box": indexes["boxes"].setdefault(anc, len(indexes["boxes"]))}
    return {}


def _collect_blocks(document) -> list[_Block]:
    blocks: list[_Block] = []
    seen = set()
    indexes = {"tables": {}, "boxes": {}}

    def scan(root, parent, zone):
        for p_el in root.iter(W_P):
            if p_el in seen or _in_fallback(p_el):
                continue
            seen.add(p_el)
            par = Paragraph(p_el, parent)
            text = par.text.strip()
            if not text:
                continue
            meta = {"zone": zone, **_structure_meta(p_el, indexes), **_format_meta(par)}
            blocks.append(_Block(len(blocks), par, text, meta))

    scan(document.element.body, document, "body")
    seen_parts = set()
    for section in document.sections:
        for hf, zone in ((section.header, "header"), (section.footer, "footer")):
            if hf.is_linked_to_previous or id(hf._element) in seen_parts:
                continue
            seen_parts.add(id(hf._element))
            scan(hf._element, hf, zone)
    return blocks


def _all_paragraph_elements(document) -> list:
    els = list(document.element.body.iter(W_P))
    seen_parts = set()
    for section in document.sections:
        for hf in (section.header, section.footer):
            if not hf.is_linked_to_previous and id(hf._element) not in seen_parts:
                seen_parts.add(id(hf._element))
                els.extend(hf._element.iter(W_P))
    return els


# --------------------------------------------------------------------------- #
# Expansion du template : cloner les blocs répétés au lieu d'abandonner des données
# --------------------------------------------------------------------------- #
@dataclass
class _Entry:
    p: object
    kind: str
    i: int
    j: int | None


def _parse_label(label: str):
    m = LABEL_RE.match(re.sub(r"\s+", "", label or "").upper())
    if not m:
        return None
    return m.group(1), (int(m.group(2)) if m.group(2) is not None else None), (
        int(m.group(3)) if m.group(3) is not None else None)


def _reindex(label: str, new_i: int) -> str:
    parsed = _parse_label(label)
    if not parsed or parsed[1] is None:
        return label
    kind, _i, j = parsed
    return f"{kind}:{new_i}" + (f".{j}" if j is not None else "")


def _ordered_labeled(document, elabel: dict) -> list:
    return [p for p in _all_paragraph_elements(document) if p in elabel]


def _entries(document, elabel: dict, kinds: set[str]) -> list[_Entry]:
    out = []
    for p in _ordered_labeled(document, elabel):
        parsed = _parse_label(elabel[p])
        if parsed and parsed[0] in kinds and parsed[1] is not None:
            out.append(_Entry(p, parsed[0], parsed[1], parsed[2]))
    return out


def _split_runs(entries: list[_Entry]) -> list[list[_Entry]]:
    """Une même liste répétée dans deux sections (résumé latéral + liste complète) repart de 0 :
    chaque liste est traitée séparément."""
    runs: list[list[_Entry]] = []
    cur: list[_Entry] = []
    seen: set = set()
    last_i = -1
    for e in entries:
        key = (e.kind, e.i, e.j)
        if cur and (e.i < last_i or key in seen):
            runs.append(cur)
            cur, seen = [], set()
        cur.append(e)
        seen.add(key)
        last_i = e.i
    if cur:
        runs.append(cur)
    return runs


def _lca(elements: list):
    chains = [list(reversed(list(e.iterancestors()))) for e in elements]
    lca = None
    for level in zip(*chains):
        if all(node is level[0] for node in level):
            lca = level[0]
        else:
            break
    return lca


def _sanitize_clone(clone, next_id: list[int]) -> None:
    """Évite les identifiants dupliqués qui font « réparer » le fichier par Word, et ne duplique jamais
    un saut de section (un bloc cloné qui traverse une frontière de page ne doit pas créer de page)."""
    for sect in list(clone.iter(qn("w:sectPr"))):
        if sect.getparent() is not None and sect.getparent().tag == qn("w:pPr"):
            sect.getparent().remove(sect)
    for el in list(clone.iter()):
        for attr in (f"{{{W14_NS}}}paraId", f"{{{W14_NS}}}textId"):
            if attr in el.attrib:
                del el.attrib[attr]
        if el.tag in (qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
            if el.getparent() is not None:
                el.getparent().remove(el)
        elif el.tag.endswith("}docPr") or el.tag.endswith("}cNvPr"):
            if "id" in el.attrib:
                el.set("id", str(next_id[0]))
                next_id[0] += 1


def _max_drawing_id(document) -> int:
    ids = [int(el.get("id")) for el in document.element.body.iter()
           if (el.tag.endswith("}docPr") or el.tag.endswith("}cNvPr")) and (el.get("id") or "").isdigit()]
    return max(ids, default=0)


def _clone_units(document, run: list[_Entry], needed: int, elabel: dict, family: str,
                 report: FillReport, next_id: list[int]) -> bool:
    groups: dict[int, list] = {}
    for e in run:
        groups.setdefault(e.i, []).append(e.p)
    idxs = sorted(groups)
    cap = len(idxs)
    if needed <= cap:
        return True
    lca = _lca([e.p for e in run])
    if lca is None or lca.tag == W_P:
        return False

    def child_of(p):
        node = p
        while node.getparent() is not lca:
            node = node.getparent()
        return node

    children = list(lca)
    pos = {c: k for k, c in enumerate(children)}
    spans = {}
    for i in idxs:
        ks = sorted(pos[child_of(p)] for p in groups[i])
        spans[i] = (ks[0], ks[-1])
    # Seul le DERNIER bloc est cloné : il ne doit pas chevaucher le précédent (deux entrées d'un parcours
    # peuvent partager la première ligne d'un tableau sans gêner le clonage des lignes suivantes).
    if len(idxs) >= 2 and spans[idxs[-2]][1] >= spans[idxs[-1]][0]:
        return False  # derniers blocs entrelacés (ex. deux expériences côte à côte) : clonage impossible
    last = idxs[-1]
    lo, hi = spans[last]
    core = children[lo:hi + 1]
    sep: list = []
    if cap >= 2:
        prev_hi = spans[idxs[-2]][1]
        sep = children[prev_hi + 1:lo]
        if any(_deep_text(c) or (c.tag == W_P and page_break_runs(c)) or (c.tag == W_P and has_section_break(c))
               for c in sep):
            sep = []  # séparateur avec texte (ex. « — SUITE ») ou saut : jamais dupliqué
    anchor = children[hi]
    for k in range(needed - cap):
        new_i = last + 1 + k
        for src in sep + core:
            clone = copy.deepcopy(src)
            _sanitize_clone(clone, next_id)
            anchor.addnext(clone)
            anchor = clone
            # familles alimentées par la même liste du CV (expériences détaillées + parcours résumé) :
            # une ligne de tableau clonée porte les deux, elles sont réindexées ensemble
            own = set().union(*(k for k, attr in FAMILIES.values() if attr == FAMILIES[family][1]))
            for sp, cp in zip(src.iter(W_P), clone.iter(W_P)):
                if sp in elabel:
                    parsed = _parse_label(elabel[sp])
                    kind = parsed[0] if parsed else ""
                    if src not in core:
                        elabel[cp] = elabel[sp]
                    elif kind in own:
                        elabel[cp] = _reindex(elabel[sp], new_i)
                    elif kind == "KEEP":
                        elabel[cp] = elabel[sp]
                    else:
                        # donnée d'une AUTRE famille prise dans le bloc cloné (ex. une formation dans la
                        # ligne d'un tableau de parcours) : la copie reste vide, jamais dupliquée.
                        elabel[cp] = "BLANK"
    report.expanded[family] = report.expanded.get(family, 0) + (needed - cap)
    return True


def _expand_bullets(document, elabel: dict, cv, report: FillReport, next_id: list[int]) -> None:
    kinds = FAMILIES["experiences"][0]
    runs = _split_runs(_entries(document, elabel, kinds))
    # Un « parcours » étiqueté EXP_PERIOD:i (colonne de dates) forme une série sans puces : on ne la
    # traite que s'il n'existe aucune série avec des puces.
    with_bullets = [r for r in runs if any(e.kind == "EXP_BULLET" for e in r)]
    for run in (with_bullets or runs):
        by_exp: dict[int, list[_Entry]] = {}
        for e in run:
            if e.kind == "EXP_BULLET":
                by_exp.setdefault(e.i, []).append(e)
        for i in {e.i for e in run}:
            exp = cv.experiences[i] if i < len(cv.experiences) else None
            need = len(exp.highlights) if exp else 0
            have = sorted(by_exp.get(i, []), key=lambda e: (e.j or 0))
            if need <= len(have):
                continue
            if not have:
                report.unplaced["puces"] = report.unplaced.get("puces", 0) + (need - 0)
                continue
            tail = have[-1]
            anchor = tail.p
            for k in range(need - len(have)):
                clone = copy.deepcopy(tail.p)
                _sanitize_clone(clone, next_id)
                anchor.addnext(clone)
                anchor = clone
                elabel[clone] = f"EXP_BULLET:{i}.{(tail.j or 0) + 1 + k}"
            report.expanded["puces"] = report.expanded.get("puces", 0) + (need - len(have))


_WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
EXP_HEADER_KINDS = {"EXP_COMPANY", "EXP_ROLE"}


def _page_anchor_of(p_el):
    """Ancre DrawingML positionnée par rapport à la PAGE qui contient ce paragraphe (zone de texte)."""
    for anc in p_el.iterancestors():
        if anc.tag == f"{_WP}anchor":
            pv = anc.find(f"{_WP}positionV")
            return anc if pv is not None and pv.get("relativeFrom") == "page" else None
    return None


def _host_paragraph(anchor):
    node = anchor
    while node is not None and node.tag != W_P:
        node = node.getparent()
    return node


def _normalize_page_anchored_headers(document, elabel: dict, report: FillReport, next_id: list[int]) -> None:
    """Dans certains templates, le bandeau « entreprise / poste » d'UNE expérience est un cadre posé à une
    position fixe de la PAGE (celui qui ouvre la page), alors que les autres suivent leur paragraphe.
    Cloné ou déplacé, un tel cadre se superpose à ceux de la même page. On le remplace par une copie de
    l'en-tête d'une expérience dont le cadre suit son paragraphe (mêmes étiquettes, indice conservé)."""
    reference = None
    flagged: list = []
    for p in list(elabel):
        parsed = _parse_label(elabel[p])
        if not parsed or parsed[0] not in EXP_HEADER_KINDS or p.getparent() is None:
            continue
        anchor = next((a for a in p.iterancestors() if a.tag == f"{_WP}anchor"), None)
        host = _host_paragraph(anchor) if anchor is not None else None
        if host is None:
            continue
        if _page_anchor_of(p) is not None:
            if host not in [h for h, _ in flagged]:
                flagged.append((host, parsed[1]))
        elif reference is None:
            reference = host
    if reference is None or not flagged:
        return
    for host, idx in flagged:
        if host is reference or host.getparent() is None or idx is None:
            continue
        new = copy.deepcopy(reference)
        _sanitize_clone(new, next_id)
        host.addprevious(new)
        host.getparent().remove(host)
        for sp, cp in zip(reference.iter(W_P), new.iter(W_P)):
            if sp in elabel:
                elabel[cp] = _reindex(elabel[sp], idx)
        for old in [q for q in elabel if q.getparent() is None]:
            del elabel[old]
        report.warnings.append(
            f"L'en-tête de l'expérience {idx + 1} était posé à une position fixe de la page : "
            "il a été remplacé par le modèle d'en-tête des autres expériences.")


def _drop_synthese_subtitle(document, elabel: dict, report) -> None:
    """Sous le titre « SYNTHÈSE », les lignes « poste / années d'expérience » répètent le bandeau « PROFIL EXPRESS »
    et le résumé : elles sont retirées (étiquette BLANK)."""
    in_synthese, removed = False, 0
    for p in _all_paragraph_elements(document):
        text = "".join(t.text or "" for t in p.iter(W_T)).strip()
        if not text:
            continue
        norm = re.sub(r"[^A-Z]", "", unicodedata.normalize("NFKD", text.upper()))
        if norm.startswith("SYNTHESE") and len(text) < 40:
            in_synthese = True
            continue
        if not in_synthese:
            continue
        parsed = _parse_label(elabel.get(p, "")) if p in elabel else None
        kind = parsed[0] if parsed else ""
        if kind in ("TITLE", "YEARS", "TITLE_YEARS"):
            elabel[p] = "BLANK"
            removed += 1
            continue
        break
    if removed:
        report.warnings.append("Synthèse : lignes « poste / années d'expérience » en double retirées.")


def _repair_parcours_rows(document, elabel: dict, report: FillReport) -> None:
    """Parcours en tableau « dates | entreprise – poste » : l'étiquetage (LLM, mémorisé dans le cache) peut numéroter
    les en-têtes et les périodes de façon décalée (EXP_HEADER:0 et :1 sur des lignes SANS date, EXP_PERIOD:0 en face de
    EXP_HEADER:2). Résultat : les dates apparaissent deux lignes plus bas que leurs entreprises.
    Règle : dans un tableau où certaines lignes contiennent à la fois un en-tête et une période, un en-tête sans
    période sur sa ligne n'est pas une expérience (il est vidé), et les lignes complètes sont renumérotées 0, 1, 2…
    dans l'ordre du document, en-tête et période portant le même indice."""
    rows: dict = {}
    order: list = []
    for p in _ordered_labeled(document, elabel):
        parsed = _parse_label(elabel[p])
        if not parsed or parsed[0] not in ("EXP_HEADER", "EXP_PERIOD") or parsed[2] is not None:
            continue
        tr = p.xpath("ancestor::w:tr[1]")
        if not tr:
            continue
        tr = tr[0]
        if tr not in rows:
            rows[tr] = {"EXP_HEADER": [], "EXP_PERIOD": []}
            order.append(tr)
        rows[tr][parsed[0]].append(p)
    paired = [tr for tr in order if rows[tr]["EXP_HEADER"] and rows[tr]["EXP_PERIOD"]]
    if not paired:
        return
    tables = {tr.getparent() for tr in paired}
    new_labels: dict = {}
    for k, tr in enumerate(paired):
        new_labels[rows[tr]["EXP_HEADER"][0]] = f"EXP_HEADER:{k}"
        new_labels[rows[tr]["EXP_PERIOD"][0]] = f"EXP_PERIOD:{k}"
    dropped = 0
    for tr in order:
        if tr.getparent() not in tables or tr in paired:
            continue
        for p in rows[tr]["EXP_HEADER"] + rows[tr]["EXP_PERIOD"]:
            new_labels[p] = "BLANK"
            dropped += 1
    changed = {p: lab for p, lab in new_labels.items() if _norm_label(elabel[p]) != lab}
    if not changed:
        return
    elabel.update(changed)
    report.warnings.append(
        "Parcours : correspondance entreprises / dates corrigée"
        + (f" ({dropped} ligne(s) sans date écartée(s))." if dropped else "."))


def _norm_label(label: str) -> str:
    return re.sub(r"\s+", "", label or "").upper()


SIDEBAR_KINDS = {"EDU_DEGREE", "EDU_INSTITUTION", "EDU_YEAR", "EDU_LINE", "LANG", "CERT", "KEY_SKILL",
                 "SKILL", "SKILL_CAT", "SKILL_ITEMS", "SKILL_LINE"}


def _own_paragraphs(tc) -> list:
    return [p for p in tc.iter(W_P) if next((a for a in p.iterancestors() if a.tag == W_TC), None) is tc]


def _decouple_sidebar_column(document, elabel: dict, report: FillReport) -> None:
    """Colonne latérale (formation, langues…) et colonne principale (parcours) PARTAGEANT les mêmes lignes de
    tableau : une formation de 4 lignes agrandit la ligne du parcours voisin → trous et dates décalées de leur
    intitulé. La 1re colonne est alors fusionnée verticalement : ses paragraphes vont dans une seule cellule,
    chaque colonne prend la hauteur de son propre contenu."""
    tcpr_after = {qn("w:tcW"), qn("w:gridSpan"), qn("w:hMerge")}
    for tbl in list(document.element.body.iter(W_TBL)):
        if any(a.tag == W_TC for a in tbl.iterancestors()) or tbl.find(f".//{W_TBL}") is not None:
            continue
        rows = tbl.findall(W_TR)
        if len(rows) < 2:
            continue
        first, others, ok = [], [], True
        for tr in rows:
            tcs = tr.findall(W_TC)
            if len(tcs) < 2:
                ok = False
                break
            pr = tcs[0].find(qn("w:tcPr"))
            if pr is not None and (pr.find(qn("w:gridSpan")) is not None or pr.find(qn("w:vMerge")) is not None):
                ok = False
                break
            first.append(tcs[0])
            for tc in tcs[1:]:
                others.extend(_own_paragraphs(tc))
        if not ok:
            continue

        def kinds(paras):
            out = set()
            for p in paras:
                parsed = _parse_label(elabel.get(p, ""))
                if parsed and parsed[0] not in ("KEEP", "BLANK"):
                    out.add(parsed[0])
            return out

        side = kinds([p for tc in first for p in _own_paragraphs(tc)])
        main = kinds(others)
        if not side or not main or not side <= SIDEBAR_KINDS or not all(k.startswith("EXP_") for k in main):
            continue
        target = first[0]
        for tc in first[1:]:
            for p in _own_paragraphs(tc):
                target.append(p)                      # déplace (les clés d'étiquette suivent l'élément)
            tc.append(OxmlElement("w:p"))
        report.decoupled_rows.extend(rows[1:])
        for k, tc in enumerate(first):
            pr = tc.find(qn("w:tcPr"))
            if pr is None:
                pr = OxmlElement("w:tcPr")
                tc.insert(0, pr)
            vm = OxmlElement("w:vMerge")
            if k == 0:
                vm.set(qn("w:val"), "restart")
            pos = 0
            for idx, child in enumerate(pr):
                if child.tag in tcpr_after:
                    pos = idx + 1
            pr.insert(pos, vm)
        report.warnings.append("Colonne latérale (formation / langues) dissociée du parcours : elle ne partage plus "
                               "les lignes de tableau avec lui.")


def _expand_template(document, elabel: dict, cv, report: FillReport) -> None:
    next_id = [_max_drawing_id(document) + 1]
    _normalize_page_anchored_headers(document, elabel, report, next_id)
    for family, (kinds, attr) in FAMILIES.items():
        needed = len(getattr(cv, attr))
        runs = _split_runs(_entries(document, elabel, kinds))
        for run in runs:
            if len({e.i for e in run}) >= needed:
                continue
            if not _clone_units(document, run, needed, elabel, family, report, next_id):
                missing = needed - len({e.i for e in run})
                report.unplaced[family] = max(report.unplaced.get(family, 0), missing)
                report.warnings.append(
                    f"Impossible d'agrandir la liste « {family} » du template (blocs entrelacés) : "
                    f"{missing} élément(s) du CV sans emplacement."
                )
        if needed and not runs and family not in ("parcours", "competences_cles"):  # résumé / section optionnelle
            if family == "competences" and any((_parse_label(l) or ("",))[0].startswith("SKILL") for l in elabel.values()):
                continue  # les compétences ont un autre emplacement (SKILLS_ALL, SKILL:i)
            report.unplaced[family] = needed
            report.warnings.append(f"Le template n'a aucun emplacement pour « {family} » ({needed} élément(s) du CV).")
    _expand_bullets(document, elabel, cv, report, next_id)
    _decouple_sidebar_column(document, elabel, report)


# --------------------------------------------------------------------------- #
# Post-traitement
# --------------------------------------------------------------------------- #
def _sync_fallbacks(document) -> None:
    """Recopie le texte des zones de texte mc:Choice dans leur copie mc:Fallback."""
    for alt in list(document.element.body.iter(MC_ALT)):
        choice, fallback = alt.find(MC_CHOICE), alt.find(MC_FALLBACK)
        if choice is None or fallback is None:
            continue
        for cbox, fbox in zip(choice.iter(W_TXBX), fallback.iter(W_TXBX)):
            for cp, fp in zip(cbox.findall(W_P), fbox.findall(W_P)):
                ctext = _direct_text(cp)
                if _direct_text(fp) != ctext:
                    _set_text(Paragraph(fp, None), ctext)


def _prune_rows_and_tables(orig_rows: list, data_filled: set) -> None:
    """Retire les lignes vidées. Un tableau dont plus aucune cellule de donnée n'est remplie
    (ex. en-tête « Domaine | Compétences » sans aucune ligne) est retiré entièrement."""
    touched = []
    for tr in orig_rows:
        tbl = tr.getparent()
        if tbl is None or _deep_text(tr):
            continue
        tbl.remove(tr)
        touched.append(tbl)
        if not tbl.findall(W_TR):
            holder = tbl.getparent()
            if holder is not None:
                holder.remove(tbl)
                if holder.tag in {W_TC, W_TXBX, qn("w:hdr"), qn("w:ftr")} and not holder.findall(W_P):
                    holder.append(holder.makeelement(W_P, {}))
    for tbl in touched:
        holder = tbl.getparent()
        if holder is None:
            continue
        if not any(p in data_filled for p in tbl.iter(W_P)):
            holder.remove(tbl)
            if holder.tag in {W_TC, W_TXBX, qn("w:hdr"), qn("w:ftr")} and not holder.findall(W_P):
                holder.append(holder.makeelement(W_P, {}))


def _drop_emptied_rows(orig_rows: list) -> None:
    """Après retrait des titres orphelins : les lignes de tableau qui n'ont plus ni texte ni élément visuel
    (leurs filets de cellule restaient affichés) disparaissent, puis le tableau s'il est vide."""
    for tr in orig_rows:
        tbl = tr.getparent()
        if tbl is None or _deep_text(tr) or any(e.tag in VISUAL_TAGS_ROW for e in tr.iter()):
            continue
        tbl.remove(tr)
        if not tbl.findall(W_TR):
            parent = tbl.getparent()
            if parent is not None:
                parent.remove(tbl)


VISUAL_TAGS_ROW = {qn("w:drawing"), qn("w:pict"), qn("w:object"), MC_ALT}


def _prune_text_boxes(orig_boxes: list) -> None:
    for box in orig_boxes:
        if _deep_text(box):
            continue
        run = next(box.iterancestors(W_R), None)
        if run is not None and run.getparent() is not None:
            run.getparent().remove(run)


def _is_heading_text(text: str) -> bool:
    t = text.strip()
    return 3 <= len(t) <= 60 and t == t.upper() and any(c.isalpha() for c in t) and not t.endswith(":")


def _cell_key_of(p_el):
    """(tableau, colonne) de la cellule la plus proche, None hors tableau."""
    for anc in p_el.iterancestors():
        if anc.tag == W_TC:
            tr = anc.getparent()
            return (tr.getparent(), tr.findall(W_TC).index(anc))
        if anc.tag == W_BODY:
            return None
    return None


def _remove_orphan_headings(document, ordered: list, elabel: dict, replacements: dict[int, str],
                            report: FillReport, cell_map: dict | None = None) -> None:
    """Supprime un titre de section KEEP dont TOUTES les données (jusqu'au titre suivant) sont vides.
    Un titre sans donnée directe (titre parent) n'est jamais retiré, sauf en fin de document.
    `ordered` : paragraphes étiquetés DU CORPS, dans l'ordre du document, relevés AVANT les suppressions
    (jamais la marque d'un en-tête ou d'un pied de page)."""
    cell_map = cell_map if cell_map is not None else {}
    _cell_key = lambda p: cell_map[p] if p in cell_map else _cell_key_of(p)  # noqa: E731
    all_headings = [p for p in ordered
                    if _parse_label(elabel[p]) and _parse_label(elabel[p])[0] == "KEEP"
                    and _is_heading_text(_direct_text(p))]
    # Un titre dans une cellule de tableau (« FORMATION » en colonne latérale) ne se rattache qu'aux
    # données de SA colonne ; l'ordre du document mélangerait les colonnes.
    cell_headings = [p for p in all_headings if _cell_key(p) is not None]
    headings = [p for p in all_headings if _cell_key(p) is None]
    hset = set(headings)
    spans: dict = {}
    current = None
    for p in ordered:
        if p in hset:
            current = p
            spans[current] = []
        elif p in cell_headings:
            current = None          # un titre de colonne coupe la portée du titre de flux précédent
        elif current is not None:
            parsed = _parse_label(elabel[p])
            if parsed and parsed[0] != "KEEP":
                spans[current].append(p)
    for h in cell_headings:
        key = _cell_key(h)
        data, started = [], False
        for p in ordered:
            if p is h:
                started = True
                continue
            if not started or _cell_key(p) != key:
                continue
            if p in cell_headings:
                break
            parsed = _parse_label(elabel[p])
            if parsed and parsed[0] != "KEEP":
                data.append(p)
        spans[h] = data
    for h, data in spans.items():
        if not data or h.getparent() is None:
            continue
        if any(replacements.get(id(p), "" if p.getparent() is None else _direct_text(p)).strip() for p in data):
            continue
        report.removed_headings.append(_direct_text(h).strip())
        _remove_or_collapse(h)

    # titre parent sans donnée directe (« FORMATION ET COMPÉTENCES ») dont tous les sous-titres
    # (« FORMATION », « COMPÉTENCES », reconnus car contenus dans son texte) ont disparu
    folded = lambda t: re.sub(r"\s+", " ", t.strip().casefold())  # noqa: E731
    for idx, h in enumerate(headings):
        if spans.get(h) or h.getparent() is None:
            continue
        parent_text = folded(_direct_text(h)) or ""
        subs = []
        for later in headings[idx + 1:]:
            if folded(_direct_text(later)) and folded(_direct_text(later)) in parent_text:
                subs.append(later)
            else:
                break
        if subs and all(sub.getparent() is None for sub in subs):
            report.removed_headings.append(_direct_text(h).strip())
            _remove_or_collapse(h)

    # titres de fin de document restés sans rien en dessous
    body = document.element.body
    while True:
        kids = [k for k in body if k.tag not in (qn("w:sectPr"),)]
        tail = next((k for k in reversed(kids) if not is_blank_block(k)), None)
        if tail is not None and tail in hset and tail.getparent() is body:
            report.removed_headings.append(_direct_text(tail).strip())
            body.remove(tail)
        else:
            break


def _alive(el) -> bool:
    return el is not None and el.getparent() is not None and bool(_deep_text(el))


def _spacer_context(document) -> dict:
    """Pour chaque paragraphe vide du corps : (bloc de texte précédent, bloc de texte suivant).
    Un paragraphe vide entre deux blocs de texte voulus par le template sert d'espaceur (sous un
    bandeau, avant un titre) : on le garde tant que ses deux voisins existent encore."""
    kids = [k for k in document.element.body if k.tag != qn("w:sectPr")]
    ctx = {}
    for i, k in enumerate(kids):
        if k.tag == W_P and is_blank_paragraph(k):
            prev = next((x for x in reversed(kids[:i]) if _deep_text(x)), None)
            nxt = next((x for x in kids[i + 1:] if _deep_text(x)), None)
            ctx[k] = (prev, nxt)
    return ctx


def _live_spacers(ctx: dict) -> set:
    """Espaceurs à conserver : voisins de texte encore présents, et UNE seule ligne vide par série
    (les lignes vides empilées sont les « espaces en trop »)."""
    keep: set = set()
    for p, (prev, nxt) in ctx.items():
        if p.getparent() is None or not (_alive(prev) and _alive(nxt)):
            continue
        before = p.getprevious()
        if before is not None and before in ctx:
            continue   # série de lignes vides : seule la première est un espaceur
        keep.add(p)
    return keep


def _center_figure_cells(blocks, elabel: dict) -> None:
    """Cases « En chiffres » : le template centre certains textes avec `jc=center` et d'autres avec un retrait
    gauche calculé pour SON texte d'exemple (« 4 divisions »). Avec un autre texte (« 61 »), le second est décalé.
    Tous les textes de la grille prennent l'alignement centré des cases qui le sont déjà."""
    figs = [b.para._p for b in blocks
            if (_parse_label(elabel.get(b.para._p, "")) or ("",))[0] in ("FIG_VALUE", "FIG_LABEL", "FIG")]
    def jc(p):
        el = p.find(qn("w:pPr") + "/" + qn("w:jc"))
        return el.get(qn("w:val")) if el is not None else None
    if not any(jc(p) == "center" for p in figs):
        return
    for p in figs:
        if jc(p) == "center":
            continue
        ppr = p.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr")
            p.insert(0, ppr)
        for tag in ("w:jc", "w:ind"):
            for el in ppr.findall(qn(tag)):
                ppr.remove(el)
        el = OxmlElement("w:jc")
        el.set(qn("w:val"), "center")
        # ordre du schéma : jc vient après spacing / ind / contextualSpacing, avant rPr
        rpr = ppr.find(qn("w:rPr"))
        (rpr.addprevious(el) if rpr is not None else ppr.append(el))
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "8")
        el.addprevious(ind)


def _row_alignment_spacers(document) -> set:
    """Paragraphe vide d'une cellule placé en face d'un paragraphe de TEXTE de la cellule voisine (même rang dans la
    même ligne de tableau) : il aligne les deux colonnes (ex. une ligne vide devant « Entreprise – Poste » pour
    qu'elle soit en face de la date, sous le titre PARCOURS). Le supprimer décale toute la colonne d'une ligne."""
    keep: set = set()
    for tr in document.element.body.iter(W_TR):
        cells = [_own_paragraphs(tc) for tc in tr.findall(W_TC)]
        for ps in cells:
            for k, p in enumerate(ps):
                if _direct_text(p).strip() or _has_anchor(p):
                    continue
                if any(len(o) > k and _direct_text(o[k]).strip() for o in cells if o is not ps):
                    keep.add(p)
    return keep


def _fixed_rules_warning(document, report: FillReport) -> None:
    """Filets / traits posés à des coordonnées FIXES de la page (souvent dans l'en-tête) : ils ne suivent
    pas le texte. Si un bloc du CV a une hauteur différente de l'exemple du template, un filet peut
    traverser une ligne. On le signale (la correction se fait dans le template)."""
    wp = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
    a_ext = "{http://schemas.openxmlformats.org/drawingml/2006/main}ext"
    seen, n = set(), 0
    parts = [document.element.body]
    for section in document.sections:
        for hf in (section.header, section.footer):
            if id(hf._element) not in seen:
                seen.add(id(hf._element))
                parts.append(hf._element)
    for root in parts:
        for anchor in root.iter(wp + "anchor"):
            pv = anchor.find(wp + "positionV")
            if pv is None or pv.get("relativeFrom") != "page":
                continue
            for ext in anchor.iter(a_ext):   # formes d'un groupe : un « filet » est un rectangle très fin
                try:
                    cx, cy = int(ext.get("cx")), int(ext.get("cy"))
                except (TypeError, ValueError):
                    continue
                if min(cx, cy) <= 38100 and max(cx, cy) >= 600000:
                    n += 1
    if n:
        report.warnings.append(
            f"Le template contient {n} filet(s) placé(s) à des coordonnées fixes de la page : ils ne suivent pas "
            "le texte et peuvent croiser une ligne si un bloc a une autre hauteur que dans l'exemple. "
            "Dans Word, remplacez-les par une bordure de paragraphe (bordure du bas) sous les titres.")


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_RE = re.compile(r"(?:\+?\d[\d .()-]{7,}\d)")


def _label_header_footer_for_candidate(blocks, labels: dict) -> None:
    """CV_HEADER_FOOTER=candidate : l'en-tête / pied de page montre le candidat, sur toutes les pages.
    Classement déterministe (aucun appel LLM) : e-mail → EMAIL, numéro → PHONE, ligne courte sans chiffre
    ni ponctuation de phrase en tête de zone → NAME ; le reste (copyright, adresse du cabinet) reste KEEP.
    Une valeur absente du CV vide la ligne au lieu de laisser les données du cabinet."""
    for b in blocks:
        if b.meta.get("zone") not in ("header", "footer"):
            continue
        t = b.text.strip()
        if not t:
            continue
        if _EMAIL_RE.search(t) and len(t) < 80:
            labels[str(b.id)] = "EMAIL"
        elif _PHONE_RE.search(t) and len(t) < 60 and sum(c.isalpha() for c in t) < 40:
            labels[str(b.id)] = "PHONE"
        elif re.fullmatch(r"[^\W\d_]+(?:[ '’-][^\W\d_]+){1,3}", t) and b.meta.get("zone") == "header":
            labels[str(b.id)] = "NAME"
        else:
            labels[str(b.id)] = "KEEP"


def _keep_header_footer(blocks, labels: dict, report: FillReport) -> None:
    """Les en-têtes et pieds de page d'un template appartiennent au cabinet (logo, contact commercial,
    mention de copyright) : ils sont conservés tels quels, sur TOUTES les pages, sauf marqueur
    [À REMPLIR]. Sinon une page recevait le nom du candidat et les autres gardaient l'ancien contact.
    CV_FILL_HEADER_FOOTER=1 rétablit l'étiquetage automatique de ces zones."""
    if os.getenv("CV_FILL_HEADER_FOOTER", "").strip().lower() in {"1", "true", "oui", "yes", "on"}:
        return
    if os.getenv("CV_HEADER_FOOTER", "candidate").strip().lower() == "candidate":
        _label_header_footer_for_candidate(blocks, labels)
        return
    forced = []
    for b in blocks:
        if b.meta.get("zone") in ("header", "footer") and not re.search(r"\[[^\]\n]{2,80}\]", b.text):
            if labels.get(str(b.id), "KEEP").upper() != "KEEP":
                forced.append(b.text[:50])
            labels[str(b.id)] = "KEEP"
    if forced:
        report.warnings.append(
            "En-tête / pied de page conservés tels quels (propres au cabinet) : " + "; ".join(sorted(set(forced))))


def _continues_previous(blocks: list, elabel: dict) -> bool:
    """La section commence par une donnée (pas par un titre fixe) : elle poursuit la page précédente."""
    for blk in blocks:
        for p in blk.iter(W_P):
            text = _direct_text(p).strip()
            if not text:
                continue
            parsed = _parse_label(elabel.get(p, "")) if p in elabel else None
            heading = parsed is not None and parsed[0] == "KEEP" and _is_heading_text(text)
            return not heading
    return False


def _unresolved_placeholders(document) -> list[str]:
    found = []
    for p in _all_paragraph_elements(document):
        if _in_fallback(p):
            continue
        for m in re.finditer(r"\[[^\]\n]{2,80}\]", _direct_text(p)):
            found.append(m.group(0))
    return sorted(set(found))


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def fill_template(document, cv_data, api_key=None, model=None, mapper=None, labeler=None,
                  layout_options: LayoutOptions | None = None,
                  photo: bytes | None = None) -> tuple[bytes | None, FillReport]:
    """Remplit `document` (python-docx) avec cv_data.

    Retourne (octets du .docx ou None si le template ne contient aucun texte, rapport).
    `mapper` (ancienne interface, payload → {id: texte}) désactive l'expansion du template.
    `labeler` (payload → {id: étiquette}) remplace l'étiquetage par défaut (marqueurs [..] puis LLM)."""
    report = FillReport()
    blocks = _collect_blocks(document)
    if not blocks:
        return None, report
    had_text = snapshot_section_text(document)
    _fixed_rules_warning(document, report)

    payload = [{"id": b.id, "text": b.text, **b.meta} for b in blocks]
    elabel: dict | None = None
    if mapper is not None:
        replacements = mapper(payload, cv_data, api_key=api_key, model=model)
    else:
        if labeler is None:
            from app.services.generator.ai.groq_service import label_template_blocks as labeler  # noqa: PLC0415
        from app.services.generator.ai.groq_service import resolve_replacements  # noqa: PLC0415

        labels = dict(labeler(payload, api_key=api_key, model=model))
        _keep_header_footer(blocks, labels, report)
        elabel = {b.para._p: labels[str(b.id)] for b in blocks if str(b.id) in labels}
        _repair_parcours_rows(document, elabel, report)
        _drop_synthese_subtitle(document, elabel, report)
        from app.services.template.layout.skills_repair import repair_skill_grid  # noqa: PLC0415
        repair_skill_grid(document, elabel, report, _parse_label)
        from app.services.template.layout.experience_region import rebuild_experience_region  # noqa: PLC0415
        rebuild_experience_region(document, elabel, cv_data, report, _parse_label, _ordered_labeled,
                                  _sanitize_clone, _max_drawing_id)
        _expand_template(document, elabel, cv_data, report)
        blocks = _collect_blocks(document)
        for b in blocks:
            if b.para._p not in elabel:
                elabel[b.para._p] = "KEEP"
                report.warnings.append(f"Bloc sans étiquette traité comme fixe : {b.text[:60]!r}")
        payload = [{"id": b.id, "text": b.text, **b.meta} for b in blocks]
        replacements = resolve_replacements(payload, {str(b.id): elabel[b.para._p] for b in blocks}, cv_data)

    cell_map = {p: _cell_key_of(p) for p in elabel} if elabel is not None else {}
    label_order = (
        [p for p in _ordered_labeled(document, elabel) if any(a.tag == W_BODY for a in p.iterancestors())]
        if elabel is not None else []
    )

    if elabel is not None:
        _center_figure_cells(blocks, elabel)
    spacer_ctx = _spacer_context(document)
    row_spacers = _row_alignment_spacers(document)

    if elabel is not None:
        report.template_headings = [
            _direct_text(p).strip() for p in label_order
            if (_parse_label(elabel[p]) or ("",))[0] == "KEEP" and _is_heading_text(_direct_text(p))]

    # Instantané « avant » : ce qui avait du contenu et qui devra disparaître s'il est vidé.
    all_p = _all_paragraph_elements(document)
    orig_paragraphs = [p for p in all_p if _direct_text(p).strip()]
    orig_rows = [tr for tr in document.element.body.iter(W_TR) if _deep_text(tr)]
    orig_boxes = [bx for bx in document.element.body.iter(W_TXBX) if _deep_text(bx)]

    list_rpr: dict[str, object] = {}
    if elabel is not None:
        by_kind: dict[str, list] = {}
        for b in blocks:
            kind = (_parse_label(elabel[b.para._p]) or ("",))[0]
            if kind in UNIFORM_KINDS:
                by_kind.setdefault(kind, []).append(b.para._p)
        for kind, paras in by_kind.items():
            rpr = _canonical_rpr(paras)
            list_rpr[kind] = copy.deepcopy(rpr) if rpr is not None else None

    # Lignes « tête + reste » (année / diplôme, entreprise / poste) : mise en forme de chaque run prise sur la
    # première ligne du template qui a deux runs, pour que toutes les lignes soient identiques.
    pair_rpr: dict[str, tuple] = {}
    if elabel is not None:
        for b in blocks:
            kind = (_parse_label(elabel[b.para._p]) or ("",))[0]
            if kind in UNIFORM_KINDS and kind not in pair_rpr:
                texts = [r for r in _text_runs(b.para._p) if _run_text(r)]
                if len(texts) >= 2:
                    heads = [r.find(qn("w:rPr")) for r in (texts[0], max(texts[1:], key=lambda r: len(_run_text(r))))]
                    pair_rpr[kind] = tuple(copy.deepcopy(h) if h is not None else None for h in heads)

    # 1. Remplacement des textes (les éléments visuels sont préservés)
    final_text: dict[int, str] = {}
    for b in blocks:
        key = str(b.id)
        if key in replacements:
            new_text = replacements[key]
            final_text[id(b.para._p)] = new_text.replace(SPLIT_MARK, "")
            if new_text:
                kept_runs = _set_text(b.para, new_text)
                kind = (_parse_label(elabel[b.para._p]) or ("",))[0] if elabel is not None else ""
                if kind in list_rpr and not kept_runs:
                    _apply_rpr(b.para._p, list_rpr[kind])
                elif kept_runs and kind in pair_rpr:
                    texts = [r for r in _text_runs(b.para._p) if _run_text(r)]
                    for run, rpr in zip((texts[0], texts[-1]), pair_rpr[kind]):
                        old_rpr = run.find(qn("w:rPr"))
                        if old_rpr is not None:
                            run.remove(old_rpr)
                        if rpr is not None:
                            run.insert(0, copy.deepcopy(rpr))
            else:
                _clear_paragraph_text(b.para._p)
                _remove_num_pr(b.para._p)

    # 2. Copies mc:Fallback alignées sur mc:Choice
    _sync_fallbacks(document)

    # 3. Suppression des paragraphes vidés, puis des lignes / tableaux / boîtes devenus vides
    for p_el in orig_paragraphs:
        if p_el.getparent() is not None and not _direct_text(p_el).strip():
            _remove_or_collapse(p_el)
    def _is_data(b) -> bool:
        if elabel is None:
            return True
        return not elabel[b.para._p].upper().startswith(("KEEP", "BLANK"))

    data_filled = {b.para._p for b in blocks if replacements.get(str(b.id), "").strip() and _is_data(b)}
    _prune_rows_and_tables(orig_rows, data_filled)
    _prune_text_boxes(orig_boxes)

    # 4. Titres de section vidés (« FORMATION » sans aucune formation)
    if elabel is not None:
        id_text = {id(p): _direct_text(p) for p in elabel if p.getparent() is not None}
        _remove_orphan_headings(document, label_order, elabel, id_text, report, cell_map)
        _drop_emptied_rows(orig_rows)
        for tr in report.decoupled_rows:           # lignes devenues vides une fois la colonne latérale fusionnée
            if tr.getparent() is not None and not _deep_text(tr):
                tr.getparent().remove(tr)

    # 5. Sections vidées, sections de suite, sauts de page, paragraphes vides, espacements, fin de document
    pre = LayoutReport()
    remove_emptied_sections(document, had_text, pre)
    if elabel is not None:
        make_sections_continuous(document, lambda blocks: _continues_previous(blocks, elabel), pre)
    report.layout = apply_layout_policy(document, layout_options, protected=_live_spacers(spacer_ctx) | {p for p in row_spacers if p.getparent() is not None})
    report.layout.merge(pre)
    report.removed_headings += report.layout.removed_headings
    report.unresolved_placeholders = _unresolved_placeholders(document)

    from app.services.generator.cv.photo import apply_photo, clear_photo_text_placeholders  # noqa: PLC0415
    report.photo = apply_photo(document, photo)
    clear_photo_text_placeholders(document)

    from app.services.template.layout.experience_scratch import ensure_experiences  # noqa: PLC0415
    from app.services.template.layout.header_fix import extract_phone_icon  # noqa: PLC0415
    phone_icon = extract_phone_icon(document)      # icône téléphone répétée par section : retirée du corps
    ensure_experiences(document, cv_data, report)
    from app.services.template.layout.sidebar_fix import fix_sidebar_decor  # noqa: PLC0415
    fix_sidebar_decor(document, report)
    from app.services.template.layout.gap_fix import trim_gaps_before_headings  # noqa: PLC0415
    from app.services.template.layout.gap_fix import drop_orphan_experience_lines, fit_title_paragraphs  # noqa: PLC0415
    fit_title_paragraphs(document, elabel, _parse_label, report)
    from app.services.template.layout.gap_fix import space_after_icon_headings, tighten_title_band  # noqa: PLC0415
    space_after_icon_headings(document, report)
    drop_orphan_experience_lines(document, report)
    trim_gaps_before_headings(document, report)
    from app.services.template.layout.header_fix import ensure_experience_periods, unify_page_headers  # noqa: PLC0415
    unify_page_headers(document, report)
    from app.services.template.layout.header_fix import clean_anonymous_header  # noqa: PLC0415
    clean_anonymous_header(document, cv_data, report)
    from app.services.template.layout.header_fix import place_phone_icon, scrub_stale_fallbacks  # noqa: PLC0415
    place_phone_icon(document, phone_icon, cv_data, report)
    scrub_stale_fallbacks(document)
    try:
        from app.services.template.layout.figure_style import style_key_figures, widen_parcours_periods  # noqa: PLC0415
        style_key_figures(document)
        widen_parcours_periods(document)
    except Exception as exc:  # noqa: BLE001 — la mise en forme esthétique ne doit jamais bloquer la génération
        logger.warning("Mise en forme EN CHIFFRES / PARCOURS ignorée : %s", exc)
    try:
        from app.services.template.layout.header_fix import ensure_candidate_name  # noqa: PLC0415
        ensure_candidate_name(document, cv_data, report)
    except Exception:  # noqa: BLE001
        pass
    try:
        ensure_experience_periods(document, cv_data, report)
    except Exception:  # noqa: BLE001
        pass

    out = BytesIO()
    document.save(out)
    return out.getvalue(), report


def fill_template_in_place(document, cv_data, api_key=None, model=None, mapper=None) -> bytes | None:
    """Interface historique : retourne les octets du .docx, ou None si le template ne contient aucun
    texte (l'appelant peut alors utiliser build_ilead_cv)."""
    data, _report = fill_template(document, cv_data, api_key=api_key, model=model, mapper=mapper)
    return data
