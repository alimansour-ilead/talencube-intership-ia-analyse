"""
docx_layout.py — nettoyage de mise en page ciblé d'un DOCX déjà rempli.

Remplace les passes « aveugles » de template_engine.py (_strip_forced_page_breaks,
_compact_docx_spacing) et de template_filler.py (_remove_all_page_breaks,
_compact_document_layout), qui supprimaient TOUS les sauts de page, remettaient TOUS les
interlignes à 0 et pouvaient fusionner deux tableaux ou supprimer un saut de section.

Règles appliquées ici :
- un paragraphe n'est « vide » que s'il n'a ni texte, ni image/forme/champ, ni bordure, ni
  trame, ni saut de section : un filet horizontal (paragraphe vide avec bordure) est conservé ;
- un paragraphe vide entre deux tableaux, ou le dernier paragraphe d'une cellule / zone de
  texte / fin de document, est réduit à 1 pt (Word l'exige) au lieu d'être supprimé ;
- un saut de page est supprimé s'il est superflu (rien avant, rien après, saut hors corps du
  document, saut qui ne fait que reproduire le découpage en pages du template). Le saut qui
  suit une page de garde conçue (premier saut, précédé d'un tableau ou d'un dessin) est
  conservé et converti en « saut de page avant » sur le paragraphe suivant, ce qui évite la
  ligne vide en haut de page ;
- un saut de section n'est supprimé que si la section est vide et que la page suivante a les
  mêmes propriétés (taille, marges, colonnes, en-têtes/pieds) ;
- les espacements verticaux sont plafonnés (6 pt par défaut) au lieu d'être remis à zéro.

Ce module ne connaît PAS la pagination réelle : seul un moteur de rendu (Word, LibreOffice)
la calcule. Voir app/pagination.py pour le contrôle après rendu PDF.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from docx.oxml.ns import qn

logger = logging.getLogger(__name__)

MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
MC_ALT = f"{{{MC_NS}}}AlternateContent"

W_P, W_T, W_R, W_BR = qn("w:p"), qn("w:t"), qn("w:r"), qn("w:br")
W_TBL, W_TR, W_TC = qn("w:tbl"), qn("w:tr"), qn("w:tc")
W_TXBX = qn("w:txbxContent")
W_SECTPR, W_PPR = qn("w:sectPr"), qn("w:pPr")

VISUAL_TAGS = {
    qn("w:drawing"), qn("w:pict"), qn("w:object"), qn("w:fldChar"), qn("w:fldSimple"),
    qn("w:sdt"), qn("w:sym"), qn("w:footnoteReference"), qn("w:endnoteReference"),
    qn("w:commentReference"), MC_ALT,
}
CONTAINER_TAGS = {W_TC, W_TXBX, qn("w:hdr"), qn("w:ftr"), qn("w:sdtContent"),
                  qn("w:footnote"), qn("w:endnote")}

# « EXPÉRIENCES PROFESSIONNELLES — SUITE », « Formation (suite) », « Experience (continued) »
CONTINUATION_RE = re.compile(
    r"^(?P<base>.*?)[\s\-–—:·|]*[(\[]?\s*(?:suite|continued|cont\.?)\s*[)\]]?\s*\.?$",
    re.IGNORECASE,
)


@dataclass
class LayoutOptions:
    # "smart" : voir docstring du module ; "none" : retire tous les sauts ; "all" : conserve tout.
    page_break_policy: str = "smart"
    # Plafond des espacements avant/après (pt). None (défaut) = ne rien modifier : l'espacement d'un
    # template est souvent calculé pour se placer sous un bandeau ou un cadre fixe ; le plafonner
    # décalait le texte sous ces éléments. Les espaces en trop viennent des paragraphes vides et des
    # sections vidées, traités séparément.
    max_paragraph_gap_pt: float | None = None
    remove_continuation_headings: bool = True


@dataclass
class LayoutReport:
    removed_blank_paragraphs: int = 0
    collapsed_paragraphs: int = 0
    removed_page_breaks: int = 0
    kept_page_breaks: int = 0
    removed_sections: int = 0
    capped_spacings: int = 0
    removed_headings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def merge(self, other: "LayoutReport") -> None:
        for name in ("removed_blank_paragraphs", "collapsed_paragraphs", "removed_page_breaks",
                     "kept_page_breaks", "removed_sections", "capped_spacings"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.removed_headings += other.removed_headings
        self.warnings += other.warnings


# --------------------------------------------------------------------------- #
# Prédicats
# --------------------------------------------------------------------------- #
def paragraph_text(p_el) -> str:
    """Texte visible du paragraphe lui-même (sans celui des zones de texte qu'il ancre)."""
    return "".join(
        t.text or ""
        for t in p_el.xpath("./w:r/w:t | ./w:hyperlink/w:r/w:t | ./w:ins/w:r/w:t | ./w:smartTag/w:r/w:t")
    )


def has_visual(p_el) -> bool:
    return any(el.tag in VISUAL_TAGS for el in p_el.iter())


def has_section_break(p_el) -> bool:
    ppr = p_el.find(W_PPR)
    return ppr is not None and ppr.find(W_SECTPR) is not None


def _has_decoration(p_el) -> bool:
    """Bordure ou trame sur le paragraphe : un « filet » vide est un élément visuel."""
    ppr = p_el.find(W_PPR)
    return ppr is not None and (ppr.find(qn("w:pBdr")) is not None or ppr.find(qn("w:shd")) is not None)


def page_break_runs(p_el) -> list:
    return [br for br in p_el.iter(W_BR) if br.get(qn("w:type")) == "page"]


def has_page_break_before(p_el) -> bool:
    ppr = p_el.find(W_PPR)
    node = ppr.find(qn("w:pageBreakBefore")) if ppr is not None else None
    return node is not None and node.get(qn("w:val"), "1") not in ("0", "false", "off")


def is_blank_paragraph(p_el) -> bool:
    """Sans texte, sans élément visuel, sans décoration, sans saut de section ni de page."""
    return not (
        paragraph_text(p_el).strip()
        or has_visual(p_el)
        or has_section_break(p_el)
        or _has_decoration(p_el)
        or page_break_runs(p_el)
        or has_page_break_before(p_el)
    )


def _deep_text(el) -> str:
    return "".join(t.text or "" for t in el.iter(W_T)).strip()


def is_blank_block(el) -> bool:
    """Élément de niveau bloc (paragraphe / tableau) sans contenu visible."""
    if el.tag == W_P:
        return not (paragraph_text(el).strip() or has_visual(el) or _has_decoration(el))
    if el.tag == W_TBL:
        return not (_deep_text(el) or any(e.tag in VISUAL_TAGS for e in el.iter()))
    return True


# --------------------------------------------------------------------------- #
# Paragraphes vides
# --------------------------------------------------------------------------- #
def collapse_paragraph(p_el) -> None:
    """Réduit un paragraphe qu'on ne peut pas supprimer à une ligne de 1 pt, sans toucher
    aux images, formes ou champs qu'il contient."""
    ppr = p_el.get_or_add_pPr()  # API python-docx : respecte l'ordre des éléments du schéma OOXML
    for tag in ("w:numPr", "w:keepNext", "w:keepLines", "w:pageBreakBefore", "w:ind"):
        node = ppr.find(qn(tag))
        if node is not None:
            ppr.remove(node)
    spacing = ppr.get_or_add_spacing()
    for key in list(spacing.attrib):
        del spacing.attrib[key]
    spacing.set(qn("w:before"), "0")
    spacing.set(qn("w:after"), "0")
    spacing.set(qn("w:line"), "20")  # 1 pt
    spacing.set(qn("w:lineRule"), "exact")
    # Taille de la marque de paragraphe : sinon Word garde la hauteur de la police par défaut.
    rpr = ppr.find(qn("w:rPr"))
    if rpr is None:
        rpr = ppr.makeelement(qn("w:rPr"), {})
        anchor = next((c for c in ppr if c.tag in (W_SECTPR, qn("w:pPrChange"))), None)
        if anchor is not None:
            anchor.addprevious(rpr)
        else:
            ppr.append(rpr)
    for tag in ("w:sz", "w:szCs"):
        node = rpr.find(qn(tag))
        if node is None:
            node = rpr.makeelement(qn(tag), {})
            rpr.append(node)
        node.set(qn("w:val"), "2")
    # Retire les sauts de ligne parasites (jamais les dessins, formes ou champs).
    for br in list(p_el.iter(W_BR)):
        if br.get(qn("w:type")) in (None, "textWrapping"):
            br.getparent().remove(br)


def _must_keep_paragraph(p_el) -> bool:
    """Le paragraphe est obligatoire : seul bloc d'un conteneur, ou séparateur de tableaux."""
    parent = p_el.getparent()
    if parent is None:
        return False
    blocks = [c for c in parent if c.tag in (W_P, W_TBL)]
    if parent.tag in CONTAINER_TAGS:
        if len(blocks) == 1:
            return True
        return blocks[-1] is p_el and blocks[-2].tag == W_TBL  # une cellule finit par un paragraphe
    if parent.tag == qn("w:body"):
        prev = p_el.getprevious()
        nxt = p_el.getnext()
        while nxt is not None and nxt.tag != W_SECTPR and nxt.tag not in (W_P, W_TBL):
            nxt = nxt.getnext()
        if prev is not None and prev.tag == W_TBL:
            # deux tableaux collés fusionnent dans Word ; un tableau final exige un paragraphe
            return nxt is None or nxt.tag in (W_TBL, W_SECTPR)
        return False
    return True  # contexte inconnu (sdt, notes...) : prudence


def clean_blank_paragraphs(roots: list, report: LayoutReport, protected: set | None = None) -> None:
    protected = protected or set()
    for root in roots:
        for p_el in list(root.iter(W_P)):
            if p_el.getparent() is None or not is_blank_paragraph(p_el) or p_el in protected:
                continue
            if _must_keep_paragraph(p_el):
                collapse_paragraph(p_el)
                report.collapsed_paragraphs += 1
            else:
                p_el.getparent().remove(p_el)
                report.removed_blank_paragraphs += 1


# --------------------------------------------------------------------------- #
# Sauts de page
# --------------------------------------------------------------------------- #
def _drop_break_runs(p_el) -> int:
    n = 0
    for br in page_break_runs(p_el):
        run = br.getparent()
        run.remove(br)
        n += 1
        if run.tag == W_R and not [c for c in run if c.tag != qn("w:rPr")]:
            run.getparent().remove(run)
    return n


def _drop_page_breaks(p_el) -> int:
    n = _drop_break_runs(p_el)
    ppr = p_el.find(W_PPR)
    node = ppr.find(qn("w:pageBreakBefore")) if ppr is not None else None
    if node is not None:
        ppr.remove(node)
        n += 1
    return n


def _next_block(el):
    nxt = el.getnext()
    while nxt is not None and nxt.tag not in (W_P, W_TBL, W_SECTPR):
        nxt = nxt.getnext()
    return nxt


def _set_page_break_before(p_el) -> None:
    ppr = p_el.get_or_add_pPr()
    if ppr.find(qn("w:pageBreakBefore")) is None:
        ppr.get_or_add_pageBreakBefore()


def process_page_breaks(document, options: LayoutOptions, report: LayoutReport) -> None:
    body = document.element.body
    policy = options.page_break_policy

    # 1. Sauts hors du corps du document (cellules, zones de texte) : jamais voulus.
    if policy != "all":
        for p_el in list(body.iter(W_P)):
            if p_el.getparent() is not body and page_break_runs(p_el):
                report.removed_page_breaks += _drop_page_breaks(p_el)

    # 2. Sauts au niveau du corps.
    kids = [k for k in body if k.tag != W_SECTPR]
    holders = [i for i, k in enumerate(kids)
               if k.tag == W_P and (page_break_runs(k) or has_page_break_before(k))]
    if not holders:
        return

    def segment_blank(start: int, stop: int) -> bool:
        return all(is_blank_block(k) for k in kids[start:stop])

    last_kept = -1
    removed_holders: list = []
    for pos, idx in enumerate(holders):
        holder = kids[idx]
        nxt_idx = holders[pos + 1] if pos + 1 < len(holders) else len(kids)
        own_text = bool(paragraph_text(holder).strip()) or has_visual(holder)
        before_blank = segment_blank(last_kept + 1, idx) and not own_text
        after_blank = segment_blank(idx + 1, nxt_idx)
        is_first_break = last_kept == -1 and pos == 0
        cover_like = is_first_break and any(
            k.tag == W_TBL or any(e.tag in {qn("w:drawing"), qn("w:pict")} for e in k.iter())
            for k in kids[:idx]
        )
        if policy == "all":
            keep = True
        elif policy == "none":
            keep = False
        else:
            keep = cover_like and not before_blank and not after_blank
        if keep:
            last_kept = idx
            report.kept_page_breaks += 1
            if holder.tag == W_P and not paragraph_text(holder).strip() and not has_visual(holder):
                nxt = _next_block(holder)
                if (nxt is not None and nxt.tag == W_P and not has_section_break(nxt)
                        and not is_blank_paragraph(nxt) and page_break_runs(holder)
                        and len(page_break_runs(holder)) == 1):
                    # « saut de page avant » sur le paragraphe suivant : plus de ligne vide
                    # en haut de la page suivante.
                    _set_page_break_before(nxt)
                    _drop_page_breaks(holder)
        else:
            report.removed_page_breaks += _drop_page_breaks(holder)
            removed_holders.append(holder)

    # 3. Titres de continuation (« … — SUITE ») devenus faux dès que la page n'est plus forcée.
    if options.remove_continuation_headings and policy != "all":
        for holder in removed_holders:
            heading = holder if not is_blank_paragraph(holder) else _next_block(holder)
            if heading is None or heading.tag != W_P:
                continue
            text = paragraph_text(heading).strip()
            match = CONTINUATION_RE.match(text)
            if match and match.group("base").strip() and len(text) < 90:
                report.removed_headings.append(text)
                heading.getparent().remove(heading)


# --------------------------------------------------------------------------- #
# Sauts de section
# --------------------------------------------------------------------------- #
def _section_signature(sect_pr) -> tuple:
    sig = []
    for child in sect_pr:
        if child.tag == qn("w:type"):
            continue
        sig.append((child.tag, tuple(sorted((k, v) for k, v in child.attrib.items()))))
    return tuple(sig)


def _remove_section_break(holder, own_blank: bool) -> None:
    """Retire le saut de section ; le paragraphe n'est supprimé que s'il est vide."""
    if own_blank:
        holder.getparent().remove(holder)
    else:
        ppr = holder.find(W_PPR)
        ppr.remove(ppr.find(W_SECTPR))


def process_section_breaks(document, report: LayoutReport) -> None:
    body = document.element.body
    final_sect = body.find(W_SECTPR)
    if final_sect is None:
        return
    kids = [k for k in body if k.tag != W_SECTPR]
    holders = [i for i, k in enumerate(kids) if k.tag == W_P and has_section_break(k)]
    for pos in reversed(range(len(holders))):
        idx = holders[pos]
        holder = kids[idx]
        sect = holder.find(W_PPR).find(W_SECTPR)
        prev_idx = holders[pos - 1] if pos > 0 else -1
        following = holders[pos + 1] if pos + 1 < len(holders) else len(kids)
        next_sect = (kids[following].find(W_PPR).find(W_SECTPR)
                     if following < len(kids) else final_sect)
        own_blank = is_blank_paragraph_ignoring_section(holder)
        section_blank = own_blank and all(is_blank_block(k) for k in kids[prev_idx + 1:idx])
        next_blank = all(is_blank_block(k) for k in kids[idx + 1:following])
        same = _section_signature(sect) == _section_signature(next_sect)
        if section_blank and same:
            _remove_section_break(holder, own_blank)
            report.removed_sections += 1
        elif next_blank and following == len(kids) and not same:
            # dernière section vide avec d'autres propriétés : ne pas forcer une page blanche
            node = next_sect.find(qn("w:type"))
            if node is None:
                node = next_sect.makeelement(qn("w:type"), {})
                next_sect.insert(0, node)
            node.set(qn("w:val"), "continuous")
            report.warnings.append("Section finale vide : type de section mis à « continu » pour éviter une page blanche.")
        elif next_blank and same and following == len(kids):
            _remove_section_break(holder, own_blank)
            report.removed_sections += 1
        elif section_blank:
            report.warnings.append("Section vide conservée : ses propriétés de page diffèrent de la suivante.")


def is_blank_paragraph_ignoring_section(p_el) -> bool:
    return not (paragraph_text(p_el).strip() or has_visual(p_el) or _has_decoration(p_el))


# --------------------------------------------------------------------------- #
# Sections : retrait des sections vidées, sections de « suite » sans saut de page
# --------------------------------------------------------------------------- #
@dataclass
class Section:
    holder: object          # paragraphe porteur du sectPr, None pour la dernière section
    blocks: list            # blocs du corps (paragraphes / tableaux), porteur compris
    key: object = None      # identité d'origine (paragraphe porteur ou "final")

    def __post_init__(self):
        if self.key is None:
            self.key = self.holder if self.holder is not None else "final"


def split_sections(document) -> list[Section]:
    body = document.element.body
    sections: list[Section] = []
    cur: list = []
    for k in body:
        if k.tag == W_SECTPR:
            continue
        cur.append(k)
        if k.tag == W_P and has_section_break(k):
            sections.append(Section(k, cur))
            cur = []
    sections.append(Section(None, cur))
    return sections


def section_sectpr(document, section: Section):
    if section.holder is not None:
        return section.holder.find(W_PPR).find(W_SECTPR)
    return document.element.body.find(W_SECTPR)


def _blocks_have_text(blocks: list) -> bool:
    return any(_deep_text(b) for b in blocks)


def snapshot_section_text(document) -> dict:
    """Pour chaque section (clé : paragraphe porteur, ou "final") : contient-elle du texte ?
    À appeler AVANT de remplir le template."""
    return {(s.holder if s.holder is not None else "final"): _blocks_have_text(s.blocks)
            for s in split_sections(document)}


_REF_TAGS = (qn("w:headerReference"), qn("w:footerReference"))


def _move_header_refs(src_sect, dst_sect) -> None:
    """En-têtes / pieds de page : une section sans référence hérite de la précédente. Si on supprime
    une section, ses références passent à la suivante (sinon elle changerait d'en-tête)."""
    if src_sect is None or dst_sect is None:
        return
    have = {(c.tag, c.get(qn("w:type"))) for c in dst_sect if c.tag in _REF_TAGS}
    for ref in [c for c in src_sect if c.tag in _REF_TAGS]:
        if (ref.tag, ref.get(qn("w:type"))) not in have:
            dst_sect.insert(0, ref)


def remove_emptied_sections(document, had_text: dict, report: LayoutReport) -> None:
    """Supprime les sections qui avaient du texte dans le template et n'en ont plus une fois rempli
    (typiquement les pages d'expériences du template en trop) : leur contenu restant (filets, icônes,
    formes) et leur saut de section partent avec elles. C'est ce qui évite les pages blanches dont le
    nombre dépendait du template et non du contenu du candidat."""
    body = document.element.body
    sections = split_sections(document)
    for pos in reversed(range(len(sections))):
        sec = sections[pos]
        if not had_text.get(sec.key) or _blocks_have_text(sec.blocks):
            continue
        if len(sections) == 1:
            return
        if sec.holder is None:
            # dernière section : la précédente devient la dernière (son sectPr passe en fin de corps)
            prev = sections[pos - 1]
            prev_sect = prev.holder.find(W_PPR).find(W_SECTPR)
            final = body.find(W_SECTPR)
            for blk in sec.blocks:
                body.remove(blk)
            prev_sect.getparent().remove(prev_sect)
            if final is not None:
                body.remove(final)
            body.append(prev_sect)
            holder_removed = False
            if _is_blank_after_strip(prev.holder):
                body.remove(prev.holder)
                holder_removed = True
            sections.pop()
            sections[pos - 1] = Section(None, [b for b in prev.blocks if not (holder_removed and b is prev.holder)],
                                        key=prev.key)
        else:
            nxt = sections[pos + 1]
            _move_header_refs(section_sectpr(document, sec), section_sectpr(document, nxt))
            for blk in sec.blocks:
                if blk.getparent() is body:
                    body.remove(blk)
            sections.pop(pos)
        report.removed_sections += 1


def _is_blank_after_strip(p_el) -> bool:
    return not (paragraph_text(p_el).strip() or has_visual(p_el) or _has_decoration(p_el))


def make_sections_continuous(document, should_flow, report: LayoutReport) -> None:
    """Une section qui ne fait que POURSUIVRE la précédente (sa première ligne est une donnée, pas un
    titre de page) démarre sur la même page : la pagination suit le contenu et non le découpage du
    template. `should_flow(section_blocks) -> bool` décide pour chaque section après la première."""
    for sec in split_sections(document)[1:]:
        if not should_flow(sec.blocks):
            continue
        sect = section_sectpr(document, sec)
        if sect is None:
            continue
        node = sect.find(qn("w:type"))
        if node is not None and node.get(qn("w:val")) == "continuous":
            continue
        if node is None:
            node = sect.makeelement(qn("w:type"), {})
            sect.insert(0, node)
        node.set(qn("w:val"), "continuous")
        report.warnings.append("Section de suite fusionnée dans la page précédente (pagination selon le contenu).")


# --------------------------------------------------------------------------- #
# Espacements
# --------------------------------------------------------------------------- #
def _spacing_value(ppr, attr: str):
    if ppr is None:
        return None
    spacing = ppr.find(qn("w:spacing"))
    if spacing is None:
        return None
    if spacing.get(qn(f"w:{attr}Autospacing")) in ("1", "true", "on"):
        return 280  # ≈ 14 pt, valeur HTML « auto » de Word
    raw = spacing.get(qn(f"w:{attr}"))
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


def _effective_gap(p_el, attr: str, styles: dict, default_style_id, doc_default) -> int:
    value = _spacing_value(p_el.find(W_PPR), attr)
    if value is not None:
        return value
    ppr = p_el.find(W_PPR)
    pstyle = ppr.find(qn("w:pStyle")) if ppr is not None else None
    sid = pstyle.get(qn("w:val")) if pstyle is not None else default_style_id
    seen = set()
    while sid and sid not in seen and sid in styles:
        seen.add(sid)
        style = styles[sid]
        value = _spacing_value(style.find(W_PPR), attr)
        if value is not None:
            return value
        based = style.find(qn("w:basedOn"))
        sid = based.get(qn("w:val")) if based is not None else None
    return doc_default.get(attr, 0)


def cap_spacing(document, roots: list, max_pt: float, report: LayoutReport) -> None:
    cap = int(max_pt * 20)
    styles_el = document.styles.element
    styles = {s.get(qn("w:styleId")): s for s in styles_el.findall(qn("w:style"))}
    default_style_id = next(
        (sid for sid, s in styles.items()
         if s.get(qn("w:type")) == "paragraph" and s.get(qn("w:default")) in ("1", "true")), None)
    doc_default = {}
    sp = styles_el.find(qn("w:docDefaults"))
    if sp is not None:
        node = sp.find(f"{qn('w:pPrDefault')}/{qn('w:pPr')}/{qn('w:spacing')}")
        if node is not None:
            for attr in ("before", "after"):
                try:
                    doc_default[attr] = int(node.get(qn(f"w:{attr}"), 0))
                except ValueError:
                    pass
    for root in roots:
        for p_el in root.iter(W_P):
            if is_blank_paragraph(p_el) and p_el.find(W_PPR) is not None:
                spacing = p_el.find(W_PPR).find(qn("w:spacing"))
                if spacing is not None and spacing.get(qn("w:lineRule")) == "exact":
                    continue  # déjà réduit
            for attr in ("before", "after"):
                if _effective_gap(p_el, attr, styles, default_style_id, doc_default) > cap:
                    spacing = p_el.get_or_add_pPr().get_or_add_spacing()
                    for suffix in ("Autospacing", "Lines"):
                        spacing.attrib.pop(qn(f"w:{attr}{suffix}"), None)
                    spacing.set(qn(f"w:{attr}"), str(cap))
                    report.capped_spacings += 1
        for tc_mar in root.iter(qn("w:tcMar")):
            for edge in ("top", "bottom"):
                node = tc_mar.find(qn(f"w:{edge}"))
                if node is not None:
                    try:
                        if int(node.get(qn("w:w"), 0)) > cap:
                            node.set(qn("w:w"), str(cap))
                            report.capped_spacings += 1
                    except ValueError:
                        pass


# --------------------------------------------------------------------------- #
# Fin de document
# --------------------------------------------------------------------------- #
def finalize_tail(document, report: LayoutReport) -> None:
    """Évite la page blanche finale : plus de paragraphes vides en queue, dernier paragraphe
    obligatoire (après un tableau) réduit à 1 pt, aucun saut de page en fin de document."""
    body = document.element.body
    kids = [k for k in body if k.tag != W_SECTPR]
    while kids and kids[-1].tag == W_P and is_blank_paragraph(kids[-1]):
        if len(kids) >= 2 and kids[-2].tag == W_TBL:
            collapse_paragraph(kids[-1])  # obligatoire après un tableau final
            report.collapsed_paragraphs += 1
            return
        body.remove(kids[-1])
        report.removed_blank_paragraphs += 1
        kids.pop()
    if kids and kids[-1].tag == W_TBL:
        p_el = body.makeelement(W_P, {})
        sect = body.find(W_SECTPR)
        if sect is not None:
            sect.addprevious(p_el)
        else:
            body.append(p_el)
        collapse_paragraph(p_el)
        report.collapsed_paragraphs += 1
    elif kids and kids[-1].tag == W_P:
        # saut en fin de dernier paragraphe = page blanche ; « saut avant » = voulu, on le garde
        report.removed_page_breaks += _drop_break_runs(kids[-1])


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def layout_roots(document) -> list:
    roots = [document.element.body]
    seen = set()
    for section in document.sections:
        for hf in (section.header, section.footer):
            if hf.is_linked_to_previous:
                continue
            el = hf._element
            if id(el) not in seen:
                seen.add(id(el))
                roots.append(el)
    return roots


def apply_layout_policy(document, options: LayoutOptions | None = None, protected: set | None = None) -> LayoutReport:
    """`protected` : paragraphes vides à ne jamais supprimer ni réduire (espaceurs voulus par le template)."""
    options = options or LayoutOptions()
    report = LayoutReport()
    process_page_breaks(document, options, report)
    process_section_breaks(document, report)
    roots = layout_roots(document)
    clean_blank_paragraphs(roots, report, protected)
    if options.max_paragraph_gap_pt is not None:
        cap_spacing(document, roots, options.max_paragraph_gap_pt, report)
    finalize_tail(document, report)
    return report
