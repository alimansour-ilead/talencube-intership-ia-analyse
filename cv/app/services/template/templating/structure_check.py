"""structure_check.py — le CV final suit-il la structure du template ?

Contrôle simple et vérifiable, sans LLM : on compare les TITRES FIXES (texte en majuscules) et les
en-têtes / pieds de page du template et du document généré.

- les titres du document final doivent apparaître dans le même ORDRE que dans le template ;
- aucun titre qui n'existe pas dans le template ;
- un titre du template absent du résultat doit avoir été retiré faute de données (rapporté par le
  remplissage), sinon c'est signalé ;
- les en-têtes et pieds de page du template sont conservés.

Ce n'est pas une preuve de mise en page identique (voir le contrôle PDF dans pagination.py), mais cela
détecte les écarts de structure : section ajoutée hors du template, ordre modifié, titre perdu.
"""

from __future__ import annotations

import re
from io import BytesIO

from docx import Document
from docx.oxml.ns import qn

W_P, W_T = qn("w:p"), qn("w:t")


def _is_heading(text: str) -> bool:
    t = text.strip()
    return 3 <= len(t) <= 60 and t == t.upper() and any(c.isalpha() for c in t) and not t.endswith(":")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold())


def _paragraph_text(p_el) -> str:
    return "".join(t.text or "" for t in p_el.xpath("./w:r/w:t | ./w:hyperlink/w:r/w:t"))


def body_headings(document) -> list[str]:
    seen, out = set(), []
    for p in document.element.body.iter(W_P):
        if p in seen:
            continue
        seen.add(p)
        # une copie mc:Fallback répète le texte du mc:Choice
        if any(a.tag.endswith("}Fallback") for a in p.iterancestors()):
            continue
        text = _paragraph_text(p)
        if _is_heading(text):
            out.append(text.strip())
    return out


def header_footer_texts(document) -> list[str]:
    texts, seen = [], set()
    for section in document.sections:
        for hf in (section.header, section.footer):
            if id(hf._element) in seen:
                continue
            seen.add(id(hf._element))
            for p in hf._element.iter(W_P):
                t = _paragraph_text(p).strip()
                if t:
                    texts.append(t)
    return texts


def check_structure(template_bytes: bytes, output_bytes: bytes, removed_headings: list[str] | None = None,
                    fixed_headings: list[str] | None = None) -> list[str]:
    """Liste de messages (vide si la structure est conforme).

    `fixed_headings` : titres fixes du template dans l'ordre (étiquetés KEEP par le remplissage). Sans
    cette liste, on prend les titres en majuscules du template qui ne sont pas des marqueurs [..]."""
    tpl, out = Document(BytesIO(template_bytes)), Document(BytesIO(output_bytes))
    removed = {_norm(h) for h in (removed_headings or []) if h}
    if fixed_headings is None:
        fixed_headings = [h for h in body_headings(tpl) if "[" not in h]
    tpl_h = list(fixed_headings)
    out_h: list[str] = []
    for h in body_headings(out):
        if not out_h or _norm(out_h[-1]) != _norm(h):
            out_h.append(h)
    messages: list[str] = []

    tpl_norm = [_norm(h) for h in tpl_h]
    pos = -1
    for h in out_h:
        n = _norm(h)
        if n not in tpl_norm:
            continue          # texte en majuscules qui n'est pas un titre du template (nom d'entreprise, sigle…)
        later = [i for i in range(pos + 1, len(tpl_norm)) if tpl_norm[i] == n]
        if not later:
            messages.append(f"Ordre des titres différent du template : « {h} ».")
        else:
            pos = later[0]
    out_norm = {_norm(h) for h in out_h}
    for h in tpl_h:
        if _norm(h) not in out_norm and _norm(h) not in removed:
            messages.append(f"Titre du template manquant dans le CV : « {h} ».")

    out_hf = {_norm(t) for t in header_footer_texts(out)}
    for t in header_footer_texts(tpl):
        if "[" in t:
            continue          # marqueur [..] : champ à remplir, pas un texte du cabinet
        if _norm(t) not in out_hf:
            messages.append(f"En-tête / pied de page du template modifié : « {t[:50]} ».")
    return messages
