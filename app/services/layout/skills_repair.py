"""skills_repair.py — réétiquette la grille « COMPÉTENCES » d'un template quand les étiquettes de l'exemple sont fausses.

Le LLM d'étiquetage numérote parfois la grille de façon incohérente (SKILLS_ALL répété sur 7 cases, SKILL_CAT:0 sans
SKILL_ITEMS:0…). Résultat : les catégories ne se remplissent pas et la section disparaît du CV final.
La grille est une table dont chaque ligne contient une catégorie (1re cellule) et ses outils (dernière cellule) :
on relit donc la STRUCTURE, pas les numéros. Chaque ligne à deux cellules de texte ou plus reçoit SKILL_CAT:k et
SKILL_ITEMS:k (k = rang de la ligne) ; les autres étiquettes de compétences de la table passent en BLANK.
"""
from __future__ import annotations

from docx.oxml.ns import qn

W_P, W_T, W_TR, W_TC, W_TBL = qn("w:p"), qn("w:t"), qn("w:tr"), qn("w:tc"), qn("w:tbl")
SKILL_KINDS = {"SKILL_CAT", "SKILL_ITEMS", "SKILL_LINE", "SKILLS_ALL", "SKILL"}


def _text(el) -> str:
    return "".join(t.text or "" for t in el.iter(W_T)).strip()


def _kind(label: str, parse) -> str:
    parsed = parse(label or "")
    return parsed[0] if parsed else ""


def repair_skill_grid(document, elabel: dict, report, parse_label) -> bool:
    changed = False
    for tbl in document.element.body.iter(W_TBL):
        if tbl.getparent() is not None and tbl.getparent().tag == W_TC:
            continue                                     # table imbriquée : on ne touche pas
        labeled = [p for p in tbl.iter(W_P) if _kind(elabel.get(p, ""), parse_label) in SKILL_KINDS]
        if len(labeled) < 2:
            continue
        rows = []
        for tr in tbl.findall(W_TR):
            cells = [tc for tc in tr.findall(W_TC) if _text(tc)]
            has_skill_label = any(_kind(elabel.get(p, ""), parse_label) in SKILL_KINDS for p in tr.iter(W_P))
            if len(cells) >= 2 and has_skill_label:       # la ligne d'en-tête (« Domaine | Outils ») est ignorée
                first = next(p for p in cells[0].iter(W_P) if _text(p))
                last = next(p for p in cells[-1].iter(W_P) if _text(p))
                rows.append((first, last))
        if len(rows) < 2:
            continue
        new = {}
        for k, (cat, items) in enumerate(rows):
            new[cat] = f"SKILL_CAT:{k}"
            new[items] = f"SKILL_ITEMS:{k}"
        for p in labeled:
            if p not in new:
                new[p] = "BLANK"
        if all(elabel.get(p) == lab for p, lab in new.items()):
            continue
        elabel.update(new)
        changed = True
    if changed:
        report.warnings.append("Compétences : étiquettes de la grille corrigées d'après sa structure (catégorie / outils).")
    return changed
