"""
placeholder_labeler.py — étiquetage DÉTERMINISTE des blocs d'un template à marqueurs [ENTRE CROCHETS].

Pour un template construit sur le modèle fourni par l'application ([NOM PRÉNOM], [ENTREPRISE 1],
[COMPÉTENCE 3], [Responsabilité ou réalisation principale]...), le rôle de chaque bloc est écrit dans le
template lui-même : inutile (et risqué) de le faire deviner à un LLM. Ce module produit les mêmes
étiquettes que le LLM (voir LABELING_PROMPT dans groq_service.py), sans appel réseau, de façon
reproductible.

Contrat : `label_by_placeholders(blocks)` renvoie {id: étiquette} si TOUS les blocs ont pu être
classés avec certitude, sinon None (l'appelant retombe alors sur le LLM). Aucune étiquette n'est
devinée.
"""

from __future__ import annotations

import re
import unicodedata

HEADINGS = {
    "profil express", "synthèse", "en chiffres", "parcours", "expériences professionnelles",
    "formation", "formation et compétences", "compétences", "compétences clés", "langues",
    "certifications", "informations complémentaires", "méthodes et outils", "domaines métier",
    "domaine", "compétences / outils", "environnement", "environnement :", "contact",
    "summary", "profile", "skills", "key skills", "education", "experience",
    "professional experience", "work experience", "languages",
}
TOKEN_RE = re.compile(r"\[([^\]]+)\]")


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip().upper()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).casefold()


def _num(token: str) -> int | None:
    m = re.search(r"(\d+)\s*$", token)
    return int(m.group(1)) if m else None


def _is_heading(text: str) -> bool:
    n = _norm(text)
    if n in HEADINGS or n.startswith("expériences professionnelles") or n.startswith("©"):
        return True
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and text.strip() == text.strip().upper() and "[" not in text and len(text) <= 60


def label_by_placeholders(blocks: list[dict]) -> dict[str, str] | None:
    labels: dict[str, str] = {}
    section = ""
    in_exp = False
    exp_idx = -1
    bullet_j = 0
    role_done: set[int] = set()
    counters: dict[tuple[str, str], int] = {}
    skill_row = -1

    def next_count(kind: str) -> int:
        # Les compteurs repartent de 0 à CHAQUE titre de section : la formation du bandeau latéral et la
        # formation détaillée de la page 4 sont deux listes distinctes (chacune numérotée depuis 0).
        key = (kind, "")
        counters[key] = counters.get(key, -1) + 1
        return counters[key]

    for block in blocks:
        bid, text = str(block["id"]), str(block.get("text", "")).strip()
        tokens = TOKEN_RE.findall(text)

        if not tokens:
            if _is_heading(text):
                labels[bid] = "KEEP"
                n = _norm(text)
                section = n
                counters.clear()
                if not n.startswith("expériences professionnelles"):
                    in_exp = False
                continue
            return None  # texte libre : probablement des données réelles d'un ancien candidat

        folded = [_fold(t) for t in tokens]
        first = folded[0]

        # ---- marqueurs multiples dans un même bloc ------------------------------------------
        if len(tokens) >= 2:
            fs = " ".join(folded)
            numbered = re.search(r"ENTREPRISE\s*(\d+)", fs)
            if "PERIODE" in fs and numbered:
                # « [ENTREPRISE 2] — [PÉRIODE] » : en-tête d'une expérience du détail (pas d'un résumé)
                exp_idx = int(numbered.group(1)) - 1
                bullet_j, in_exp = 0, True
                labels[bid] = f"EXP_LINE:{exp_idx}"
            elif "PERIODE" in fs and "ENTREPRISE" in fs and "POSTE" in fs:
                labels[bid] = f"EXP_HEADER:{next_count('EXP_HEADER')}"
            elif "ANNEE" in fs and ("DIPLOME" in fs or "ETABLISSEMENT" in fs):
                labels[bid] = f"EDU_LINE:{next_count('EDU')}"
            elif "LANGUE" in fs and "NIVEAU" in fs:
                labels[bid] = f"LANG:{next_count('LANG')}"
            elif all(any(k in f for k in ("TELEPHONE", "EMAIL", "LOCALISATION")) for f in folded):
                labels[bid] = "CONTACT_LINE"
            elif "DOMAINE METIER" in fs:
                labels[bid] = "SECTORS"
            elif any(any(k in f for k in ("NOM", "TELEPHONE", "EMAIL", "LOCALISATION", "LINKEDIN", "INTITULE"))
                     for f in folded):
                labels[bid] = "MIXED_LINE"
            else:
                return None
            continue

        # ---- un seul marqueur ---------------------------------------------------------------
        t = first
        if t.startswith("ENTREPRISE"):
            n = _num(t)
            exp_idx = (n - 1) if n else exp_idx + 1
            bullet_j, in_exp = 0, True
            labels[bid] = f"EXP_COMPANY:{exp_idx}"
        elif t.startswith("INTITULE DU POSTE") or t == "POSTE":
            if in_exp and exp_idx not in role_done:
                role_done.add(exp_idx)
                labels[bid] = f"EXP_ROLE:{exp_idx}"
            else:
                labels[bid] = "TITLE"
        elif t.startswith("INTITULE DU ROLE"):
            labels[bid] = "TITLE"
        elif t.startswith("NOM PRENOM") or t.startswith("NOM DU CANDIDAT") or t == "NOM":
            labels[bid] = "NAME"
        elif t.startswith("TELEPHONE"):
            labels[bid] = "PHONE"
        elif t.startswith("EMAIL") or t.startswith("E-MAIL"):
            labels[bid] = "EMAIL"
        elif t.startswith("LOCALISATION"):
            labels[bid] = "LOCATION"
        elif t.startswith("LINKEDIN"):
            labels[bid] = "LINKEDIN"
        elif t.startswith("SPECIALITE"):
            labels[bid] = "SPECIALITY"
        elif t.startswith("SECTEURS"):
            labels[bid] = "SECTORS"
        elif t.startswith("NOMBRE"):
            labels[bid] = "YEARS"
        elif t.startswith("COMPETENCE ") and _num(t) is not None:
            labels[bid] = f"KEY_SKILL:{_num(t) - 1}"
        elif t.startswith("RESUME"):
            labels[bid] = "SUMMARY"
        elif re.match(r"X \w+", t):
            labels[bid] = f"FIG:{next_count('FIG')}"
        elif t.startswith("NOM DU PROJET"):
            labels[bid] = f"EXP_PROJECT:{exp_idx}" if in_exp else None
        elif t.startswith("SECTEUR / DOMAINE"):
            labels[bid] = f"EXP_DOMAIN:{exp_idx}" if in_exp else None
        elif t.startswith(("RESPONSABILITE", "RESULTAT", "METHODE DE TRAVAIL")) and in_exp:
            labels[bid] = f"EXP_BULLET:{exp_idx}.{bullet_j}"
            bullet_j += 1
        elif t.startswith("TECHNOLOGIES") and in_exp:
            labels[bid] = f"EXP_ENV:{exp_idx}"
        elif t.startswith("DOMAINE ") and _num(t) is not None:
            skill_row = _num(t) - 1
            labels[bid] = f"SKILL_CAT:{skill_row}"
        elif t.startswith("COMPETENCES, OUTILS"):
            labels[bid] = f"SKILL_ITEMS:{max(skill_row, 0)}"
        elif t.startswith("LANGUE"):
            labels[bid] = f"LANG:{next_count('LANG')}"
        elif t.startswith(("METHODE /", "OUTIL DE GESTION", "METHODE DE RECETTE")):
            labels[bid] = "BLANK"  # le modèle de données n'a pas de champ « méthodes » : jamais inventé
        elif t.startswith("REFERENCE"):
            labels[bid] = "BLANK"  # référence de mission : donnée absente du CV
        elif "CABINET" in t or t.startswith("LOGO"):
            labels[bid] = "KEEP"  # marque du cabinet : propre au template, jamais remplie
        else:
            return None
        if labels[bid] is None:
            return None
    return labels
