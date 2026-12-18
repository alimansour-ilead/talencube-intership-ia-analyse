"""derived_figures.py — tableau « EN CHIFFRES » alimenté par des COMPTAGES vérifiables du CV.

Le LLM ne peut proposer que des chiffres écrits dans la source (règle de fidélité : aucun chiffre
inventé). Résultat fréquent : aucun chiffre, donc le tableau du template disparaissait. On le complète ici,
en Python, avec des comptages de ce que le CV final contient réellement (nombre d'expériences, de
technologies, de formations, de langues) : chaque valeur se vérifie en comptant les lignes du CV.
Aucune durée ni aucun volume n'est calculé ou estimé.
"""

from __future__ import annotations

import re

MAX_FIGURES = 6


def _count(n: int, singular: str, plural: str) -> dict:
    """Le nombre seul en grand (une case de tableau étroite ne doit pas passer à la ligne), le nom dessous."""
    return {"value": str(n), "label": singular if n == 1 else plural}


def _distinct(items) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = re.sub(r"\s+", " ", str(it).strip().casefold())
        if key and key not in seen:
            seen.add(key)
            out.append(str(it).strip())
    return out


def derive_key_figures(cv) -> list[dict]:
    """Chiffres à ajouter à `cv.key_figures` (liste de {"value", "label"}), sans doublon de sens."""
    existing = " ".join(f"{k.value} {k.label}" for k in cv.key_figures).casefold()
    figures: list[dict] = []

    years = (cv.experience_years or "").strip()
    if years and "expérience" not in existing and "experience" not in existing:
        value = re.sub(r"\s*d['’]\s*exp[ée]rience.*$", "", years, flags=re.IGNORECASE).strip()
        if value:
            figures.append({"value": value, "label": "d'expérience"})

    n_exp = len(cv.experiences)
    if n_exp:
        figures.append(_count(n_exp, "expérience professionnelle", "expériences professionnelles"))

    skills = list(cv.skills) + list(cv.key_skills)
    for cat in cv.skills_by_category:
        skills += [x for x in re.split(r"[,;·•]\s*", cat.items) if x.strip()]
    n_skills = len(_distinct(skills))
    if n_skills:
        figures.append(_count(n_skills, "compétence technique", "compétences techniques"))

    if cv.education:
        figures.append(_count(len(cv.education), "formation", "formations"))
    if cv.languages:
        figures.append(_count(len(cv.languages), "langue", "langues"))
    if cv.certifications:
        figures.append(_count(len(cv.certifications), "certification", "certifications"))
    return figures


def with_derived_key_figures(cv):
    """Copie de `cv` dont key_figures est complété jusqu'à MAX_FIGURES. Retourne (cv, nombre ajouté)."""
    room = MAX_FIGURES - len(cv.key_figures)
    if room <= 0:
        return cv, 0
    extra = derive_key_figures(cv)[:room]
    if not extra:
        return cv, 0
    new = cv.model_copy(deep=True)
    new.key_figures = list(new.key_figures) + [type(new.key_figures[0])(**e) if new.key_figures else
                                               _make_figure(cv, e) for e in extra]
    return new, len(extra)


def _make_figure(cv, data: dict):
    from app.services.generator.ai.groq_service import KeyFigure  # noqa: PLC0415
    return KeyFigure(**data)


# --------------------------------------------------------------------------- #
# Années d'expérience : chiffre rond calculé à partir des périodes
# --------------------------------------------------------------------------- #
import unicodedata  # noqa: E402
from datetime import date  # noqa: E402

_MONTHS = {
    "janv": 1, "jan": 1, "fevr": 2, "fev": 2, "feb": 2, "mars": 3, "mar": 3, "avr": 4, "apr": 4, "mai": 5, "may": 5,
    "juin": 6, "jun": 6, "juil": 7, "jul": 7, "aout": 8, "aug": 8, "sept": 9, "sep": 9, "oct": 10, "nov": 11,
    "dec": 12,
}
_PRESENT_RE = re.compile(r"pr[eé]sent|aujourd|en cours|actuel|current|now|ce jour", re.IGNORECASE)
_DATE_RE = re.compile(r"(?:(?P<m>[A-Za-zéèêûôîàç\.]{3,9})\.?\s+)?(?P<y>(?:19|20)\d{2})")


def _strip(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def _month_index(year: int, month: int) -> int:
    return year * 12 + month - 1


def parse_period_months(period: str, today: date | None = None) -> tuple[int, int] | None:
    """« Janv. 2011 – Déc. 2013 », « 2004 - 2008 », « Août 2023 – Présent » → (mois début, mois fin) inclus."""
    today = today or date.today()
    if not period:
        return None
    parts = re.split(r"\s*[–—-]\s*|\s+(?:à|a|to)\s+", period.strip(), maxsplit=1)
    ends = []
    for k, part in enumerate(parts[:2]):
        if _PRESENT_RE.search(part):
            ends.append(_month_index(today.year, today.month))
            continue
        m = _DATE_RE.search(part)
        if not m:
            return None
        month = None
        if m.group("m"):
            month = _MONTHS.get(_strip(m.group("m")).rstrip("."))
        if month is None:
            month = 1 if k == 0 else 12
        ends.append(_month_index(int(m.group("y")), month))
    if len(ends) == 1:
        ends.append(ends[0] + 11 if len(parts) == 1 else ends[0])
    return (ends[0], ends[1]) if ends[1] >= ends[0] else None


def total_experience_years(cv, today: date | None = None) -> int | None:
    """Années d'expérience cumulées (chevauchements comptés une fois), arrondies à l'année inférieure.
    Le bloc « Expériences antérieures » n'est pas compté. Retourne None si aucune période n'est exploitable."""
    spans, coarse = [], []
    for exp in cv.experiences:
        if re.search(r"ant[eé]rieur|earlier|previous", exp.role or "", re.IGNORECASE):
            continue
        span = parse_period_months(exp.period or "", today)
        if not span:
            continue
        # période « 2007 – 2008 » (années seules) : ancienne expérience annexe si des périodes datées au mois existent
        has_month = bool(re.search(r"[A-Za-zéûô]{3,}\.?\s+(?:19|20)\d{2}", exp.period or ""))
        (spans if has_month else coarse).append((span, exp))
    if spans and coarse:
        main_start = min(s[0] for s, _ in spans)
        coarse = [(s, e) for s, e in coarse if s[0] >= main_start]    # on écarte celles qui précèdent la carrière principale
    spans = [s for s, _ in spans] + [s for s, _ in coarse]
    if not spans:
        return None
    spans.sort()
    total, (cur_s, cur_e) = 0, spans[0]
    for s, e in spans[1:]:
        if s <= cur_e + 1:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s + 1
            cur_s, cur_e = s, e
    total += cur_e - cur_s + 1
    return total // 12


_YEARS_TEXT_RE = re.compile(r"(?:plus\s+de\s+|\+\s*|over\s+|more\s+than\s+)?\b(\d{1,2})\s*\+?\s*(ans|years)\b", re.IGNORECASE)


_MONTH_PAT = (r"(?:janv|f[ée]vr?|mars|avr|mai|juin|juil|ao[uû]t?|sept|oct|nov|d[ée]c|jan|feb|mar|apr|jun|jul|aug|sep|dec)"
              r"[a-zéû]*\.?")
_SRC_PERIOD_RE = re.compile(
    rf"({_MONTH_PAT}\s+(?:19|20)\d{{2}})\s*(?:[–—-]|à|to)\s*({_MONTH_PAT}\s+(?:19|20)\d{{2}}|pr[ée]sent|aujourd.hui|"
    r"en cours|ce jour|actuel|current|now)", re.IGNORECASE)


def total_years_from_source(source_texts, today: date | None = None) -> int | None:
    """Années d'expérience cumulées d'après les périodes DATÉES AU MOIS du CV source (indépendant des erreurs du modèle :
    périodes décalées ou omises). Chevauchements comptés une fois. None si aucune période exploitable."""
    spans = []
    for text in source_texts or []:
        for m in _SRC_PERIOD_RE.finditer(text or ""):
            span = parse_period_months(f"{m.group(1)} - {m.group(2)}", today)
            if span:
                spans.append(span)
    if not spans:
        return None
    spans.sort()
    total, (cur_s, cur_e) = 0, spans[0]
    for s_, e_ in spans[1:]:
        if s_ <= cur_e + 1:
            cur_e = max(cur_e, e_)
        else:
            total += cur_e - cur_s + 1
            cur_s, cur_e = s_, e_
    total += cur_e - cur_s + 1
    return total // 12


def with_computed_experience_years(cv, today: date | None = None, source_texts=None):
    """Remplace « plus de 15 ans » par le total calculé (ex. 18 ans) dans experience_years, les chiffres clés et le
    résumé, si le total calculé est supérieur au chiffre annoncé. Retourne (cv, total ou None)."""
    total = total_years_from_source(source_texts, today) or total_experience_years(cv, today)
    stated = _YEARS_TEXT_RE.search(cv.experience_years or "")
    if total is None or total < 1 or (stated and total <= int(stated.group(1))):
        return cv, None
    new = cv.model_copy(deep=True)
    unit = "years" if re.search(r"years", cv.experience_years or "", re.IGNORECASE) else "ans"
    new.experience_years = f"{total} {unit}" + (" d'expérience" if unit == "ans" else " of experience")

    old = int(stated.group(1)) if stated else None

    def fix(text: str) -> str:
        # seul l'ancien total est remplacé : « 5 ans de Kubernetes » reste inchangé
        return _YEARS_TEXT_RE.sub(
            lambda m: f"{total} {m.group(2).lower()}" if old is None or int(m.group(1)) == old else m.group(0), text)

    for fig in new.key_figures:
        if old is not None and re.fullmatch(rf"{old}\s*\+", (fig.value or "").strip()):
            fig.value = f"{total} ans" if unit == "ans" else f"{total} years"      # « 15+ » → « 18 ans »
            continue
        if _YEARS_TEXT_RE.search(f"{fig.value} {fig.label}"):
            fig.value, fig.label = fix(fig.value), fix(fig.label)
    new.summary = fix(new.summary or "")
    return new, total


def with_fallback_skill_categories(cv):
    """Si le modèle n'a renvoyé aucune catégorie de compétences, la section « COMPÉTENCES » du template serait
    supprimée. On la remplit alors avec les compétences du CV (aucune invention) dans une catégorie unique.
    Retourne (cv, ajouté: bool)."""
    if cv.skills_by_category:
        return cv, False
    items = _distinct(list(cv.skills) + list(cv.key_skills))
    if not items:
        return cv, False
    from app.services.generator.ai.groq_service import SkillCategory  # noqa: PLC0415
    new = cv.model_copy(deep=True)
    new.skills_by_category = [SkillCategory(category="Compétences techniques", items=", ".join(items[:40]))]
    return new, True


def with_grouped_earlier_experiences(cv):
    """Regroupe les anciennes expériences courtes (périodes en années seules, antérieures à la carrière principale
    datée au mois) en UN bloc « Expériences antérieures » : organisations en en-tête, une puce par organisation.
    Faits recopiés tels quels, rien n'est ajouté. Retourne (cv, nombre d'expériences regroupées)."""
    main, old = [], []
    for k, exp in enumerate(cv.experiences):
        if re.search(r"ant[eé]rieur|earlier|previous", exp.role or "", re.IGNORECASE):
            return cv, 0                      # déjà regroupé par le modèle
        span = parse_period_months(exp.period or "")
        has_month = bool(re.search(r"[A-Za-zéûô]{3,}\.?\s+(?:19|20)\d{2}", exp.period or ""))
        (main if has_month or not span else old).append((k, exp, span, has_month))
    dated = [t for t in main if t[3] and t[2]]
    if not dated:
        return cv, 0
    main_start = min(t[2][0] for t in dated)
    group = [(k, e, sp) for k, e, sp, _ in old if sp and sp[0] < main_start]
    if len(group) < 2:
        return cv, 0
    first_year = min(sp[0] for _, _, sp in group) // 12
    last_year = max(sp[1] for _, _, sp in group) // 12
    companies = []
    bullets = []
    for _, e, _sp in sorted(group, key=lambda t: -t[2][0]):
        if e.company and e.company not in companies:
            companies.append(e.company)
        head = " – ".join(x for x in (e.role, e.company) if x)
        head = f"{head} ({e.period})" if e.period else head
        body = " ; ".join(h.rstrip(" .") for h in e.highlights)
        bullets.append(f"{head} : {body}" if body else head)
    new = cv.model_copy(deep=True)
    template = new.experiences[group[0][0]]
    grouped = template.model_copy(update=dict(
        company=", ".join(companies), role="Expériences antérieures", period=f"{first_year} - {last_year}",
        project="", location="", domain="", environment="", highlights=bullets))
    drop = {k for k, _, _ in group}
    last_index = max(drop)
    experiences = []
    for k, e in enumerate(new.experiences):
        if k == last_index:
            experiences.append(grouped)
        elif k not in drop:
            experiences.append(e)
    new.experiences = experiences
    return new, len(group)


# --------------------------------------------------------------------------- #
# Période affichée dans le bandeau d'une expérience : « Janvier 2011 - Décembre 2013 »
# --------------------------------------------------------------------------- #
_FR_MONTHS = {
    "janvier": "Janvier", "janv": "Janvier", "fevrier": "Février", "fevr": "Février", "fev": "Février",
    "mars": "Mars", "avril": "Avril", "avr": "Avril", "mai": "Mai", "juin": "Juin", "juillet": "Juillet",
    "juil": "Juillet", "aout": "Août", "septembre": "Septembre", "sept": "Septembre", "octobre": "Octobre",
    "oct": "Octobre", "novembre": "Novembre", "nov": "Novembre", "decembre": "Décembre", "dec": "Décembre",
}
_YEAR_ONLY_RE = re.compile(r"^(?:19|20)\d{2}$")


def format_period_long(period: str) -> str:
    """« Janv. 2011 – Déc. 2013 » → « Janvier 2011 - Décembre 2013 » ; « Août 2023 – Présent » →
    « Août 2023 - Aujourd'hui ». Les années seules restent telles quelles. Une période qui ne se lit pas
    (autre langue, format inattendu) est rendue inchangée."""
    if not period or not period.strip():
        return period
    parts = re.split(r"\s*[–—-]\s*", period.strip())
    if len(parts) != 2:
        return period
    out = []
    for part in parts:
        part = part.strip()
        if _PRESENT_RE.search(part):
            out.append("Aujourd'hui")
            continue
        if _YEAR_ONLY_RE.match(part):
            out.append(part)
            continue
        m = re.match(r"^([A-Za-zéèêûôîàç]{3,10})\.?\s+((?:19|20)\d{2})$", part)
        month = _FR_MONTHS.get(_strip(m.group(1)).rstrip(".")) if m else None
        if not month:
            return period
        out.append(f"{month} {m.group(2)}")
    return f"{out[0]} - {out[1]}"


_LANG_NAMES = {"français": "Français", "francais": "Français", "french": "Français", "anglais": "Anglais",
               "english": "Anglais", "arabe": "Arabe", "arabic": "Arabe", "espagnol": "Espagnol", "allemand": "Allemand",
               "italien": "Italien", "portugais": "Portugais", "chinois": "Chinois", "russe": "Russe"}
_LANG_LEVEL = re.compile(
    r"(langue\s+maternelle|maternelle|natif|native|bilingue|courant|fluent|op[ée]rationnel|interm[ée]diaire|"
    r"professionnel|scolaire|notions|d[ée]butant|[abc][12])", re.IGNORECASE)


def with_source_languages(cv, source_texts):
    """Ajoute à `languages` les langues que le CV source liste sous « Langues » et que le modèle a omises (souvent le
    français, langue maternelle). Aucune invention : nom et niveau sont recopiés de la source. Retourne (cv, ajoutées)."""
    text = "\n".join(source_texts or [])
    window = ""
    for m in re.finditer(r"\blangues?\b\s*[:\-–]?", text, re.IGNORECASE):
        chunk = text[m.end():m.end() + 160]
        chunk = re.split(r"\n\s*\n", chunk)[0]
        window += " " + chunk
    if not window.strip():
        return cv, 0
    have = _strip(" ".join(cv.languages)).lower()
    found = []
    for m in re.finditer(r"\b(" + "|".join(_LANG_NAMES) + r")\b", window, re.IGNORECASE):
        name = _LANG_NAMES[_strip(m.group(1)).lower() if _strip(m.group(1)).lower() in _LANG_NAMES else m.group(1).lower()]
        if _strip(name).lower() in have or any(f[0] == name for f in found):
            continue
        level_m = _LANG_LEVEL.search(window[m.end():m.end() + 40].split(",")[0].split(";")[0])
        found.append((name, level_m.group(1) if level_m else "", m.start()))
    if not found:
        return cv, 0
    new = cv.model_copy(deep=True)
    for name, level, _pos in sorted(found, key=lambda f: -f[2]):
        entry = f"{name} ({level})" if level else name
        # avant les langues déjà présentes si elle précède, dans la source, la première langue déjà listée
        first_have = min((mm.start() for mm in re.finditer(
            r"\b(" + "|".join(_LANG_NAMES) + r")\b", window, re.IGNORECASE)
            if _strip(_LANG_NAMES.get(mm.group(1).lower(), "")).lower() in have), default=None)
        if first_have is not None and _pos < first_have:
            new.languages.insert(0, entry)
        else:
            new.languages.append(entry)
    return new, len(found)
