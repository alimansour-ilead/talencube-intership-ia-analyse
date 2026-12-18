"""
batch.py — un CV final distinct par entreprise, avec le template de CETTE entreprise.

Chaque cible (CompanyTarget) porte SON template (octets), SON poste et SA description de poste ; rien
n'est partagé entre cibles : le template est rouvert depuis ses octets pour chaque entreprise, la
rédaction et la validation sont refaites pour le poste visé. Le pipeline par cible est :

    rédaction (LLM, faits du CV source uniquement)
      → validation CV source ↔ CV final (+ correction) → remplissage du template de l'entreprise
      → contrôle de fidélité du DOCX → rendu PDF : nombre réel de pages, pages blanches.

Rien n'est déclaré « ok » sans contrôle : voir CompanyResult.status et .notes.
"""

from __future__ import annotations

import os
import argparse
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from app.services.generator.cv.derived_figures import (with_computed_experience_years, with_derived_key_figures,
                                 with_fallback_skill_categories, with_grouped_earlier_experiences,
                                 with_source_languages)
from app.services.generator.ai.groq_service import TemplateLabelingError
from app.services.template.pdf.pdf_template import PDF_LAYOUT_NOTE, load_layout, load_template
from app.services.generator.cv.cv_validation import (
    Issue,
    ValidationReport,
    check_render_fidelity,
    generate_validated_cv,
)
from app.services.template.layout.pagination import analyze_pdf, estimate_pages, repair_blank_pages
from app.services.template.templating.template_engine import render_cv_with_report

logger = logging.getLogger(__name__)


@dataclass
class CompanyTarget:
    company: str
    role: str
    template_filename: str
    template_bytes: bytes
    job_description: str = ""


@dataclass
class CompanyResult:
    company: str
    role: str
    template_filename: str
    docx_filename: str = ""
    docx_bytes: bytes | None = None
    status: str = "error"            # "ok" | "needs_review" | "error"
    page_count: int | None = None    # nombre RÉEL, mesuré sur le PDF rendu
    estimated_pages: tuple[int, int] | None = None   # indicatif, d'après le volume de contenu
    blank_pages: list[int] = field(default_factory=list)
    layout_checked: bool = False
    validation: dict = field(default_factory=dict)
    render: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str = ""
    tailored_cv: dict = field(default_factory=dict)
    pdf_bytes: bytes | None = None

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("docx_bytes", "tailored_cv", "pdf_bytes")}
        d["estimated_pages"] = list(self.estimated_pages) if self.estimated_pages else None
        return d


def safe_filename_part(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text or "NA"


def docx_name(candidate: str, company: str) -> str:
    if not (company or "").strip():
        return f"CV_{safe_filename_part(candidate)}.docx"
    return f"CV_{safe_filename_part(candidate)}_{safe_filename_part(company)}.docx"


def _llm_validation_enabled(explicit: bool | None) -> bool:
    """Relecture LLM : paramètre explicite, sinon CV_LLM_VALIDATION (1 par défaut, 0 pour économiser le quota)."""
    if explicit is not None:
        return explicit
    return os.getenv("CV_LLM_VALIDATION", "1").strip().lower() not in {"0", "false", "non", "no", "off"}


def generate_one(cv_texts: list[str], target: CompanyTarget, api_key: str | None = None,
                 model: str | None = None, page_limit: int | None = None, use_llm_validation: bool | None = None,
                 max_retries: int | None = None, tailor=None, labeler=None, chat=None,
                 check_pdf: bool = True, raise_errors: bool = False, photo: bytes | None = None,
                 anonymize: bool | None = None) -> CompanyResult:
    result = CompanyResult(target.company, target.role, target.template_filename)
    try:
        # Template PDF → DOCX AVANT tout appel LLM : un PDF inutilisable ne consomme aucun token.
        layout_spec = load_layout(target.template_filename, target.template_bytes)
        if layout_spec is not None:
            template_bytes, template_name, template_notes = b"", "template.docx", [PDF_LAYOUT_NOTE]
        else:
            template_bytes, template_name, template_notes = load_template(target.template_filename, target.template_bytes)
        result.notes.extend(template_notes)
        validated = generate_validated_cv(
            cv_texts, target.role, target.job_description, api_key=api_key, model=model,
            max_retries=max_retries, use_llm_validation=_llm_validation_enabled(use_llm_validation), tailor=tailor, chat=chat,
        )
        cv, report = validated.cv, validated.report
        try:
            cv, n_grouped = with_grouped_earlier_experiences(cv)
        except Exception as exc:  # noqa: BLE001 — un regroupement raté ne doit jamais bloquer la génération
            logger.warning("Regroupement des anciennes expériences ignoré : %s", exc)
            n_grouped = 0
        if n_grouped:
            result.notes.append(f"{n_grouped} ancienne(s) expérience(s) regroupée(s) en « Expériences antérieures ».")
        cv, total_years = with_computed_experience_years(cv, source_texts=cv_texts)
        cv, n_lang = with_source_languages(cv, cv_texts)
        if n_lang:
            result.notes.append(f"{n_lang} langue(s) de la source omise(s) par le modèle ajoutée(s) à la section Langues.")
        cv, added_cat = with_fallback_skill_categories(cv)
        if added_cat:
            result.notes.append("Aucune catégorie de compétences renvoyée : section COMPÉTENCES remplie avec les compétences du CV.")
        if total_years:
            result.notes.append(f"Années d'expérience calculées à partir des périodes : {total_years} ans.")
        cv, n_derived = with_derived_key_figures(cv)
        if n_derived:
            result.notes.append(f"{n_derived} chiffre(s) clé(s) calculé(s) par comptage du CV (tableau « En chiffres »).")
        render_args = dict(api_key=api_key, model=model, page_limit=page_limit, labeler=labeler, photo=photo,
                           anonymize=anonymize)
        try:
            docx, render = render_cv_with_report(template_bytes, cv, template_name, layout_spec=layout_spec, **render_args)
        except TemplateLabelingError as exc:
            # Template impossible à remplir en place : on reconstruit son style (couleurs, colonnes, rubriques) au lieu d'échouer.
            from app.services.template.pdf.pdf_layout import layout_from_docx  # noqa: PLC0415
            layout_spec = layout_from_docx(template_bytes) if template_bytes else None
            if layout_spec is None:
                raise
            docx, render = render_cv_with_report(b"", cv, template_name, layout_spec=layout_spec, **render_args)
            result.notes.append(f"{exc} Mise en page du template reconstruite à la place (couleurs, colonnes, rubriques).")
        fill = render.fill
        status = getattr(fill, "photo", "") if fill else ""
        if status == "inserted":
            result.notes.append("Photo du candidat insérée dans l'emplacement photo du template.")
        elif status == "empty":
            result.notes.append("Emplacement photo du template laissé vide : aucune photo de candidat trouvée dans le CV.")
        elif status == "no_placeholder" and photo:
            result.notes.append("Photo trouvée dans le CV, mais ce template n'a pas d'emplacement photo.")
        unplaced = getattr(fill, "unplaced", {}) if fill else {}
        issues = check_render_fidelity(cv, docx, unplaced)
        if render.path != "builtin" and any(i.code == "experience_missing" and i.severity == "error" for i in issues):
            # Le template remplacé perd une expérience entière : on ne livre jamais un CV incomplet.
            from app.services.template.templating.template_engine import build_ilead_cv  # noqa: PLC0415
            try:
                fallback, own_layout = None, False
                if template_bytes:
                    # d'abord la mise en page DU template (couleurs, bandeau, colonnes), puis seulement celle d'I-Lead
                    from app.services.template.pdf.pdf_layout import layout_from_docx, render_from_layout  # noqa: PLC0415
                    spec = layout_from_docx(template_bytes)
                    if spec is not None:
                        cand = render_from_layout(spec, cv, photo, page_limit)
                        if not any(i.code == "experience_missing" for i in check_render_fidelity(cv, cand, {})):
                            fallback, own_layout = cand, True
                if fallback is None:
                    fallback = build_ilead_cv(cv)
                fallback_issues = check_render_fidelity(cv, fallback, {})
                if not any(i.code == "experience_missing" for i in fallback_issues):
                    docx, issues = fallback, fallback_issues
                    render.path = "pdf_layout" if own_layout else "builtin"
                    fill = None
                    unplaced = {}
                    result.notes.append(
                        "Le template ne pouvait pas accueillir toutes les expériences du CV : mise en page "
                        + ("reconstruite d'après le template (couleurs, colonnes, rubriques)" if own_layout
                           else "I-Lead intégrée")
                        + " utilisée pour ne perdre aucune expérience.")
            except Exception as exc:  # noqa: BLE001
                result.notes.append(f"Repli sur la mise en page intégrée impossible : {exc}")
        for issue in issues:
            report.add(issue)

        pdf_report = None
        if check_pdf:
            try:
                docx, pdf_report, log = repair_blank_pages(docx)
                result.notes += log
                result.layout_checked = True
            except Exception as exc:  # noqa: BLE001 — ni Word ni LibreOffice
                result.notes.append(f"Contrôle PDF non effectué : {exc}. Exportez le DOCX en PDF pour vérifier "
                                    "le nombre de pages et l'absence de page blanche.")
        if pdf_report is not None:
            result.page_count = pdf_report.page_count
            result.blank_pages = pdf_report.blank_pages
            result.pdf_bytes = pdf_report.pdf
            cover = 1 if (fill and fill.layout.kept_page_breaks) else 0
            est = estimate_pages(cv, cover)
            result.estimated_pages = (est.low, est.high)
            if pdf_report.page_count > est.high + 1:
                result.notes.append(f"Pagination plus longue que prévu ({pdf_report.page_count} pages pour "
                                    f"{est.low}-{est.high} estimées) : vérifier visuellement.")
        if render.path == "builtin":
            result.notes += render.warnings
        elif getattr(render, "structure_issues", None):
            result.notes += [f"Structure : {m}" for m in render.structure_issues]
        if fill:
            result.render = {
                "path": render.path, "expanded": fill.expanded, "unplaced": fill.unplaced,
                "removed_headings": fill.removed_headings,
                "unresolved_placeholders": fill.unresolved_placeholders,
                "layout": fill.layout.__dict__ | {"removed_headings": fill.layout.removed_headings},
                "warnings": fill.warnings,
            }
        result.docx_bytes = docx
        result.docx_filename = docx_name(cv.full_name or "candidat", target.company)
        result.validation = report.to_dict()
        result.tailored_cv = cv.model_dump()
        clean = (not report.errors and not result.blank_pages and result.layout_checked
                 and not getattr(render, "structure_issues", None))
        result.status = "ok" if clean else "needs_review"
        if not result.layout_checked:
            result.notes.append("Mise en page non contrôlée sur un PDF rendu.")
    except Exception as exc:  # noqa: BLE001 — une entreprise en échec n'arrête pas les autres
        if raise_errors:
            raise
        logger.exception("Échec pour %s", target.company)
        result.error = f"{exc.__class__.__name__}: {exc}"
        result.status = "error"
    return result


def generate_for_companies(cv_texts: list[str], targets: list[CompanyTarget], out_dir: str | Path | None = None,
                           **kwargs) -> list[CompanyResult]:
    """Un DOCX par entreprise. Les noms de fichiers sont uniques ; un manifest.json résume le lot."""
    seen: dict[str, int] = {}
    for t in targets:
        key = t.company.strip().casefold()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            raise ValueError(f"Entreprise en double : {t.company!r}. Une entreprise = un poste = un template.")
    results = [generate_one(cv_texts, t, **kwargs) for t in targets]
    names: dict[str, int] = {}
    for r in results:
        if r.docx_filename:
            names[r.docx_filename] = names.get(r.docx_filename, 0) + 1
            if names[r.docx_filename] > 1:
                r.docx_filename = r.docx_filename.replace(".docx", f"_{names[r.docx_filename]}.docx")
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for r in results:
            if r.docx_bytes:
                (out / r.docx_filename).write_bytes(r.docx_bytes)
        (out / "manifest.json").write_text(
            json.dumps([r.summary() for r in results], ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    """python -m app.services.generator.generation.batch --cv cv.pdf --manifest entreprises.json --out sortie/

    entreprises.json : [{"company": "...", "role": "...", "template": "chemin.docx",
                         "job_description": "texte ou null", "job_description_file": "offre.txt"}]"""
    from dotenv import load_dotenv  # noqa: PLC0415

    from app.services.generator.cv.parsers import extract_text_from_file  # noqa: PLC0415

    load_dotenv()
    ap = argparse.ArgumentParser(description="Un CV DOCX distinct par entreprise.")
    ap.add_argument("--cv", action="append", required=True, help="CV source (.pdf/.docx/.txt), répétable")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--no-llm-validation", action="store_true")
    args = ap.parse_args(argv)

    from app.services.generator.cv.photo import extract_candidate_photo  # noqa: PLC0415
    cv_texts, photo = [], None
    for path in args.cv:
        p = Path(path)
        raw = p.read_bytes()
        cv_texts.append(extract_text_from_file(p.name, raw))
        photo = photo or extract_candidate_photo(p.name, raw)
    base = Path(args.manifest).parent
    targets = []
    for item in json.loads(Path(args.manifest).read_text(encoding="utf-8")):
        tpl = (base / item["template"]).resolve() if not Path(item["template"]).is_absolute() else Path(item["template"])
        jd = item.get("job_description") or ""
        if item.get("job_description_file"):
            jd = (base / item["job_description_file"]).read_text(encoding="utf-8")
        targets.append(CompanyTarget(item["company"], item["role"], tpl.name, tpl.read_bytes(), jd))
    results = generate_for_companies(cv_texts, targets, args.out, page_limit=args.max_pages,
                                     use_llm_validation=not args.no_llm_validation, photo=photo)
    for r in results:
        print(f"{r.status.upper():13} {r.company} — {r.role} → {r.docx_filename or '(aucun fichier)'} "
              f"pages={r.page_count} blanches={r.blank_pages} {r.error}")
    return 0 if all(r.status != "error" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
