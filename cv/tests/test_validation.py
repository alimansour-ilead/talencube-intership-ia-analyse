"""Validateur CV source ↔ CV final : dates, compétences, contenu inventé ou omis, boucle de correction."""
import json

from app.services.generator.cv.cv_validation import (
    generate_validated_cv,
    strip_unsupported_skills,
    validate_against_source,
    validate_cv,
    validate_with_llm,
)
from helpers import make_cv, source_text_for


def codes(issues, severity=None):
    return {(i.code, i.field) for i in issues if severity is None or i.severity == severity}


def fresh():
    cv = make_cv(n_exp=3)
    return cv, source_text_for(cv)


def test_faithful_cv_has_no_error():
    cv, src = fresh()
    assert [i for i in validate_against_source(src, cv) if i.severity == "error"] == []


def test_modified_date_is_detected_with_source_passage():
    cv, src = fresh()
    cv.experiences[1].period = "2015 - 2016"       # année absente de la source
    issues = validate_against_source(src, cv)
    hit = [i for i in issues if i.code == "date_changed" and i.field == "experiences[1].period"]
    assert hit and hit[0].severity == "error"
    assert "Société Exemple 2" in hit[0].source_passage      # le passage source est cité


def test_date_attached_to_wrong_company_is_flagged():
    cv, src = fresh()
    cv.experiences[0].period, cv.experiences[2].period = cv.experiences[2].period, cv.experiences[0].period
    issues = validate_against_source(src, cv)
    assert ("date_changed", "experiences[0].period") in codes(issues)   # années réelles, mauvais poste


def test_invented_present_end_date_is_flagged():
    cv, src = fresh()
    cv.experiences[0].period = "2024 - Présent"
    assert ("date_changed", "experiences[0].period") in codes(validate_against_source(src, cv), "error")


def test_skill_without_proof_is_error_everywhere_it_appears():
    cv, src = fresh()
    cv.skills.append("Kubernetes")
    cv.key_skills.append("Terraform")
    cv.skills_by_category[0].items += ", Rust"
    cv.experiences[0].environment += ", Snowflake"
    found = {i.final_text for i in validate_against_source(src, cv) if i.code == "skill_unsupported" and i.severity == "error"}
    assert {"Kubernetes", "Terraform", "Rust", "Snowflake"} <= found


def test_invented_company_institution_certification_language():
    cv, src = fresh()
    cv.experiences[0].company = "Globex Corporation"
    cv.education[0].institution = "Université Fantôme"
    cv.certifications = ["AWS Solutions Architect"]
    cv.languages.append("Japonais (courant)")
    errs = codes(validate_against_source(src, cv), "error")
    assert ("company_unsupported", "experiences[0].company") in errs
    assert ("invented", "education[0].institution") in errs
    assert ("invented", "certifications[0]") in errs
    assert ("invented", "languages[2]") in errs


def test_invented_number_is_flagged_but_numbers_from_source_are_fine():
    cv, src = fresh()
    cv.experiences[0].highlights[0] += " Réduction des coûts de 40 %."
    cv.summary += " Plus de 15 projets livrés."
    errs = codes(validate_against_source(src, cv), "error")
    assert ("number_unsupported", "experiences[0].highlights[0]") in errs
    assert ("number_unsupported", "summary") in errs


def test_experience_years_computed_by_model_is_flagged():
    cv, src = fresh()
    cv.experience_years = "17 ans"
    assert ("number_unsupported", "experience_years") in codes(validate_against_source(src, cv))


def test_omitted_experience_is_detected():
    cv, src = fresh()
    del cv.experiences[1]                           # période 2022-2023 toujours dans la source
    issues = validate_against_source(src, cv)
    omitted = [i for i in issues if i.code == "omitted"]
    assert omitted and "2022" in omitted[0].source_passage


def test_sub_period_of_kept_experience_is_not_reported_as_omission():
    cv, src = fresh()
    src += "\n2024 - 2024 Mission ponctuelle chez le même client"
    assert not [i for i in validate_against_source(src, cv) if i.code == "omitted"]


def test_truncated_source_is_an_error():
    cv, src = fresh()
    assert ("source_truncated", "source") in codes(validate_against_source(src, cv, source_truncated=True), "error")


# ------------------------------------------------------------------ relecture LLM
def fake_chat(payload):
    return lambda messages: payload


def test_llm_issue_with_verifiable_quotes_is_an_error():
    cv, src = fresh()
    cv.experiences[0].highlights[0] = "Pilotage de la migration des données chez le client."
    payload = {"issues": [{
        "type": "distorted", "field": "experiences[0].highlights[0]",
        "final_text": "Pilotage de la migration des données chez le client.",
        "source_quote": "Mission 1.1 : pilotage d'un chantier de migration de données.",
        "explanation": "Portée modifiée.",
    }]}
    issues = validate_with_llm(src, cv, chat=fake_chat(payload))
    assert len(issues) == 1 and issues[0].severity == "error" and issues[0].verified


def test_llm_fabricated_quote_is_downgraded_and_marked_unverified():
    cv, src = fresh()
    payload = {"issues": [{"type": "invented", "field": "summary", "final_text": cv.summary,
                           "source_quote": "Cette phrase n'existe pas dans le CV source.", "explanation": "x"}]}
    issue = validate_with_llm(src, cv, chat=fake_chat(payload))[0]
    assert issue.severity == "warning" and issue.verified is False
    assert "introuvable" in issue.message


def test_llm_cannot_inject_replacement_text_or_unknown_types():
    cv, src = fresh()
    payload = {"issues": [
        {"type": "invented", "field": "summary", "final_text": cv.summary, "source_quote": "",
         "explanation": "x", "replacement": "TEXTE DE REMPLACEMENT"},
        {"type": "style", "field": "summary", "final_text": "", "source_quote": "", "explanation": "x"},
    ]}
    issues = validate_with_llm(src, cv, chat=fake_chat(payload))
    assert len(issues) == 1
    assert "REMPLACEMENT" not in json.dumps([i.to_dict() for i in issues])


def test_llm_outage_keeps_deterministic_result_and_says_so():
    cv, src = fresh()
    cv.skills.append("Kubernetes")

    def boom(messages):
        raise RuntimeError("quota")
    report = validate_cv(src, cv, use_llm=True, chat=boom)
    assert report.status == "needs_review" and report.llm_used is False
    assert any("non effectuée" in i.message for i in report.warnings)


# ------------------------------------------------------------------ boucle de correction
def test_loop_retries_with_source_passages_and_converges():
    cv_ok, src = fresh()
    bad = cv_ok.model_copy(deep=True)
    bad.experiences[1].period = "2010 - 2011"
    seen = []

    def tailor(cv_texts, target_role, job_description="", api_key=None, model=None, feedback=None):
        seen.append(feedback)
        return bad if feedback is None else cv_ok

    result = generate_validated_cv([src], "Data Engineer", tailor=tailor, use_llm_validation=False)
    assert result.report.attempts == 2 and result.report.status == "ok"
    assert seen[0] is None and "Société Exemple 2" in seen[1]      # le retour contient le passage source


def test_loop_removes_unproven_skills_when_model_keeps_inventing_them():
    cv_ok, src = fresh()
    bad = cv_ok.model_copy(deep=True)
    bad.skills.append("Kubernetes")
    bad.skills_by_category[0].items += ", Rust"

    def tailor(**kwargs):
        return bad.model_copy(deep=True)

    result = generate_validated_cv([src], "Data Engineer", tailor=tailor, use_llm_validation=False, max_retries=1)
    assert result.report.removed_unsupported_skills == ["Kubernetes", "Rust"]
    assert "Kubernetes" not in result.cv.skills and "Rust" not in result.cv.skills_by_category[0].items
    assert result.report.status == "ok"


def test_loop_does_not_hide_remaining_errors():
    cv_ok, src = fresh()
    bad = cv_ok.model_copy(deep=True)
    bad.experiences[0].period = "1999 - 2001"
    result = generate_validated_cv([src], "x", tailor=lambda **k: bad.model_copy(deep=True),
                                   use_llm_validation=False, max_retries=1)
    assert result.report.status == "needs_review" and result.report.attempts == 2


def test_strip_unsupported_skills_only_removes_never_adds():
    cv, src = fresh()
    cv.skills.append("Kubernetes")
    before = set(cv.skills)
    out, removed = strip_unsupported_skills(cv, src)
    assert removed == ["Kubernetes"] and set(out.skills) < before


def test_rate_limit_during_retry_keeps_first_cv_and_reports():
    from app.services.generator.ai.groq_service import GroqRateLimitError
    from app.services.generator.cv.cv_validation import generate_validated_cv
    cv = make_cv(2, 2)
    src = source_text_for(cv)
    bad = cv.model_copy(deep=True)
    bad.experiences[0].period = "1999 - 2000"   # date modifiée → erreur à corriger
    calls = []

    def tailor(**kw):
        calls.append(kw.get("feedback"))
        if len(calls) == 1:
            return bad
        raise GroqRateLimitError("quota")

    res = generate_validated_cv([src], "Data", tailor=tailor, use_llm_validation=False)
    assert res.cv is bad and len(calls) == 2
    assert any(i.code == "retry_skipped_rate_limit" for i in res.report.errors)


def test_default_retries_is_one(monkeypatch):
    from app.services.generator.cv.cv_validation import generate_validated_cv
    monkeypatch.delenv("CV_MAX_RETRIES", raising=False)
    cv = make_cv(2, 2)
    src = source_text_for(cv)
    bad = cv.model_copy(deep=True)
    bad.experiences[0].period = "1999 - 2000"
    n = []
    generate_validated_cv([src], "Data", tailor=lambda **kw: (n.append(1), bad)[1], use_llm_validation=False)
    assert len(n) == 2   # 1 génération + 1 relance


def test_llm_languages_as_dicts_are_accepted_without_adding_information():
    from app.services.generator.ai.groq_service import TailoredCV
    cv = TailoredCV.model_validate({
        "languages": [{"language": "Arabe", "level": "langue maternelle"},
                      {"language": "Français", "level": "courant (C1)"}, "Anglais (B2)", None],
        "certifications": [{"name": "PMP"}], "skills": ["Python", {"name": "SQL"}],
    })
    assert cv.languages == ["Arabe (langue maternelle)", "Français (courant (C1))", "Anglais (B2)"]
    assert cv.certifications == ["PMP"] and cv.skills == ["Python", "SQL"]


def test_llm_wrong_types_are_coerced_not_rejected():
    from app.services.generator.ai.groq_service import TailoredCV
    cv = TailoredCV.model_validate({
        "experience_years": 12, "phone": None, "sectors": ["Banque", "Assurance"],
        "experiences": [{"role": "Dev", "company": {"name": "ACME"}, "period": ["2020", "2022"],
                         "highlights": ["a", {"text": "b"}, None]}],
        "education": [{"degree": "Master", "institution": "Univ", "year": 2010}],
        "skills_by_category": [{"category": "BI", "items": ["Power BI", "SQL"]}],
    })
    assert cv.experience_years == "12" and cv.phone == "" and cv.sectors == "Banque, Assurance"
    e = cv.experiences[0]
    assert e.company == "ACME" and e.period == "2020, 2022" and e.highlights == ["a", "b"]
    assert cv.education[0].year == "2010" and cv.skills_by_category[0].items == "Power BI, SQL"


def test_source_compaction_is_lossless_for_content_and_avoids_needless_truncation(monkeypatch):
    from app.services.generator.ai.groq_service import compact_source_text, source_budget
    noisy = ("Jeanne   Exemple\n\n\n\nDATA ENGINEER\n12\nCONFIDENTIEL\nSociété A   2020 - 2022\n"
             "CONFIDENTIEL\nPage 2/3\nSociété B 2018 - 2020\nCONFIDENTIEL\nCONFIDENTIEL\n").replace("\\\n", "\n")
    c = compact_source_text(noisy)
    for must in ("Jeanne Exemple", "Société A 2020 - 2022", "Société B 2018 - 2020", "DATA ENGINEER"):
        assert must in c
    assert "Page 2/3" not in c and c.count("CONFIDENTIEL") == 2
    big = ("Ligne utile\n" + " \n" * 20000)
    _, truncated = source_budget([big], 16000)
    assert truncated is False


def test_empty_period_is_reported_as_warning():
    """Une expérience sans période ne doit plus passer inaperçue (case de dates vide dans le CV)."""
    from helpers import make_cv, source_text_for
    from app.services.generator.cv.cv_validation import validate_against_source
    cv = make_cv()
    src = source_text_for(cv)
    cv.experiences[0].period = ""
    issues = validate_against_source(src, cv)
    assert any(i.code == "period_missing" and i.field == "experiences[0].period" and i.severity == "warning"
               for i in issues)


def test_summary_with_subject_pronoun_is_flagged():
    from helpers import make_cv, source_text_for
    from app.services.generator.cv.cv_validation import validate_against_source
    cv = make_cv()
    src = source_text_for(cv)
    cv.summary = "Ingénieur données. Il conçoit des plateformes. Maîtrise de Python."
    assert any(i.code == "summary_pronoun" for i in validate_against_source(src, cv))
    cv.summary = "Ingénieur données. Conception de plateformes. Maîtrise de Python."
    assert not any(i.code == "summary_pronoun" for i in validate_against_source(src, cv))


def test_prompt_forbids_dropping_experiences_and_default_output_budget_is_large():
    from pathlib import Path
    import inspect
    from app.services.generator.ai import groq_service
    from app.config.paths import PROMPT_FILE
    prompt = (PROMPT_FILE).read_text(encoding="utf-8")
    assert "ne sert JAMAIS à écarter une expérience" in prompt
    assert '"CV_MAX_OUTPUT_TOKENS", 8192' in inspect.getsource(groq_service)


def test_experience_years_are_computed_from_periods_and_replace_stated_total():
    from datetime import date

    from app.services.generator.cv.derived_figures import total_experience_years, with_computed_experience_years
    from helpers import make_cv

    cv = make_cv(5, 1, 1, 1)
    periods = ["Août 2023 – Présent", "Oct. 2019 – Juil. 2023", "Janv. 2008 – Déc. 2013", "Oct. 2014 – Janv. 2015", "Fév. 2015 – Sept. 2019"]
    for exp, per in zip(cv.experiences, periods):
        exp.period = per
    cv.experience_years = "plus de 15 ans d'expérience"
    cv.summary = "Ingénieur avec plus de 15 ans d'expérience dont 5 ans de Kubernetes."
    today = date(2026, 12, 15)
    assert total_experience_years(cv, today) == 18
    new, total = with_computed_experience_years(cv, today)
    assert total == 18 and new.experience_years == "18 ans d'expérience"
    assert "18 ans d'expérience dont 5 ans de Kubernetes" in new.summary


def test_older_year_only_experiences_before_the_main_career_are_not_counted():
    from datetime import date

    from app.services.generator.cv.derived_figures import total_experience_years
    from helpers import make_cv

    cv = make_cv(5, 1, 1, 1)
    for exp, per in zip(cv.experiences, ["Janv. 2008 – Déc. 2013", "Oct. 2014 – Janv. 2015", "Fév. 2015 – Sept. 2019",
                                         "Oct. 2019 – Présent", "2004 – 2008"]):
        exp.period = per
    assert total_experience_years(cv, date(2026, 12, 15)) == 18


def test_empty_skill_categories_fall_back_to_cv_skills():
    from app.services.generator.cv.derived_figures import with_fallback_skill_categories
    from helpers import make_cv

    cv = make_cv(1, 1, 1, 0)
    cv.skills, cv.key_skills = ["Docker", "Kubernetes", "docker"], []
    new, added = with_fallback_skill_categories(cv)
    assert added and new.skills_by_category[0].items == "Docker, Kubernetes"


def test_earlier_year_only_experiences_are_grouped_in_one_block():
    from app.services.generator.cv.derived_figures import with_grouped_earlier_experiences
    from helpers import make_cv

    cv = make_cv(5, 2, 1, 1)
    for exp, (co, role, per) in zip(cv.experiences, [
            ("CAGIP", "Ingénieur", "Août 2023 – Présent"), ("Bouygues Telecom", "Analyste", "Janv. 2008 – Déc. 2011"),
            ("TF1", "Analyste d'exploitation", "2007 – 2008"), ("INA", "Analyste logistique", "2005 – 2007"),
            ("AAAI", "Technicien réseaux", "2004 – 2005")]):
        exp.company, exp.role, exp.period = co, role, per
    new, n = with_grouped_earlier_experiences(cv)
    assert n == 3 and len(new.experiences) == 3
    last = new.experiences[-1]
    assert last.role == "Expériences antérieures" and last.period == "2004 - 2008"
    assert last.company == "TF1, INA, AAAI" and len(last.highlights) == 3
    assert last.highlights[0].startswith("Analyste d'exploitation – TF1 (2007 – 2008)")


def test_period_is_written_with_full_month_names():
    from app.services.generator.cv.derived_figures import format_period_long

    assert format_period_long("Janv. 2011 – Déc. 2013") == "Janvier 2011 - Décembre 2013"
    assert format_period_long("Août 2023 – Présent") == "Août 2023 - Aujourd'hui"
    assert format_period_long("2004 – 2008") == "2004 - 2008"
    assert format_period_long("Aug 2020 – Dec 2021") == "Aug 2020 – Dec 2021"      # autre langue : inchangé


def test_missing_mother_tongue_language_is_reported():
    cv = make_cv(1, 1, 1, 1)
    cv.languages = ["Anglais (opérationnel)"]
    issues = validate_against_source("Langues : Français (langue maternelle), Anglais (opérationnel)", cv)
    assert any(i.code == "language_omitted" for i in issues)
    cv.languages = ["Français (langue maternelle)", "Anglais (opérationnel)"]
    issues = validate_against_source("Langues : Français (langue maternelle), Anglais (opérationnel)", cv)
    assert not any(i.code == "language_omitted" for i in issues)


def test_languages_omitted_by_model_are_restored_from_source():
    from app.services.generator.cv.derived_figures import with_source_languages
    cv = make_cv(1, 1, 1, 1)
    cv.languages = ["Anglais (opérationnel)"]
    new, n = with_source_languages(cv, ["LANGUES\nFrançais (langue maternelle) – Anglais (opérationnel)\n\nLOISIRS"])
    assert n == 1 and new.languages[0] == "Français (langue maternelle)" and new.languages[1] == "Anglais (opérationnel)"
    new2, n2 = with_source_languages(new, ["Langues : Français, Anglais"])
    assert n2 == 0


def test_years_come_from_source_periods_not_from_shifted_model_periods():
    from datetime import date
    from app.services.generator.cv.derived_figures import total_years_from_source, with_computed_experience_years
    src = ["Août 2023 – Présent CAGIP\nOct. 2019 – Juil. 2023 JCDecaux\nSept. 2017 – Oct. 2019 CAGIP\n"
           "Févr. 2015 – Sept. 2017 BNP\nOct. 2014 – Janv. 2015 Structis\nJanv. 2011 – Déc. 2013 Bouygues\n"
           "Janv. 2008 – Déc. 2011 Bouygues"]
    assert total_years_from_source(src, date(2026, 12, 15)) in (18, 19)
    cv = make_cv(1, 1, 1, 1)
    cv.experience_years = "plus de 15 ans d'expérience"
    cv.experiences[0].period = "Oct. 2014 – Janv. 2015"        # période décalée par le modèle
    new, total = with_computed_experience_years(cv, date(2026, 12, 15), source_texts=src)
    assert total in (18, 19) and str(total) in new.experience_years


def test_grouping_ignores_month_period_that_cannot_be_parsed():
    from app.services.generator.cv.derived_figures import with_grouped_earlier_experiences
    from app.services.generator.ai.groq_service import TailoredCV
    cv = TailoredCV(experiences=[dict(role="A", company="X", period="Sept. 2020 – ???"),
                                 dict(role="B", company="Y", period="2004 - 2008")])
    out, n = with_grouped_earlier_experiences(cv)
    assert n == 0 and len(out.experiences) == 2


def test_bare_plus_figure_is_replaced_by_computed_years():
    from datetime import date
    from app.services.generator.cv.derived_figures import with_computed_experience_years
    from app.services.generator.ai.groq_service import TailoredCV
    cv = TailoredCV(experience_years="plus de 15 ans", key_figures=[dict(value="15+", label="production"), dict(value="7", label="postes")],
                    experiences=[dict(role="A", company="X", period="Janvier 2005 - Présent")])
    out, total = with_computed_experience_years(cv, today=date(2026, 12, 16))
    assert total == 22 and out.key_figures[0].value == "22 ans" and out.key_figures[1].value == "7"
