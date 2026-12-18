"""Un CV distinct par entreprise, avec le template de CETTE entreprise."""
import json

import pytest

from app.services.generator.generation.batch import CompanyTarget, docx_name, generate_for_companies, generate_one
from app.services.generator.cv.cv_validation import docx_visible_text
from conftest import HAS_OFFICE
from helpers import make_cv, make_flow_template, make_table_textbox_template, source_text_for


def make_targets(ilead_template):
    return [
        CompanyTarget("Alpha SA", "Data Engineer", "alpha.docx", ilead_template, "Offre Alpha"),
        CompanyTarget("Beta Conseil", "Lead Data", "beta.docx", make_table_textbox_template("BETA CONSEIL")),
        CompanyTarget("Acme", "Architecte Données", "acme.docx", make_flow_template("ACME CONSULTING")),
    ]


def fake_tailor_factory(cv):
    calls = []

    def tailor(cv_texts, target_role, job_description="", api_key=None, model=None, feedback=None):
        calls.append((target_role, job_description))
        out = cv.model_copy(deep=True)
        out.target_title = target_role            # seul le poste visé change ; les faits restent ceux du CV
        return out
    tailor.calls = calls
    return tailor


def test_one_distinct_docx_per_company_with_its_own_template(tmp_path, ilead_template):
    cv = make_cv(n_exp=4, n_bullets=3)
    tailor = fake_tailor_factory(cv)
    results = generate_for_companies(
        [source_text_for(cv)], make_targets(ilead_template), tmp_path, tailor=tailor,
        use_llm_validation=False, check_pdf=HAS_OFFICE,
    )
    assert [r.company for r in results] == ["Alpha SA", "Beta Conseil", "Acme"]
    assert [r.docx_filename for r in results] == [
        "CV_Jeanne_Exemple_Alpha_SA.docx", "CV_Jeanne_Exemple_Beta_Conseil.docx", "CV_Jeanne_Exemple_Acme.docx"]
    assert all((tmp_path / r.docx_filename).exists() for r in results)
    # chaque poste visé est celui de SON entreprise
    assert tailor.calls == [("Data Engineer", "Offre Alpha"), ("Lead Data", ""), ("Architecte Données", "")]
    texts = {r.company: docx_visible_text(r.docx_bytes) for r in results}
    assert "Data Engineer" in texts["Alpha SA"] and "Lead Data" in texts["Beta Conseil"]
    assert "Architecte Données" in texts["Acme"]
    # aucun mélange de templates
    assert "PROFIL EXPRESS" in texts["Alpha SA"] and "PROFIL EXPRESS" not in texts["Acme"]
    assert "ACME CONSULTING" in texts["Acme"] and "ACME CONSULTING" not in texts["Alpha SA"]
    assert "BETA CONSEIL" in texts["Beta Conseil"] and "BETA CONSEIL" not in texts["Acme"]
    # tous les faits du CV source sont conservés dans chaque CV
    for r in results:
        assert r.validation["errors"] == [], r.validation["errors"]
        for k in range(1, 5):
            assert f"Société Exemple {k}" in texts[r.company]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [m["company"] for m in manifest] == ["Alpha SA", "Beta Conseil", "Acme"]
    assert all(m["template_filename"] for m in manifest)


@pytest.mark.skipif(not HAS_OFFICE, reason="LibreOffice absent")
def test_each_result_reports_real_page_count_and_no_blank_page(ilead_template):
    cv = make_cv(n_exp=4)
    results = generate_for_companies([source_text_for(cv)], make_targets(ilead_template),
                                     tailor=fake_tailor_factory(cv), use_llm_validation=False)
    for r in results:
        assert r.layout_checked and r.page_count >= 1 and r.blank_pages == []
        assert r.estimated_pages is not None
        assert r.status == "ok", (r.company, r.validation, r.notes)


def test_status_is_not_ok_when_validation_finds_errors(ilead_template):
    cv = make_cv(n_exp=2)
    bad = cv.model_copy(deep=True)
    bad.experiences[0].period = "1990 - 1991"          # date absente de la source
    r = generate_one([source_text_for(cv)], make_targets(ilead_template)[0],
                     tailor=lambda **k: bad.model_copy(deep=True), use_llm_validation=False,
                     max_retries=0, check_pdf=False)
    assert r.status == "needs_review" and r.validation["errors"]


def test_unchecked_layout_is_never_reported_ok(ilead_template):
    cv = make_cv(n_exp=2)
    r = generate_one([source_text_for(cv)], make_targets(ilead_template)[0], tailor=fake_tailor_factory(cv),
                     use_llm_validation=False, check_pdf=False)
    assert r.status == "needs_review" and r.layout_checked is False
    assert any("non contrôlée" in n for n in r.notes)


def test_one_failing_company_does_not_stop_the_others(ilead_template):
    cv = make_cv(n_exp=2)
    targets = make_targets(ilead_template)
    targets[1] = CompanyTarget("Cassée", "X", "x.docx", b"pas un docx")
    results = generate_for_companies([source_text_for(cv)], targets, tailor=fake_tailor_factory(cv),
                                     use_llm_validation=False, check_pdf=False)
    assert [r.status for r in results][1] == "error" and results[1].docx_bytes is None
    assert results[0].docx_bytes and results[2].docx_bytes


def test_duplicate_company_is_rejected(ilead_template):
    t = make_targets(ilead_template)[0]
    with pytest.raises(ValueError):
        generate_for_companies(["x"], [t, t])


def test_filename_is_sanitised():
    assert docx_name("Éloïse O'Neil", "R&D / Acme: Paris") == "CV_Eloise_O_Neil_R_D_Acme_Paris.docx"
    assert docx_name("Jeanne Exemple", "") == "CV_Jeanne_Exemple.docx"
