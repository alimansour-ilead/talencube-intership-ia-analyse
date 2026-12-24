"""Tests de scripts/calibrate_face.py : calculs FAR / FRR / EER et recherche des paires (sans modèle)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import calibrate_face as cf  # noqa: E402


def test_separated_scores_give_zero_eer_and_ordered_thresholds():
    g = [0.6, 0.65, 0.7, 0.75, 0.8]
    i = [0.0, 0.05, 0.1, 0.15, 0.2]
    m = cf.compute_metrics(g, i, target_far=0.0, target_frr=0.0)
    assert m["eer"] == 0.0
    assert m["reject"] <= m["accept"]
    assert max(i) < m["accept"] <= min(g)
    assert m["far_at_accept"] == 0.0 and m["frr_at_accept"] == 0.0


def test_overlap_gives_nonzero_eer_and_review_band():
    rng = np.random.default_rng(0)
    g = rng.normal(0.55, 0.12, 400)
    i = rng.normal(0.10, 0.12, 400)
    m = cf.compute_metrics(g, i, target_far=0.01, target_frr=0.05)
    assert 0.0 < m["eer"] < 0.2
    assert m["far_at_accept"] <= 0.01
    assert m["genuine_rejected"] <= 0.05
    assert m["reject"] <= m["accept"]


def test_far_and_frr_definitions():
    assert cf.far_at(np.array([0.1, 0.5, 0.9]), 0.5) == pytest.approx(2 / 3)   # >= seuil
    assert cf.frr_at(np.array([0.1, 0.5, 0.9]), 0.5) == pytest.approx(1 / 3)   # < seuil


def test_resolution_warning_flag():
    m = cf.compute_metrics([0.7] * 10, [0.1, 0.2, 0.15, 0.05], target_far=0.001)
    assert m["far_target_reachable"] is False
    assert m["far_resolution"] == pytest.approx(0.25)


def test_requires_both_kinds_of_pairs():
    with pytest.raises(ValueError):
        cf.compute_metrics([], [0.1])
    with pytest.raises(ValueError):
        cf.compute_metrics([0.5], [])


def test_scores_split_genuine_and_impostor():
    e = lambda *v: np.array(v, dtype=np.float32) / np.linalg.norm(v)
    emb = {"a": (e(1, 0), e(1, 0.1)), "b": (e(0, 1), e(0.1, 1))}
    g, i = cf.scores(emb)
    assert {x[:2] for x in g} == {("a", "a"), ("b", "b")}
    assert {x[:2] for x in i} == {("a", "b"), ("b", "a")}
    assert min(x[2] for x in g) > max(x[2] for x in i)


def test_find_pairs(tmp_path):
    (tmp_path / "ali").mkdir(); (tmp_path / "ali" / "selfie.png").write_bytes(b"x"); (tmp_path / "ali" / "cin.pdf").write_bytes(b"x")
    (tmp_path / "sara").mkdir(); (tmp_path / "sara" / "selfie.jpg").write_bytes(b"x")
    pairs, skipped = cf.find_pairs(tmp_path)
    assert [p[0] for p in pairs] == ["ali"] and skipped == ["sara"]
