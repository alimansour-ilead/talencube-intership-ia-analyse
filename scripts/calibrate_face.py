"""Calibration des seuils de vérification faciale (FAR / FRR / EER) sur de vraies paires selfie / CIN.

Usage (depuis la racine du projet, avec le .venv actif) :
    python scripts/calibrate_face.py <dossier_donnees> [--far 0.001] [--frr 0.01] [--csv scores.csv]

Dossier attendu : un sous-dossier par personne, avec deux fichiers :
    <dossier_donnees>/<personne>/selfie.jpg   (ou .jpeg / .png)
    <dossier_donnees>/<personne>/cin.jpg      (ou .jpeg / .png / .pdf)

- Paires « authentiques » : selfie et CIN de la MÊME personne.
- Paires « imposteurs »   : selfie d'une personne avec la CIN d'une AUTRE (toutes les combinaisons).
- Les images passent par les mêmes contrôles de qualité que le service : une image refusée est comptée à part.

Données personnelles : ne mettez ces photos que sur un poste autorisé, avec le consentement des personnes,
et ne les versionnez jamais (le dossier calibration_data/ est ignoré par Git).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import math

import numpy as np

SELFIE_EXT = (".jpg", ".jpeg", ".png")
CIN_EXT = (".jpg", ".jpeg", ".png", ".pdf")


def far_at(impostor: np.ndarray, t: float) -> float:
    """Part des imposteurs acceptés à ce seuil (score >= t)."""
    return float(np.mean(impostor >= t)) if impostor.size else 0.0


def frr_at(genuine: np.ndarray, t: float) -> float:
    """Part des authentiques refusés à ce seuil (score < t)."""
    return float(np.mean(genuine < t)) if genuine.size else 0.0


def compute_metrics(genuine, impostor, target_far: float = 0.001, target_frr: float = 0.01) -> dict:
    """Calcule l'EER et propose les deux seuils (accepter / refuser).

    - accepter : plus petit seuil dont le FAR est <= target_far (peu d'imposteurs acceptés) ;
    - refuser  : plus grand seuil dont le FRR est <= target_frr (peu d'authentiques refusés d'office) ;
    - entre les deux : « à vérifier » par un humain.
    """
    g = np.sort(np.asarray(genuine, dtype=float))
    i = np.sort(np.asarray(impostor, dtype=float))
    if g.size == 0 or i.size == 0:
        raise ValueError("Il faut au moins une paire authentique et une paire imposteur.")

    candidates = np.unique(np.concatenate([g, i, [g.min() - 1e-6, i.max() + 1e-6]]))

    eer, eer_t, best = 1.0, float(candidates[0]), 2.0
    for t in candidates:
        far, frr = far_at(i, t), frr_at(g, t)
        gap = abs(far - frr)
        if gap < best:
            best, eer, eer_t = gap, (far + frr) / 2, float(t)

    accept = next((float(t) for t in candidates if far_at(i, t) <= target_far), float(candidates[-1]))
    reject = next((float(t) for t in reversed(candidates) if frr_at(g, t) <= target_frr), float(candidates[0]))
    # arrondis dans le sens sûr : « accepter » vers le haut, « refuser » vers le bas
    accept = math.ceil(accept * 1e4) / 1e4
    reject = min(math.floor(reject * 1e4) / 1e4, accept)

    in_review = lambda x: float(np.mean((x >= reject) & (x < accept)))
    return {
        "n_genuine": int(g.size), "n_impostor": int(i.size),
        "eer": round(eer, 4), "eer_threshold": round(eer_t, 4),
        "accept": round(accept, 4), "reject": round(reject, 4),
        "far_at_accept": round(far_at(i, accept), 5), "frr_at_accept": round(frr_at(g, accept), 4),
        "genuine_rejected": round(frr_at(g, reject), 4), "impostor_rejected": round(1 - far_at(i, reject), 4),
        "genuine_in_review": round(in_review(g), 4), "impostor_in_review": round(in_review(i), 4),
        "far_resolution": round(1 / i.size, 6),
        "far_target_reachable": bool(1 / i.size <= target_far),
    }


def find_pairs(root: Path):
    """Liste (nom, fichier selfie, fichier CIN) pour chaque sous-dossier complet."""
    pairs, skipped = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        selfie = next((f for e in SELFIE_EXT for f in [d / f"selfie{e}"] if f.exists()), None)
        cin = next((f for e in CIN_EXT for f in [d / f"cin{e}"] if f.exists()), None)
        (pairs if selfie and cin else skipped).append((d.name, selfie, cin) if selfie and cin else d.name)
    return pairs, skipped


def embeddings(pairs):
    """Empreintes normalisées par personne, via les mêmes contrôles que le service. Retourne (ok, refus)."""
    from fastapi import HTTPException
    from app.face.service.face_service import _embedding
    from app.face.service.images import decode_image
    from app.face.service.quality import CIN, SELFIE, valid_face

    ok, refused = {}, []
    for name, selfie_path, cin_path in pairs:
        try:
            s_face, _ = valid_face(decode_image(selfie_path.read_bytes(), "selfie"), SELFIE, True, "selfie")
            c_face, _ = valid_face(decode_image(cin_path.read_bytes(), "cin"), CIN, False, "cin")
            ok[name] = (_embedding(s_face), _embedding(c_face))
        except HTTPException as e:
            d = e.detail if isinstance(e.detail, dict) else {}
            refused.append((name, d.get("source", "?"), d.get("code", str(e.detail))))
    return ok, refused


def scores(emb: dict):
    """Scores authentiques et imposteurs (cosinus des empreintes normalisées)."""
    names = list(emb)
    genuine, impostor = [], []
    for a in names:
        for b in names:
            sim = float(np.dot(emb[a][0], emb[b][1]))
            (genuine if a == b else impostor).append((a, b, sim))
    return genuine, impostor


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--far", type=float, default=0.001, help="FAR cible au seuil « accepter » (défaut 0,1 %%)")
    ap.add_argument("--frr", type=float, default=0.01, help="Part max d'authentiques refusés d'office (défaut 1 %%)")
    ap.add_argument("--csv", type=Path, help="Écrit tous les scores dans ce fichier CSV")
    args = ap.parse_args(argv)

    if not args.data_dir.is_dir():
        print(f"Dossier introuvable : {args.data_dir}")
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    pairs, skipped = find_pairs(args.data_dir)
    print(f"{len(pairs)} personne(s) avec selfie + CIN ; {len(skipped)} dossier(s) incomplet(s) ignoré(s).")
    emb, refused = embeddings(pairs)
    for name, src, code in refused:
        print(f"  refusé par le contrôle de qualité : {name} ({src}) -> {code}")
    if len(emb) < 2:
        print("Il faut au moins 2 personnes valides pour former des paires imposteurs.")
        return 2

    genuine, impostor = scores(emb)
    m = compute_metrics([x[2] for x in genuine], [x[2] for x in impostor], args.far, args.frr)

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["type", "selfie_de", "cin_de", "similarite"])
            for kind, rows in (("authentique", genuine), ("imposteur", impostor)):
                w.writerows([kind, a, b, round(s, 4)] for a, b, s in rows)

    print(f"\nPaires : {m['n_genuine']} authentiques, {m['n_impostor']} imposteurs "
          f"({len(refused)} personne(s) écartée(s) pour qualité).")
    print(f"EER (taux d'égale erreur) : {m['eer']:.2%} au seuil {m['eer_threshold']}")
    print(f"\nSeuils proposés :\n  VERIFY_ACCEPT={m['accept']}\n  VERIFY_REJECT={m['reject']}")
    print(f"À ces seuils : faux acceptés = {m['far_at_accept']:.3%} ; authentiques non acceptés = {m['frr_at_accept']:.1%} ;")
    print(f"  authentiques en « à vérifier » = {m['genuine_in_review']:.1%} ; imposteurs en « à vérifier » = {m['impostor_in_review']:.1%} ;")
    print(f"  authentiques refusés d'office = {m['genuine_rejected']:.1%}.")
    if not m["far_target_reachable"]:
        print(f"\nATTENTION : avec {m['n_impostor']} paires imposteurs, le plus petit FAR mesurable est "
              f"{m['far_resolution']:.3%} : la cible {args.far:.3%} ne peut pas être prouvée. Ajoutez des personnes.")
    if m["n_genuine"] < 30:
        print(f"ATTENTION : seulement {m['n_genuine']} paires authentiques : estimation très imprécise "
              "(viser plusieurs centaines de personnes pour une décision réelle).")
    print("\nCes seuils valent pour CE jeu de données et CE modèle (buffalo_l). Refaire la mesure si le modèle change.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
