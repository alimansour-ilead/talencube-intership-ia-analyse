"""Détection de visages et empreintes (InsightFace buffalo_l, via onnxruntime : pas de torch).

Instance DÉDIÉE en buffalo_l, même sur CPU : le modèle plus léger (buffalo_sc) est trop faible pour valider
une identité. Chargement paresseux (la 1re requête télécharge le modèle ~280 Mo si absent), ou au démarrage
avec FACE_PRELOAD=1.
"""
from __future__ import annotations

import logging
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_model = None
_model_lock = threading.Lock()      # protège le chargement
_infer_lock = threading.Lock()      # une inférence à la fois (évite de saturer le CPU)


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from insightface.app import FaceAnalysis
                try:
                    import onnxruntime as ort
                    gpu = "CUDAExecutionProvider" in ort.get_available_providers()
                except Exception:
                    gpu = False
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
                model = FaceAnalysis(name="buffalo_l", providers=providers)
                model.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640))
                _model = model
                logger.info("[Face] buffalo_l chargé (%s)", "GPU" if gpu else "CPU")
    return _model


def preload_model() -> None:
    """Évite la latence de la 1re requête."""
    get_model()


def _run_detection(model, img: np.ndarray, padded: bool):
    """Un essai de détection ; avec bordure grise si padded=True (coordonnées ramenées à l'original)."""
    if not padded:
        return model.get(img)
    h, w = img.shape[:2]
    pad = int(max(h, w) * 0.4)
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    faces = model.get(big)
    for f in faces:
        f.bbox = f.bbox - np.array([pad, pad, pad, pad], dtype=f.bbox.dtype)
        if getattr(f, "kps", None) is not None:
            f.kps = f.kps - pad
    return faces


def detect(img: np.ndarray, relaxed: bool = False):
    """Détecte les visages avec plusieurs stratégies ; la première qui trouve quelque chose gagne.

    Normal (selfie) : 640 px, puis avec bordure (un selfie très rapproché échappe au détecteur sinon).
    Tolérant (photo de CIN : petit visage, reflets, filigrane) : seuil abaissé à 0.3, jusqu'à 1024 px.
    """
    plan = [((640, 640), 0.5, False), ((640, 640), 0.5, True)]
    if relaxed:
        plan = [((640, 640), 0.5, False), ((640, 640), 0.3, False),
                ((1024, 1024), 0.3, False), ((640, 640), 0.3, True)]

    with _infer_lock:
        model = get_model()
        det = model.det_model
        saved = (getattr(det, "input_size", (640, 640)), getattr(det, "det_thresh", 0.5))
        try:
            for size, thresh, padded in plan:
                det.input_size, det.det_thresh = size, thresh
                faces = _run_detection(model, img, padded)
                if faces:
                    return faces
            return []
        finally:
            det.input_size, det.det_thresh = saved      # on remet les réglages par défaut
