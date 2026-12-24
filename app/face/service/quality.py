"""Contrôle de qualité du visage (taille, netteté, luminosité, pose) avant toute comparaison."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from app.face.service import detector
from app.face.service.errors import quality_error


@dataclass(frozen=True)
class QualityProfile:
    min_face_px: int
    min_blur: float
    min_bright: float
    max_bright: float
    max_yaw: float
    max_pitch: float
    min_det_score: float


SELFIE = QualityProfile(120, 40, 60, 200, 25, 25, 0.7)
CIN = QualityProfile(40, 15, 50, 225, 35, 35, 0.3)       # photo de CIN : petite, reflets


def area(face) -> float:
    x1, y1, x2, y2 = face.bbox
    return float((x2 - x1) * (y2 - y1))


def metrics(img: np.ndarray, face) -> dict:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return {"face_px": 0, "blur": 0.0, "brightness": 0.0, "yaw": 0.0, "pitch": 0.0,
                "det_score": round(float(face.det_score), 3)}
    gray = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2GRAY)
    pose = getattr(face, "pose", None)          # [pitch, yaw, roll]
    return {
        "face_px": int(x2 - x1),
        "blur": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "brightness": round(float(gray.mean()), 1),
        "pitch": round(float(pose[0]), 1) if pose is not None else 0.0,
        "yaw": round(float(pose[1]), 1) if pose is not None else 0.0,
        "det_score": round(float(face.det_score), 3),
    }


def valid_face(img: np.ndarray, profile: QualityProfile, single_only: bool, source: Optional[str] = None):
    """Renvoie (visage principal, mesures) ou lève une erreur 422 explicite."""
    faces = sorted(detector.detect(img, relaxed=(profile is CIN)), key=area, reverse=True)
    if not faces:
        raise quality_error("no_face", None, source)
    main = faces[0]
    if single_only and len(faces) > 1 and area(faces[1]) > 0.25 * area(main):
        raise quality_error("multiple_faces", None, source)
    m = metrics(img, main)
    if m["det_score"] < profile.min_det_score:
        raise quality_error("low_confidence", m, source)
    if m["face_px"] < profile.min_face_px:
        raise quality_error("face_too_small", m, source)
    if m["brightness"] < profile.min_bright:
        raise quality_error("too_dark", m, source)
    if m["brightness"] > profile.max_bright:
        raise quality_error("too_bright", m, source)
    if m["blur"] < profile.min_blur:
        raise quality_error("blurry", m, source)
    if abs(m["yaw"]) > profile.max_yaw or abs(m["pitch"]) > profile.max_pitch:
        raise quality_error("bad_pose", m, source)
    return main, m
