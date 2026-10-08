"""
face_verification.py — Vérification d'identité du candidat : selfie en direct vs photo de la CIN.

Se branche sur le service existant (main.py) comme un APIRouter :

    POST /verify_identity : selfie + CIN (JPG, PNG ou PDF) -> accepted | review | rejected

Points de conception :
  * Instance InsightFace DÉDIÉE en buffalo_l, même sur CPU. Le shared_arcface de
    main.py passe en buffalo_sc (88 %) sur CPU : trop faible pour valider une identité.
  * Sans état : rien n'est mémorisé côté Python, chaque appel est indépendant.
  * Le service ne décide pas de l'accès : il renvoie un statut, c'est Spring Boot / Angular
    qui l'appliquent (seul "accepted" doit ouvrir l'accès à l'examen).
"""
import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile


router = APIRouter(tags=["face-verification"])

# ─────────────────────────── Configuration ───────────────────────────
API_KEY = os.environ.get("FACE_API_KEY", "")          # vide = pas d'auth (dev)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_SIDE = 1600

# Similarité cosinus ArcFace — valeurs de départ À CALIBRER sur vos vrais cas.
VERIFY_ACCEPT = float(os.environ.get("VERIFY_ACCEPT", "0.40"))
VERIFY_REJECT = float(os.environ.get("VERIFY_REJECT", "0.25"))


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
CIN = QualityProfile(40, 15, 50, 225, 35, 35, 0.3)   # photo de CIN : petite, reflets

MESSAGES = {
    "invalid_image": "Image illisible ou format non supporté.",
    "no_face": "Aucun visage détecté.",
    "multiple_faces": "Plusieurs visages détectés. Une seule personne doit être visible.",
    "face_too_small": "Visage trop petit. Rapprochez-vous de la caméra.",
    "blurry": "Image floue. Stabilisez la caméra ou améliorez la mise au point.",
    "too_dark": "Image trop sombre. Améliorez l'éclairage.",
    "too_bright": "Image trop claire ou reflet important. Évitez la lumière directe.",
    "bad_pose": "Visage non frontal. Regardez droit vers la caméra.",
    "low_confidence": "Visage peu net ou partiellement caché.",
    "pdf_unreadable": "PDF illisible, vide ou protégé par un mot de passe.",
}

# ─────────────────── Modèle dédié (chargement paresseux) ───────────────────
_model = None
_model_lock = threading.Lock()      # protège le chargement
_infer_lock = threading.Lock()      # une inférence à la fois (évite de saturer le CPU)


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from insightface.app import FaceAnalysis
                try:
                    import onnxruntime as ort
                    # On regarde ce que onnxruntime sait réellement faire (pas torch)
                    gpu = "CUDAExecutionProvider" in ort.get_available_providers()
                except Exception:
                    gpu = False
                providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                             if gpu else ["CPUExecutionProvider"])
                m = FaceAnalysis(name="buffalo_l", providers=providers)
                m.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640))
                _model = m
                print(f"[FaceVerif] ✅ buffalo_l chargé ({'GPU' if gpu else 'CPU'})")
    return _model


def preload_model():
    """À appeler au démarrage (startup_event) pour éviter la latence de la 1re requête."""
    _get_model()


def _run_detection(model, img: np.ndarray, padded: bool):
    """Un essai de détection ; avec bordure grise si padded=True (coordonnées ramenées à l'original)."""
    if not padded:
        return model.get(img)
    h, w = img.shape[:2]
    p = int(max(h, w) * 0.4)
    big = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    faces = model.get(big)
    for f in faces:
        f.bbox = f.bbox - np.array([p, p, p, p], dtype=f.bbox.dtype)
        if getattr(f, "kps", None) is not None:
            f.kps = f.kps - p
    return faces


def _detect(img: np.ndarray, relaxed: bool = False):
    """
    Détecte les visages en essayant plusieurs stratégies, la première qui trouve quelque chose gagne.

    Normal (selfie) : 640 px, puis avec bordure
        (un selfie très rapproché, visage qui remplit le cadre, échappe au détecteur sinon).
    Tolérant (photo de CIN : petit visage, reflets, filigrane) : en plus, seuil de détection abaissé
        à 0.3 et résolution d'analyse jusqu'à 1024 px.
    """
    plan = [((640, 640), 0.5, False), ((640, 640), 0.5, True)]
    if relaxed:
        plan = [((640, 640), 0.5, False), ((640, 640), 0.3, False),
                ((1024, 1024), 0.3, False), ((640, 640), 0.3, True)]

    with _infer_lock:
        model = _get_model()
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
            det.input_size, det.det_thresh = saved   # on remet les réglages par défaut


# ─────────────────────────── Sécurité ───────────────────────────
def require_key(x_api_key: str = Header(default="")):
    if API_KEY and not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "Clé API invalide")


# ─────────────────────────── Utilitaires image ───────────────────────────
def _quality_error(code: str, metrics: Optional[dict] = None,
                   source: Optional[str] = None) -> HTTPException:
    """source = 'selfie' ou 'cin' : permet au frontend de renvoyer à la bonne étape."""
    return HTTPException(422, {"code": code, "message": MESSAGES[code],
                               "metrics": metrics or {}, "source": source})


def _pdf_first_page(data: bytes, source: Optional[str]) -> np.ndarray:
    """Rend la 1re page d'un PDF en image (scan de CIN). Nécessite PyMuPDF (pip install pymupdf)."""
    try:
        try:
            import pymupdf as fitz          # nom actuel (PyMuPDF >= 1.24.3)
        except ImportError:
            import fitz                     # anciennes versions
    except ImportError:
        raise HTTPException(500, "Lecture des PDF indisponible : installer pymupdf sur le serveur")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
        if doc.needs_pass or doc.page_count == 0:
            raise ValueError("pdf protégé ou vide")
        page = doc[0]
        # ~200 dpi, mais sans dépasser MAX_SIDE*1.25 px sur le grand côté (pages géantes)
        zoom = min(200 / 72, MAX_SIDE * 1.25 / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        doc.close()
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR if pix.n == 1 else cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"[FaceVerif] PDF illisible ({source}) : {e}")
        raise _quality_error("pdf_unreadable", None, source)


def _read_image(upload: UploadFile, source: Optional[str] = None) -> np.ndarray:
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (max 5 Mo)")

    if data[:5] == b"%PDF-":                       # détecté par le contenu, pas par l'extension
        if source != "cin":
            raise _quality_error("invalid_image", None, source)    # le PDF n'est accepté que pour la CIN
        img = _pdf_first_page(data, source)
    else:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise _quality_error("invalid_image", None, source)

    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _area(f) -> float:
    x1, y1, x2, y2 = f.bbox
    return float((x2 - x1) * (y2 - y1))


def _metrics(img: np.ndarray, f) -> dict:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in f.bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return {"face_px": 0, "blur": 0.0, "brightness": 0.0, "yaw": 0.0, "pitch": 0.0,
                "det_score": round(float(f.det_score), 3)}
    gray = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2GRAY)
    pose = getattr(f, "pose", None)          # [pitch, yaw, roll]
    return {
        "face_px": int(x2 - x1),
        "blur": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "brightness": round(float(gray.mean()), 1),
        "pitch": round(float(pose[0]), 1) if pose is not None else 0.0,
        "yaw": round(float(pose[1]), 1) if pose is not None else 0.0,
        "det_score": round(float(f.det_score), 3),
    }


def _valid_face(img: np.ndarray, profile: QualityProfile, single_only: bool,
                source: Optional[str] = None):
    faces = sorted(_detect(img, relaxed=(profile is CIN)), key=_area, reverse=True)
    if not faces:
        raise _quality_error("no_face", None, source)
    main = faces[0]
    if single_only and len(faces) > 1 and _area(faces[1]) > 0.25 * _area(main):
        raise _quality_error("multiple_faces", None, source)
    m = _metrics(img, main)
    if m["det_score"] < profile.min_det_score:
        raise _quality_error("low_confidence", m, source)
    if m["face_px"] < profile.min_face_px:
        raise _quality_error("face_too_small", m, source)
    if m["brightness"] < profile.min_bright:
        raise _quality_error("too_dark", m, source)
    if m["brightness"] > profile.max_bright:
        raise _quality_error("too_bright", m, source)
    if m["blur"] < profile.min_blur:
        raise _quality_error("blurry", m, source)
    if abs(m["yaw"]) > profile.max_yaw or abs(m["pitch"]) > profile.max_pitch:
        raise _quality_error("bad_pose", m, source)
    return main, m


def _norm_emb(face) -> np.ndarray:
    e = face.embedding.astype(np.float32)
    n = np.linalg.norm(e)
    return e / n if n > 0 else e


def _sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


# ─────────────────────────── Endpoints ───────────────────────────
@router.post("/verify_identity", dependencies=[Depends(require_key)])
def verify_identity(selfie: UploadFile = File(...),
                    cin: UploadFile = File(...)):
    """Selfie en direct vs photo de la CIN (avant l'examen)."""
    start = time.time()
    selfie_face, selfie_q = _valid_face(_read_image(selfie, "selfie"), SELFIE, True, "selfie")
    cin_face, cin_q = _valid_face(_read_image(cin, "cin"), CIN, False, "cin")

    selfie_emb, cin_emb = _norm_emb(selfie_face), _norm_emb(cin_face)
    sim = _sim(selfie_emb, cin_emb)

    if sim >= VERIFY_ACCEPT:
        status = "accepted"
    elif sim >= VERIFY_REJECT:
        status = "review"            # peut passer l'examen, dossier à vérifier par un humain
    else:
        status = "rejected"

    return {
        "status": status,
        "verified": status == "accepted",
        "similarity": round(sim, 4),
        "thresholds": {"accept": VERIFY_ACCEPT, "reject": VERIFY_REJECT},
        "quality": {"selfie": selfie_q, "cin": cin_q},
        "processing_time": round(time.time() - start, 2),
    }