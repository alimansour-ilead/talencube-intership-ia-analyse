"""Lecture des images envoyées (JPG, PNG, ou PDF pour la CIN) -> tableau OpenCV (BGR)."""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from fastapi import HTTPException

from app.face.service.errors import quality_error

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_SIDE = 1600


def _pdf_first_page(data: bytes, source: Optional[str]) -> np.ndarray:
    """Rend la 1re page d'un PDF en image (scan de CIN). Nécessite PyMuPDF."""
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
        # ~200 dpi, sans dépasser MAX_SIDE*1.25 px sur le grand côté (pages géantes)
        zoom = min(200 / 72, MAX_SIDE * 1.25 / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        doc.close()
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR if pix.n == 1 else cv2.COLOR_RGB2BGR)
    except Exception as exc:
        logger.warning("PDF illisible (%s) : %s", source, exc)
        raise quality_error("pdf_unreadable", None, source)


def decode_image(data: bytes, source: Optional[str] = None) -> np.ndarray:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (max 5 Mo)")

    if data[:5] == b"%PDF-":                       # détecté par le contenu, pas par l'extension
        if source != "cin":
            raise quality_error("invalid_image", None, source)    # le PDF n'est accepté que pour la CIN
        img = _pdf_first_page(data, source)
    else:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise quality_error("invalid_image", None, source)

    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img
