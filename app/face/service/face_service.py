"""FaceService (≈ @Service) : vérification d'identité = selfie en direct comparé à la photo de la CIN.

Sans état : rien n'est mémorisé côté Python, chaque appel est indépendant.
Le service ne décide PAS de l'accès : il renvoie un statut ; c'est Spring / Angular qui l'appliquent
(seul « accepted » doit ouvrir l'accès à l'examen).
"""
from __future__ import annotations

import os
import time

import numpy as np

from app.face.service import detector
from app.face.service.images import decode_image
from app.face.service.quality import CIN, SELFIE, valid_face


def _embedding(face) -> np.ndarray:
    e = face.embedding.astype(np.float32)
    n = np.linalg.norm(e)
    return e / n if n > 0 else e


class FaceService:
    def preload(self) -> None:
        detector.preload_model()

    @staticmethod
    def thresholds() -> tuple[float, float]:
        """Similarité cosinus ArcFace — valeurs de départ À CALIBRER sur de vrais cas."""
        return float(os.getenv("VERIFY_ACCEPT", "0.40")), float(os.getenv("VERIFY_REJECT", "0.25"))

    def verify_identity(self, selfie: bytes, cin: bytes) -> dict:
        start = time.time()
        accept, reject = self.thresholds()
        selfie_face, selfie_q = valid_face(decode_image(selfie, "selfie"), SELFIE, True, "selfie")
        cin_face, cin_q = valid_face(decode_image(cin, "cin"), CIN, False, "cin")

        similarity = float(np.dot(_embedding(selfie_face), _embedding(cin_face)))
        if similarity >= accept:
            status = "accepted"
        elif similarity >= reject:
            status = "review"            # peut passer l'examen, dossier à vérifier par un humain
        else:
            status = "rejected"

        return {
            "status": status,
            "verified": status == "accepted",
            "similarity": round(similarity, 4),
            "thresholds": {"accept": accept, "reject": reject},
            "quality": {"selfie": selfie_q, "cin": cin_q},
            "processing_time": round(time.time() - start, 2),
        }
