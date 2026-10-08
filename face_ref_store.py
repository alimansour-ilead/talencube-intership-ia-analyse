"""
face_ref_store.py — Stockage de l'embedding de référence (selfie validé) d'un candidat.

Redis si REDIS_URL est définie (partagé entre réplicas), sinon repli en mémoire locale.
Clés préfixées "face_ref:" : aucun conflit si le même Redis sert un autre service.
"""
import os
import pickle
import re
import threading
import time
from typing import Optional

import numpy as np
import redis
from fastapi import HTTPException

REF_TTL_SECONDS = int(os.environ.get("FACE_REF_TTL", str(6 * 3600)))
_PREFIX = "face_ref:"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_redis_client: Optional[redis.Redis] = None
_url = os.environ.get("REDIS_URL")
if _url:
    try:
        _redis_client = redis.from_url(_url, socket_connect_timeout=5)
        _redis_client.ping()
        print("[FaceRefStore] ✅ Connecté à Redis")
    except Exception as e:
        print(f"[FaceRefStore] ❌ Redis indisponible ({e}) — repli mémoire locale")
        _redis_client = None
else:
    print("[FaceRefStore] ⚠️ REDIS_URL absente — mémoire locale (un seul réplica)")

_local: dict = {}
_lock = threading.Lock()


def _key(candidate_id: str) -> str:
    if not _ID_RE.match(candidate_id):
        raise HTTPException(400, "candidate_id invalide")
    return _PREFIX + candidate_id


def save_reference(candidate_id: str, emb: np.ndarray) -> None:
    key, emb = _key(candidate_id), emb.astype(np.float32)
    if _redis_client is not None:
        try:
            _redis_client.setex(key, REF_TTL_SECONDS, pickle.dumps(emb))
            return
        except Exception as e:
            print(f"[FaceRefStore] Écriture Redis impossible, repli local: {e}")
    with _lock:
        _local[key] = (emb, time.time() + REF_TTL_SECONDS)


def load_reference(candidate_id: str) -> Optional[np.ndarray]:
    key = _key(candidate_id)
    if _redis_client is not None:
        try:
            data = _redis_client.get(key)
            if data is not None:
                return pickle.loads(data)
        except Exception as e:
            print(f"[FaceRefStore] Lecture Redis impossible: {e}")
    with _lock:
        entry = _local.get(key)
        if entry and entry[1] > time.time():
            return entry[0]
    return None


def delete_reference(candidate_id: str) -> None:
    """À appeler en fin d'examen (RGPD : ne pas garder la référence plus que nécessaire)."""
    key = _key(candidate_id)
    if _redis_client is not None:
        try:
            _redis_client.delete(key)
        except Exception as e:
            print(f"[FaceRefStore] Suppression Redis impossible: {e}")
    with _lock:
        _local.pop(key, None)
