"""Authentification des appels à l'API : le token émis par le backend Spring est vérifié AVANT tout traitement.

Deux modes (variable AUTH_MODE) :

* ``jwt``        : le token est un JWT signé par Spring ; il est vérifié ici (signature, expiration, émetteur,
                   audience). Aucun appel réseau : rapide, et le service reste disponible si Spring est lent.
* ``introspect`` : le token est transmis à Spring (SPRING_VALIDATE_URL) qui répond 200 s'il est valide.
                   À utiliser si les tokens sont opaques / des identifiants de session. Le résultat est mis en
                   cache quelques secondes (AUTH_CACHE_SECONDS) pour ne pas interroger Spring à chaque requête.

Sans configuration valide, l'API REFUSE tout (fail closed). ``AUTH_MODE=off`` (développement local uniquement)
désactive la vérification.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuthUser:
    id: str
    roles: tuple[str, ...] = ()


def _unauthorized(detail: str = "Authentification requise.") -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def _bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise _unauthorized()
    return token.strip()


def _roles_from(claims: dict) -> tuple[str, ...]:
    raw = claims.get("roles") or claims.get("authorities") or claims.get("role") or []
    if isinstance(raw, str):
        raw = [raw]
    return tuple(str(r) for r in raw)


# --------------------------------------------------------------------------- mode jwt

_jwks_client = None
_jwks_lock = threading.Lock()


def _verification_key(token: str):
    """Clé de vérification : JWKS (RS/ES) > clé publique PEM > secret partagé (HS)."""
    global _jwks_client
    import jwt  # noqa: PLC0415

    jwks_url = os.getenv("JWT_JWKS_URL", "").strip()
    if jwks_url:
        with _jwks_lock:
            if _jwks_client is None:
                _jwks_client = jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)
        return _jwks_client.get_signing_key_from_jwt(token).key
    public_key = os.getenv("JWT_PUBLIC_KEY", "").strip().replace("\\n", "\n")
    if public_key:
        return public_key
    secret = os.getenv("JWT_SECRET", "")
    if not secret:
        raise RuntimeError("JWT_SECRET, JWT_PUBLIC_KEY ou JWT_JWKS_URL doit être défini.")
    if os.getenv("JWT_SECRET_IS_BASE64", "0") == "1":
        return base64.b64decode(secret)
    return secret.encode("utf-8")


def _verify_jwt(token: str) -> AuthUser:
    import jwt  # noqa: PLC0415

    algorithms = [a.strip() for a in os.getenv("JWT_ALGORITHMS", "HS256").split(",") if a.strip()]
    if "none" in (a.lower() for a in algorithms):
        raise RuntimeError("L'algorithme « none » est interdit.")
    issuer = os.getenv("JWT_ISSUER", "").strip() or None
    audience = os.getenv("JWT_AUDIENCE", "").strip() or None
    options = {"require": ["exp"], "verify_aud": audience is not None}
    try:
        claims = jwt.decode(token, _verification_key(token), algorithms=algorithms,
                            issuer=issuer, audience=audience, options=options,
                            leeway=int(os.getenv("JWT_LEEWAY_SECONDS", "10")))
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Session expirée : reconnectez-vous.") from exc
    except jwt.PyJWTError as exc:
        logger.info("JWT refusé : %s", exc)
        raise _unauthorized("Token invalide.") from exc
    subject = str(claims.get("sub") or claims.get("userId") or claims.get("id") or "")
    if not subject:
        raise _unauthorized("Token sans identifiant utilisateur.")
    return AuthUser(subject, _roles_from(claims))


# --------------------------------------------------------------------------- mode introspect

_cache: dict[str, tuple[float, AuthUser]] = {}
_cache_lock = threading.Lock()


def _introspect(token: str) -> AuthUser:
    import httpx  # noqa: PLC0415

    url = os.getenv("SPRING_VALIDATE_URL", "").strip()
    if not url.startswith("https://") and os.getenv("AUTH_ALLOW_HTTP", "0") != "1":
        raise RuntimeError("SPRING_VALIDATE_URL doit être une URL https://.")
    key = hashlib.sha256(token.encode()).hexdigest()
    ttl = float(os.getenv("AUTH_CACHE_SECONDS", "60"))
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
        for k in [k for k, v in _cache.items() if v[0] <= now]:  # purge des entrées expirées
            _cache.pop(k, None)
    try:
        resp = httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=5.0, follow_redirects=False)
    except httpx.HTTPError as exc:
        logger.warning("Vérification du token impossible (Spring injoignable) : %s", exc)
        raise HTTPException(status_code=503, detail="Service d'authentification indisponible.") from exc
    if resp.status_code in (401, 403):
        raise _unauthorized("Token invalide ou expiré.")
    if resp.status_code != 200:
        logger.warning("Réponse inattendue de Spring (%s)", resp.status_code)
        raise HTTPException(status_code=503, detail="Service d'authentification indisponible.")
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    subject = str(data.get("id") or data.get("userId") or data.get("username") or data.get("sub")
                  or "user-" + key[:12])
    user = AuthUser(subject, _roles_from(data))
    with _cache_lock:
        _cache[key] = (now + ttl, user)
    return user


# --------------------------------------------------------------------------- dépendance FastAPI

def require_user(request: Request) -> AuthUser:
    """Dépendance FastAPI (fonction synchrone : exécutée dans un thread, la boucle d'événements reste libre)."""
    mode = os.getenv("AUTH_MODE", "").strip().lower()
    if mode == "off":
        return AuthUser("local-dev")
    if mode not in ("jwt", "introspect"):
        logger.error("AUTH_MODE absent ou invalide (« jwt » ou « introspect » attendu) : accès refusé.")
        raise HTTPException(status_code=503, detail="Authentification non configurée sur le serveur.")
    token = _bearer(request)
    try:
        return _verify_jwt(token) if mode == "jwt" else _introspect(token)
    except RuntimeError as exc:  # configuration incorrecte : jamais d'accès par défaut
        logger.error("Configuration d'authentification incorrecte : %s", exc)
        raise HTTPException(status_code=503, detail="Authentification mal configurée sur le serveur.") from exc


def require_role(role: str):
    """≈ @PreAuthorize("hasRole('ADMIN')") : « Depends(require_role("ADMIN")) » sur une route.
    Accepte « ADMIN » comme « ROLE_ADMIN » (préfixe ajouté par Spring Security)."""
    def check(user: AuthUser = Depends(require_user)) -> AuthUser:
        if role not in user.roles and f"ROLE_{role}" not in user.roles:
            raise HTTPException(status_code=403, detail="Droits insuffisants.")
        return user
    return check
