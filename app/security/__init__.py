"""Sécurité (≈ Spring Security) : vérification du token émis par le backend Spring."""
from app.security.auth import AuthUser, require_role, require_user

__all__ = ["AuthUser", "require_role", "require_user"]
