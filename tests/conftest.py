import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

HAS_OFFICE = bool(shutil.which("soffice") or shutil.which("libreoffice"))
needs_office = pytest.mark.skipif(not HAS_OFFICE, reason="LibreOffice absent : contrôle du rendu PDF impossible")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, tmp_path):
    """Les tests ne contactent jamais Groq : étiquetage par marqueurs uniquement, clé factice."""
    monkeypatch.setenv("CV_TOKEN_DB", str(tmp_path / "tokens.db"))
    monkeypatch.setenv("CV_LABELER", "strict")
    monkeypatch.setenv("CV_HEADER_FOOTER", "keep")   # les tests de contenu comparent au contact du cabinet
    monkeypatch.setenv("CV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")
    monkeypatch.delenv("CV_USE_TEMPLATE_LAYOUT", raising=False)


@pytest.fixture(scope="session")
def ilead_template() -> bytes:
    return (ROOT / "app" / "cv" / "resources" / "CV_Template_Standard_I-Lead.docx").read_bytes()


@pytest.fixture
def auth_headers(monkeypatch):
    """Configure la vérification de token (mode jwt) et renvoie une fonction qui fabrique l'en-tête Authorization
    d'un utilisateur donné, comme le ferait le backend Spring."""
    import time
    import jwt
    secret = "s" * 40
    monkeypatch.setenv("AUTH_MODE", "jwt")
    monkeypatch.setenv("JWT_SECRET", secret)

    def make(user_id: str = "acme") -> dict:
        token = jwt.encode({"sub": user_id, "exp": int(time.time()) + 300}, secret, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}
    return make
