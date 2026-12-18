"""Sécurité de l'API : le token émis par Spring est vérifié avant tout traitement."""
import base64
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import jwt
import pytest
from fastapi.testclient import TestClient

SECRET = "x" * 40
CV_TEXT = b"Jeanne Exemple\nIngenieure donnees\n2019-2024 Acme : pipelines Spark et SQL, entrepots de donnees."
FILES = lambda: {"cvs": ("cv.txt", CV_TEXT), "template": ("t.docx", b"PK")}
DATA = {"target_role": "Dev", "groq_api_key": "gsk_pirate"}
JWT_ENV = {"AUTH_MODE": "jwt", "JWT_SECRET": SECRET, "CORS_ORIGINS": "https://front.example.com"}


class FakeResult:
    docx_filename = "CV.docx"; company = "c"; role = "r"; template_filename = "t.docx"; status = "ok"
    page_count = 1; estimated_pages = None; blank_pages = []; docx_bytes = b"PK"; pdf_bytes = None
    validation = {}; render = {}; notes = []; error = None; tailored_cv = {}


@pytest.fixture
def seen(monkeypatch):
    """Remplace la génération par une doublure et mémorise ce que le contrôleur lui a transmis."""
    from app.cv.service import cv_service as generation
    calls = {"clients": [], "api_key": "unset"}

    def fake_generate_one(*args, **kwargs):
        calls["api_key"] = kwargs.get("api_key")
        return FakeResult()

    monkeypatch.setattr(generation, "generate_one", fake_generate_one)
    monkeypatch.setattr(generation, "set_client", lambda c: calls["clients"].append(c))
    return calls


@pytest.fixture
def make_client(monkeypatch):
    def make(env):
        for k in list(os.environ):
            if k.startswith(("AUTH_", "JWT_", "SPRING_", "CORS_", "ALLOW_", "CV_ADMIN", "CV_MAX_UPLOAD")):
                monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        from app.main import create_app
        return TestClient(create_app())
    return make


def tok(secret=SECRET, exp=300, **claims):
    return jwt.encode({"sub": "u42", "exp": int(time.time()) + exp, **claims}, secret, algorithm="HS256")


def H(token):
    return {"Authorization": f"Bearer {token}"}


def test_no_token_refused(make_client):
    assert make_client(JWT_ENV).post("/api/generate", files=FILES(), data=DATA).status_code == 401


def test_valid_token_ok_client_id_from_token_and_browser_groq_key_ignored(make_client, seen):
    c = make_client(JWT_ENV)
    r = c.post("/api/generate", files=FILES(), data=DATA, headers={**H(tok()), "X-Client-Id": "usurpe"})
    assert r.status_code == 200, r.text
    assert seen["clients"][-1] == "u42"          # identifiant du token, pas de l'en-tête
    assert seen["api_key"] is None               # clé Groq envoyée par le navigateur ignorée


def test_expired_forged_none_alg_garbage_and_wrong_scheme(make_client):
    c = make_client(JWT_ENV)
    post = lambda headers: c.post("/api/generate", files=FILES(), data=DATA, headers=headers).status_code
    assert post(H(tok(exp=-100))) == 401
    assert post(H(tok(secret="y" * 40))) == 401
    assert post(H(jwt.encode({"sub": "u1", "exp": int(time.time()) + 300}, None, algorithm="none"))) == 401
    assert post(H("abc.def.ghi")) == 401
    assert post({"Authorization": "Basic abc"}) == 401


def test_token_without_expiry_refused(make_client):
    c = make_client(JWT_ENV)
    t = jwt.encode({"sub": "u1"}, SECRET, algorithm="HS256")
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H(t)).status_code == 401


def test_issuer_and_audience(make_client, seen):
    c = make_client({**JWT_ENV, "JWT_ISSUER": "spring", "JWT_AUDIENCE": "cvpro"})
    post = lambda t: c.post("/api/generate", files=FILES(), data=DATA, headers=H(t)).status_code
    assert post(tok(iss="spring", aud="cvpro")) == 200
    assert post(tok(iss="autre", aud="cvpro")) == 401
    assert post(tok(iss="spring", aud="autre")) == 401


def test_base64_secret_like_spring(make_client, seen):
    raw = os.urandom(32)
    c = make_client({**JWT_ENV, "JWT_SECRET": base64.b64encode(raw).decode(), "JWT_SECRET_IS_BASE64": "1"})
    good = jwt.encode({"sub": "u1", "exp": int(time.time()) + 300}, raw, algorithm="HS256")
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H(good)).status_code == 200


def test_hs384_token_accepted_when_allowed(make_client, seen):
    """Spring (jjwt) choisit HS384/HS512 selon la longueur du secret."""
    c = make_client({**JWT_ENV, "JWT_ALGORITHMS": "HS256,HS384,HS512"})
    t = jwt.encode({"sub": "u1", "exp": int(time.time()) + 300}, SECRET, algorithm="HS384")
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H(t)).status_code == 200


def test_fail_closed_when_not_configured(make_client):
    c = make_client({})
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H(tok())).status_code == 503
    c = make_client({"AUTH_MODE": "jwt"})        # pas de secret
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H(tok())).status_code == 503


PUBLIC_ROUTES = {"/", "/api/health"}


def test_every_route_is_protected_except_the_public_ones(make_client):
    """Garde-fou : une nouvelle route ajoutée sans « Depends(require_user) » fait échouer ce test."""
    c = make_client(JWT_ENV)
    app = c.app
    paths = app.openapi()["paths"]
    assert "/api/generate" in paths and "/api/usage" in paths
    for path, operations in paths.items():
        if path in PUBLIC_ROUTES:
            continue
        for method in operations:
            r = c.request(method.upper(), path)
            assert r.status_code == 401, f"{method.upper()} {path} accessible sans token ({r.status_code})"
    assert c.get("/api/health").status_code == 200


def test_usage_isolation_between_users(make_client):
    c = make_client(JWT_ENV)
    assert c.get("/api/usage", headers=H(tok())).status_code == 200
    assert c.get("/api/usage?client=autre", headers=H(tok())).status_code == 403
    assert c.get("/api/usage?all=true", headers=H(tok())).status_code == 403
    c = make_client({**JWT_ENV, "CV_ADMIN_TOKEN": "adm"})
    assert c.get("/api/usage?all=true", headers={**H(tok()), "X-Admin-Token": "adm"}).status_code == 200
    assert c.get("/api/usage?all=true", headers={**H(tok()), "X-Admin-Token": "faux"}).status_code == 403


def test_require_role_like_pre_authorize(make_client):
    from fastapi import Depends, FastAPI
    from app.security import AuthUser, require_role
    app = FastAPI()

    @app.get("/admin")
    def admin(user: AuthUser = Depends(require_role("ADMIN"))):
        return {"user": user.id}

    make_client(JWT_ENV)
    c = TestClient(app)
    assert c.get("/admin", headers=H(tok(roles=["ROLE_ADMIN"]))).status_code == 200
    assert c.get("/admin", headers=H(tok(roles=["ADMIN"]))).status_code == 200
    assert c.get("/admin", headers=H(tok(roles=["USER"]))).status_code == 403
    assert c.get("/admin", headers=H(tok())).status_code == 403
    assert c.get("/admin").status_code == 401


def test_cors_only_for_the_front_origin(make_client):
    c = make_client(JWT_ENV)
    ok = c.options("/api/generate", headers={"Origin": "https://front.example.com",
                                             "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "authorization"})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "https://front.example.com"
    bad = c.options("/api/generate", headers={"Origin": "https://pirate.com", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers
    with pytest.raises(RuntimeError):
        make_client({**JWT_ENV, "CORS_ORIGINS": "*"})


def test_upload_size_limit(make_client):
    c = make_client({**JWT_ENV, "CV_MAX_UPLOAD_MB": "1"})
    big = {"cvs": ("cv.txt", CV_TEXT * 40000), "template": ("t.docx", b"PK")}
    assert c.post("/api/generate", files=big, data=DATA, headers=H(tok())).status_code == 413


# ----------------------------------------------------------------- mode « introspect » (faux backend Spring)
class FakeSpring(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):
        FakeSpring.hits += 1
        auth = self.headers.get("Authorization", "")
        status, body = ((200, b'{"id":"77","roles":["USER"]}') if auth == "Bearer bon-token"
                        else (500, b"{}") if auth == "Bearer boom" else (401, b"{}"))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def spring_url():
    server = HTTPServer(("127.0.0.1", 0), FakeSpring)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/validate"
    server.shutdown()


def test_introspect_mode_with_cache(make_client, seen, spring_url):
    c = make_client({"AUTH_MODE": "introspect", "SPRING_VALIDATE_URL": spring_url, "AUTH_ALLOW_HTTP": "1"})
    FakeSpring.hits = 0
    post = lambda t: c.post("/api/generate", files=FILES(), data=DATA, headers=H(t)).status_code
    assert post("mauvais") == 401
    assert post("boom") == 503
    assert [post("bon-token") for _ in range(3)] == [200, 200, 200]
    assert seen["clients"][-1] == "77"
    assert FakeSpring.hits == 3                  # 2 refus + 1 seul appel pour 3 requêtes valides (cache)


def test_introspect_fails_closed(make_client):
    c = make_client({"AUTH_MODE": "introspect", "SPRING_VALIDATE_URL": "http://127.0.0.1:1/validate",
                     "AUTH_ALLOW_HTTP": "1"})
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H("x")).status_code == 503   # Spring injoignable
    c = make_client({"AUTH_MODE": "introspect", "SPRING_VALIDATE_URL": "http://spring.exemple/validate"})
    assert c.post("/api/generate", files=FILES(), data=DATA, headers=H("x")).status_code == 503   # http refusé
