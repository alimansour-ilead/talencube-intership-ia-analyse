"""Module face : vérification d'identité (selfie vs CIN). Le détecteur InsightFace est remplacé par une doublure."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

URL = "/api/face/verify-identity"


def jpeg(seed: int = 0, size: int = 400) -> bytes:
    """Image bruitée de luminosité moyenne ≈ 128 (donc nette, ni sombre ni claire)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 200, (size, size, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def fake_face(vec, px=300, score=0.95, yaw=0.0, pitch=0.0):
    return SimpleNamespace(bbox=np.array([20, 20, 20 + px, 20 + px], dtype=np.float32), det_score=score,
                           pose=np.array([pitch, yaw, 0.0]), embedding=np.array(vec, dtype=np.float32), kps=None)


@pytest.fixture
def client(monkeypatch, auth_headers):
    monkeypatch.setenv("ENABLED_MODULES", "cv,face")
    from app.main import create_app
    c = TestClient(create_app())
    c.jwt = auth_headers("candidat-1")
    return c


@pytest.fixture
def detect(monkeypatch):
    """detect.by_source[...] = liste de visages renvoyée pour chaque image (selfie : seed 1, CIN : seed 2)."""
    from app.face.service import detector
    plan = {}

    def fake_detect(img, relaxed=False):
        return plan.get("cin" if relaxed else "selfie", [])

    monkeypatch.setattr(detector, "detect", fake_detect)
    return plan


def post(client, selfie=None, cin=None, headers=True):
    files = {"selfie": ("s.jpg", selfie if selfie is not None else jpeg(1)),
             "cin": ("c.jpg", cin if cin is not None else jpeg(2))}
    return client.post(URL, files=files, headers=client.jwt if headers else {})


def test_same_person_is_accepted(client, detect):
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], [fake_face([1, 0.1, 0], px=80)]
    r = post(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "accepted" and body["verified"] is True
    assert body["similarity"] > 0.9
    assert body["quality"]["selfie"]["face_px"] == 300


def test_different_person_is_rejected(client, detect):
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], [fake_face([0, 1, 0], px=80)]
    body = post(client).json()
    assert body["status"] == "rejected" and body["verified"] is False


def test_in_between_goes_to_review(client, detect, monkeypatch):
    monkeypatch.setenv("VERIFY_ACCEPT", "0.9")
    monkeypatch.setenv("VERIFY_REJECT", "0.1")
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], [fake_face([1, 1, 0], px=80)]   # cos ≈ 0.71
    body = post(client).json()
    assert body["status"] == "review" and body["verified"] is False
    assert body["thresholds"] == {"accept": 0.9, "reject": 0.1}


def error(r):
    assert r.status_code == 422, r.text
    return r.json()["detail"]


def test_no_face_on_selfie(client, detect):
    detect["selfie"], detect["cin"] = [], [fake_face([1, 0, 0], px=80)]
    d = error(post(client))
    assert d["code"] == "no_face" and d["source"] == "selfie" and d["message"]


def test_no_face_on_cin(client, detect):
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], []
    assert error(post(client))["source"] == "cin"


def test_two_similar_faces_on_selfie(client, detect):
    detect["selfie"] = [fake_face([1, 0, 0]), fake_face([0, 1, 0])]
    detect["cin"] = [fake_face([1, 0, 0], px=80)]
    assert error(post(client))["code"] == "multiple_faces"


def test_small_selfie_face(client, detect):
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0], px=60)], [fake_face([1, 0, 0], px=80)]
    assert error(post(client))["code"] == "face_too_small"


def test_side_view_selfie(client, detect):
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0], yaw=40)], [fake_face([1, 0, 0], px=80)]
    assert error(post(client))["code"] == "bad_pose"


def test_unreadable_image(client, detect):
    d = error(post(client, selfie=b"pas une image"))
    assert d["code"] == "invalid_image" and d["source"] == "selfie"


def test_pdf_refused_for_selfie(client, detect):
    assert error(post(client, selfie=b"%PDF-1.4 ..."))["code"] == "invalid_image"


def test_pdf_cin_is_rendered_as_image(client, detect):
    fitz = pytest.importorskip("pymupdf")
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_image(page.rect, stream=jpeg(2), keep_proportion=False)
    pdf = doc.tobytes()
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], [fake_face([1, 0, 0], px=80)]
    r = post(client, cin=pdf)
    assert r.status_code == 200, r.text


def test_password_protected_pdf_cin(client, detect):
    fitz = pytest.importorskip("pymupdf")
    doc = fitz.open()
    doc.new_page()
    pdf = doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="autre")
    detect["selfie"] = [fake_face([1, 0, 0])]
    d = error(post(client, cin=pdf))
    assert d["code"] == "pdf_unreadable" and d["source"] == "cin"


def test_too_large_file(client, detect):
    assert post(client, selfie=b"x" * (5 * 1024 * 1024 + 10)).status_code == 413


def test_requires_token(client, detect):
    assert post(client, headers=False).status_code == 401


def test_old_url_still_works_and_is_protected(client, detect):
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], [fake_face([1, 0, 0], px=80)]
    files = {"selfie": ("s.jpg", jpeg(1)), "cin": ("c.jpg", jpeg(2))}
    assert client.post("/verify_identity", files=files).status_code == 401
    assert client.post("/verify_identity", files=files, headers=client.jwt).status_code == 200


# --- appel serveur à serveur par Spring (clé partagée) -----------------------------------------

def test_spring_service_key_is_accepted(client, detect, monkeypatch):
    monkeypatch.setenv("FACE_API_KEY", "cle-partagee-spring")
    detect["selfie"], detect["cin"] = [fake_face([1, 0, 0])], [fake_face([1, 0, 0], px=80)]
    files = {"selfie": ("s.jpg", jpeg(1)), "cin": ("c.jpg", jpeg(2))}
    assert client.post(URL, files=files, headers={"X-API-Key": "cle-partagee-spring"}).status_code == 200
    assert client.post("/verify_identity", files=files, headers={"X-API-Key": "cle-partagee-spring"}).status_code == 200


def test_wrong_service_key_is_refused(client, detect, monkeypatch):
    monkeypatch.setenv("FACE_API_KEY", "cle-partagee-spring")
    files = {"selfie": ("s.jpg", jpeg(1)), "cin": ("c.jpg", jpeg(2))}
    assert client.post(URL, files=files, headers={"X-API-Key": "mauvaise"}).status_code == 401


def test_service_key_ignored_when_not_configured(client, detect, monkeypatch):
    monkeypatch.delenv("FACE_API_KEY", raising=False)
    files = {"selfie": ("s.jpg", jpeg(1)), "cin": ("c.jpg", jpeg(2))}
    assert client.post(URL, files=files, headers={"X-API-Key": ""}).status_code == 401
    assert client.post(URL, files=files, headers={"X-API-Key": "nimporte"}).status_code == 401


# --- modules actifs ---------------------------------------------------------------------------

def test_face_is_off_by_default(monkeypatch, auth_headers):
    monkeypatch.delenv("ENABLED_MODULES", raising=False)
    from app.main import create_app
    paths = set(create_app().openapi()["paths"])
    assert "/api/generate" in paths and URL not in paths


def test_face_alone_does_not_import_cv(monkeypatch):
    import subprocess, sys, textwrap
    code = textwrap.dedent("""
        import os, sys
        os.environ["ENABLED_MODULES"] = "face"
        from app.main import create_app
        app = create_app()
        paths = set(app.openapi()["paths"])
        assert "/api/face/verify-identity" in paths and "/api/generate" not in paths, paths
        assert "app.cv.controller" not in sys.modules
        print("ok")
    """)
    root = __import__("pathlib").Path(__file__).resolve().parent.parent
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


def test_unknown_module_is_refused(monkeypatch):
    monkeypatch.setenv("ENABLED_MODULES", "cv,toto")
    from app.main import enabled_modules
    with pytest.raises(RuntimeError):
        enabled_modules()
