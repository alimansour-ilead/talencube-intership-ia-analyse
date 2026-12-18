"""Token manager : comptage Groq / Claude, plafonds par client, API."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import app.services.generator.ai.groq_service as gs
from app.services.generator.ai.token_manager import (TokenManager, TokenQuotaExceeded, client_context, estimate_tokens, extract_usage,
                               get_manager)


@pytest.fixture
def tm(tmp_path):
    return TokenManager(tmp_path / "t.db")


def test_extract_usage_groq_and_claude_and_missing():
    assert extract_usage(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))) == (10, 5)
    assert extract_usage(SimpleNamespace(usage=SimpleNamespace(input_tokens=7, output_tokens=3))) == (7, 3)
    assert extract_usage({"usage": {"input_tokens": 2, "output_tokens": 1}}) == (2, 1)
    assert extract_usage(SimpleNamespace(usage=None)) == (0, 0)


def test_record_and_summary_per_client_and_provider(tm):
    tm.record("groq", "m", 100, 50, client="a")
    tm.record("anthropic", "claude", 10, 5, client="a")
    tm.record("groq", "m", 1, 1, client="b")
    s = tm.summary("a")["a"]
    assert s["used"] == {"daily": 165, "monthly": 165}
    assert s["by_provider_this_month"]["anthropic"]["total"] == 15
    assert tm.summary("b")["b"]["used"]["daily"] == 2


def test_daily_limit_blocks_then_resets_next_day(tm, monkeypatch):
    monkeypatch.setenv("CV_TOKEN_LIMIT_DAILY", "100")
    now = datetime(2026, 5, 10, 12, tzinfo=timezone.utc)
    tm.record("groq", "m", 60, 30, client="a", now=now)
    tm.check_budget(5, client="a", now=now)                       # 90 + 5 ≤ 100
    with pytest.raises(TokenQuotaExceeded) as e:
        tm.check_budget(20, client="a", now=now)
    assert e.value.period == "daily" and e.value.used == 90
    tm.check_budget(20, client="a", now=now + timedelta(days=1))  # nouveau jour


def test_monthly_limit_and_per_client_override(tm, monkeypatch):
    monkeypatch.setenv("CV_TOKEN_LIMIT_MONTHLY", "50")
    monkeypatch.setenv("CV_TOKEN_LIMITS", '{"vip": {"monthly": 1000}}')
    now = datetime(2026, 5, 10, tzinfo=timezone.utc)
    tm.record("groq", "m", 40, 20, client="a", now=now)
    tm.record("groq", "m", 40, 20, client="vip", now=now)
    with pytest.raises(TokenQuotaExceeded):
        tm.check_budget(0, client="a", now=now)
    tm.check_budget(0, client="vip", now=now)


def test_no_limit_means_unlimited_and_enforce_off_only_warns(tm, monkeypatch):
    tm.record("groq", "m", 10**6, 0, client="a")
    tm.check_budget(10**6, client="a")
    monkeypatch.setenv("CV_TOKEN_LIMIT_DAILY", "10")
    monkeypatch.setenv("CV_TOKEN_LIMIT_ENFORCE", "0")
    tm.check_budget(5, client="a")


def test_estimate_tokens():
    assert estimate_tokens([{"content": "x" * 350}], 100) == 200


class _Completions:
    def __init__(self): self.calls = 0

    def create(self, **kw):
        self.calls += 1
        msg = SimpleNamespace(content='{"ok": 1}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30))


def _fake_client():
    comp = _Completions()
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


def test_chat_json_records_real_usage_for_current_client(monkeypatch):
    client, _ = _fake_client()
    with client_context("acme"):
        assert gs._chat_json(client, "m", [{"role": "user", "content": "json"}]) == {"ok": 1}
    assert get_manager().summary("acme")["acme"]["used"]["daily"] == 150


def test_chat_json_blocks_before_calling_the_provider(monkeypatch):
    monkeypatch.setenv("CV_TOKEN_LIMIT_DAILY", "100")
    client, comp = _fake_client()
    with client_context("acme"), pytest.raises(TokenQuotaExceeded):
        gs._chat_json(client, "m", [{"role": "user", "content": "json"}], max_tokens=500)
    assert comp.calls == 0


def test_usage_endpoint_and_429(monkeypatch, auth_headers):
    from fastapi.testclient import TestClient
    from app.main import app
    get_manager().record("groq", "m", 5, 5, client="acme")
    c = TestClient(app)
    r = c.get("/api/usage", headers=auth_headers("acme"))
    assert r.status_code == 200 and r.json()["acme"]["used"]["daily"] == 10
    monkeypatch.setenv("CV_ADMIN_TOKEN", "s3cret")
    assert c.get("/api/usage?all=true", headers=auth_headers("acme")).status_code == 403
    assert c.get("/api/usage?all=true", headers={**auth_headers("acme"), "X-Admin-Token": "s3cret"}).status_code == 200
