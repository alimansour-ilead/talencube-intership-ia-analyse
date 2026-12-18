"""token_manager.py — compteur centralisé de tokens LLM (Groq et Claude/Anthropic) par client.

Rôle : savoir combien de tokens chaque client consomme et refuser les appels quand son plafond est atteint.

- Chaque appel LLM passe par `check_budget` (avant) et `record` (après, avec le `usage` renvoyé par le
  fournisseur : valeurs réelles, jamais estimées pour le compteur).
- Stockage SQLite (CV_TOKEN_DB, défaut `<CV_CACHE_DIR ou .cache>/tokens.db`) : survit aux redémarrages et
  supporte plusieurs threads / processus.
- Plafonds (0 ou absent = illimité), en tokens totaux (entrée + sortie), tous fournisseurs confondus :
    CV_TOKEN_LIMIT_DAILY, CV_TOKEN_LIMIT_MONTHLY          → défaut pour chaque client
    CV_TOKEN_LIMITS='{"acme": {"daily": 200000, "monthly": 3000000}}' → surcharge par client
  CV_TOKEN_LIMIT_ENFORCE=0 : avertit dans les logs au lieu de bloquer.
- Jours et mois sont comptés en UTC.
- Client courant : `set_client(id)` (contextvar), alimenté par l'en-tête HTTP `X-Client-Id`.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CLIENT = "default"
_client_var: contextvars.ContextVar[str] = contextvars.ContextVar("cv_token_client", default=DEFAULT_CLIENT)
_operation_var: contextvars.ContextVar[str] = contextvars.ContextVar("cv_token_operation", default="")


class TokenQuotaExceeded(Exception):
    """Plafond de tokens atteint pour un client (traduit en HTTP 429 par l'API)."""

    def __init__(self, message: str, client: str, period: str, limit: int, used: int):
        super().__init__(message)
        self.client, self.period, self.limit, self.used = client, period, limit, used


# ------------------------------------------------------------------ client / opération courants
def sanitize_client_id(value: str | None) -> str:
    v = "".join(c for c in (value or "").strip() if c.isalnum() or c in "-_.@")[:64]
    return v or DEFAULT_CLIENT


def set_client(client_id: str | None) -> contextvars.Token:
    return _client_var.set(sanitize_client_id(client_id))


def current_client() -> str:
    return _client_var.get()


@contextmanager
def client_context(client_id: str | None):
    token = set_client(client_id)
    try:
        yield
    finally:
        _client_var.reset(token)


@contextmanager
def operation(name: str):
    """Étiquette les appels faits dans le bloc (ex. « tailor », « label », « validate »)."""
    token = _operation_var.set(name)
    try:
        yield
    finally:
        _operation_var.reset(token)


# ------------------------------------------------------------------ usage fournisseur
def extract_usage(resp) -> tuple[int, int]:
    """(tokens_entrée, tokens_sortie) d'une réponse Groq (`prompt/completion_tokens`) ou Claude
    (`input/output_tokens`). (0, 0) si le fournisseur n'a rien renvoyé."""
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return 0, 0

    def pick(*names: str) -> int:
        for n in names:
            v = usage.get(n) if isinstance(usage, dict) else getattr(usage, n, None)
            if isinstance(v, (int, float)):
                return int(v)
        return 0

    return pick("prompt_tokens", "input_tokens"), pick("completion_tokens", "output_tokens")


def estimate_tokens(messages: list[dict] | str, max_output: int = 0) -> int:
    """Estimation prudente (~3,5 caractères par token) pour le contrôle AVANT appel uniquement."""
    if isinstance(messages, str):
        chars = len(messages)
    else:
        chars = sum(len(str(m.get("content", ""))) for m in messages)
    return int(chars / 3.5) + max(0, max_output)


# ------------------------------------------------------------------ gestionnaire
def _env_int(name: str) -> int:
    try:
        return max(0, int(os.getenv(name, "0") or 0))
    except ValueError:
        return 0


def _period_starts(now: datetime) -> tuple[str, str]:
    return now.strftime("%Y-%m-%dT00:00:00"), now.strftime("%Y-%m-01T00:00:00")


class TokenManager:
    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            db_path = os.getenv("CV_TOKEN_DB") or Path(os.getenv("CV_CACHE_DIR") or ".cache") / "tokens.db"
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:", check_same_thread=False) if self.db_path == ":memory:" else None
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, client TEXT NOT NULL,
                provider TEXT NOT NULL, model TEXT NOT NULL, operation TEXT NOT NULL DEFAULT '',
                prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, total_tokens INTEGER NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_usage_client_ts ON usage(client, ts)")

    @contextmanager
    def _conn(self):
        if self._mem is not None:
            with self._lock:
                yield self._mem
                self._mem.commit()
            return
        conn = sqlite3.connect(self.db_path, timeout=15)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- plafonds
    @staticmethod
    def limits_for(client: str) -> dict[str, int]:
        limits = {"daily": _env_int("CV_TOKEN_LIMIT_DAILY"), "monthly": _env_int("CV_TOKEN_LIMIT_MONTHLY")}
        raw = os.getenv("CV_TOKEN_LIMITS", "").strip()
        if raw:
            try:
                override = (json.loads(raw) or {}).get(client)
                if isinstance(override, dict):
                    for k in ("daily", "monthly"):
                        if k in override:
                            limits[k] = max(0, int(override[k]))
            except (ValueError, TypeError):
                logger.warning("CV_TOKEN_LIMITS invalide (JSON attendu) : ignoré.")
        return limits

    # -- lecture
    def used(self, client: str, since_iso: str, provider: str | None = None) -> int:
        sql = "SELECT COALESCE(SUM(total_tokens),0) FROM usage WHERE client=? AND ts>=?"
        args: list = [client, since_iso]
        if provider:
            sql += " AND provider=?"
            args.append(provider)
        with self._conn() as c:
            return int(c.execute(sql, args).fetchone()[0])

    def summary(self, client: str | None = None, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        day, month = _period_starts(now)
        with self._conn() as c:
            clients = [client] if client else [r[0] for r in c.execute("SELECT DISTINCT client FROM usage ORDER BY client")]
        out = {}
        for cl in clients:
            limits = self.limits_for(cl)
            used = {"daily": self.used(cl, day), "monthly": self.used(cl, month)}
            with self._conn() as c:
                rows = c.execute(
                    "SELECT provider, SUM(prompt_tokens), SUM(completion_tokens), SUM(total_tokens), COUNT(*) "
                    "FROM usage WHERE client=? AND ts>=? GROUP BY provider", (cl, month)).fetchall()
            out[cl] = {
                "used": used, "limits": limits,
                "remaining": {k: (max(0, limits[k] - used[k]) if limits[k] else None) for k in used},
                "by_provider_this_month": {r[0]: {"prompt": r[1], "completion": r[2], "total": r[3], "calls": r[4]}
                                           for r in rows},
            }
        return out

    # -- contrôle et enregistrement
    def check_budget(self, estimated: int = 0, client: str | None = None, now: datetime | None = None) -> None:
        client = client or current_client()
        limits = self.limits_for(client)
        if not any(limits.values()):
            return
        now = now or datetime.now(timezone.utc)
        day, month = _period_starts(now)
        for period, since in (("daily", day), ("monthly", month)):
            limit = limits[period]
            if not limit:
                continue
            used = self.used(client, since)
            if used + estimated > limit:
                label = "journalier" if period == "daily" else "mensuel"
                msg = (f"Plafond {label} de tokens atteint pour le client « {client} » : {used} utilisés sur {limit}"
                       f"{f' (appel estimé : {estimated})' if estimated else ''}. "
                       f"Réessayez à la prochaine période ou demandez une augmentation du quota.")
                if os.getenv("CV_TOKEN_LIMIT_ENFORCE", "1").strip().lower() in {"0", "false", "non", "no", "off"}:
                    logger.warning("[tokens] %s (non bloquant)", msg)
                    return
                raise TokenQuotaExceeded(msg, client, period, limit, used)

    def record(self, provider: str, model: str, prompt_tokens: int, completion_tokens: int,
               client: str | None = None, op: str | None = None, now: datetime | None = None) -> None:
        prompt_tokens, completion_tokens = max(0, int(prompt_tokens)), max(0, int(completion_tokens))
        if prompt_tokens + completion_tokens == 0:
            return
        now = now or datetime.now(timezone.utc)
        with self._conn() as c:
            c.execute(
                "INSERT INTO usage(ts, client, provider, model, operation, prompt_tokens, completion_tokens, total_tokens)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (now.strftime("%Y-%m-%dT%H:%M:%S"), client or current_client(), provider, model or "",
                 op if op is not None else _operation_var.get(), prompt_tokens, completion_tokens,
                 prompt_tokens + completion_tokens))
        logger.info("[tokens] %s %s/%s : %d entrée + %d sortie", client or current_client(), provider, model,
                    prompt_tokens, completion_tokens)

    def record_response(self, provider: str, model: str, resp) -> tuple[int, int]:
        p, c = extract_usage(resp)
        self.record(provider, model, p, c)
        return p, c


_manager: TokenManager | None = None
_manager_key: str | None = None
_manager_lock = threading.Lock()


def get_manager() -> TokenManager:
    """Singleton ; recréé si CV_TOKEN_DB / CV_CACHE_DIR changent (tests)."""
    global _manager, _manager_key
    key = f"{os.getenv('CV_TOKEN_DB', '')}|{os.getenv('CV_CACHE_DIR', '')}"
    with _manager_lock:
        if _manager is None or key != _manager_key:
            _manager, _manager_key = TokenManager(), key
        return _manager
