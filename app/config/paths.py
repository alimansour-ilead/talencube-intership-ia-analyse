"""Chemins du projet, au même endroit pour tous les modules (≈ les propriétés de chemin de application.properties).

Racine du projet = dossier qui contient « app/ », « static/ » et « tests/ ».
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]          # config/ -> app/ -> racine
RESOURCES_DIR = BASE_DIR / "app" / "cv" / "resources"   # prompt.txt, modèle Word d'exemple, static/
STATIC_DIR = RESOURCES_DIR / "static"

PROMPT_FILE = RESOURCES_DIR / "prompt.txt"
SAMPLE_TEMPLATE_FILE = RESOURCES_DIR / "CV_Template_Standard_I-Lead.docx"


def cache_dir() -> Path:
    """Dossier de cache (CV_CACHE_DIR, sinon « .cache » à la racine). Lu à chaque appel : les tests peuvent le changer."""
    base = os.getenv("CV_CACHE_DIR")
    return Path(base) if base else BASE_DIR / ".cache"
