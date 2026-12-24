"""Formats de réponse du module face (≈ DTO) : documentent l'API dans /docs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class VerifyIdentityResponse(BaseModel):
    status: Literal["accepted", "review", "rejected"]
    verified: bool
    similarity: float
    thresholds: dict[str, float]
    quality: dict[str, dict]
    processing_time: float
