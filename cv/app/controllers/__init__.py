"""Contrôleurs (≈ les @RestController de Spring). Chaque module expose un « router » FastAPI."""
from app.controllers import generation, health, templates, usage, web

ROUTERS = [health.router, web.router, templates.router, generation.router, usage.router]
