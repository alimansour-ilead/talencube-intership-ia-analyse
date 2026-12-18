# Projet CV dans `talencube-intership-ia-analyse`

Le projet CV est **ajouté à côté** de l'ancien code. Aucun fichier existant n'est modifié ni remplacé.

| | Ancien service (analyse vidéo / visage) | Service CV |
|---|---|---|
| Point d'entrée | `main.py`, `main_face.py` | `app/main.py` |
| Lancement | `uvicorn main:app` / `uvicorn main_face:app` | `uvicorn app.main:app` |
| Dépendances | `requirements.txt`, `requirements_face.txt` | `requirements_cv.txt` |
| Docker | `Dockerfile` (blocs `[FACE]`, commentés) | `Dockerfile` (blocs `[CV]`, actifs) |

## Pourquoi les anciennes fonctions restent inactives
Le service CV ne fait jamais `import main`, `import face_verification`, `torch`, etc. Il n'expose que ses 7 routes CV.
Ni `main.py` ni `main_face.py` ne sont lancés : tant que tu démarres `app.main:app`, seul le CV tourne.

## Fichiers ajoutés
`app/`, `tests/`, `docs/`, `exemples/`, `requirements_cv.txt`,
`requirements_cv-dev.txt`, `pytest_cv.ini`, `docker-compose.cv.yml`, `Caddyfile`, `.env.example`, `README_CV.md`.
L'ancienne interface web du CV est dans `app/resources/static/` (et non `static/`, qui reste celui de l'ancien projet).

## Lancer en local
```powershell
python -m venv .venv-cv
.venv-cv\Scripts\activate
pip install -r requirements_cv.txt
copy .env.example .env      # GROQ_API_KEY, AUTH_MODE=off, CORS_ORIGINS=http://localhost:4200
uvicorn app.main:app --port 8000
```
Utilise un environnement virtuel **séparé** de l'ancien projet (torch, mediapipe… ne sont pas nécessaires).

## Tests
`pytest -c pytest_cv.ini`

## Déployer (Railway)
Il n'y a qu'**un seul `Dockerfile`** pour tout le dépôt : le service CV y est actif, la vérification faciale et l'ancien service y sont commentés (blocs `[FACE]` / `[ANCIEN]`). Railway le prend par défaut, rien à configurer.
Pour changer de service : commente les blocs `[CV]`, décommente les blocs `[FACE]`, puis adapte le `CMD`.
Le `Procfile` et `runtime.txt` de l'ancien projet ne concernent pas le service CV.

## Attention : `.env`
Les deux services lisent le fichier `.env` de la racine s'il existe. Si l'ancien projet en a un, ne mélange pas les clés : mets celles du CV dans un `.env` propre au service CV.
