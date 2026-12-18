# Module CV dans `talencube-intership-ia-analyse`

```
talencube-intership-ia-analyse/
├─ app/                  NOUVEAU : un seul main, un dossier par module
│  ├─ main.py  config/  security/  common/
│  └─ cv/                module CV (controller + service)
├─ tests/  docs/cv/  requirements_cv.txt  pytest_cv.ini  .env.example  Caddyfile  docker-compose.cv.yml  README_CV.md
├─ Dockerfile  .dockerignore  .gitignore       partagés (un seul Dockerfile pour tous les modules)
└─ main.py, main_face.py, face_verification.py …   anciens services (inactifs)
```

## Pourquoi les anciennes fonctions restent inactives
`app/` n'importe jamais `main.py`, `face_verification`, `torch`… Le `Dockerfile` lance `app.main:app` ; les blocs `[FACE]` / `[ANCIEN]` y sont commentés.

## Lancer en local
```powershell
python -m venv .venv-cv
.venv-cv\Scripts\activate
pip install -r requirements_cv.txt
copy .env.example .env      # GROQ_API_KEY, AUTH_MODE=off, CORS_ORIGINS=http://localhost:4200
uvicorn app.main:app --port 8000
```
Environnement virtuel **séparé** de l'ancien projet. `pytest -c pytest_cv.ini` pour les tests.

## Docker / Railway
`docker build -t cv-pro .` depuis la racine. Railway prend le `Dockerfile` par défaut.
Autre module plus tard : décommente ses blocs dans le `Dockerfile`, adapte le `CMD` (ou ajoute-le à `app/main.py`).

## `.env`
Non versionné (`.gitignore`). Ne mélange pas les clés avec un éventuel `.env` de l'ancien projet.
