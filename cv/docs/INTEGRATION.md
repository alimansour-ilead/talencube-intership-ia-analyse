# Projet CV dans `talencube-intership-ia-analyse`

Tout ce qui concerne le CV est dans le dossier **`cv/`**. Le reste du dépôt (ancien service, vérification faciale) n'est pas touché.

```
talencube-intership-ia-analyse/
├─ Dockerfile, .dockerignore, .gitignore     partagés : un seul Dockerfile pour tous les services
├─ main.py, main_face.py, face_verification.py …   anciens services (inactifs)
└─ cv/                                        PROJET CV
   ├─ app/services/generator/                 générateur : lecture des CV, IA (Groq), validation, orchestration
   ├─ app/services/template/                  template : remplissage du Word, mise en page, PDF
   ├─ app/controllers, security, config, schemas
   ├─ tests/  docs/  exemples/
   └─ requirements_cv.txt, pytest_cv.ini, .env.example, docker-compose.cv.yml, Caddyfile, README_CV.md
```

## Pourquoi les anciennes fonctions restent inactives
Le service CV ne fait jamais `import main`, `import face_verification`, `torch`, etc. Il n'expose que ses 7 routes CV.
Le `Dockerfile` lance `app.main:app` (CV) ; les blocs `[FACE]` / `[ANCIEN]` y sont commentés.

## Lancer en local
```powershell
cd cv
python -m venv .venv-cv
.venv-cv\Scripts\activate
pip install -r requirements_cv.txt
copy .env.example .env      # GROQ_API_KEY, AUTH_MODE=off, CORS_ORIGINS=http://localhost:4200
uvicorn app.main:app --port 8000
```
Utilise un environnement virtuel **séparé** de l'ancien projet (torch, mediapipe… ne sont pas nécessaires).

## Tests
`cd cv` puis `pytest -c pytest_cv.ini`

## Docker / Railway
Un seul `Dockerfile` à la racine, contexte = racine du dépôt (il copie `cv/app` et `cv/requirements_cv.txt`).
`docker build -t cv-pro .` depuis la racine. Railway le prend par défaut.
Pour changer de service : commente les blocs `[CV]`, décommente ceux de `[FACE]`, adapte le `CMD`.

## Attention : `.env`
Mets les clés du CV dans `cv/.env` (non versionné, voir `.gitignore`). Ne mélange pas avec un éventuel `.env` de l'ancien projet.
