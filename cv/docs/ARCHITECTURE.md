# Architecture du projet

Le code est organisé en couches, comme un projet Spring Boot : les **contrôleurs** reçoivent les requêtes, les **services**
font le travail, la **sécurité** vérifie le token, la **configuration** règle l'application.

## Arborescence

```
cv-pro/
├─ app/
│  ├─ main.py                      Point d'entrée (≈ Application.java) : crée l'app et branche le reste
│  ├─ config/
│  │  ├─ web.py                    CORS et taille maximale des envois (≈ WebConfig)
│  │  └─ paths.py                  Chemins du projet et dossier de cache (≈ application.properties)
│  ├─ security/
│  │  └─ auth.py                   Vérification du token Spring : require_user, require_role (≈ SecurityConfig)
│  ├─ controllers/                 Les routes (≈ @RestController)
│  │  ├─ health.py                 GET  /api/health            (public)
│  │  ├─ generation.py             POST /api/generate, /api/generate-batch
│  │  ├─ templates.py              GET  /api/sample-template, POST /api/convert-pdf
│  │  ├─ usage.py                  GET  /api/usage
│  │  ├─ web.py                    GET  /                      (ancienne page, public)
│  │  └─ request_utils.py          Vérification des entrées (taille, type de fichier, pages)
│  ├─ schemas/
│  │  └─ cv_response.py            Format de la réponse JSON (≈ DTO)
│  ├─ services/                    La logique (≈ @Service), en deux parties
│  │  ├─ generator/                GÉNÉRATEUR : produit le contenu du CV
│  │  │  ├─ generation/batch.py    Orchestration : un CV, ou un CV par entreprise
│  │  │  ├─ ai/                    groq_service, token_manager (quotas), placeholder_labeler
│  │  │  └─ cv/                    parsers (lecture des CV), photo, cv_validation, derived_figures
│  │  └─ template/                 TEMPLATE : met le contenu dans le modèle Word / PDF
│  │     ├─ templating/            template_engine, template_filler, structure_check
│  │     ├─ layout/                mise en page Word : docx_layout, pagination, header_fix, sidebar_fix, gap_fix, …
│  │     └─ pdf/                   pdf_layout, pdf_template
│  └─ resources/                   prompt.txt, modèle Word d'exemple, static/ (ancienne page web)
├─ tests/                          201 tests, dont test_security_api.py pour la sécurité
├─ docs/                           Ce guide, RAILWAY.md, DEPLOIEMENT.md, DIAGNOSTIC.md (audit initial)
├─ exemples/                       Service Angular et contrôleur Spring à copier dans tes projets
├─ docker-compose.cv.yml, Caddyfile   (le Dockerfile est à la racine du dépôt)
└─ requirements_cv.txt, requirements_cv-dev.txt, pytest_cv.ini, .env.example
```

## Le chemin d'une requête

```
Angular ──▶ config/web.py (CORS, taille) ──▶ controllers/generation.py
                                                 │  Depends(require_user)  ◀── security/auth.py vérifie le token
                                                 ▼
                                   services/generator/generation/batch.py  (orchestre)
                                     ├─ services/generator/cv/        lit les CV, la photo
                                     ├─ services/generator/ai/        appelle Groq, compte les tokens
                                     ├─ services/template/templating remplit le modèle Word
                                     ├─ services/template/layout/    corrige la mise en page
                                     ├─ services/template/pdf/       PDF et nombre de pages
                                     └─ services/generator/cv/cv_validation  contrôle le résultat
                                                 ▼
                                   schemas/cv_response.py  ──▶ réponse JSON
```

Règle de dépendance : un contrôleur appelle un service, jamais l'inverse. Les services ne connaissent ni FastAPI
ni le token.

## Équivalences avec Spring

| Spring | Ici |
|---|---|
| `Application.java` | `app/main.py` |
| `WebConfig` / `addCorsMappings` | `app/config/web.py` |
| `application.properties` | variables d'environnement (`.env.example`) et `app/config/paths.py` |
| `SecurityConfig` + filtre JWT | `app/security/auth.py` |
| `.authenticated()` | `Depends(require_user)` sur la route |
| `permitAll()` | route sans `Depends` (seulement `/api/health` et `/`) |
| `@PreAuthorize("hasRole('ADMIN')")` | `Depends(require_role("ADMIN"))` |
| `@RestController` | un fichier de `app/controllers/` avec un `router` |
| `@Service` | un module de `app/services/` |
| DTO | `app/schemas/` |
| `ResponseStatusException` | `HTTPException` |

## Ajouter une route

1. Crée ou ouvre un fichier dans `app/controllers/` avec un `router = APIRouter()`.
2. Écris la route avec **`user: AuthUser = Depends(require_user)`**.
3. Ajoute le `router` à la liste `ROUTERS` dans `app/controllers/__init__.py`.
4. Lance `pytest` : le test `test_every_route_is_protected_except_the_public_ones` échoue si ta route est ouverte
   sans token. Si la route doit vraiment être publique, ajoute son chemin à `PUBLIC_ROUTES` dans ce test.

## Correspondance anciens chemins -> nouveaux

`DIAGNOSTIC.md` (audit initial) cite les anciens chemins.

| Ancien | Nouveau |
|---|---|
| `app/batch.py` | `app/services/generator/generation/batch.py` |
| `app/groq_service.py`, `token_manager.py`, `placeholder_labeler.py` | `app/services/generator/ai/` |
| `app/parsers.py`, `photo.py`, `cv_validation.py`, `derived_figures.py` | `app/services/generator/cv/` |
| `app/template_engine.py`, `template_filler.py`, `structure_check.py` | `app/services/template/templating/` |
| `app/docx_layout.py`, `pagination.py`, `header_fix.py`, `sidebar_fix.py`, `gap_fix.py`, `experience_region.py`, `experience_scratch.py`, `figure_style.py`, `skills_repair.py` | `app/services/template/layout/` |
| `app/pdf_layout.py`, `pdf_template.py` | `app/services/template/pdf/` |
| `app/auth.py` | `app/security/auth.py` |
| `app/prompt.txt`, `app/CV_Template_Standard_I-Lead.docx` | `app/resources/` |
| `app/main.py` (toutes les routes) | `app/controllers/*.py` |

La logique interne des services n'a pas changé : seuls les emplacements, les imports et les chemins de fichiers ont été
adaptés. Les fichiers `groq_service.py` et `template_engine copy.py` qui traînaient à la racine ne sont pas repris.

## Lancer et tester

```bash
python -m venv .venv && source .venv/bin/activate       # Windows : .\.venv\Scripts\activate
pip install -r requirements_cv-dev.txt
cp .env.example .env                                    # puis remplir (AUTH_MODE=off pour tester en local sans token)
uvicorn app.main:app --reload
pytest -c pytest_cv.ini
```
