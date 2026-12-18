# Architecture du module CV (comme un projet Spring Boot)

Un seul `main.py` pour tout le dépôt ; chaque module a son dossier dans `app/` avec **un controller** et **un service**.

```
app/
├─ main.py                  ≈ Application.java : branche tous les modules (un seul point d'entrée)
├─ config/                  ≈ WebConfig : CORS, taille des envois, chemins          (partagé)
├─ security/                ≈ SecurityConfig : vérifie le token Spring              (partagé)
├─ common/health.py         GET /api/health (public)                                (partagé)
└─ cv/                      ══ MODULE CV ══
   ├─ controller.py         ≈ CvController : TOUTES les routes du CV
   ├─ service/
   │  ├─ cv_service.py      ≈ CvService : TOUTE la logique (generate, generate_batch, sample_template, convert_pdf, usage)
   │  ├─ cvdata/            outils : lire les CV (texte, OCR, photo) et valider le résultat
   │  ├─ ai/                outils : Groq, quotas de tokens
   │  ├─ generation/        outils : orchestration d'un CV / d'un CV par entreprise
   │  ├─ templating/        outils : remplissage du modèle Word
   │  ├─ layout/            outils : mise en page Word
   │  └─ pdf/               outils : PDF et nombre de pages
   ├─ schemas.py            ≈ DTO : format de la réponse JSON
   └─ resources/            prompt.txt, modèle Word d'exemple, static/ (ancienne page web)
tests/                      201 tests
docs/cv/                    ce guide, RAILWAY.md, DEPLOIEMENT.md, DIAGNOSTIC.md, exemples/ (Angular, Spring)
```

## Le chemin d'une requête
```
Angular ─▶ config/web.py (CORS, taille) ─▶ cv/controller.py ── Depends(require_user) ◀── security/auth.py (token)
                                              │
                                              ▼
                                   cv/service/cv_service.py  (CvService)
                                     ├─ cvdata/       lit les CV, la photo, contrôle le résultat
                                     ├─ ai/           appelle Groq, compte les tokens
                                     ├─ generation/   orchestre
                                     └─ templating/ layout/ pdf/   remplissent le Word, corrigent, produisent le PDF
                                              ▼
                                   cv/schemas.py ─▶ réponse JSON
```
Règle : le controller appelle le service, jamais l'inverse. Le service ne connaît ni le token ni les routes.

## Ajouter une route CV
1. Une méthode dans `CvService`. 2. Une route dans `controller.py` avec `user: AuthUser = Depends(require_user)`.
3. `pytest -c pytest_cv.ini` : le test `test_every_route_is_protected_except_the_public_ones` échoue si la route est ouverte.

## Ajouter un autre module (ex. `face`)
Créer `app/face/controller.py` + `app/face/service/`, puis ajouter `face_controller.router` à `MODULE_ROUTERS` dans `app/main.py`.
`config/` et `security/` sont réutilisés tels quels.

## Équivalences Spring
| Spring | Ici |
|---|---|
| `Application.java` | `app/main.py` |
| `WebConfig` | `app/config/web.py` |
| `SecurityConfig` / `.authenticated()` | `app/security/auth.py` / `Depends(require_user)` |
| `@PreAuthorize("hasRole('ADMIN')")` | `Depends(require_role("ADMIN"))` |
| `@RestController` | `app/cv/controller.py` |
| `@Service` | `app/cv/service/cv_service.py` (`CvService`) |
| DTO | `app/cv/schemas.py` |
| `application.properties` | variables d'environnement (`.env.example`) |

## Lancer / tester
```
pip install -r requirements_cv-dev.txt
cp .env.example .env          # AUTH_MODE=off pour tester en local sans token
uvicorn app.main:app --reload --port 8000
pytest -c pytest_cv.ini
python -m app.cv.service.generation.batch --help
```
