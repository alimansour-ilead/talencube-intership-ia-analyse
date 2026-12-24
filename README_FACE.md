# Module face — vérification d'identité (selfie + CIN)

Même service, même `app/main.py` que le CV : un module = un dossier (`app/face/`) avec **un controller** et **un service**.

```
app/face/
├─ controller.py        POST /api/face/verify-identity   (token Spring obligatoire)
├─ schemas.py           format de la réponse
└─ service/
   ├─ face_service.py   FaceService : orchestre la vérification
   ├─ detector.py       InsightFace buffalo_l (onnxruntime, pas de torch)
   ├─ quality.py        taille, netteté, luminosité, pose
   ├─ images.py         lecture JPG / PNG / PDF (CIN)
   └─ errors.py         erreurs 422 explicites (code + message + source selfie|cin)
```

## Qui appelle ce service ?
Aujourd'hui le front Angular appelle **Spring** (`/api/codingame/face/verify`), qui relaie vers ce service avec l'en-tête
`X-API-Key` = `FACE_API_KEY` (même valeur des deux côtés). Un appel direct avec le token Spring (`Authorization: Bearer`) est aussi accepté.
Il suffit donc, côté Spring, de pointer l'URL du service face vers le service Python unique (même adresse que le CV).

## Choisir les modules actifs
Variable `ENABLED_MODULES` : `cv` (défaut), `face`, ou `cv,face`. Un module inactif n'est pas importé.

## Lancer en local (CV + face, même venv, même port)
Dans le `.env`, ajouter `ENABLED_MODULES=cv,face` (avec `AUTH_MODE=off` et `CORS_ORIGINS` pour les tests locaux), puis :
```powershell
.venv-cv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```
Un seul fichier de dépendances (`requirements.txt`) pour tous les modules, un seul service, un seul port (8000) :
`/api/generate` (CV) et `/api/face/verify-identity` (face). Documentation : http://localhost:8000/docs
La 1re vérification télécharge le modèle (~280 Mo) dans `~/.insightface`.
Si `pip` échoue avec Python 3.14 (paquets sans version prête), refaire le venv en Python 3.12 : `py -3.12 -m venv .venv-cv`.

## Réponse
`status` : `accepted` | `review` | `rejected`, `similarity`, `thresholds`, `quality`. Seul `accepted` doit ouvrir l'accès à l'examen : le service ne décide pas, Spring/Angular appliquent.
Erreurs de qualité : HTTP 422 avec `detail.code` (`no_face`, `blurry`, `too_dark`, …) et `detail.source` (`selfie` ou `cin`).

L'ancienne route `/verify_identity` reste disponible (même protection par token).
Railway : tant que `ENABLED_MODULES` n'est pas défini, seul le CV est actif.
Les anciens fichiers `main_face.py` et `face_verification.py` sont remplacés par ce module.


## Calibrer les seuils (FAR / FRR / EER)

Les seuils `VERIFY_ACCEPT` et `VERIFY_REJECT` sont des valeurs de départ. Pour les régler :

1. Créer `calibration_data/<personne>/selfie.jpg` et `calibration_data/<personne>/cin.jpg` (ou `.png`, `.pdf` pour la CIN), un dossier par personne, avec leur consentement. Ce dossier est ignoré par Git.
2. Lancer, avec le `.venv` actif : `python scripts/calibrate_face.py calibration_data --csv scores.csv`
3. Reporter `VERIFY_ACCEPT` et `VERIFY_REJECT` affichés dans `.env` (puis dans Railway).

Le script compare le selfie de chaque personne à sa propre CIN (paires authentiques) et aux CIN des autres (imposteurs), avec les mêmes contrôles de qualité que le service. Plus il y a de personnes, plus la mesure est fiable : avec peu de personnes, il affiche un avertissement.
