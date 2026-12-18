> Toutes les commandes de ce fichier se lancent **depuis le dossier `cv/`** (voir `docs/INTEGRATION.md`).

# CV Pro — Générateur de CV Entreprise avec Groq AI

> **Organisation du code, sécurité (token Spring) et déploiement** : voir `docs/ARCHITECTURE.md`, `docs/RAILWAY.md` et `docs/DEPLOIEMENT.md`.

Application web permettant d'importer un ou plusieurs CV (`.pdf`, `.docx`, `.txt`) ainsi qu'un template Word (`.docx`) aux couleurs de votre entreprise, puis d'utiliser l'API Groq pour extraire les informations et les adapter au poste visé. Un PDF peut être fourni comme CV source, mais le template de l'entreprise doit être en DOCX.

## Installation et lancement

1. Créer un fichier `.env` à partir de `.env.example` et y renseigner votre clé Groq :
   ```bash
   cp .env.example .env
   ```
2. Lancer le serveur :
   ```bash
   .\.venv\Scripts\uvicorn app.main:app --reload
   ```
3. Ouvrir [http://127.0.0.1:8000](http://127.0.0.1:8000) dans votre navigateur.

## Adaptation du CV à chaque offre

Le CV peut être modifié selon la description de poste : collez l'offre dans le champ « Description du poste » (ou `job_description` / `job_description_file` en mode batch) et relancez la génération pour chaque nouvelle offre. Le résumé, l'intitulé visé, l'ordre des compétences clés et des puces sont orientés vers les exigences de l'offre, avec son vocabulaire quand il désigne une compétence déjà présente dans le CV. Les faits (employeurs, dates, diplômes, compétences) viennent uniquement du CV source : une exigence sans preuve dans le CV n'est jamais ajoutée. Longueur d'offre lue : `CV_MAX_JD_CHARS` (défaut 6000).

## Pagination et mise en page

Le nombre de pages dépend du **contenu du candidat**, pas du template : le mode par défaut est « Automatique ». Le nombre réel de pages est mesuré après conversion en PDF (LibreOffice) et affiché dans le résultat ; l'estimation avant rendu (`app/services/template/layout/pagination.py`) est indicative et ne garantit rien. Une limite de 1 à 5 pages reste possible : elle réduit alors progressivement la taille du texte (minimum 7 pt).

Mise en page (`app/services/template/layout/docx_layout.py`) : seuls les sauts de page superflus sont retirés (le saut qui suit une page de garde dessinée est conservé), les paragraphes vides sont réduits sans toucher aux images, icônes et zones de texte, les espacements sont plafonnés à 6 pt. Les pages blanches sont détectées sur le PDF rendu.

## Validation du contenu

Après génération, `app/services/generator/cv/cv_validation.py` compare la source et le CV final : dates modifiées, entreprises / établissements / certifications / langues inventés, compétences sans preuve dans la source, chiffres inventés, expériences omises. Un contrôle LLM optionnel s'y ajoute (citations vérifiées mécaniquement). Le validateur ne propose jamais de texte de remplacement. Un statut `needs_review` signale ce qui demande un contrôle humain. Une validation automatique n'est pas une preuve : relisez le CV.

## Contrôle de structure

Pour chaque template, `app/services/template/templating/structure_check.py` vérifie que les titres fixes du template restent dans le même ordre (un titre absent n'est toléré que s'il a été retiré faute de données) et que les en-têtes / pieds de page ne changent pas. Les écarts apparaissent dans `notes` (« Structure : … ») et passent le statut à `needs_review`.

## Un CV par entreprise

- API : `POST /api/generate-batch` (`cvs`, `templates`, `companies_json` ; chaque entreprise est associée à un template par son nom de fichier exact).
- CLI : `python -m app.services.generator.generation.batch --cv cv.pdf --manifest entreprises.json --out sortie/`
- Fichiers : `CV_NomCandidat_NomEntreprise.docx` + `manifest.json` (statut, pages réelles, pages blanches, validation).

## Variables d'environnement

| Variable | Défaut | Rôle |
|---|---|---|
| `GROQ_API_KEY` | — | Clé Groq (ne jamais la versionner ni l'envoyer par archive) |
| `CV_LABELER` | `auto` | `auto` / `heuristic` : cache, puis marqueurs `[..]`, puis **un seul** appel LLM mémorisé ; `strict` : jamais de LLM (refuse un template inconnu) ; `llm` : toujours le LLM |
| `CV_CACHE_DIR` | `.cache/` | Cache des étiquettes de template : un template n'est étiqueté par le LLM qu'une seule fois |
| `CV_MAX_INPUT_CHARS` | 16000 | Caractères max par CV source envoyés au LLM |
| `CV_MAX_OUTPUT_TOKENS` | 8192 | Tokens de sortie max (un modèle de raisonnement y compte aussi sa réflexion : trop bas, il abrège ou omet des expériences) |
| `CV_MAX_JD_CHARS` | 6000 | Caractères max de la description de poste envoyés au LLM |
| `CV_MAX_RETRIES` | 1 | Relances de correction après validation (chacune = 1 appel LLM complet ; 0 pour économiser le quota) |
| `CV_LLM_VALIDATION` | 1 | `0` désactive la relecture LLM (les contrôles déterministes restent actifs) |
| `CV_VALIDATION_MAX_CHARS` | 20000 | Taille max envoyée au validateur LLM |
| `CV_FILL_HEADER_FOOTER` | — | `1` : laisse l'étiquetage remplir aussi les en-têtes / pieds de page (par défaut ils restent tels quels) |
| `CV_USE_TEMPLATE_LAYOUT` | — | `1` force la mise en page intégrée (ignore le template) |

## Tests

```
pip install -r requirements_cv-dev.txt
pytest -c pytest_cv.ini
```

LibreOffice (`soffice`) est nécessaire pour les tests de rendu PDF ; sans lui ils sont ignorés.

## Test manuel

1. Générez un CV, ouvrez le DOCX dans Word.
2. Exportez en PDF (Fichier > Exporter) ou : `soffice --headless --convert-to pdf CV.docx`.
3. Vérifiez le nombre de pages, l'absence de page blanche et d'espaces anormaux.
4. Comparez avec la source : expériences, dates, formations, compétences.

## Limites de l'API Groq

Si le quota de tokens du modèle est atteint, l'application arrête les reprises inutiles et affiche le délai de réessai renvoyé par Groq. Attendez ce délai avant de relancer la génération. Les quotas disponibles se consultent dans la console Groq de l'organisation.

## Formats acceptés et OCR

Les CV sources acceptés sont les fichiers `.pdf`, `.docx`, `.txt` et `.md`. Les PDF contenant du texte sont lus directement. Si un PDF est scanné ou composé d'images, l'application utilise automatiquement Tesseract OCR en secours.

Installez Tesseract et les données françaises :

- Windows : installez Tesseract OCR, puis ajoutez son dossier au `PATH`.
- Ubuntu/Debian : `sudo apt-get install tesseract-ocr tesseract-ocr-fra poppler-utils`
- macOS : `brew install tesseract tesseract-lang poppler`

La variable `OCR_LANG` permet de choisir les langues, par exemple `fra+eng` (valeur par défaut).

## Variables disponibles dans votre template `.docx`

Vous pouvez télécharger un exemple prêt à l'emploi directement depuis l'interface (`Télécharger un template exemple (.docx)`), ou créer le vôtre dans Word avec les balises Jinja2 suivantes :

- `{{ full_name }}`, `{{ target_title }}`, `{{ email }}`, `{{ phone }}`, `{{ location }}`, `{{ linkedin }}`
- `{{ summary }}`
- `{{ skills_text }}` (ou boucle `{% for s in skills %}`)
- `{% for exp in experiences %}` avec `exp.role`, `exp.company`, `exp.period`, `exp.location`, `exp.highlights`
- `{% for edu in education %}` avec `edu.degree`, `edu.institution`, `edu.year`
- `{{ languages_text }}`, `{{ certifications_text }}`


## Formation, langues, « En chiffres » et en-tête candidat

- **Troncature par section** : si le CV source dépasse `CV_MAX_INPUT_CHARS`, ce sont les expériences qui sont rognées ;
  les sections Formation / Langues / Certifications / Compétences sont conservées (`_fit_to_budget`).
- **Contrôle d'omission** : source avec diplôme (ou langues) mais CV final sans formation (ou langues) →
  erreurs `education_omitted` / `languages_omitted` renvoyées au modèle au prochain essai.
- **Tableau « En chiffres »** : chiffres explicites de la source d'abord, complétés (max. 6) par des COMPTAGES
  du CV final (expériences, compétences, formations, langues, certifications), jamais par une estimation.
- **`CV_HEADER_FOOTER=keep|candidate`** (défaut `candidate`) : `candidate` remplace le nom / téléphone / e-mail du
  cabinet dans l'en-tête et le pied de page par ceux du candidat, sur toutes les pages (sans appel LLM) ; `keep` conserve le contact du cabinet.

## Token Management (`app/services/generator/ai/token_manager.py`)

Compteur centralisé des tokens par client, pour Groq et Claude (le `usage` réel renvoyé par le fournisseur est
lu aux deux formats : `prompt/completion_tokens` et `input/output_tokens`). Aujourd'hui seuls les appels Groq
existent dans le projet ; un futur appel Claude n'a qu'à faire `get_manager().record_response("anthropic", model, resp)`
après avoir appelé `check_budget(estimation)`.

- Chaque appel Groq : contrôle du plafond AVANT l'appel (estimation entrée + `max_tokens`), enregistrement APRÈS.
- Client = en-tête HTTP `X-Client-Id` (défaut `default`). Cet identifiant est déclaratif : pour un vrai contrôle
  commercial, placez l'API derrière une authentification qui fixe cet en-tête.
- Stockage SQLite : `CV_TOKEN_DB` (défaut `.cache/tokens.db`).
- Plafonds (0 = illimité) : `CV_TOKEN_LIMIT_DAILY`, `CV_TOKEN_LIMIT_MONTHLY`, surcharge par client
  `CV_TOKEN_LIMITS='{"acme":{"daily":200000,"monthly":3000000}}'`. Jour et mois en UTC.
- Plafond atteint : HTTP 429 avec le quota restant ; `CV_TOKEN_LIMIT_ENFORCE=0` = simple avertissement.
- `GET /api/usage` : consommation du client courant (jour, mois, par fournisseur, restant).
  `GET /api/usage?all=true` : tous les clients ; protégez-le avec `CV_ADMIN_TOKEN` (en-tête `X-Admin-Token`).

## Templates PDF, listes longues

- Un template peut être un **.pdf** (texte sélectionnable) : `app/services/template/pdf/pdf_template.py` le convertit en DOCX (pdf2docx, sinon
  LibreOffice) avant tout appel LLM, avec un avertissement dans les notes. La conversion reconstitue paragraphes et
  tableaux : fidèle dans l'ensemble, jamais identique ; un .docx reste préférable. PDF scanné → refusé (pas d'OCR).
- Langues et certifications : le template est agrandi par clonage de lignes (comme formations et expériences) au lieu de
  regrouper plusieurs éléments sur une même ligne. Template sans section langues → avertissement (pas d'erreur).
- « En chiffres » : le nombre seul est en grand, son libellé dessous (`54` / `compétences techniques`).

## Mise en forme fidèle au template (formation, parcours, chiffres)

- Ligne de formation : l'année passe en tête dans son propre run (gras / couleur du template), puis « diplôme, école ».
- Ligne de parcours : « Entreprise – Poste » au format de l'exemple ; la période n'y est ajoutée que si l'exemple en contient
  une (elle a sa propre colonne de dates ; sinon la ligne passait à la ligne et se décalait des dates).
- Colonne latérale (formation / langues) et parcours qui partagent les lignes d'un tableau : la colonne latérale est fusionnée
  verticalement pour que chaque colonne prenne la hauteur de son propre contenu (plus de trous entre les entrées).
- Une ligne vide placée en face d'un titre de la colonne voisine (alignement dates / entreprises) n'est plus supprimée.
- Cases « En chiffres » : toutes centrées (le template centrait certaines par un retrait calculé pour son texte d'exemple).

## Colonne latérale (fond gris, filets orange)

`app/services/template/layout/sidebar_fix.py` corrige après remplissage les formes à position fixe du template : le rectangle gris de la colonne
latérale est prolongé jusqu'au bas de la zone de texte, et les filets fins posés sous « PROFIL EXPRESS » /
« COMPÉTENCES CLÉS » deviennent des bordures de ces titres (ils suivent donc le texte). Si le nombre de titres ne
correspond pas au nombre de filets, le template n'est pas modifié. Les compétences clés au-delà des emplacements du
template sont ajoutées par clonage de ligne (plus de « SQL · Power BI » regroupés sur une ligne).

## Photo du candidat (`app/services/generator/cv/photo.py`)

- Si le CV source (.docx ou .pdf) contient la photo du candidat, elle est insérée dans l'**emplacement photo du template**,
  recadrée à sa forme (visage centré si détecté). Sinon l'emplacement est conservé mais **vide** : la photo d'exemple du
  template (celle d'une autre personne) est remplacée par une image transparente. Un texte « [PHOTO] » est effacé.
- Emplacement photo = image dont le nom / texte alternatif évoque une photo, ou image de taille « photo d'identité »
  (≈ 1,8 à 11 cm, quasi carrée ou portrait). Logos (larges) et pictogrammes (< 50 pt) sont ignorés.
- Photo du candidat = image portrait / carrée, assez grande et non unie. Avec `opencv-python-headless` (visage requis) les logos
  et schémas sont écartés ; **sans détecteur de visage, une image carrée du CV (logo carré) pourrait être prise pour la photo**.
- Le rapport indique « photo insérée », « emplacement laissé vide » ou « template sans emplacement photo ».

## Options
- `CV_ANONYMIZE=1` : nom remplacé par ses initiales (« M. M. »), téléphone et e-mail retirés. Désactivé par défaut.
- L année de « © Copyright I-LEAD Consulting » est mise à jour automatiquement (année en cours) dans le corps, les en-têtes et pieds de page.

- Interface : case « CV anonyme » (champ `anonymize`) ; décochée, le nom reste tel quel.
