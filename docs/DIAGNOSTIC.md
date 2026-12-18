# Diagnostic et corrections — CV Pro

Références de lignes : code **d'origine** (`cv-pro.zip`). Les fonctions citées existent encore, mais ont été remplacées ou déléguées (voir « Corrections »).

## 0. Périmètre réellement fourni

| Élément | Fourni ? |
|---|---|
| Code (`app/`, `static/`) | Oui. **Pas de `agents.py`** : la logique LLM est dans `app/groq_service.py`. |
| Template | Un seul : `app/CV_Template_Standard_I-Lead.docx` (5 pages, 4 sauts de page, 3 tableaux, 5 emplacements d'expérience) |
| CV source d'un candidat | **Non** |
| Offres d'emploi / rôles | **Non** |
| Correspondance entreprise ↔ template | **Non** |
| Templates propres à chaque entreprise | **Non** |

Conséquence : **aucun CV final par entreprise n'a été généré**. Rien n'a été inventé. Les tests utilisent un candidat fictif (« Jeanne Exemple »).

Fichiers parasites (non importés, non modifiés) : `groq_service.py` et `template_engine copy.py` à la racine ; `.cache/template_labels.json` (inutilisé).

## 1. Diagnostic (code d'origine)

| # | Symptôme | Cause | Où |
|---|---|---|---|
| 1 | **Template ignoré** | `_is_sample_template()` : si le template contient ≥ 2 marqueurs (`[NOM PRÉNOM]`…), le document uploadé est jeté et `build_ilead_cv` (marque « I-Lead Consulting » en dur) est utilisé. | `template_engine.py` l.612, l.775-776, l.227 |
| 2 | **Expériences / formations perdues sans erreur** | Remplissage sur place : les blocs en trop n'ont pas d'emplacement et disparaissent. Mesuré : template à 2 emplacements, CV de 5 exp./3 formations/20 puces → 2/5, 1/3, 4/20 conservés. Le seul signal est un `logger.warning` faux. | `groq_service.py` l.864 ; `template_filler.py` |
| 3 | **Troncature silencieuse de la source** | `8500 // n` caractères au total, `max_tokens=3072`, prompt « 1 à 3 puces ». | `groq_service.py` l.348, l.365-366 ; `prompt.txt` |
| 4 | **Chemin intégré tronque** | `key_skills[:8]`, `education[:4]`, `experiences[:6]`, `key_figures[:6]`. | `template_engine.py` l.397, 461, 466, 490, 517 |
| 5 | **Images, icônes, zones de texte détruites** | `Run.text = ""` supprime `w:drawing`, `w:pict`, `mc:AlternateContent` du run. | `template_filler.py` `_set_text` l.77-92, `_collapse` l.95-100, l.396 |
| 6 | **Espaces excessifs** | `_compact_docx_spacing` force `line_spacing = 1.0` sur tous les paragraphes (annule la réduction à 1 pt des paragraphes vides), met tous les espacements et marges de cellule à 0. | `template_engine.py` l.645-667 |
| 7 | **Pages blanches** | Le dernier paragraphe obligatoire après un tableau n'est pas réduit ; sauts de page manuels conservés ou retirés sans discernement ; paragraphes vides entre deux tableaux supprimés (les tableaux fusionnent dans Word) ; paragraphes portant un `sectPr` supprimés. | `template_engine.py` ; `template_filler.py` l.249-321 |
| 8 | **Suppression globale des sauts, `keepNext`, `keepLines`, `docGrid`** par regex dans **toutes** les parties XML (y compris `styles.xml`). | `re.sub` sur tout le zip. | `template_engine.py` `_strip_forced_page_breaks` l.333-350 |
| 9 | **Pagination héritée du template** | La structure en emplacements (3+2 pages d'expériences) impose le nombre de pages. `_fit_docx_to_page_limit` réduit les polices jusqu'à 7 pt ; l'UI proposait « 2 pages » par défaut. | `template_engine.py` l.687 ; `static/index.html` |
| 10 | **Contenu modifié** | Température 0,2 ; filet de sécurité e-mail qui réécrit aussi les blocs « conservés » (contact du cabinet). | `groq_service.py` l.365, l.854 |
| 11 | **Aucune validation sémantique** | `_clean_cv` ne normalise que les espaces. Dates, compétences, entreprises inventées ou modifiées ne sont jamais détectées. | `groq_service.py` |
| 12 | **Placeholders résiduels non détectés** | Aucun contrôle de `[…]`. | — |
| 13 | **python-docx utilisé comme s'il connaissait la pagination** | Les limites de pages sont appliquées à l'aveugle (réduction de polices) sans rendu. | `template_engine.py` |

### Limites de python-docx

python-docx lit et écrit le XML OOXML. Il **ne met pas en page** : il ignore les polices réellement disponibles, les césures, les tableaux qui s'étirent, les zones de texte flottantes, les `keepNext`. Le **nombre réel de pages n'existe qu'après rendu** (Word ou LibreOffice). Toute estimation faite à partir du texte est indicative.

### Contrôle fiable après rendu

`soffice --headless --convert-to pdf` → `pypdf` :
- nombre de pages ;
- page « blanche » = pas de texte dans la bande du corps (marges haute/basse exclues, donc en-têtes/pieds répétés ignorés) **et** taux d'encre quasi nul sur l'image (`pdf2image`), pour ne pas confondre avec une page qui ne contient qu'une image.

## 2. Corrections, par priorité

| P | Correction | Fichier / fonction |
|---|---|---|
| P0 | Ne plus jeter le template : l'ajout d'un template dérivé de l'exemple passe par le remplissage sur place. `CV_USE_TEMPLATE_LAYOUT=1` force toujours le chemin intégré. | `template_engine.render_cv_with_report` |
| P0 | **Ne plus rien perdre** : clonage des blocs répétés (expériences, puces, formations, lignes de compétences, parcours) ; ce qui ne peut pas être placé est **signalé** (`FillReport.unplaced`) et remonte en **erreur** dans la validation de rendu. | `template_filler._expand_template`, `_expand_bullets`, `validate…check_render_fidelity` |
| P0 | Remplacement de texte qui préserve images / icônes / zones de texte. | `template_filler._set_text`, `_clear_run_text` |
| P0 | Pagination dictée par le contenu : le défaut UI est « Automatique ». Le nombre réel vient du PDF. | `static/index.html`, `batch.generate_one` |
| P1 | Politique de mise en page : sauts de page « smart » (seul le saut après une page de garde dessinée est conservé, transformé en `pageBreakBefore`), sauts de section superflus retirés, paragraphes vides réduits (pas supprimés si porteurs de visuel, bordure, `sectPr`, ou entre deux tableaux), espacements plafonnés à 6 pt (pas mis à zéro). | `docx_layout.apply_layout_policy` |
| P1 | Validation sémantique source ↔ CV final (déterministe + LLM optionnel avec citations vérifiées mécaniquement), intégrée à une boucle de correction. Le validateur ne fournit **jamais** de texte de remplacement ; la réparation est une régénération avec feedback ou une **suppression** (compétences sans preuve). | `cv_validation.py` |
| P1 | Budgets d'entrée/sortie du LLM explicites et configurables, temperature 0. | `groq_service.source_budget`, `tailor_cv_with_groq` |
| P2 | Étiquetage déterministe des templates à `[PLACEHOLDERS]` (sans LLM). LLM en repli. | `placeholder_labeler.py` |
| P2 | Génération par entreprise : un DOCX par couple (entreprise, template), nom `CV_<Candidat>_<Entreprise>.docx`, manifeste, statut honnête. | `batch.py`, `/api/generate-batch` |
| P2 | Estimation indicative du nombre de pages (non garantie). | `pagination.estimate_pages` |

## 3. Risques de régression et comment les tester

| Changement | Risque | Test |
|---|---|---|
| Sauts de page « smart » | Un template qui **veut** plusieurs pages de garde perd des sauts. | `tests/test_layout.py` ; option `page_break_policy="all"` ou `"none"`. Vérifier visuellement. |
| Plafond d'espacement 6 pt | Un template très aéré devient plus dense. | `LayoutOptions(max_paragraph_gap_pt=…)` ; comparer le PDF. |
| Template d'exemple rempli sur place | Le rendu change par rapport à `build_ilead_cv`. | Rendu de `CV_Template_Standard_I-Lead.docx` ; `tests/test_filler.py`. |
| Clonage de blocs | Mise en page cassée dans des cellules complexes. | `test_filler.py` (tableaux, zones de texte, ordre poste/entreprise). **À valider dans Word sur vos vrais templates.** |
| Budgets d'entrée 16 000 caractères / sortie 4096 tokens | Limites TPM de Groq. | Ajuster `CV_MAX_INPUT_CHARS`, `CV_MAX_OUTPUT_TOKENS`. **Non testé en réel.** |
| Défaut UI « Automatique » | Décision produit (avant : 2 pages). | Choisir une limite dans le sélecteur si besoin. |

## 4. Limites assumées

- **Validation LLM ≠ preuve.** Les contrôles déterministes (dates, entreprises, établissements, certifications, langues, compétences, nombres) sont fiables sur la forme ; le contrôle LLM est un relecteur : ses citations sont vérifiées mécaniquement dans la source et le CV final, sinon l'alerte est rétrogradée en avertissement.
- Jamais ouvert dans Microsoft Word (rendu vérifié avec LibreOffice uniquement ; l'ordre des enfants `w:pPr` a été contrôlé contre le schéma).
- Les appels Groq (étiquetage de repli, adaptation du CV, validateur LLM) n'ont **pas** été exécutés en réel ; ils sont couverts par des doublures de test.
- `[LOGO / NOM DU CABINET]` et `[NOM DU CABINET]` restent en place dans le template I-Lead : ce sont les champs de marque du propriétaire du template, signalés dans `unresolved_placeholders`.

## 5. Addendum — template réel I-Lead « OZI » (page par section, décors fixes)

Analyse de `OZI_Data_Engineer…I-Lead.docx` (template) et du CV généré à partir de celui-ci.

| Symptôme observé | Cause | Correction |
|---|---|---|
| 5 pages dont 2 vides + 1 sans contenu | Le template a 7 sections `NEW_PAGE` (une par page). Les sections d'expériences en trop étaient vidées de leur texte mais **leur saut de section restait** : page blanche avec en-tête et décors. | `docx_layout.remove_emptied_sections` : une section qui avait du texte et n'en a plus est supprimée (en-têtes reportés sur la suivante). `make_sections_continuous` : une section qui ne fait que poursuivre la précédente démarre sur la même page. Le nombre de pages suit le contenu. |
| En-tête : « Mohamed Amine » page 1, « Youssef ABOUSSIF » sur les autres, tél. et e-mail du cabinet supprimés | L'étiquetage LLM traitait l'en-tête comme des données du candidat, page par page. | `_keep_header_footer` : en-têtes et pieds de page conservés tels quels sur toutes les pages (sauf marqueur `[…]`). `CV_FILL_HEADER_FOOTER=1` pour l'ancien comportement. |
| Bandeau bleu qui recouvre « PROFIL EXPRESS » et « SYNTHÈSE » | (1) paragraphes vides d'espacement supprimés ; (2) plafond d'espacement à 6 pt qui décalait le texte ; (3) le titre sur 2 lignes (poste + années) devenait une seule ligne, donc le contenu remontait. | (1) `_spacer_context` / `_live_spacers` : un espaceur entre deux blocs de texte toujours présents est conservé (une ligne par série) ; (2) plafond désactivé par défaut (`max_paragraph_gap_pt=None`) ; (3) nouvelle étiquette `TITLE_YEARS` (poste + « N ans d'expérience » sur deux lignes). |
| Puces en gras une sur deux | Le texte était écrit dans le **premier** run du paragraphe (parfois un mot en gras). | Le texte va dans le run le plus long ; les listes répétées (`UNIFORM_KINDS`) prennent la mise en forme majoritaire. |
| Titres « FORMATION », « LANGUES » et leurs filets restaient sans contenu | Le rattachement titre → données suivait l'ordre du document, qui mélange les colonnes d'un tableau ; les paragraphes supprimés gardaient leur ancien texte. | Rattachement par colonne de cellule ; paragraphes détachés comptés comme vides ; `_drop_emptied_rows`. |
| Plus de 5 expériences : bandeaux d'expérience superposés / absents | Le bandeau de l'expérience qui ouvre une page est un cadre posé à une position fixe de la **page** : cloné, il se superposait. Des lignes de tableau clonées recopiaient des étiquettes d'autres familles (une formation y était perdue en silence). | `_normalize_page_anchored_headers` remplace ce cadre par l'en-tête d'une expérience qui suit son paragraphe ; une copie ne reprend que les étiquettes de sa famille ; le contrôle d'entrelacement ne porte plus que sur le dernier bloc. |
| Données du template conservées par erreur | — | Contrôle `unresolved_placeholders` inchangé ; les blocs sans étiquette sont signalés. |

**Limite connue (non corrigible côté code).** Les filets de la colonne latérale sont des rectangles très fins dans un groupe de formes posé à des coordonnées fixes de la page. Ils ne suivent pas le texte : si un bloc a une autre hauteur que dans l'exemple (ex. « SECTEURS » sur 1 ligne au lieu de 2), un filet peut traverser une ligne. L'application le signale dans `render.warnings`. Correction dans le template : remplacer ces filets par une bordure de paragraphe (bordure du bas) sous les titres.

**Vérification.** `tests/test_sections.py` (sections vidées, sections de suite, en-têtes, puces, titres de colonne, espaceurs, `TITLE_YEARS`). Le rendu a été contrôlé avec LibreOffice sur le template réel avec **deux CV fictifs** (3 et 7 expériences) et des étiquettes que j'ai écrites à la main pour imiter un étiquetage LLM raisonnable : l'étiquetage réel par Groq n'a **pas** pu être exécuté ici.
