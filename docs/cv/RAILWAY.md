# CV Pro sur Railway, appelé par Angular, protégé par le token Spring

## Le schéma

```
Angular ──(1) login──────────────────────────▶ Spring (Heroku)
        ◀─(2) token ─────────────────────────
Angular ──(3) POST /api/generate + Bearer ───▶ Python (Railway)
                                                │ (4) vérifie le token (jwt : en local / introspect : demande à Spring)
                                                │ (5) 401 si invalide, sinon génère le CV
        ◀─(6) CV (docx + pdf en base64) ───────┘
```

Pourquoi l'Angular appelle Railway **directement** et non via Spring : le routeur de Heroku coupe une requête qui ne répond pas en 30 secondes. Une génération de CV dure plus longtemps. Un passage par Spring ferait donc échouer les appels.

## Ce qui protège l'URL

| Protection | Où |
|---|---|
| Token Spring obligatoire sur toutes les routes sauf `/api/health` | `app/security/auth.py`, `app/config/web.py` |
| Refus par défaut si l'authentification n'est pas configurée | `require_user` (réponse 503, jamais d'accès ouvert) |
| Signature, expiration obligatoire, algorithme imposé (`none` interdit), émetteur et audience en option | `_verify_jwt` |
| Seul ton front peut appeler l'API depuis un navigateur (CORS, sans `*`) | `CORS_ORIGINS` |
| Identifiant utilisateur lu dans le token : quotas non contournables | `set_client(user.id)` |
| Clé Groq jamais acceptée depuis le navigateur | `ALLOW_CLIENT_GROQ_KEY=0` |
| Taille des envois limitée | `CV_MAX_UPLOAD_MB` |
| HTTPS | fourni par Railway |

Limite à connaître : le CORS protège contre les autres sites web, pas contre un script qui appelle l'API directement. Dans ce cas, c'est le token qui protège.

## 1. Choisir le mode de vérification

**Mode `jwt` (recommandé).** À utiliser si Spring émet des JWT, ce qui est le cas le plus courant. Il te faut :
- le secret de signature (souvent `jwt.secret` dans `application.properties`). Si le code Spring fait `Decoders.BASE64.decode(secret)`, mets `JWT_SECRET_IS_BASE64=1` ;
- ou la clé publique, si Spring signe en RS256.

Aucun appel réseau n'est nécessaire, donc c'est rapide, et le service marche même si Heroku est lent à se réveiller.

**Mode `introspect`.** À utiliser si les tokens sont opaques ou des sessions. Ajoute `exemples/spring/TokenValidationController.java` à ton backend, puis renseigne `SPRING_VALIDATE_URL`. Le résultat est gardé 60 secondes pour ne pas solliciter Spring à chaque requête. Si Spring est injoignable, le service **refuse** la requête (503).

## 2. Côté Railway

1. Crée un projet, puis « Deploy from GitHub repo » avec ce projet. Railway détecte le `Dockerfile`.
2. Le `requirements_cv.txt` du projet contient déjà PyJWT et httpx.
3. **Settings > Region** : une région Europe (Amsterdam).
4. **Variables** : copie `.env.example` et remplis-le. Point d'attention : `CORS_ORIGINS` = URL exacte de ton front, `GROQ_API_KEY`, les variables `JWT_*` ou `SPRING_VALIDATE_URL`, `RAILWAY_RUN_UID=0`.
5. **Volumes** : ajoute un volume monté sur `/data` (cache et compteur de tokens).
6. **Settings > Networking** : « Generate domain », puis mets cette URL dans `environment.cvProUrl` côté Angular.
7. **Settings > Healthcheck path** : `/api/health`.
8. Mémoire : prévois au moins 2 à 3 Go (LibreOffice et OpenCV). Surveille l'usage au début et ajuste `UVICORN_WORKERS` (2 par défaut).

## 3. Côté Angular

- Copie `exemples/angular/cv-pro.service.ts`, adapte l'import de ton `AuthService` et ajoute `cvProUrl` dans `environment.ts` et `environment.prod.ts`.
- Si tu as un intercepteur qui ajoute le token à toutes les requêtes, **limite-le à l'URL de ton backend Spring**. Sinon il enverrait le token à d'autres domaines, et ici le service l'ajoute lui-même.
- Gère l'erreur 401 (token expiré) en renvoyant l'utilisateur à la connexion.

## 4. Vérifier

```bash
URL=https://ton-service.up.railway.app

curl -i $URL/api/health                               # 200
curl -i $URL/api/usage                                # 401 : pas de token
curl -i -H "Authorization: Bearer n-importe-quoi" $URL/api/usage   # 401
curl -i -H "Authorization: Bearer <vrai token Spring>" $URL/api/usage   # 200
```

Teste ensuite depuis Angular, puis vérifie dans les logs Railway qu'une requête sans token est bien refusée.

Les tests automatiques : `pip install PyJWT[crypto] httpx pytest` puis `pytest` (la suite complète).

## 5. Points à surveiller

- **Durée des requêtes.** Je n'ai pas pu vérifier la durée maximale d'une requête HTTP sur Railway. Teste une vraie génération dès le premier déploiement. Si elle est coupée, il faudra passer à un mode asynchrone : l'API renvoie un identifiant de tâche, et Angular interroge régulièrement le résultat.
- **Expiration du token.** Il n'est vérifié qu'au début de chaque requête. Une génération qui commence avec un token valide va jusqu'au bout.
- **Ancienne interface.** La page `app/resources/static/index.html` ne fonctionne plus seule, car elle n'envoie pas de token. L'Angular la remplace.
- **Plusieurs workers et cache.** Avec le mode `introspect`, le cache de validation est propre à chaque worker. Spring peut donc recevoir un appel par worker et par minute, ce qui est négligeable.
- **Clé Groq.** Si l'ancien `.env` a circulé, génère une nouvelle clé.
