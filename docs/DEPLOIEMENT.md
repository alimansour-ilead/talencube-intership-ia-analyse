# Déployer CV Pro sur un VPS (variante)

> Ce guide est la variante VPS. Pour Railway, suis **RAILWAY.md**. Dans les deux cas, l'authentification est faite par l'application (token Spring) : voir `.env.example`.

## 0. Contenu du dossier à envoyer sur le serveur

```
cv-pro/
├─ app/                  (ton dossier app/, sans __pycache__ ; avec auth.py et main.py de ce kit)
├─ (static/ : déplacé dans app/resources/static)
├─ requirements.txt
├─ Dockerfile            (ce kit)
├─ .dockerignore         (ce kit)
├─ docker-compose.yml    (ce kit)
├─ Caddyfile             (ce kit, variante VPS)
└─ .env                  (créé sur le serveur, à partir de .env.example)
```

Ne copie PAS : `.venv`, `.cache`, ton `.env` local, `tests`, `groq_service.py` ni `template_engine copy.py` (racine).

## 1. Serveur

- Debian 12 ou Ubuntu 24.04, 2 vCPU, 4 Go de RAM, 40 Go de disque, région UE.
- Connexion par clé SSH, mot de passe désactivé.
- Pare-feu : n'ouvrir que 22, 80 et 443.

## 2. DNS

Créer un enregistrement `A` : `cv.exemple.fr` -> IP du serveur. Attendre qu'il se propage avant l'étape 5 (sinon Let's Encrypt échoue).

## 3. Installer Docker

```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER   # puis se reconnecter
```

## 4. Envoyer le projet

Depuis ton PC Windows (PowerShell), après avoir copié les dossiers utiles dans un dossier propre :

```powershell
scp -r .\cv-pro utilisateur@IP_DU_SERVEUR:~/
```

## 5. Configurer et lancer

```bash
cd ~/cv-pro
cp .env.example .env
nano .env                       # clé Groq, domaine, identifiant

# jeton admin -> à coller dans CV_ADMIN_TOKEN
openssl rand -hex 24

docker compose up -d --build
docker compose logs -f
```

Teste `https://cv.exemple.fr/api/health` : la réponse doit être `{"status":"ok"}`. Les autres routes répondent 401 sans token Spring valide.

## 6. Vérifier

```bash
docker compose ps                                        # app = healthy
docker compose exec app soffice --version
docker compose exec app tesseract --list-langs           # doit contenir fra
docker compose exec app fc-list | grep -i -E "carlito|liberation"
```

Puis génère un CV de test et compare le nombre de pages avec celui de Word.

## 7. Exploitation

| Tâche | Commande |
|---|---|
| Logs | `docker compose logs -f app` |
| Mettre à jour le code | remplacer `app/` et `static/`, puis `docker compose up -d --build` |
| Redémarrer | `docker compose restart app` |
| Sauvegarder le compteur de tokens et le cache | `docker run --rm -v cv-pro_cvdata:/data -v $PWD:/b alpine tar czf /b/cvdata.tgz -C /data .` |
| Mises à jour système | `sudo apt update && sudo apt upgrade` régulièrement |

## 8. Points d'attention

- **Données personnelles.** Les CV transitent par le serveur et par Groq (États-Unis). Informe les candidats et prévois une mention RGPD. L'app ne stocke pas les CV : ils ne sont traités qu'en mémoire.
- **Authentification.** Chaque appel doit porter le token émis par Spring. Les quotas de tokens IA sont comptés par utilisateur (identifiant tiré du token).
- **Concurrence.** Les routes de génération exécutent du code bloquant dans des fonctions `async`. Avec 2 workers (`UVICORN_WORKERS`), deux générations peuvent tourner en même temps ; une troisième attend. Pour plus d'utilisateurs, augmente `UVICORN_WORKERS` et la RAM (compte environ 1 Go par génération).
- **Clé Groq.** Si l'ancien `.env` a été envoyé par archive ou e-mail, génère une nouvelle clé dans la console Groq.
