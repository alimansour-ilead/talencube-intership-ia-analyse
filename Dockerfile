# ═══════════════════════════════════════════════════════════════
# DOCKERFILE UNIQUE DU DÉPÔT — plusieurs services, un seul fichier.
#
# SERVICE ACTIF : CV Pro (génération de CV dans un template) → app.main:app
# Vérification faciale (main_face.py) et ancien service d'analyse (main.py) :
# COMMENTÉS (pas supprimés). Pour en réactiver un : décommenter ses blocs
# marqués [FACE] / [ANCIEN] et commenter les blocs [CV] (voir docs/INTEGRATION.md).
# ═══════════════════════════════════════════════════════════════

FROM python:3.11-slim
WORKDIR /app

# [FACE] paquets système de la vérification faciale (commentés)
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     libgl1 \
#     libglib2.0-0 \
#     libgomp1 \
#     # libsm6 / libxext6 : inutiles avec opencv-python-headless (ancien service)
#     libsm6 \
#     libxext6 \
#     build-essential \
#     curl \
#     unzip \
#     && rm -rf /var/lib/apt/lists/*

# [CV] LibreOffice (DOCX -> PDF, comptage des pages), Tesseract + français (OCR),
# poppler (pdf2image), polices métriquement compatibles Calibri/Arial/Cambria.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libreoffice-writer \
        tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng \
        poppler-utils \
        libglib2.0-0 libgl1 libgomp1 build-essential \
        fonts-liberation fonts-crosextra-carlito fonts-crosextra-caladea fonts-dejavu-core \
    && fc-cache -f \
    && rm -rf /var/lib/apt/lists/*

# [CV] Utilisateur non-root (LibreOffice a besoin d'un HOME inscriptible)
RUN useradd --create-home --uid 1000 cvpro \
    && mkdir -p /data/cache && chown -R cvpro:cvpro /data


# ← Casse le cache Docker à partir d'ici — change la valeur ci-dessous
# à chaque fois qu'un rebuild complet est nécessaire (ex: nouvelles
# dépendances système, nouveau fichier .task, etc.), même si
# requirements.txt lui-même n'a pas changé.
ARG CACHEBUST=1

# ── Ancien service : requirements complets (commenté) ──
# COPY requirements_ancien.txt .

# [FACE] ses dépendances (insightface, onnxruntime, pymupdf) sont dans requirements.txt : un seul fichier pour tous les modules.

# [CV + FACE] dépendances de tous les modules (le module actif se choisit avec ENABLED_MODULES, défaut : cv)
COPY requirements.txt .
# insightface installe aussi « opencv-python » (version avec interface graphique, qui exige libGL.so.1, absente de
# python:3.11-slim) : il écrase « opencv-python-headless » et fait planter « import cv2 » au démarrage.
# On réinstalle donc UNIQUEMENT la version headless, puis on vérifie l'import : si ça casse, c'est le BUILD qui
# échoue (Railway garde alors l'ancien déploiement) au lieu d'un service planté en production.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y opencv-python opencv-python-headless \
    && pip install --no-cache-dir opencv-python-headless \
    && python -c "import cv2, numpy; print('cv2', cv2.__version__, 'numpy', numpy.__version__)"

# ── Ancien service : torch / moviepy / mediapipe / cascades OpenCV (commenté) ──
# RUN pip install --no-cache-dir torch torchvision torchaudio \
#     --index-url https://download.pytorch.org/whl/cpu

# RUN pip install --no-cache-dir "moviepy<2.0" && \
#     pip install --no-cache-dir -r requirements_ancien.txt

# RUN python -c "import mediapipe; print('mediapipe version:', mediapipe.__version__); print('solutions disponible:', hasattr(mediapipe, 'solutions'))"

# RUN CV2_DATA_DIR=$(python -c "import cv2; print(cv2.data.haarcascades)") && \
#     mkdir -p "$CV2_DATA_DIR" && \
#     curl -L -o "${CV2_DATA_DIR}haarcascade_frontalface_default.xml" \
#     https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml && \
#     curl -L -o "${CV2_DATA_DIR}haarcascade_eye.xml" \
#     https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml

# RUN mkdir -p models/mediapipe && \
#     curl -L -o models/mediapipe/face_landmarker.task \
#     https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task && \
#     curl -L -o models/mediapipe/pose_landmarker_lite.task \
#     https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task

# ── Ancien service : préchargement buffalo_sc + buffalo_m (commenté) ──
# (les explications d'origine sont conservées juste en dessous)
# ← AJOUT : préchargement des modèles InsightFace À LA CONSTRUCTION de
# l'image, au lieu de les laisser se télécharger au démarrage du
# conteneur (comportement par défaut d'insightface, sans ligne
# explicite ici auparavant — contrairement aux modèles MediaPipe et
# aux cascades OpenCV ci-dessus, déjà préchargés de cette façon).
#
# Confirmé en production : buffalo_m échouait systématiquement à se
# charger sur Railway (probablement un timeout ou un souci réseau au
# démarrage — plus probable pour ce modèle, plus volumineux que
# buffalo_sc, qui lui réussissait à charger). Précharger ici élimine
# complètement cette dépendance réseau au runtime : le modèle est
# déjà présent sur le disque de l'image avant même que le conteneur
# ne démarre, quelle que soit la condition réseau de Railway à ce
# moment précis.
#
# buffalo_sc reste aussi préchargé ici par cohérence (déjà fonctionnel
# via le téléchargement au runtime, mais autant fiabiliser les deux
# de la même façon et gagner quelques secondes au démarrage).
# RUN mkdir -p /root/.insightface/models && \
#     curl -L -o /tmp/buffalo_sc.zip \
#     https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip && \
#     mkdir -p /tmp/extract_sc && \
#     unzip -q /tmp/buffalo_sc.zip -d /tmp/extract_sc && \
#     mkdir -p /root/.insightface/models/buffalo_sc && \
#     find /tmp/extract_sc -name "*.onnx" -exec mv {} /root/.insightface/models/buffalo_sc/ \; && \
#     rm -rf /tmp/buffalo_sc.zip /tmp/extract_sc && \
#     curl -L -o /tmp/buffalo_m.zip \
#     https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip && \
#     mkdir -p /tmp/extract_m && \
#     unzip -q /tmp/buffalo_m.zip -d /tmp/extract_m && \
#     mkdir -p /root/.insightface/models/buffalo_m && \
#     find /tmp/extract_m -name "*.onnx" -exec mv {} /root/.insightface/models/buffalo_m/ \; && \
#     rm -rf /tmp/buffalo_m.zip /tmp/extract_m && \
#     echo "Modèles InsightFace préchargés avec succès" && \
#     echo "--- buffalo_sc ---" && ls -la /root/.insightface/models/buffalo_sc/ && \
#     echo "--- buffalo_m ---" && ls -la /root/.insightface/models/buffalo_m/

# ── Vérification faciale : préchargement de buffalo_l À LA CONSTRUCTION ──
# Évite le téléchargement réseau au démarrage du conteneur sur Railway.
# RUN mkdir -p /root/.insightface/models/buffalo_l /tmp/extract_l && \
#     curl -L -o /tmp/buffalo_l.zip \
#     https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip && \
#     unzip -q /tmp/buffalo_l.zip -d /tmp/extract_l && \
#     find /tmp/extract_l -name "*.onnx" -exec mv {} /root/.insightface/models/buffalo_l/ \; && \
#     rm -rf /tmp/buffalo_l.zip /tmp/extract_l && \
#     ls -la /root/.insightface/models/buffalo_l/


# ── Ancien service : copie de tout le code (commenté) ──
# COPY . .

# ── Vérification faciale : uniquement les 2 fichiers nécessaires ──
# COPY main_face.py face_verification.py ./

# [CV] code du module CV (dossier app/)
COPY app ./app

ENV CV_CACHE_DIR=/data/cache \
    CV_TOKEN_DB=/data/cache/tokens.db \
    UVICORN_WORKERS=2 \
    PYTHONUNBUFFERED=1

USER cvpro

# [FACE] Modèle buffalo_l (~280 Mo) téléchargé À LA CONSTRUCTION, dans le dossier de cvpro (/home/cvpro/.insightface) :
# le démarrage du conteneur n'a plus besoin du réseau (ce téléchargement échouait au runtime sur Railway).
# Non bloquant : si le réseau du build refuse, l'image se construit quand même (le CV n'en dépend pas)
# et le modèle sera téléchargé à la 1re requête face, comme avant.
RUN python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])" \
    && echo "Modèle buffalo_l préchargé" \
    || echo "ATTENTION : préchargement buffalo_l ignoré (réseau du build) — il sera téléchargé au 1er appel face"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=15s --start-period=30s --retries=5 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.getenv('PORT','8000'), timeout=10)"

# ← models/vit_emotion.onnx n'est PAS généré ici (à la construction)
# — confirmé en production que ça échouait systématiquement (réseau
# restreint vers HuggingFace pendant le build sur Railway).
#
# Stratégie actuelle : ce fichier est généré automatiquement AU
# DÉMARRAGE DU SERVEUR (voir main.py) si absent — le réseau à
# l'exécution est souvent moins restreint que pendant la
# construction. Rien à faire ici dans le Dockerfile pour ça ;
# "COPY . ." copie déjà normalement export_onnx.py comme tout le
# reste du code, et main.py s'occupe de l'exécuter si besoin au
# démarrage.

# ── Ancien CMD (commenté) ──
# CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

# ── Vérification faciale ──
# ── [FACE] Vérification faciale (commenté) ──
# CMD ["sh", "-c", "uvicorn main_face:app --host 0.0.0.0 --port ${PORT:-8000}"]

# ── [CV] Service actif (Railway fournit $PORT ; 8000 par défaut) ──
# Chaque worker charge son propre exemplaire du modèle de visage (~500 Mo de mémoire) : avec le module face actif,
# on force 1 worker. Sans face, UVICORN_WORKERS (défaut 2) s'applique.
CMD ["sh", "-c", "W=${UVICORN_WORKERS:-2}; case \",$(echo ${ENABLED_MODULES:-cv} | tr -d ' '),\" in *,face,*) W=1;; esac; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers $W --proxy-headers --forwarded-allow-ips='*'"]