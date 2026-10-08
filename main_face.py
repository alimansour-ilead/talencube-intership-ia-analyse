"""
main_face.py — Lance UNIQUEMENT la vérification faciale (sans torch, vidéo, émotions...).

    python main_face.py
ou  uvicorn main_face:app --host 0.0.0.0 --port 8089

Fichiers nécessaires dans le même dossier :
    main_face.py, face_verification.py
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import face_verification


@asynccontextmanager
async def lifespan(_: FastAPI):
    face_verification.preload_model()      # télécharge/charge buffalo_l une seule fois
    print("Face verification prête : POST /verify_identity")
    yield


app = FastAPI(title="Face Verification - TalenCube", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "http://localhost:4200").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(face_verification.router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "face-verification"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8089"))
    print(f"Docs : http://localhost:{port}/docs")
    uvicorn.run(app, host="0.0.0.0", port=port)