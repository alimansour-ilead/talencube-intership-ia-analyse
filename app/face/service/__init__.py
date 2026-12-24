"""Services du module face : FaceService est le point d'entrée ; le reste (detector, quality, images) sont ses outils."""
from app.face.service.face_service import FaceService

__all__ = ["FaceService"]
