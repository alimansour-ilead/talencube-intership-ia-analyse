"""photo.py — photo du candidat : extraction depuis le CV source, insertion dans l'emplacement photo du template.

Règle demandée : si le CV du candidat contient sa photo, elle est placée dans l'emplacement photo du template ;
sinon l'emplacement est conservé mais VIDE (jamais la photo d'exemple du template, qui serait celle d'une autre personne).

Détection (heuristiques, sans LLM) :
- Photo du candidat dans un .docx / .pdf : image portrait ou carrée, assez grande, non unie ; si OpenCV est installé,
  elle doit contenir un visage (écarte logos, pictogrammes, schémas). Sans OpenCV : la première image plausible.
- Emplacement photo du template : image dont le nom / texte alternatif évoque une photo, ou image de taille « photo
  d'identité » (≈ 1,8 à 9 cm, quasi carrée ou portrait). Les logos (images larges) et pictogrammes (< 50 pt) sont ignorés.
"""

from __future__ import annotations

import logging
import re
from io import BytesIO

logger = logging.getLogger(__name__)

EMU_PER_PT = 12700
MIN_PHOTO_PX = 120
PHOTO_NAME_RE = re.compile(r"photo|portrait|avatar|headshot|picture\s*placeholder|image\s*candidat", re.IGNORECASE)
PHOTO_TEXT_RE = re.compile(r"^\W*(?:photo|image|portrait)(?:\s+du\s+candidat|\s+candidat)?\W*$", re.IGNORECASE)

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
V = "urn:schemas-microsoft-com:vml"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


# --------------------------------------------------------------------------- #
# Image utilitaires
# --------------------------------------------------------------------------- #
def _open(data: bytes):
    from PIL import Image  # noqa: PLC0415
    img = Image.open(BytesIO(data))
    img.load()
    return img


_cascade = None
_CASCADE_UNAVAILABLE = object()


def _faces(img) -> list[tuple[int, int, int, int]] | None:
    """Visages détectés (x, y, w, h), [] si aucun, None si OpenCV est absent."""
    global _cascade
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except ImportError:
        return None
    if _cascade is None:
        try:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            _cascade = _CASCADE_UNAVAILABLE if cascade.empty() else cascade
        except Exception:  # noqa: BLE001 — cv2.data absent selon la version
            _cascade = _CASCADE_UNAVAILABLE
    if _cascade is _CASCADE_UNAVAILABLE:
        return None                       # pas de détecteur de visage : repli sur les règles de forme
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    side = max(gray.shape)
    if side > 800:
        scale = 800 / side
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    else:
        scale = 1.0
    found = _cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(max(24, int(gray.shape[1] * .08)),) * 2)
    return [tuple(int(v / scale) for v in f) for f in found]


def _photo_like(img) -> bool:
    w, h = img.size
    if min(w, h) < MIN_PHOTO_PX or not 0.55 <= w / h <= 1.4:
        return False
    from PIL import ImageStat  # noqa: PLC0415
    if max(ImageStat.Stat(img.convert("L")).stddev) < 20:          # image quasi unie
        return False
    faces = _faces(img)
    return True if faces is None else bool(faces)


def _encode(img, max_side: int = 800) -> bytes:
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    out = BytesIO()
    img.save(out, "JPEG", quality=90)
    return out.getvalue()


def crop_to_aspect(data: bytes, aspect: float) -> bytes:
    """Recadre la photo au format (largeur/hauteur) de l'emplacement : visage centré s'il est détecté, sinon
    centré horizontalement et légèrement vers le haut (un portrait garde la tête)."""
    img = _open(data).convert("RGB")
    w, h = img.size
    faces = _faces(img) or []
    if w / h > aspect:                          # trop large → coupe les côtés
        nw = int(h * aspect)
        cx = (faces[0][0] + faces[0][2] / 2) if faces else w / 2
        left = int(min(max(cx - nw / 2, 0), w - nw))
        box = (left, 0, left + nw, h)
    else:                                       # trop haute → coupe le bas (et un peu le haut)
        nh = int(w / aspect)
        cy = (faces[0][1] + faces[0][3] / 2) if faces else h * 0.4
        top = int(min(max(cy - nh * 0.45, 0), h - nh))
        box = (0, top, w, top + nh)
    return _encode(img.crop(box))


def _blank_png() -> bytes:
    from PIL import Image  # noqa: PLC0415
    out = BytesIO()
    Image.new("RGBA", (8, 8), (255, 255, 255, 0)).save(out, "PNG")
    return out.getvalue()


# --------------------------------------------------------------------------- #
# Photo du candidat (CV source)
# --------------------------------------------------------------------------- #
def _docx_images(raw: bytes) -> list[bytes]:
    from docx import Document  # noqa: PLC0415
    doc = Document(BytesIO(raw))
    part = doc.part
    out, seen = [], set()
    for el in doc.element.body.iter(f"{{{A}}}blip"):
        rid = el.get(f"{{{R}}}embed")
        rel = part.rels.get(rid) if rid else None
        if rel is None or rel.is_external or rel.target_part.partname in seen:
            continue
        seen.add(rel.target_part.partname)
        out.append(rel.target_part.blob)
    for section in doc.sections:                       # photo posée dans l'en-tête
        hp = section.header.part
        for el in section.header._element.iter(f"{{{A}}}blip"):
            rel = hp.rels.get(el.get(f"{{{R}}}embed"))
            if rel is not None and not rel.is_external and rel.target_part.partname not in seen:
                seen.add(rel.target_part.partname)
                out.append(rel.target_part.blob)
    return out


def _pdf_images(raw: bytes) -> list[bytes]:
    from pypdf import PdfReader  # noqa: PLC0415
    reader = PdfReader(BytesIO(raw))
    out = []
    for page in reader.pages[:2]:
        try:
            out.extend(im.data for im in page.images)
        except Exception as exc:  # noqa: BLE001 — une image illisible ne doit pas bloquer la génération
            logger.info("Images PDF illisibles : %s", exc)
    return out


def extract_candidate_photo(filename: str, raw: bytes) -> bytes | None:
    """Photo du candidat (JPEG) trouvée dans un CV .docx / .pdf, sinon None."""
    name = (filename or "").lower()
    try:
        if name.endswith(".docx"):
            images = _docx_images(raw)
        elif name.endswith(".pdf"):
            images = _pdf_images(raw)
        else:
            return None
    except Exception as exc:  # noqa: BLE001
        logger.info("Extraction de photo impossible (%s) : %s", filename, exc)
        return None
    for data in images[:12]:
        try:
            img = _open(data)
            if _photo_like(img):
                return _encode(img)
        except Exception:  # noqa: BLE001 — format non géré (EMF, WMF…)
            continue
    return None


# --------------------------------------------------------------------------- #
# Emplacement photo du template
# --------------------------------------------------------------------------- #
class Placeholder:
    def __init__(self, blip, part, width_pt: float, height_pt: float):
        self.blip, self.part, self.w, self.h = blip, part, width_pt, height_pt


def _size_pt(blip) -> tuple[float, float] | None:
    pic = next((a for a in blip.iterancestors() if a.tag == f"{{{PIC}}}pic"), None)
    ext = pic.find(f"{{{PIC}}}spPr/{{{A}}}xfrm/{{{A}}}ext") if pic is not None else None
    if ext is None:
        holder = next((a for a in blip.iterancestors() if a.tag in (f"{{{WP}}}inline", f"{{{WP}}}anchor")), None)
        ext = holder.find(f"{{{WP}}}extent") if holder is not None else None
    if ext is None or not ext.get("cx"):
        return None
    return int(ext.get("cx")) / EMU_PER_PT, int(ext.get("cy")) / EMU_PER_PT


def _is_placeholder(blip, w: float, h: float) -> bool:
    if h <= 0:
        return False
    label = ""
    for a in blip.iterancestors():
        dp = a.find(f"{{{WP}}}docPr")
        if dp is not None:
            label = f"{dp.get('name', '')} {dp.get('descr', '')} {dp.get('title', '')}"
            break
    pic = next((a for a in blip.iterancestors() if a.tag == f"{{{PIC}}}pic"), None)
    if pic is not None:
        c = pic.find(f"{{{PIC}}}nvPicPr/{{{PIC}}}cNvPr")
        if c is not None:
            label += f" {c.get('name', '')} {c.get('descr', '')}"
    if PHOTO_NAME_RE.search(label) and min(w, h) >= 30:
        return True
    return 50 <= w <= 260 and 50 <= h <= 320 and 0.55 <= w / h <= 1.4


def find_photo_placeholders(document) -> list[Placeholder]:
    """Images du template qui servent d'emplacement photo (corps, en-têtes, pieds de page)."""
    found: list[Placeholder] = []
    parts = [(document.element.body, document.part)]
    seen_parts = set()
    for section in document.sections:
        for hf in (section.header, section.footer):
            if id(hf._element) in seen_parts:
                continue
            seen_parts.add(id(hf._element))
            parts.append((hf._element, hf.part))
    for root, part in parts:
        for blip in root.iter(f"{{{A}}}blip"):
            if any(a.tag == f"{{{MC}}}Fallback" for a in blip.iterancestors()):
                continue
            size = _size_pt(blip)
            if size and _is_placeholder(blip, *size):
                found.append(Placeholder(blip, part, *size))
    return found


def _repoint_fallback(blip, old_rid: str, new_rid: str) -> None:
    """La copie VML (mc:Fallback) de l'image doit pointer vers la même nouvelle image."""
    alt = next((a for a in blip.iterancestors() if a.tag == f"{{{MC}}}AlternateContent"), None)
    if alt is None:
        return
    for im in alt.iter(f"{{{V}}}imagedata"):
        if im.get(f"{{{R}}}id") == old_rid:
            im.set(f"{{{R}}}id", new_rid)


def apply_photo(document, photo: bytes | None) -> str:
    """Place la photo (ou vide l'emplacement). Retourne : « inserted », « empty » ou « no_placeholder »."""
    placeholders = find_photo_placeholders(document)
    if not placeholders:
        return "no_placeholder"
    cache: dict[tuple, str] = {}
    for ph in placeholders:
        old_rid = ph.blip.get(f"{{{R}}}embed")
        aspect = ph.w / ph.h
        try:
            data = crop_to_aspect(photo, aspect) if photo else _blank_png()
        except Exception as exc:  # noqa: BLE001 — photo illisible : l'emplacement reste vide
            logger.warning("Photo inutilisable : %s", exc)
            data, photo = _blank_png(), None
        key = (id(ph.part), round(aspect, 2), bool(photo))
        if key not in cache:
            cache[key], _ = ph.part.get_or_add_image(BytesIO(data))
        new_rid = cache[key]
        ph.blip.set(f"{{{R}}}embed", new_rid)
        for crop in ph.blip.getparent().findall(f"{{{A}}}srcRect"):
            ph.blip.getparent().remove(crop)
        if old_rid:
            _repoint_fallback(ph.blip, old_rid, new_rid)
    return "inserted" if photo else "empty"


def clear_photo_text_placeholders(document) -> int:
    """Texte « [PHOTO] » / « Photo du candidat » laissé dans le template : effacé (l'emplacement reste vide)."""
    n = 0
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    for p in document.element.body.iter(f"{{{W}}}p"):
        if any(a.tag == f"{{{MC}}}Fallback" for a in p.iterancestors()):
            continue
        text = "".join(t.text or "" for t in p.iter(f"{{{W}}}t"))
        if text.strip() and PHOTO_TEXT_RE.match(text.strip()):
            for t in p.iter(f"{{{W}}}t"):
                t.text = ""
            n += 1
    return n
