"""
API

Andrea Bahena 29 de mayo
"""

from __future__ import annotations

import json
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.config import cargar_config, cfg_seccion
from app.detector import HandLandMarkDetector

_ROOT = Path(__file__).resolve().parent.parent
_cfg = cargar_config()
OUTPUT_DIR = _ROOT / str(cfg_seccion("salida", "directorio", default="output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_detector: HandLandMarkDetector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector
    _detector = HandLandMarkDetector()
    yield
    if _detector is not None:
        _detector.close()
        _detector = None


app = FastAPI(
    title="Reconocimiento de imágenes y video",
    description="Detectar articulaciones y movimientos de manos. Parámetros en config.yml",
    version="1.2.0",
    lifespan=lifespan,
)


def _guardar_json(payload: dict, stem: str) -> str:
    tz = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = OUTPUT_DIR / f"{stem}_{tz}.json"
    out_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return str(out_file)


def _ruta_video_salida(stem: str) -> Path:
    tz = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return OUTPUT_DIR / f"{stem}_anotado_{tz}.mp4"


@app.get("/health")
def health():
    cfg_video = cfg_seccion("video", default={}) or {}
    return {
        "status": "ok",
        "model_loaded": _detector is not None,
        "config_yml": str(_ROOT / "config.yml"),
        "guardar_video_anotado": cfg_video.get("guardar_video_anotado"),
    }


@app.post("/detect")
async def detect_hands(
    file: Annotated[
        UploadFile,
        File(
            description="Imagen JPG/PNG con una o dos manos."
        ),
    ],
    save_json: Annotated[
        bool | None,
        Query(description="Sobrescribe config.yml video.guardar_json (vacío = usa YAML)"),
    ] = None,
):
    if _detector is None:
        raise HTTPException(503, "Modelo no cargado")

    cfg_video = cfg_seccion("video", default={}) or {}
    if save_json is None:
        save_json = bool(cfg_video.get("guardar_json", True))

    content = await file.read()
    arr = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "No se pudo decodificar la imagen")

    payload = _detector.detect_from_bgr(image)
    payload["source_filename"] = file.filename
    payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    if save_json:
        payload["json_file"] = _guardar_json(
            payload, Path(file.filename or "imagen").stem
        )

    return JSONResponse(content=payload)


@app.post("/detect/video")
async def detect_hands_video(
    file: Annotated[
        UploadFile,
        File(description="Video MP4/AVI (p. ej. SALUDO_COMPLET0_FRONTAL.mp4)"),
    ],
    save_json: Annotated[
        bool | None,
        Query(description="Sobrescribe config.yml video.guardar_json"),
    ] = None,
    guardar_video: Annotated[
        bool | None,
        Query(description="Sobrescribe config.yml video.guardar_video_anotado"),
    ] = None,
    frame_stride: Annotated[
        int | None,
        Query(ge=1, le=10, description="Sobrescribe config.yml video.frame_stride"),
    ] = None,
    max_frames: Annotated[
        int | None,
        Query(ge=1, description="Sobrescribe config.yml video.max_frames"),
    ] = None,
):
    if _detector is None:
        raise HTTPException(503, "Modelo no cargado")

    cfg_video = cfg_seccion("video", default={}) or {}
    if save_json is None:
        save_json = bool(cfg_video.get("guardar_json", True))
    if guardar_video is None:
        guardar_video = bool(cfg_video.get("guardar_video_anotado", False))
    if frame_stride is None:
        frame_stride = int(cfg_video.get("frame_stride", 1))
    if max_frames is None and cfg_video.get("max_frames") is not None:
        max_frames = int(cfg_video["max_frames"])

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    content = await file.read()
    stem = Path(file.filename or "video").stem
    ruta_video_out = _ruta_video_salida(stem) if guardar_video else None

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        payload = _detector.detect_from_video_path(
            tmp_path,
            frame_stride=frame_stride,
            max_frames=max_frames,
            guardar_video_anotado=guardar_video,
            ruta_video_salida=ruta_video_out,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    payload["source_filename"] = file.filename
    payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    if save_json:
        payload["json_file"] = _guardar_json(payload, f"{stem}_video")

    if guardar_video and ruta_video_out is not None:
        payload["ver_video_url"] = f"/output/video/{ruta_video_out.name}"

    return JSONResponse(content=payload)


@app.get("/output/{filename}")
def get_output_file(filename: str):
    path = OUTPUT_DIR / filename
    if not path.is_file() or path.resolve().parent != OUTPUT_DIR.resolve():
        raise HTTPException(404, "Archivo no encontrado")
    media = "video/mp4" if path.suffix.lower() == ".mp4" else "application/json"
    return FileResponse(path, media_type=media)


@app.get("/output/video/{filename}")
def get_output_video(filename: str):
    path = OUTPUT_DIR / filename
    if not path.is_file() or path.suffix.lower() != ".mp4":
        raise HTTPException(404, "Video no encontrado")
    if path.resolve().parent != OUTPUT_DIR.resolve():
        raise HTTPException(404, "Video no encontrado")
    return FileResponse(path, media_type="video/mp4", filename=filename)
