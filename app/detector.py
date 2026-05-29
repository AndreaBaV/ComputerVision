"""
Detección de manos con MediaPipe Tasks (imagen y video).

Andrea Bahena (29 de mayo 2026)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app.config import cargar_config, cfg_seccion

CONEXIONES_MANO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

ARTICULACIONES = [
    "MUÑECA",
    "PULGAR_CMC",
    "PULGAR_MCP",
    "PULGAR_IP",
    "PULGAR_PUNTA",
    "INDICE_MCP",
    "INDICE_PIP",
    "INDICE_DIP",
    "INDICE_PUNTA",
    "MEDIO_MCP",
    "MEDIO_PIP",
    "MEDIO_DIP",
    "MEDIO_PUNTA",
    "ANULAR_MCP",
    "ANULAR_PIP",
    "ANULAR_DIP",
    "ANULAR_PUNTA",
    "MEÑIQUE_MCP",
    "MEÑIQUE_PIP",
    "MEÑIQUE_DIP",
    "MEÑIQUE_PUNTA",
]

# Articulaciones clave para medir gesto / movimiento
ARTICULACIONES_MOVIMIENTO = (0, 4, 8, 12, 16, 20)  # muñeca y puntas de dedos

_RAIZ = Path(__file__).resolve().parent.parent
MODELO_POR_DEFECTO = _RAIZ / "models" / "hand_landmarker.task"


def a_pixel(x_norm: float, y_norm: float, ancho: int, alto: int) -> tuple[int, int]:
    x = min(max(x_norm, 0.0), 1.0)
    y = min(max(y_norm, 0.0), 1.0)
    return int(x * ancho), int(y * alto)


def _articulaciones_desde_landmarks(
    landmarks_mano, ancho: int, alto: int
) -> list[dict[str, Any]]:
    articulaciones = []
    for i, lm in enumerate(landmarks_mano):
        x = float(min(max(lm.x, 0.0), 1.0))
        y = float(min(max(lm.y, 0.0), 1.0))
        px, py = a_pixel(x, y, ancho, alto)
        articulaciones.append(
            {
                "id": i,
                "nombre": ARTICULACIONES[i],
                "x": x,
                "y": y,
                "z": float(lm.z),
                "pixel_x": px,
                "pixel_y": py,
            }
        )
    return articulaciones


def _manos_desde_resultado(resultado, ancho: int, alto: int) -> list[dict[str, Any]]:
    manos: list[dict[str, Any]] = []
    if not resultado.hand_landmarks:
        return manos

    for indice, landmarks_mano in enumerate(resultado.hand_landmarks):
        lateralidad = "Desconocida"
        puntaje_lateralidad = None
        if resultado.handedness and indice < len(resultado.handedness):
            mejor = resultado.handedness[indice][0]
            lateralidad = mejor.category_name
            puntaje_lateralidad = float(mejor.score)

        articulaciones = _articulaciones_desde_landmarks(landmarks_mano, ancho, alto)
        manos.append(
            {
                "indice_mano": indice,
                "lateralidad": lateralidad,
                "puntaje_lateralidad": puntaje_lateralidad,
                "total_articulaciones": len(articulaciones),
                "articulaciones": articulaciones,
            }
        )
    return manos


def _calcular_movimientos(
    manos_actuales: list[dict[str, Any]],
    manos_anteriores: dict[int, dict[int, tuple[int, int]]] | None,
    fps: float,
    frame_stride: int,
) -> list[dict[str, Any]]:
    """Desplazamiento en píxeles respecto al frame anterior (por mano y articulación)."""
    movimientos: list[dict[str, Any]] = []
    if manos_anteriores is None:
        return movimientos

    dt_seg = (frame_stride / fps) if fps > 0 else 0.0

    for mano in manos_actuales:
        idx = mano["indice_mano"]
        prev = manos_anteriores.get(idx)
        if prev is None:
            continue

        deltas_articulaciones = []
        for art in mano["articulaciones"]:
            aid = art["id"]
            if aid not in ARTICULACIONES_MOVIMIENTO:
                continue
            pos_prev = prev.get(aid)
            if pos_prev is None:
                continue
            dx = art["pixel_x"] - pos_prev[0]
            dy = art["pixel_y"] - pos_prev[1]
            dist = float(np.hypot(dx, dy))
            entrada: dict[str, Any] = {
                "id": aid,
                "nombre": art["nombre"],
                "dx_px": dx,
                "dy_px": dy,
                "distancia_px": round(dist, 3),
            }
            if dt_seg > 0:
                entrada["velocidad_px_por_seg"] = round(dist / dt_seg, 3)
            deltas_articulaciones.append(entrada)

        if deltas_articulaciones:
            muneca = next((d for d in deltas_articulaciones if d["id"] == 0), None)
            movimientos.append(
                {
                    "indice_mano": idx,
                    "lateralidad": mano["lateralidad"],
                    "articulaciones": deltas_articulaciones,
                    "desplazamiento_muneca_px": muneca["distancia_px"] if muneca else 0.0,
                }
            )

    return movimientos


def _posiciones_para_seguimiento(
    manos: list[dict[str, Any]],
) -> dict[int, dict[int, tuple[int, int]]]:
    out: dict[int, dict[int, tuple[int, int]]] = {}
    for mano in manos:
        pos: dict[int, tuple[int, int]] = {}
        for art in mano["articulaciones"]:
            pos[art["id"]] = (art["pixel_x"], art["pixel_y"])
        out[mano["indice_mano"]] = pos
    return out


def _dibujar_landmarks_en_frame(
    frame_bgr: np.ndarray,
    hand_landmarks_list,
) -> np.ndarray:
    cfg = cargar_config().get("video", {})
    dibujar_conexiones = cfg.get("dibujar_conexiones", True)
    dibujar_puntos = cfg.get("dibujar_puntos", True)
    grosor = int(cfg.get("grosor_linea", 2))
    radio = int(cfg.get("radio_punto", 3))

    anotado = frame_bgr.copy()
    alto, ancho = anotado.shape[:2]

    for hand_landmarks in hand_landmarks_list:
        pts = [a_pixel(lm.x, lm.y, ancho, alto) for lm in hand_landmarks]
        if dibujar_conexiones:
            for a, b in CONEXIONES_MANO:
                cv2.line(anotado, pts[a], pts[b], (0, 255, 0), grosor)
        if dibujar_puntos:
            for x, y in pts:
                cv2.circle(anotado, (x, y), radio, (0, 0, 255), -1)
    return anotado


class HandLandMarkDetector:
    def __init__(
        self,
        ruta_modelo: str | Path | None = None,
        num_manos: int | None = None,
        confianza_minima: float | None = None,
    ) -> None:
        cargar_config()
        cfg_modelo = cfg_seccion("modelo", default={}) or {}
        cfg_det = cfg_seccion("deteccion", default={}) or {}

        self._ruta_modelo = Path(
            ruta_modelo
            or os.getenv("HAND_MODEL_PATH")
            or cfg_modelo.get("ruta", MODELO_POR_DEFECTO)
        )
        if not self._ruta_modelo.is_absolute():
            self._ruta_modelo = _RAIZ / self._ruta_modelo
        if not self._ruta_modelo.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo en {self._ruta_modelo}. "
                "Descarga hand_landmarker.task en la carpeta models/"
            )
        self._num_manos = int(num_manos if num_manos is not None else cfg_det.get("num_manos", 2))
        self._confianza_minima = float(
            confianza_minima
            if confianza_minima is not None
            else cfg_det.get("confianza_minima", 0.5)
        )
        self._min_tracking = float(cfg_det.get("min_tracking_confidence", 0.5))
        self._landmarker_imagen = self._crear_landmarker(vision.RunningMode.IMAGE)
        self._landmarker_video: vision.HandLandmarker | None = None

    def _crear_landmarker(self, modo: vision.RunningMode) -> vision.HandLandmarker:
        opciones_base = python.BaseOptions(model_asset_path=str(self._ruta_modelo))
        opciones = vision.HandLandmarkerOptions(
            base_options=opciones_base,
            num_hands=self._num_manos,
            min_hand_detection_confidence=self._confianza_minima,
            min_tracking_confidence=self._min_tracking,
            running_mode=modo,
        )
        return vision.HandLandmarker.create_from_options(opciones)

    def _landmarker_video_modo(self) -> vision.HandLandmarker:
        if self._landmarker_video is None:
            self._landmarker_video = self._crear_landmarker(vision.RunningMode.VIDEO)
        return self._landmarker_video

    def close(self) -> None:
        self._landmarker_imagen.close()
        if self._landmarker_video is not None:
            self._landmarker_video.close()
            self._landmarker_video = None

    def detect_from_bgr(self, imagen_bgr: np.ndarray) -> dict[str, Any]:
        alto, ancho = imagen_bgr.shape[:2]
        rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
        mp_imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = self._landmarker_imagen.detect(mp_imagen)
        manos = _manos_desde_resultado(resultado, ancho, alto)
        return {
            "ancho_imagen": ancho,
            "alto_imagen": alto,
            "manos_detectadas": len(manos),
            "manos": manos,
        }

    def detect_from_video_path(
        self,
        ruta_video: str | Path,
        frame_stride: int | None = None,
        max_frames: int | None = None,
        guardar_video_anotado: bool | None = None,
        ruta_video_salida: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Procesa un video frame a frame y devuelve landmarks + movimiento.
        Si config.yml tiene video.guardar_video_anotado: true, escribe MP4 anotado.
        """
        cfg_video = cargar_config().get("video", {})
        frame_stride = int(
            frame_stride if frame_stride is not None else cfg_video.get("frame_stride", 1)
        )
        if max_frames is None:
            max_frames = cfg_video.get("max_frames")
        if guardar_video_anotado is None:
            guardar_video_anotado = bool(cfg_video.get("guardar_video_anotado", False))

        ruta = Path(ruta_video)
        if not ruta.is_file():
            raise FileNotFoundError(f"Video no encontrado: {ruta}")

        cap = cv2.VideoCapture(str(ruta))
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {ruta}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames_archivo = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        landmarker = self._landmarker_video_modo()
        frames_salida: list[dict[str, Any]] = []
        posiciones_anteriores: dict[int, dict[int, tuple[int, int]]] | None = None
        indice_frame = 0
        frames_en_json = 0

        writer: cv2.VideoWriter | None = None
        ruta_video_out: Path | None = None
        if guardar_video_anotado:
            ruta_video_out = Path(ruta_video_salida) if ruta_video_salida else None
            if ruta_video_out is None:
                raise ValueError("ruta_video_salida es obligatoria si guardar_video_anotado es true")
            codec = str(cfg_video.get("codec", "mp4v"))
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(ruta_video_out), fourcc, fps, (ancho, alto))
            if not writer.isOpened():
                writer.release()
                raise ValueError(f"No se pudo crear el video de salida: {ruta_video_out}")

        while cap.isOpened():
            if max_frames is not None and indice_frame >= max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = int((indice_frame / fps) * 1000) if fps > 0 else indice_frame * 33
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            resultado = landmarker.detect_for_video(mp_imagen, timestamp_ms)

            if guardar_video_anotado and writer is not None:
                if resultado.hand_landmarks:
                    frame = _dibujar_landmarks_en_frame(frame, resultado.hand_landmarks)
                writer.write(frame)

            if indice_frame % frame_stride == 0:
                manos = _manos_desde_resultado(resultado, ancho, alto)
                movimientos = _calcular_movimientos(
                    manos, posiciones_anteriores, fps, frame_stride
                )
                posiciones_anteriores = _posiciones_para_seguimiento(manos)
                frames_salida.append(
                    {
                        "frame": indice_frame,
                        "timestamp_ms": timestamp_ms,
                        "manos_detectadas": len(manos),
                        "manos": manos,
                        "movimientos": movimientos,
                    }
                )
                frames_en_json += 1

            indice_frame += 1

        cap.release()
        if writer is not None:
            writer.release()

        frames_con_mano = sum(1 for f in frames_salida if f["manos_detectadas"] > 0)
        salida: dict[str, Any] = {
            "archivo_video": ruta.name,
            "ancho_video": ancho,
            "alto_video": alto,
            "fps": round(fps, 3),
            "total_frames_archivo": total_frames_archivo,
            "frames_leidos": indice_frame,
            "frames_en_json": frames_en_json,
            "frames_con_mano": frames_con_mano,
            "frame_stride": frame_stride,
            "max_frames": max_frames,
            "guardar_video_anotado": guardar_video_anotado,
            "frames": frames_salida,
        }
        if ruta_video_out is not None:
            salida["video_anotado"] = ruta_video_out.name
            salida["video_anotado_ruta"] = str(ruta_video_out)
        return salida
