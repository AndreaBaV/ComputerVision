"""Carga de config.yml en la raíz del proyecto."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_CONFIG: dict[str, Any] | None = None
_ROOT = Path(__file__).resolve().parent.parent


def ruta_config() -> Path:
    return Path(os.getenv("CONFIG_YML", _ROOT / "config.yml"))


def cargar_config(recargar: bool = False) -> dict[str, Any]:
    global _CONFIG
    if _CONFIG is not None and not recargar:
        return _CONFIG

    path = ruta_config()
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró config.yml en {path}")

    with path.open(encoding="utf-8") as f:
        _CONFIG = yaml.safe_load(f) or {}
    return _CONFIG


def cfg_seccion(*claves: str, default: Any = None) -> Any:
    nodo: Any = cargar_config()
    for k in claves:
        if not isinstance(nodo, dict):
            return default
        nodo = nodo.get(k, default)
    return nodo
