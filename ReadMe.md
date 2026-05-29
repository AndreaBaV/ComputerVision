# Reconocimiento de gestos de mano (MediaPipe + FastAPI)

API en Python para detectar **21 articulaciones por mano** en imágenes y videos, calcular **movimiento entre frames** y generar un **video anotado** con landmarks dibujados. Basado en los notebooks `Baseline/HandUpdate.ipynb` y `Baseline/VideoHandGestureRecognitionMediaPipe.ipynb`, usando MediaPipe **Tasks** (`HandLandmarker`).

**Autora:** Andrea Bahena — Mayo 2026

---

## Características

- Detección de hasta 2 manos por frame (MediaPipe 0.10.31).
- **Imagen:** landmarks en JSON.
- **Video:** landmarks + desplazamiento/velocidad por articulación + MP4 anotado.
- Parámetros centralizados en `config.yml` (sin editar código).
- Documentación interactiva con Swagger (`/docs`).

---

## Estructura del proyecto

```
imageRecognition/
├── app/
│   ├── main.py          # Endpoints FastAPI
│   ├── detector.py      # MediaPipe Tasks (imagen y video)
│   └── config.py        # Lectura de config.yml
├── Baseline/            # Notebooks y video de referencia
├── config.yml           # Parámetros de detección y salida
├── environment.yml      # Ambiente Conda
├── models/
│   └── hand_landmarker.task   # (descargar, no incluido en git)
├── output/              # JSON y videos generados
└── ReadMe.md
```

---

## Requisitos

- Windows 10/11 (o Linux).
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) o Anaconda.
- Python 3.11 (definido en `environment.yml`).

No subas al repositorio el instalador `Miniconda3*.exe` ni el archivo `.task` del modelo (ver `.gitignore`).

---

## Instalación

### 1. Clonar o abrir el proyecto

```powershell
cd C:\Users\andyb\8vo\imageRecognition
```

### 2. Crear y activar el ambiente Conda

```powershell
conda env create -f environment.yml
conda activate imageRecognition
```

Si el entorno ya existe:

```powershell
conda env update -f environment.yml --prune
conda activate imageRecognition
```

### 3. Descargar el modelo MediaPipe

```powershell
New-Item -ItemType Directory -Force -Path models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

### 4. Configurar `config.yml`

Ejemplo para generar video anotado y JSON:

```yaml
video:
  guardar_video_anotado: true
  guardar_json: true
  frame_stride: 1
  max_frames: null   # null = procesar todo el video
```

| Parámetro | Descripción |
|-----------|-------------|
| `modelo.ruta` | Ruta al archivo `.task` |
| `deteccion.num_manos` | Máximo de manos (1–2) |
| `deteccion.confianza_minima` | Umbral de detección |
| `video.guardar_video_anotado` | Genera MP4 con articulaciones dibujadas |
| `video.guardar_json` | Guarda JSON en `output/` |
| `video.frame_stride` | 1 = cada frame en JSON; 2 = uno sí, uno no |
| `video.max_frames` | Límite de frames (`null` = sin límite) |
| `salida.directorio` | Carpeta de salida (default: `output`) |

---

## Ejecutar la API

```powershell
conda activate imageRecognition
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Documentación: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/health` | Estado del servicio y valor de `guardar_video_anotado` |
| POST | `/detect` | Sube una imagen (JPG/PNG) → JSON con articulaciones |
| POST | `/detect/video` | Sube un video (MP4) → JSON + video anotado (si está en config) |
| GET | `/output/{filename}` | Descarga JSON o MP4 de `output/` |
| GET | `/output/video/{filename}` | Sirve el video anotado |

Los query params de `/detect/video` (`guardar_video`, `save_json`, `frame_stride`, `max_frames`) son opcionales; si no se envían, se usan los valores de `config.yml`.

---

## Uso

### Navegador (recomendado)

1. Abre **http://127.0.0.1:8000/docs**
2. **POST /detect/video** → *Try it out* → selecciona `Baseline\SALUDO_COMPLET0_FRONTAL.mp4` → **Execute**
3. En la respuesta, copia `ver_video_url` y ábrela en el navegador, por ejemplo:

   `http://127.0.0.1:8000/output/video/SALUDO_COMPLET0_FRONTAL_anotado_20260529T173605Z.mp4`

También puedes abrir el archivo directamente en la carpeta `output\`.

### PowerShell — subir video

En PowerShell, `curl` es alias de `Invoke-WebRequest`. Usa **`curl.exe`**:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/detect/video" -F "file=@C:\Users\andyb\8vo\imageRecognition\Baseline\SALUDO_COMPLET0_FRONTAL.mp4"
```

Alternativa nativa:

```powershell
$uri = "http://127.0.0.1:8000/detect/video"
$form = @{ file = Get-Item "Baseline\SALUDO_COMPLET0_FRONTAL.mp4" }
Invoke-RestMethod -Uri $uri -Method Post -Form $form
```

### Imagen

```powershell
curl.exe -X POST "http://127.0.0.1:8000/detect" -F "file=@C:\ruta\a\Hand.png"
```

---

## Formato del JSON (video)

Fragmento por frame:

```json
{
  "archivo_video": "SALUDO_COMPLET0_FRONTAL.mp4",
  "fps": 20.0,
  "frames_leidos": 120,
  "video_anotado": "SALUDO_COMPLET0_FRONTAL_anotado_20260529T173605Z.mp4",
  "ver_video_url": "/output/video/SALUDO_COMPLET0_FRONTAL_anotado_20260529T173605Z.mp4",
  "frames": [
    {
      "frame": 1,
      "timestamp_ms": 50,
      "manos_detectadas": 1,
      "manos": [
        {
          "indice_mano": 0,
          "lateralidad": "Right",
          "articulaciones": [
            {
              "id": 0,
              "nombre": "MUÑECA",
              "x": 0.51,
              "y": 0.63,
              "z": -0.04,
              "pixel_x": 326,
              "pixel_y": 302
            }
          ]
        }
      ],
      "movimientos": [
        {
          "indice_mano": 0,
          "desplazamiento_muneca_px": 8.5,
          "articulaciones": [
            {
              "nombre": "MUÑECA",
              "dx_px": 2,
              "dy_px": -1,
              "distancia_px": 2.24,
              "velocidad_px_por_seg": 44.8
            }
          ]
        }
      ]
    }
  ]
}
```

- `x`, `y`: coordenadas normalizadas (0–1).
- `pixel_x`, `pixel_y`: posición en la imagen.
- `movimientos`: vacío en el primer frame con mano; en los siguientes, desplazamiento respecto al frame anterior.

---

## Archivos de configuración

| Archivo | Uso |
|---------|-----|
| `environment.yml` | Dependencias Conda/pip (`mediapipe`, `fastapi`, `opencv`, `pyyaml`, etc.) |
| `config.yml` | Comportamiento de la API (video, detección, carpetas) |

Variable de entorno opcional:

- `CONFIG_YML` — ruta alternativa al archivo de configuración.
- `HAND_MODEL_PATH` — ruta alternativa al modelo `.task`.

---

## Relación con los notebooks

| Notebook | Rol |
|----------|-----|
| `Baseline/HandUpdate.ipynb` | API Tasks + modelo `.task` + dibujo de landmarks |
| `Baseline/VideoHandGestureRecognitionMediaPipe.ipynb` | Procesamiento frame a frame en video (API legacy; este proyecto usa Tasks) |

Migración MediaPipe: [issue #6204](https://github.com/google-ai-edge/mediapipe/issues/6204)

---

## Contenedor Docker (VM-2 Miniconda) — opcional

Para despliegue con Miniconda en Docker:

1. `Dockerfile` basado en `continuumio/miniconda3`.
2. `COPY environment.yml` → `conda env create -f environment.yml`.
3. Copiar `app/`, `config.yml`, descargar `hand_landmarker.task` en build.
4. `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]`.

---

## Solución de problemas

| Problema | Solución |
|----------|----------|
| `conda` no reconocido | Instalar Miniconda, `conda init powershell`, nueva terminal, o ruta completa a `conda.exe` |
| Modelo no encontrado | Descargar `models/hand_landmarker.task` |
| `curl -X` falla en PowerShell | Usar `curl.exe` o `Invoke-RestMethod` |
| Video no se reproduce en navegador | Abrir el MP4 desde `output\` o probar otro reproductor; codec en config: `mp4v` |
| API lenta en videos largos | En `config.yml`: `max_frames: 200` o `frame_stride: 2` |
| `No module named 'yaml'` | `pip install pyyaml` o recrear el env con `environment.yml` |

---

## Licencia y datos

Los modelos de MediaPipe están sujetos a las licencias de Google. Los videos e imágenes en `Baseline/` son material de práctica del curso.
