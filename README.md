# Multimodal Studio

A local multimodal analysis and processing app with a **Starlette + Uvicorn** backend API and a **Streamlit** frontend supporting **Text**, **Image**, **Audio**, and **Video**.

## Features

- **Text (`/api/text`)**: Word/character/sentence stats, keyword extraction, rule-based sentiment analysis, extractive summary, and transforms (`uppercase`, `lowercase`, `title`, `reverse`, `dedupe_lines`, `strip_extra_spaces`).
- **Image (`/api/image`)**: Dimensions, format/mode, color stats, dominant color swatches, brightness/contrast adjustments, resize, and filters (`grayscale`, `sepia`, `invert`, `mirror`, `flip`, `blur`, `sharpen`, `edges`, `autocontrast`, `contour`).
- **Audio (`/api/audio`)**: Full WAV waveform envelope, FFT frequency spectrum, RMS/silence metrics, and transforms (`normalize`, `reverse`, `trim_silence`, `gain_plus_6db`, `gain_minus_6db`, `speed_1_5x`, `speed_0_75x`). Metadata returned for MP3/OGG/FLAC/M4A.
- **Video (`/api/video`)**: Keyframe extraction for GIF/animated WebP and header parsing (duration, resolution, brand) for MP4/MOV.
- **Combined (`/api/analyze`)**: Send any combination of text, image, audio, and video in a single multipart request.

## Project Structure

- `backend.py` — Starlette + Uvicorn API server
- `app.py` — Streamlit frontend UI
- `requirements.txt` — Python dependencies
- `start_app.ps1` — Windows helper script to start both servers
- `Procfile` / `railway.json` — Backend deployment configuration (Railway)

## Setup

```bash
pip install -r requirements.txt
```

## Running Locally

### Windows (PowerShell helper)

```powershell
.\start_app.ps1
```

### Manual (Cross-platform)

Start the backend (terminal 1):

```bash
uvicorn backend:app --host 127.0.0.1 --port 8000
```

Start the frontend (terminal 2):

```bash
streamlit run app.py --server.port 8502 --server.address 127.0.0.1 --server.headless true
```

Then open:
- Frontend: `http://localhost:8502`
- Backend API overview: `http://localhost:8000`
- Health check: `http://localhost:8000/health`
- OpenAPI spec: `http://localhost:8000/openapi.json`

## Environment Variables

| Variable | Default | Used by |
| --- | --- | --- |
| `BACKEND_URL` | `http://localhost:8000` | `app.py` |
| `FRONTEND_URL` | `http://localhost:8502` | `backend.py` (link shown on `/`) |
| `HOST` | `0.0.0.0` | `backend.py` (`python backend.py`) |
| `PORT` / `BACKEND_PORT` | `8000` | `backend.py`, `Procfile`, `railway.json` |

## Deployment Notes

`Procfile` and `railway.json` deploy the **backend only** (`uvicorn backend:app --host 0.0.0.0 --port ${PORT:-8000}`). To host the frontend separately (e.g., Streamlit Community Cloud), point the `BACKEND_URL` environment variable to your deployed backend URL.
