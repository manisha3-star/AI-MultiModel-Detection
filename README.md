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
- Backend API: `https://ai-multimodel-detection.onrender.com`
- Health Check: `https://ai-multimodel-detection.onrender.com/health`
- OpenAPI Spec: `https://ai-multimodel-detection.onrender.com/openapi.json`

## Environment Variables

| Variable | Default | Used by |
| --- | --- | --- |
| `BACKEND_URL` | `https://ai-multimodel-detection.onrender.com` | `app.py` |
| `FRONTEND_URL` | `http://localhost:8502` | `backend.py` (link shown on `/`) |
| `HOST` | `0.0.0.0` | `backend.py` (`python backend.py`) |
| `PORT` / `BACKEND_PORT` | `8000` | `backend.py`, `Procfile`, `railway.json` |

## Deployment

### 1. Backend on Render (Free Tier)

This repo includes `render.yaml` and a lightweight `requirements-backend.txt` for Render.

1. Go to [https://dashboard.render.com](https://dashboard.render.com) → **New +** → **Web Service** (or **Blueprint** to auto-import `render.yaml`).
2. Connect the GitHub repo `manisha3-star/AI-MultiModel-Detection`.
3. Use these settings if creating a **Web Service** manually:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements-backend.txt`
   - **Start Command:** `uvicorn backend:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** Free
   - **Health Check Path:** `/health`
4. Copy the live backend URL (e.g., `https://multimodal-studio-backend.onrender.com`).

> Note: Render free-tier services sleep after ~15 minutes of inactivity, so the first request after idle may take ~30–50 seconds to wake up.

### 2. Frontend on Streamlit Community Cloud

1. Go to [https://share.streamlit.io](https://share.streamlit.io) → **Create app**.
2. Select repository `manisha3-star/AI-MultiModel-Detection`, branch `main`, main file path `app.py`.
3. Open **Advanced settings → Secrets** and add:
   ```toml
   BACKEND_URL = "https://ai-multimodel-detection.onrender.com"
   ```
4. Click **Deploy!**
5. *(Optional)* In Render → **Environment**, set `FRONTEND_URL` to your live `https://<app>.streamlit.app` URL so the backend homepage links back to the frontend.

### Alternative: Railway (Backend)

`Procfile` and `railway.json` are also included if you prefer deploying the backend on Railway (`uvicorn backend:app --host 0.0.0.0 --port ${PORT:-8000}`).
