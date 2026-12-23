"""
Multimodal Frontend App (Streamlit)
Connects to the Multimodal Backend API for Text, Image, Audio, and Video.
"""

from __future__ import annotations

import base64
import io
import os
import wave
import zipfile

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

def _get_config(key: str, default: str = "") -> str:
    env_url = os.environ.get(key)
    if env_url:
        return env_url.strip()
    try:
        secret_url = st.secrets.get(key)
        if secret_url:
            return str(secret_url).strip()
    except Exception:
        pass
    return default


DEFAULT_BACKEND = _get_config("BACKEND_URL", "https://ai-multimodel-detection.onrender.com")
FRONTEND_URL = _get_config("FRONTEND_URL")

st.set_page_config(
    page_title="Multimodal Studio — Text, Image, Audio & Video",
    page_icon="🎛️",
    layout="wide",
)


def make_sample_wav(freq_hz: float = 440.0, duration_s: float = 2.0, sample_rate: int = 22050) -> bytes:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    signal = 0.55 * np.sin(2 * np.pi * freq_hz * t) + 0.25 * np.sin(2 * np.pi * freq_hz * 1.5 * t)
    fade = np.minimum(np.linspace(0, 1, len(t)) * 10, 1.0) * np.minimum(np.linspace(1, 0, len(t)) * 10, 1.0)
    pcm = (np.clip(signal * fade, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def make_sample_gif() -> bytes:
    frames = []
    for i in range(8):
        arr = np.zeros((160, 240, 3), dtype=np.uint8)
        arr[:, :, 0] = int(30 + i * 28)
        arr[:, :, 1] = 80
        arr[:, :, 2] = int(220 - i * 20)
        x = int(20 + i * 24)
        arr[55:105, x : x + 36, :] = [255, 230, 90]
        frames.append(Image.fromarray(arr, mode="RGB"))
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=150, loop=0)
    return buf.getvalue()


def check_backend(url: str) -> dict | None:
    try:
        resp = requests.get(f"{url.rstrip('/')}/health", timeout=15)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


# Sidebar
with st.sidebar:
    st.title("🎛️ Multimodal Studio")
    backend_url = st.text_input("Backend URL", value=DEFAULT_BACKEND).rstrip("/")
    health = check_backend(backend_url)
    if health:
        st.success(f"Backend connected ({health.get('uptime_seconds', 0)}s uptime)")
        st.caption(f"API overview: {backend_url}")
        st.caption(f"Modalities: {', '.join(health.get('modalities', []))}")
    else:
        st.error(
            "Backend not reachable yet. If hosted on Render's free tier, wait ~30–50s for wake-up and refresh. "
            "For local use, start `backend.py` first."
        )

    st.divider()
    st.markdown("**Quick Links**")
    if FRONTEND_URL:
        st.markdown(f"- Frontend: [{FRONTEND_URL}]({FRONTEND_URL})")
    st.markdown(f"- Backend API: [{backend_url}]({backend_url})")
    st.markdown(f"- Health Check: [{backend_url}/health]({backend_url}/health)")
    st.markdown(f"- OpenAPI Spec: [{backend_url}/openapi.json]({backend_url}/openapi.json)")

    st.divider()
    st.markdown("**Download Project Files**")
    _project_dir = os.path.dirname(os.path.abspath(__file__))
    _project_files = [
        ("backend.py", "text/x-python"),
        ("app.py", "text/x-python"),
        ("requirements.txt", "text/plain"),
        ("requirements-backend.txt", "text/plain"),
        ("render.yaml", "text/yaml"),
        ("start_app.ps1", "text/plain"),
        ("Procfile", "text/plain"),
        ("railway.json", "application/json"),
    ]
    _zip_buf = io.BytesIO()
    with zipfile.ZipFile(_zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as _zf:
        for _fname, _ in _project_files:
            _fpath = os.path.join(_project_dir, _fname)
            if os.path.isfile(_fpath):
                _zf.write(_fpath, arcname=f"multimodal_studio/{_fname}")
    st.download_button(
        "Download Complete ZIP",
        data=_zip_buf.getvalue(),
        file_name="multimodal_studio_project.zip",
        mime="application/zip",
        width="stretch",
        key="dl_project_zip",
    )
    for _fname, _mime in _project_files:
        _fpath = os.path.join(_project_dir, _fname)
        if os.path.isfile(_fpath):
            with open(_fpath, "rb") as _fh:
                st.download_button(
                    f"Download {_fname}",
                    data=_fh.read(),
                    file_name=_fname,
                    mime=_mime,
                    width="stretch",
                    key=f"dl_{_fname}",
                )


st.title("Multimodal Studio")
st.caption("Run text, image, audio, and video processing end-to-end through the configured backend API.")

tab_text, tab_image, tab_audio, tab_video, tab_all = st.tabs(
    ["📝 Text", "🖼️ Image", "🔊 Audio", "🎬 Video", "🔗 All-in-One"]
)

# ---------------------------------------------------------------------------
# TEXT TAB
# ---------------------------------------------------------------------------
with tab_text:
    st.subheader("Text Analysis & Transform")
    default_text = (
        "Multimodal AI combines text, image, audio, and video into one unified workflow. "
        "This local backend makes it fast, clean, and easy to test every modality without external keys!"
    )
    text_input = st.text_area("Enter text", value=default_text, height=150)
    c1, c2 = st.columns([2, 1])
    with c1:
        text_transform = st.selectbox(
            "Transform",
            ["none", "uppercase", "lowercase", "title", "reverse", "dedupe_lines", "strip_extra_spaces"],
        )
    with c2:
        max_kw = st.slider("Top keywords", 3, 20, 8)

    if st.button("Analyze Text", type="primary", key="btn_text"):
        try:
            resp = requests.post(
                f"{backend_url}/api/text",
                json={"text": text_input, "transform": text_transform, "max_keywords": max_kw},
                timeout=60,
            )
            data = resp.json()
            if resp.status_code != 200:
                st.error(data.get("error", "Request failed."))
            else:
                stats = data["stats"]
                sent = data["sentiment"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Words", stats["words"])
                m2.metric("Characters", stats["characters"])
                m3.metric("Sentences", stats["sentences"])
                m4.metric("Sentiment", f"{sent['label']} ({sent['score']})")

                st.markdown("**Extractive Summary**")
                st.info(data["summary"] or "—")

                if data["top_keywords"]:
                    st.markdown("**Top Keywords**")
                    kw_df = pd.DataFrame(data["top_keywords"])
                    st.bar_chart(kw_df.set_index("word"))

                if text_transform != "none":
                    st.markdown("**Transformed Text**")
                    st.code(data["transformed_text"])
        except Exception as exc:
            st.error(f"Could not reach backend: {exc}")

# ---------------------------------------------------------------------------
# IMAGE TAB
# ---------------------------------------------------------------------------
with tab_image:
    st.subheader("Image Analysis & Processing")
    img_upload = st.file_uploader(
        "Upload an image (PNG, JPG, WebP, BMP, GIF)",
        type=["png", "jpg", "jpeg", "webp", "bmp", "gif"],
        key="img_uploader",
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        img_transform = st.selectbox(
            "Filter / Transform",
            [
                "original", "grayscale", "sepia", "invert", "mirror",
                "flip", "blur", "sharpen", "edges", "autocontrast", "contour",
            ],
        )
    with c2:
        brightness = st.slider("Brightness", 0.2, 2.5, 1.0, 0.1)
    with c3:
        contrast = st.slider("Contrast", 0.2, 2.5, 1.0, 0.1)
    with c4:
        max_width = st.number_input("Max width (0 = keep)", min_value=0, max_value=4096, value=0, step=100)

    if img_upload is not None:
        raw_img_bytes = img_upload.getvalue()
        if st.button("Process Image", type="primary", key="btn_image"):
            try:
                resp = requests.post(
                    f"{backend_url}/api/image",
                    files={"file": (img_upload.name, raw_img_bytes, img_upload.type or "application/octet-stream")},
                    data={
                        "transform": img_transform,
                        "brightness": str(brightness),
                        "contrast": str(contrast),
                        "max_width": str(int(max_width)),
                    },
                    timeout=60,
                )
                data = resp.json()
                if resp.status_code != 200:
                    st.error(data.get("error", "Request failed."))
                else:
                    dims = data["dimensions"]
                    colors = data["color_stats"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Dimensions", f"{dims['width']} × {dims['height']}")
                    m2.metric("Format", f"{data['format']} ({data['mode']})")
                    m3.metric("Brightness", colors["mean_brightness"])
                    m4.metric("File Size", data["file_size_human"])

                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Original**")
                        st.image(raw_img_bytes, width="stretch")
                    with right:
                        st.markdown(f"**Processed ({data['transform']})**")
                        proc_bytes = base64.b64decode(data["processed_image_base64"])
                        st.image(proc_bytes, width="stretch")
                        st.download_button(
                            "Download Processed PNG",
                            data=proc_bytes,
                            file_name=f"processed_{img_upload.name}.png",
                            mime="image/png",
                        )

                    if data.get("dominant_colors"):
                        st.markdown("**Dominant Colors**")
                        swatch_cols = st.columns(len(data["dominant_colors"]))
                        for col, cinfo in zip(swatch_cols, data["dominant_colors"]):
                            col.markdown(
                                f"<div style='background:{cinfo['hex']};height:42px;border-radius:8px;border:1px solid #444'></div>"
                                f"<div style='font-size:0.8rem;text-align:center;margin-top:4px'>"
                                f"<code>{cinfo['hex']}</code><br>{cinfo['percent']}%</div>",
                                unsafe_allow_html=True,
                            )
            except Exception as exc:
                st.error(f"Could not reach backend: {exc}")
    else:
        st.info("Upload an image above to analyze dimensions, dominant colors, and apply transforms.")

# ---------------------------------------------------------------------------
# AUDIO TAB
# ---------------------------------------------------------------------------
with tab_audio:
    st.subheader("Audio Analysis & Processing")
    st.caption("Full waveform, FFT spectrum, and audio transforms run natively for WAV files. MP3/OGG/M4A/FLAC return container metadata.")

    col_u, col_s = st.columns([3, 1])
    with col_u:
        audio_upload = st.file_uploader(
            "Upload an audio file (WAV, MP3, OGG, FLAC, M4A)",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
            key="audio_uploader",
        )
    with col_s:
        st.write("")
        use_sample_wav = st.checkbox("Use sample WAV (440 Hz)", value=(audio_upload is None))

    audio_transform = st.selectbox(
        "Audio Transform (WAV only)",
        ["none", "normalize", "reverse", "trim_silence", "gain_plus_6db", "gain_minus_6db", "speed_1_5x", "speed_0_75x"],
    )

    audio_bytes: bytes | None = None
    audio_name = "sample_tone.wav"
    audio_mime = "audio/wav"
    if audio_upload is not None:
        audio_bytes = audio_upload.getvalue()
        audio_name = audio_upload.name
        audio_mime = audio_upload.type or "application/octet-stream"
    elif use_sample_wav:
        audio_bytes = make_sample_wav()

    if audio_bytes is not None:
        st.audio(audio_bytes, format=audio_mime)
        if st.button("Analyze Audio", type="primary", key="btn_audio"):
            try:
                resp = requests.post(
                    f"{backend_url}/api/audio",
                    files={"file": (audio_name, audio_bytes, audio_mime)},
                    data={"transform": audio_transform},
                    timeout=60,
                )
                data = resp.json()
                if resp.status_code != 200:
                    st.error(data.get("error", "Request failed."))
                elif not data.get("decoded"):
                    st.warning(data.get("note", "Container decoded as metadata only."))
                    st.json(data)
                else:
                    props = data["audio_properties"]
                    sig = data["signal_stats"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Duration", f"{props['duration_seconds']} s")
                    m2.metric("Sample Rate", f"{props['sample_rate_hz']} Hz")
                    m3.metric("RMS Level", f"{sig['rms_dbfs']} dBFS")
                    m4.metric("Silence", f"{sig['silence_percent']}%")

                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Waveform Envelope**")
                        st.line_chart(pd.DataFrame({"amplitude": data["waveform_preview"]}))
                    with right:
                        st.markdown("**Frequency Spectrum (0–4 kHz)**")
                        if data["spectrum_preview"]:
                            sp_df = pd.DataFrame(data["spectrum_preview"]).set_index("hz")
                            st.area_chart(sp_df)

                    if data.get("top_frequencies"):
                        st.markdown("**Dominant Frequencies**")
                        st.dataframe(pd.DataFrame(data["top_frequencies"]), width="stretch")

                    if data.get("processed_audio_base64"):
                        st.markdown(f"**Processed Audio ({data['transform']})**")
                        proc_audio = base64.b64decode(data["processed_audio_base64"])
                        st.audio(proc_audio, format="audio/wav")
                        st.download_button(
                            "Download Processed WAV",
                            data=proc_audio,
                            file_name=f"processed_{audio_name}.wav",
                            mime="audio/wav",
                        )
            except Exception as exc:
                st.error(f"Could not reach backend: {exc}")

# ---------------------------------------------------------------------------
# VIDEO TAB
# ---------------------------------------------------------------------------
with tab_video:
    st.subheader("Video Analysis & Keyframe Preview")
    st.caption("Extracts keyframes natively for GIF/animated WebP and parses MP4/MOV headers (duration, brand, resolution).")

    col_u, col_s = st.columns([3, 1])
    with col_u:
        video_upload = st.file_uploader(
            "Upload a video or animated clip (MP4, MOV, WebM, AVI, MKV, GIF, WebP)",
            type=["mp4", "mov", "webm", "avi", "mkv", "gif", "webp"],
            key="video_uploader",
        )
    with col_s:
        st.write("")
        use_sample_gif = st.checkbox("Use sample animated GIF", value=(video_upload is None))

    max_kf = st.slider("Keyframes to extract (GIF/WebP)", 2, 8, 4)

    video_bytes: bytes | None = None
    video_name = "sample_clip.gif"
    video_mime = "image/gif"
    if video_upload is not None:
        video_bytes = video_upload.getvalue()
        video_name = video_upload.name
        video_mime = video_upload.type or "application/octet-stream"
    elif use_sample_gif:
        video_bytes = make_sample_gif()

    if video_bytes is not None:
        if video_name.lower().endswith((".gif", ".webp")):
            st.image(video_bytes)
        else:
            st.video(video_bytes)

        if st.button("Analyze Video", type="primary", key="btn_video"):
            try:
                resp = requests.post(
                    f"{backend_url}/api/video",
                    files={"file": (video_name, video_bytes, video_mime)},
                    data={"max_keyframes": str(max_kf)},
                    timeout=60,
                )
                data = resp.json()
                if resp.status_code != 200:
                    st.error(data.get("error", "Request failed."))
                else:
                    props = data.get("properties", {})
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Container", data.get("container", "—"))
                    m2.metric("File Size", data.get("file_size_human", "—"))
                    m3.metric("Duration", f"{props.get('duration_seconds', '—')} s")
                    dims = f"{props['width']} × {props['height']}" if props.get("width") and props.get("height") else "—"
                    m4.metric("Resolution", dims)

                    if data.get("note"):
                        st.info(data["note"])

                    if data.get("keyframes"):
                        st.markdown("**Extracted Keyframes**")
                        kf_cols = st.columns(len(data["keyframes"]))
                        for col, kf in zip(kf_cols, data["keyframes"]):
                            col.image(
                                base64.b64decode(kf["image_base64"]),
                                caption=f"Frame {kf['frame_index']} • {kf['timestamp_seconds']}s • B={kf['mean_brightness']}",
                                width="stretch",
                            )
            except Exception as exc:
                st.error(f"Could not reach backend: {exc}")

# ---------------------------------------------------------------------------
# ALL-IN-ONE TAB
# ---------------------------------------------------------------------------
with tab_all:
    st.subheader("Combined Multimodal Request (`POST /api/analyze`)")
    st.caption("Send any combination of text, image, audio, and video in one single request.")

    c_text = st.text_area("Text input (optional)", value="Testing all four modalities together.", key="combo_text")
    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        c_img = st.file_uploader("Image (optional)", type=["png", "jpg", "jpeg", "webp", "bmp"], key="combo_img")
    with cc2:
        c_aud = st.file_uploader("Audio (optional)", type=["wav", "mp3", "ogg", "flac", "m4a"], key="combo_aud")
    with cc3:
        c_vid = st.file_uploader("Video (optional)", type=["mp4", "mov", "webm", "avi", "mkv", "gif", "webp"], key="combo_vid")

    if st.button("Run Combined Analysis", type="primary", key="btn_combo"):
        form_data = {}
        files = {}
        if c_text.strip():
            form_data["text"] = c_text.strip()
        if c_img is not None:
            files["image"] = (c_img.name, c_img.getvalue(), c_img.type or "application/octet-stream")
        if c_aud is not None:
            files["audio"] = (c_aud.name, c_aud.getvalue(), c_aud.type or "application/octet-stream")
        if c_vid is not None:
            files["video"] = (c_vid.name, c_vid.getvalue(), c_vid.type or "application/octet-stream")

        try:
            resp = requests.post(
                f"{backend_url}/api/analyze",
                data=form_data,
                files=files if files else None,
                timeout=90,
            )
            payload = resp.json()
            if resp.status_code != 200:
                st.error(payload.get("error", "Request failed."))
            else:
                st.success(f"Processed {payload['count']} modality/modalities: {', '.join(payload['modalities_processed'])}")
                # Hide large base64 blobs from JSON preview for readability
                compact = {}
                for k, v in payload.get("results", {}).items():
                    cleaned = {ik: iv for ik, iv in v.items() if "base64" not in ik and ik not in ("waveform_preview", "envelope_preview", "spectrum_preview", "keyframes")}
                    if "keyframes" in v:
                        cleaned["keyframes_count"] = len(v["keyframes"])
                    compact[k] = cleaned
                st.json(compact)
        except Exception as exc:
            st.error(f"Could not reach backend: {exc}")
