"""
Multimodal Backend Server (Starlette + Uvicorn)
Supports Text, Image, Audio, and Video analysis and processing locally.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import mimetypes
import os
import re
import struct
import time
import wave
import zipfile
from collections import Counter
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ExifTags
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

# Optional media helpers
try:
    import imageio.v3 as iio
    HAS_IMAGEIO = True
except Exception:
    HAS_IMAGEIO = False

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

try:
    import imageio_ffmpeg  # type: ignore
    HAS_FFMPEG = True
except Exception:
    HAS_FFMPEG = False


START_TIME = time.time()

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "of", "at",
    "by", "for", "to", "in", "on", "from", "up", "about", "into", "over",
    "after", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "can",
    "could", "may", "might", "must", "this", "that", "these", "those", "it",
    "its", "as", "not", "no", "so", "than", "too", "very", "just", "also",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she",
    "her", "they", "them", "their", "what", "which", "who", "when", "where",
    "how", "all", "any", "both", "each", "more", "most", "other", "some",
    "such", "only", "own", "same", "then", "there", "here", "out",
}

POSITIVE_WORDS = {
    "good", "great", "awesome", "excellent", "happy", "love", "like", "best",
    "amazing", "wonderful", "fantastic", "nice", "positive", "success", "win",
    "fast", "clean", "easy", "helpful", "bright", "smooth", "smart", "strong",
    "beautiful", "perfect", "cool", "enjoy", "benefit", "improve", "improved",
    "working", "works", "ready", "clear", "accurate", "reliable",
}

NEGATIVE_WORDS = {
    "bad", "worst", "awful", "terrible", "sad", "hate", "dislike", "poor",
    "horrible", "broken", "fail", "failed", "error", "issue", "problem", "bug",
    "slow", "hard", "difficult", "dark", "weak", "ugly", "wrong", "missing",
    "crash", "crashed", "stuck", "confused", "negative", "loss", "delay",
    "complicated", "noise", "noisy", "corrupt",
}

IMAGE_TRANSFORMS = [
    "original",
    "grayscale",
    "sepia",
    "invert",
    "mirror",
    "flip",
    "blur",
    "sharpen",
    "edges",
    "autocontrast",
    "contour",
]

AUDIO_TRANSFORMS = [
    "none",
    "normalize",
    "reverse",
    "trim_silence",
    "gain_plus_6db",
    "gain_minus_6db",
    "speed_1_5x",
    "speed_0_75x",
]


def _human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _sha256_short(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_to_rgb_thumbnail(img: Image.Image, max_size: int = 480) -> Image.Image:
    out = img.convert("RGB")
    out.thumbnail((max_size, max_size))
    return out


# ---------------------------------------------------------------------------
# Text analysis
# ---------------------------------------------------------------------------

def analyze_text(text: str, transform: str = "none", max_keywords: int = 10) -> dict[str, Any]:
    cleaned = text.strip()
    words = re.findall(r"[A-Za-z0-9']+", cleaned)
    lower_words = [w.lower().strip("'") for w in words if w.strip("'")]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if s.strip()]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]

    filtered = [w for w in lower_words if w not in STOPWORDS and len(w) > 1]
    counts = Counter(filtered)
    top_keywords = [
        {"word": word, "count": count}
        for word, count in counts.most_common(max(1, min(max_keywords, 30)))
    ]

    pos_hits = [w for w in lower_words if w in POSITIVE_WORDS]
    neg_hits = [w for w in lower_words if w in NEGATIVE_WORDS]
    sentiment_raw = len(pos_hits) - len(neg_hits)
    denom = max(1, len(pos_hits) + len(neg_hits))
    sentiment_score = round(sentiment_raw / denom, 3) if (pos_hits or neg_hits) else 0.0
    if sentiment_raw > 0:
        sentiment_label = "Positive"
    elif sentiment_raw < 0:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    # Extractive summary: pick up to 2 highest-scoring sentences using keyword frequency
    summary = ""
    if sentences:
        if len(sentences) <= 2:
            summary = " ".join(sentences)
        else:
            scored = []
            for idx, sent in enumerate(sentences):
                s_words = [
                    w.lower().strip("'")
                    for w in re.findall(r"[A-Za-z0-9']+", sent)
                    if w.lower().strip("'") not in STOPWORDS
                ]
                score = sum(counts.get(w, 0) for w in s_words) / max(1, math.sqrt(len(s_words)))
                scored.append((score, idx, sent))
            top_sents = sorted(sorted(scored, reverse=True)[:2], key=lambda item: item[1])
            summary = " ".join(s for _, _, s in top_sents)

    # Apply requested transform
    transformed_text = cleaned
    if transform == "uppercase":
        transformed_text = text.upper()
    elif transform == "lowercase":
        transformed_text = text.lower()
    elif transform == "title":
        transformed_text = text.title()
    elif transform == "reverse":
        transformed_text = text[::-1]
    elif transform == "dedupe_lines":
        seen: set[str] = set()
        unique_lines = []
        for line in text.splitlines():
            key = line.strip()
            if key not in seen:
                seen.add(key)
                unique_lines.append(line)
        transformed_text = "\n".join(unique_lines)
    elif transform == "strip_extra_spaces":
        transformed_text = re.sub(r"[ \t]+", " ", text).strip()

    reading_time_sec = round((len(words) / 200.0) * 60.0, 1) if words else 0.0

    return {
        "modality": "text",
        "stats": {
            "characters": len(text),
            "characters_no_spaces": len(re.sub(r"\s+", "", text)),
            "words": len(words),
            "unique_words": len(set(lower_words)),
            "sentences": len(sentences),
            "paragraphs": len(paragraphs),
            "avg_word_length": round(sum(len(w) for w in lower_words) / len(lower_words), 2) if lower_words else 0.0,
            "reading_time_seconds": reading_time_sec,
        },
        "sentiment": {
            "label": sentiment_label,
            "score": sentiment_score,
            "positive_matches": sorted(set(pos_hits)),
            "negative_matches": sorted(set(neg_hits)),
        },
        "top_keywords": top_keywords,
        "summary": summary,
        "transform": transform,
        "transformed_text": transformed_text,
    }


# ---------------------------------------------------------------------------
# Image analysis
# ---------------------------------------------------------------------------

def _apply_image_transform(img: Image.Image, transform: str) -> Image.Image:
    rgb = img.convert("RGB")
    if transform == "grayscale":
        return ImageOps.grayscale(rgb).convert("RGB")
    if transform == "sepia":
        arr = np.asarray(rgb, dtype=np.float32)
        sepia_matrix = np.array(
            [
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131],
            ],
            dtype=np.float32,
        )
        out = np.clip(arr @ sepia_matrix.T, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")
    if transform == "invert":
        return ImageOps.invert(rgb)
    if transform == "mirror":
        return ImageOps.mirror(rgb)
    if transform == "flip":
        return ImageOps.flip(rgb)
    if transform == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=3))
    if transform == "sharpen":
        return ImageEnhance.Sharpness(rgb).enhance(2.5)
    if transform == "edges":
        return rgb.filter(ImageFilter.FIND_EDGES)
    if transform == "autocontrast":
        return ImageOps.autocontrast(rgb)
    if transform == "contour":
        return rgb.filter(ImageFilter.CONTOUR)
    return rgb


def analyze_image(
    data: bytes,
    filename: str,
    transform: str = "original",
    max_width: int = 0,
    brightness: float = 1.0,
    contrast: float = 1.0,
) -> dict[str, Any]:
    with Image.open(io.BytesIO(data)) as raw_img:
        img_format = raw_img.format or "UNKNOWN"
        img_mode = raw_img.mode
        n_frames = getattr(raw_img, "n_frames", 1)
        is_animated = bool(getattr(raw_img, "is_animated", False))

        # Extract basic EXIF safely
        exif_info: dict[str, str] = {}
        try:
            exif = raw_img.getexif()
            if exif:
                for tag_id, value in list(exif.items())[:20]:
                    tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                    val_str = str(value)
                    if len(val_str) <= 120:
                        exif_info[tag] = val_str
        except Exception:
            pass

        rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
        width, height = rgb.size
        arr = np.asarray(rgb, dtype=np.float32)

        channel_means = arr.mean(axis=(0, 1))
        channel_stds = arr.std(axis=(0, 1))
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        # Dominant colors via Pillow adaptive palette
        small = rgb.copy()
        small.thumbnail((160, 160))
        quantized = small.quantize(colors=6, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette() or []
        color_counts = quantized.getcolors(maxcolors=256) or []
        total_px = max(1, sum(c for c, _ in color_counts))
        dominant_colors = []
        for count, idx in sorted(color_counts, reverse=True)[:6]:
            r, g, b = palette[idx * 3 : idx * 3 + 3]
            dominant_colors.append(
                {
                    "hex": f"#{r:02x}{g:02x}{b:02x}",
                    "rgb": [int(r), int(g), int(b)],
                    "percent": round((count / total_px) * 100.0, 1),
                }
            )

        # Apply transform + brightness/contrast/resize
        processed = _apply_image_transform(rgb, transform)
        if abs(brightness - 1.0) > 1e-3:
            processed = ImageEnhance.Brightness(processed).enhance(max(0.1, min(3.0, brightness)))
        if abs(contrast - 1.0) > 1e-3:
            processed = ImageEnhance.Contrast(processed).enhance(max(0.1, min(3.0, contrast)))
        if max_width and max_width > 0 and processed.width > max_width:
            ratio = max_width / float(processed.width)
            new_h = max(1, int(round(processed.height * ratio)))
            processed = processed.resize((max_width, new_h), Image.Resampling.LANCZOS)

        # Keep returned preview reasonably sized for fast JSON transport
        preview_img = processed.copy()
        preview_img.thumbnail((1024, 1024))
        processed_b64 = _pil_to_b64_png(preview_img)

        gcd = math.gcd(width, height) or 1
        aspect_ratio = f"{width // gcd}:{height // gcd}"

        return {
            "modality": "image",
            "filename": filename,
            "file_size_bytes": len(data),
            "file_size_human": _human_size(len(data)),
            "sha256_short": _sha256_short(data),
            "format": img_format,
            "mode": img_mode,
            "dimensions": {
                "width": width,
                "height": height,
                "processed_width": processed.width,
                "processed_height": processed.height,
                "aspect_ratio": aspect_ratio,
                "megapixels": round((width * height) / 1_000_000.0, 2),
            },
            "animation": {
                "is_animated": is_animated,
                "frame_count": n_frames,
            },
            "color_stats": {
                "mean_rgb": [round(float(x), 1) for x in channel_means],
                "std_rgb": [round(float(x), 1) for x in channel_stds],
                "mean_brightness": round(float(gray.mean()), 1),
                "contrast_std": round(float(gray.std()), 1),
            },
            "dominant_colors": dominant_colors,
            "exif": exif_info,
            "transform": transform,
            "processed_image_base64": processed_b64,
            "processed_image_mime": "image/png",
        }


# ---------------------------------------------------------------------------
# Audio analysis (full WAV support via stdlib wave + numpy; safe metadata fallback)
# ---------------------------------------------------------------------------

def _detect_audio_container(data: bytes, filename: str) -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "WAV"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "MP3"
    if data[:4] == b"fLaC":
        return "FLAC"
    if data[:4] == b"OggS":
        return "OGG"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "M4A/MP4"
    ext = os.path.splitext(filename)[1].lstrip(".").upper()
    return ext or "UNKNOWN"


def _read_wav_as_float(data: bytes) -> tuple[np.ndarray, int, int, int]:
    """Return (samples float32 shape [n, ch] in [-1, 1], sample_rate, channels, sampwidth)."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        arr = vals.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        usable = (len(arr) // channels) * channels
        arr = arr[:usable].reshape(-1, channels)
    else:
        arr = arr.reshape(-1, 1)

    return arr, sample_rate, channels, sampwidth


def _float_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    channels = pcm16.shape[1] if pcm16.ndim == 2 else 1
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _apply_audio_transform(samples: np.ndarray, sample_rate: int, transform: str) -> tuple[np.ndarray, int]:
    if transform == "normalize":
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 1e-6:
            return samples * (0.95 / peak), sample_rate
        return samples, sample_rate
    if transform == "reverse":
        return samples[::-1].copy(), sample_rate
    if transform == "trim_silence":
        mono = np.mean(np.abs(samples), axis=1)
        idx = np.where(mono > 0.01)[0]
        if idx.size > 0:
            return samples[idx[0] : idx[-1] + 1], sample_rate
        return samples, sample_rate
    if transform == "gain_plus_6db":
        return np.clip(samples * (10 ** (6.0 / 20.0)), -1.0, 1.0), sample_rate
    if transform == "gain_minus_6db":
        return samples * (10 ** (-6.0 / 20.0)), sample_rate
    if transform in ("speed_1_5x", "speed_0_75x"):
        factor = 1.5 if transform == "speed_1_5x" else 0.75
        n_in = samples.shape[0]
        if n_in < 2:
            return samples, sample_rate
        n_out = max(1, int(n_in / factor))
        x_old = np.linspace(0, 1, n_in)
        x_new = np.linspace(0, 1, n_out)
        channels = [np.interp(x_new, x_old, samples[:, c]) for c in range(samples.shape[1])]
        return np.stack(channels, axis=1).astype(np.float32), sample_rate
    return samples, sample_rate


def analyze_audio(data: bytes, filename: str, transform: str = "none") -> dict[str, Any]:
    container = _detect_audio_container(data, filename)
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    base: dict[str, Any] = {
        "modality": "audio",
        "filename": filename,
        "container": container,
        "mime_type": mime_type,
        "file_size_bytes": len(data),
        "file_size_human": _human_size(len(data)),
        "sha256_short": _sha256_short(data),
        "decoded": False,
        "transform": transform,
    }

    if container != "WAV":
        base["note"] = (
            f"Detected {container} file. Full waveform/FFT decoding is built in for WAV files "
            "(no ffmpeg/librosa is installed for compressed audio decoding)."
        )
        return base

    try:
        samples, sample_rate, channels, sampwidth = _read_wav_as_float(data)
    except Exception as exc:
        base["note"] = f"Could not decode WAV stream: {exc}"
        return base

    mono = samples.mean(axis=1)
    n_frames = len(mono)
    duration = n_frames / float(sample_rate) if sample_rate else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if n_frames else 0.0
    peak = float(np.max(np.abs(mono))) if n_frames else 0.0
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-9)), 2)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-9)), 2)
    silence_ratio = float(np.mean(np.abs(mono) < 0.01)) if n_frames else 1.0
    zcr = float(np.mean(np.diff(np.signbit(mono)))) if n_frames > 1 else 0.0

    # Downsampled waveform preview (up to 300 buckets)
    n_bins = min(300, max(1, n_frames))
    bucket_size = max(1, n_frames // n_bins)
    trimmed = mono[: bucket_size * n_bins].reshape(n_bins, bucket_size)
    waveform_preview = [round(float(v), 4) for v in trimmed.mean(axis=1)]
    envelope_preview = [round(float(v), 4) for v in np.max(np.abs(trimmed), axis=1)]

    # FFT dominant frequencies (cap slice at 2^17 samples for speed)
    top_freqs = []
    spectrum_preview = []
    if n_frames >= 16:
        fft_slice = mono[: min(n_frames, 131072)]
        window = np.hanning(len(fft_slice))
        mag = np.abs(np.fft.rfft(fft_slice * window))
        freqs = np.fft.rfftfreq(len(fft_slice), d=1.0 / sample_rate)
        if len(mag) > 1:
            mag[0] = 0.0  # ignore DC
            # Pick top 5 spaced peaks
            order = np.argsort(mag)[::-1]
            chosen: list[float] = []
            max_mag = float(mag[order[0]]) or 1.0
            for idx in order:
                f = float(freqs[idx])
                if f < 20.0:
                    continue
                if all(abs(f - cf) > 15.0 for cf in chosen):
                    chosen.append(f)
                    top_freqs.append(
                        {
                            "hz": round(f, 1),
                            "relative_strength": round(float(mag[idx] / max_mag), 3),
                        }
                    )
                if len(top_freqs) >= 5:
                    break

            # Compact spectrum (0 - 4000 Hz or Nyquist, 80 bins)
            max_freq = min(4000.0, sample_rate / 2.0)
            edges = np.linspace(0.0, max_freq, 81)
            for i in range(80):
                mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
                val = float(np.mean(mag[mask]) / max_mag) if np.any(mask) else 0.0
                spectrum_preview.append(
                    {"hz": round(float((edges[i] + edges[i + 1]) / 2.0), 0), "magnitude": round(val, 4)}
                )

    processed_b64 = None
    processed_duration = duration
    if transform and transform != "none":
        proc_samples, proc_sr = _apply_audio_transform(samples, sample_rate, transform)
        processed_wav = _float_to_wav_bytes(proc_samples, proc_sr)
        processed_b64 = base64.b64encode(processed_wav).decode("ascii")
        processed_duration = round(proc_samples.shape[0] / float(proc_sr), 3)

    base.update(
        {
            "decoded": True,
            "audio_properties": {
                "sample_rate_hz": sample_rate,
                "channels": channels,
                "bit_depth": sampwidth * 8,
                "total_samples": n_frames,
                "duration_seconds": round(duration, 3),
                "processed_duration_seconds": processed_duration,
            },
            "signal_stats": {
                "rms_dbfs": rms_dbfs,
                "peak_dbfs": peak_dbfs,
                "silence_percent": round(silence_ratio * 100.0, 1),
                "zero_crossing_rate": round(zcr, 4),
            },
            "top_frequencies": top_freqs,
            "waveform_preview": waveform_preview,
            "envelope_preview": envelope_preview,
            "spectrum_preview": spectrum_preview,
            "processed_audio_base64": processed_b64,
            "processed_audio_mime": "audio/wav" if processed_b64 else None,
        }
    )
    return base


# ---------------------------------------------------------------------------
# Video analysis (pure-Python MP4 box parser + full GIF/WebP frame extraction)
# ---------------------------------------------------------------------------

def _parse_mp4_metadata(data: bytes) -> dict[str, Any]:
    """Extract basic MP4/MOV info (brand, duration, width/height) from top-level boxes."""
    info: dict[str, Any] = {}
    n = len(data)

    def walk(start: int, end: int, depth: int = 0) -> None:
        pos = start
        while pos + 8 <= end:
            size, box_type = struct.unpack(">I4s", data[pos : pos + 8])
            header = 8
            if size == 1:
                if pos + 16 > end:
                    break
                size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
                header = 16
            elif size == 0:
                size = end - pos
            if size < header or pos + size > end:
                break
            payload_start = pos + header
            payload_end = pos + size

            if box_type == b"ftyp" and payload_start + 4 <= payload_end:
                brand = data[payload_start : payload_start + 4].decode("ascii", errors="ignore").strip()
                if brand:
                    info["brand"] = brand
            elif box_type in (b"moov", b"trak", b"mdia") and depth < 4:
                walk(payload_start, payload_end, depth + 1)
            elif box_type == b"mvhd" and payload_start + 20 <= payload_end:
                version = data[payload_start]
                if version == 0 and payload_start + 20 <= payload_end:
                    timescale, duration = struct.unpack(">II", data[payload_start + 12 : payload_start + 20])
                    if timescale > 0:
                        info["duration_seconds"] = round(duration / float(timescale), 3)
                        info["timescale"] = timescale
                elif version == 1 and payload_start + 32 <= payload_end:
                    timescale, duration = struct.unpack(">IQ", data[payload_start + 20 : payload_start + 32])
                    if timescale > 0:
                        info["duration_seconds"] = round(duration / float(timescale), 3)
                        info["timescale"] = timescale
            elif box_type == b"tkhd" and payload_start + 84 <= payload_end:
                version = data[payload_start]
                offset = payload_start + (88 if version == 1 else 76)
                if offset + 8 <= payload_end:
                    w_fixed, h_fixed = struct.unpack(">II", data[offset : offset + 8])
                    w = w_fixed >> 16
                    h = h_fixed >> 16
                    if w > 0 and h > 0:
                        info["width"] = w
                        info["height"] = h

            pos += size

    walk(0, min(n, 64 * 1024 * 1024))
    return info


def _detect_video_container(data: bytes, filename: str) -> str:
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "MP4/MOV"
    if data[:4] == b"\x1aE\xdf\xa3":
        return "MKV/WEBM"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "AVI"
    ext = os.path.splitext(filename)[1].lstrip(".").upper()
    return ext or "UNKNOWN"


def analyze_video(data: bytes, filename: str, max_keyframes: int = 4) -> dict[str, Any]:
    container = _detect_video_container(data, filename)
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    max_keyframes = max(1, min(max_keyframes, 8))

    result: dict[str, Any] = {
        "modality": "video",
        "filename": filename,
        "container": container,
        "mime_type": mime_type,
        "file_size_bytes": len(data),
        "file_size_human": _human_size(len(data)),
        "sha256_short": _sha256_short(data),
        "frames_decoded": False,
        "keyframes": [],
        "properties": {},
    }

    # Full frame extraction for GIF / animated WebP via Pillow
    if container in ("GIF", "WEBP"):
        try:
            with Image.open(io.BytesIO(data)) as img:
                n_frames = getattr(img, "n_frames", 1)
                width, height = img.size
                total_ms = 0
                indices = sorted(
                    set(
                        int(round(i * (n_frames - 1) / max(1, max_keyframes - 1)))
                        for i in range(min(n_frames, max_keyframes))
                    )
                )
                keyframes = []
                brightness_vals = []
                for f_idx in range(n_frames):
                    img.seek(f_idx)
                    dur = img.info.get("duration", 100) or 100
                    total_ms += int(dur)
                    if f_idx in indices:
                        thumb = _pil_to_rgb_thumbnail(img, max_size=360)
                        gray = np.asarray(thumb.convert("L"), dtype=np.float32)
                        b_mean = round(float(gray.mean()), 1)
                        brightness_vals.append(b_mean)
                        keyframes.append(
                            {
                                "frame_index": f_idx,
                                "timestamp_seconds": round(total_ms / 1000.0, 2),
                                "mean_brightness": b_mean,
                                "image_base64": _pil_to_b64_png(thumb),
                                "mime": "image/png",
                            }
                        )
                duration_s = round(total_ms / 1000.0, 3)
                fps = round(n_frames / duration_s, 2) if duration_s > 0 else 0.0
                result["frames_decoded"] = True
                result["properties"] = {
                    "width": width,
                    "height": height,
                    "frame_count": n_frames,
                    "duration_seconds": duration_s,
                    "estimated_fps": fps,
                    "mean_keyframe_brightness": round(float(np.mean(brightness_vals)), 1) if brightness_vals else 0.0,
                }
                result["keyframes"] = keyframes
                return result
        except Exception as exc:
            result["note"] = f"Could not decode {container} frames: {exc}"
            return result

    # Basic MP4/MOV header parsing without ffmpeg
    if container == "MP4/MOV":
        mp4_meta = _parse_mp4_metadata(data)
        result["properties"] = mp4_meta
        result["note"] = (
            "Parsed MP4/MOV container metadata natively. "
            "Install `opencv-python` or `imageio-ffmpeg` if you also want frame-by-frame thumbnail extraction for H.264/MP4."
        )
        return result

    result["note"] = (
        f"Detected {container} file metadata. "
        "Frame extraction works out of the box for GIF/animated WebP, and MP4/MOV headers are parsed natively. "
        "Install `opencv-python` or `imageio-ffmpeg` for full video frame decoding."
    )
    return result


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------

async def homepage(request: Request) -> HTMLResponse:
    uptime = round(time.time() - START_TIME, 1)
    frontend_url = os.environ.get("FRONTEND_URL", "").strip()
    if frontend_url:
        from html import escape
        safe_url = escape(frontend_url, quote=True)
        frontend_html = f'<a href="{safe_url}" target="_blank">{safe_url}</a>'
    else:
        frontend_html = "<span>Set <code>FRONTEND_URL</code> in environment variables</span>"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Multimodal Backend API</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: #0f172a; color: #e2e8f0; margin: 0; padding: 2rem;
    }}
    .wrap {{ max-width: 860px; margin: 0 auto; }}
    h1 {{ margin: 0 0 0.25rem; font-size: 1.9rem; }}
    .sub {{ color: #94a3b8; margin-bottom: 1.5rem; }}
    .badge {{
      display: inline-block; background: #065f46; color: #6ee7b7;
      padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
    }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 12px;
      padding: 1.1rem 1.25rem; margin-bottom: 1rem;
    }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; }}
    th, td {{ text-align: left; padding: 0.55rem 0.4rem; border-bottom: 1px solid #334155; font-size: 0.94rem; }}
    code {{ background: #0f172a; padding: 0.15rem 0.4rem; border-radius: 6px; color: #7dd3fc; }}
    a {{ color: #38bdf8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .method {{ font-weight: 700; color: #34d399; font-family: monospace; }}
    .get {{ color: #60a5fa; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Multimodal Backend API</h1>
    <div class="sub">
      <span class="badge">ONLINE</span>
      &nbsp; Text &bull; Image &bull; Audio &bull; Video &nbsp;|&nbsp; Uptime: {uptime}s
    </div>

    <div class="card">
      <strong>Frontend App:</strong>
      {frontend_html}
      &nbsp;&bull;&nbsp;
      <strong>Health:</strong> <a href="/health">/health</a>
      &nbsp;&bull;&nbsp;
      <strong>OpenAPI JSON:</strong> <a href="/openapi.json">/openapi.json</a>
    </div>

    <div class="card">
      <strong>Endpoints</strong>
      <table>
        <thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead>
        <tbody>
          <tr><td class="method get">GET</td><td><code>/health</code></td><td>Server status, uptime, and capability flags</td></tr>
          <tr><td class="method get">GET</td><td><code>/openapi.json</code></td><td>OpenAPI 3.0 specification</td></tr>
          <tr><td class="method get">GET</td><td><a href="/download/project.zip"><code>/download/project.zip</code></a></td><td>Download complete project ZIP archive</td></tr>
          <tr><td class="method get">GET</td><td><code>/download/{{filename}}</code></td><td>Download <code>backend.py</code>, <code>app.py</code>, <code>requirements.txt</code>, or <code>start_app.ps1</code></td></tr>
          <tr><td class="method">POST</td><td><code>/api/text</code></td><td>JSON: <code>{{"text": "...", "transform": "none"}}</code></td></tr>
          <tr><td class="method">POST</td><td><code>/api/image</code></td><td>Multipart: <code>file</code>, optional <code>transform</code>, <code>max_width</code>, <code>brightness</code>, <code>contrast</code></td></tr>
          <tr><td class="method">POST</td><td><code>/api/audio</code></td><td>Multipart: <code>file</code>, optional <code>transform</code> (full WAV decode + FFT + transforms)</td></tr>
          <tr><td class="method">POST</td><td><code>/api/video</code></td><td>Multipart: <code>file</code>, optional <code>max_keyframes</code> (GIF/WebP frames + MP4 metadata)</td></tr>
          <tr><td class="method">POST</td><td><code>/api/analyze</code></td><td>Multipart fusion endpoint accepting any mix of text, image, audio, video</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>"""
    return HTMLResponse(html)


async def health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "service": "multimodal-backend",
            "uptime_seconds": round(time.time() - START_TIME, 1),
            "modalities": ["text", "image", "audio", "video"],
            "capabilities": {
                "text_analysis": True,
                "image_transforms": IMAGE_TRANSFORMS,
                "audio_wav_decode": True,
                "audio_transforms": AUDIO_TRANSFORMS,
                "video_gif_webp_frames": True,
                "video_mp4_header_parse": True,
                "opencv_installed": HAS_CV2,
                "ffmpeg_installed": HAS_FFMPEG,
                "imageio_installed": HAS_IMAGEIO,
            },
        }
    )


async def openapi_spec(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "openapi": "3.0.3",
            "info": {
                "title": "Multimodal Backend API",
                "version": "1.0.0",
                "description": "Local backend for text, image, audio, and video processing.",
            },
            "paths": {
                "/health": {"get": {"summary": "Health check"}},
                "/api/text": {"post": {"summary": "Analyze and transform text"}},
                "/api/image": {"post": {"summary": "Analyze and transform an uploaded image"}},
                "/api/audio": {"post": {"summary": "Analyze and transform an uploaded audio file"}},
                "/api/video": {"post": {"summary": "Analyze an uploaded video or animated image"}},
                "/api/analyze": {"post": {"summary": "Combined multimodal analysis across text/image/audio/video"}},
            },
        }
    )


async def handle_text(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Expected JSON body with 'text' field."}, status_code=400)

    text = str(body.get("text", ""))
    if not text.strip():
        return JSONResponse({"error": "Field 'text' cannot be empty."}, status_code=400)

    transform = str(body.get("transform", "none"))
    max_keywords = int(body.get("max_keywords", 10))
    return JSONResponse(analyze_text(text, transform=transform, max_keywords=max_keywords))


async def handle_image(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Missing multipart 'file' upload."}, status_code=400)

    data = await upload.read()
    if not data:
        return JSONResponse({"error": "Uploaded image file is empty."}, status_code=400)

    transform = str(form.get("transform", "original"))
    try:
        max_width = int(form.get("max_width", 0) or 0)
        brightness = float(form.get("brightness", 1.0) or 1.0)
        contrast = float(form.get("contrast", 1.0) or 1.0)
    except ValueError:
        return JSONResponse({"error": "Invalid numeric parameter for image processing."}, status_code=400)

    try:
        result = analyze_image(
            data,
            filename=getattr(upload, "filename", "image"),
            transform=transform,
            max_width=max_width,
            brightness=brightness,
            contrast=contrast,
        )
    except Exception as exc:
        return JSONResponse({"error": f"Failed to process image: {exc}"}, status_code=400)

    return JSONResponse(result)


async def handle_audio(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Missing multipart 'file' upload."}, status_code=400)

    data = await upload.read()
    if not data:
        return JSONResponse({"error": "Uploaded audio file is empty."}, status_code=400)

    transform = str(form.get("transform", "none"))
    result = analyze_audio(data, filename=getattr(upload, "filename", "audio"), transform=transform)
    return JSONResponse(result)


async def handle_video(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Missing multipart 'file' upload."}, status_code=400)

    data = await upload.read()
    if not data:
        return JSONResponse({"error": "Uploaded video file is empty."}, status_code=400)

    try:
        max_keyframes = int(form.get("max_keyframes", 4) or 4)
    except ValueError:
        max_keyframes = 4

    result = analyze_video(data, filename=getattr(upload, "filename", "video"), max_keyframes=max_keyframes)
    return JSONResponse(result)


async def handle_analyze(request: Request) -> JSONResponse:
    form = await request.form()
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}

    text = str(form.get("text", "") or "").strip()
    if text:
        results["text"] = analyze_text(text)

    img_file = form.get("image")
    if img_file is not None and hasattr(img_file, "read"):
        data = await img_file.read()
        if data:
            try:
                results["image"] = analyze_image(data, filename=getattr(img_file, "filename", "image"))
            except Exception as exc:
                errors["image"] = str(exc)

    audio_file = form.get("audio")
    if audio_file is not None and hasattr(audio_file, "read"):
        data = await audio_file.read()
        if data:
            results["audio"] = analyze_audio(data, filename=getattr(audio_file, "filename", "audio"))

    video_file = form.get("video")
    if video_file is not None and hasattr(video_file, "read"):
        data = await video_file.read()
        if data:
            results["video"] = analyze_video(data, filename=getattr(video_file, "filename", "video"))

    if not results and not errors:
        return JSONResponse(
            {"error": "Provide at least one input: 'text', 'image', 'audio', or 'video'."},
            status_code=400,
        )

    return JSONResponse(
        {
            "modalities_processed": list(results.keys()),
            "count": len(results),
            "results": results,
            "errors": errors,
        }
    )


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DOWNLOADABLE_FILES = {
    "backend.py": "text/x-python; charset=utf-8",
    "app.py": "text/x-python; charset=utf-8",
    "requirements.txt": "text/plain; charset=utf-8",
    "start_app.ps1": "text/plain; charset=utf-8",
    "Procfile": "text/plain; charset=utf-8",
    "railway.json": "application/json; charset=utf-8",
}


def _build_project_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in DOWNLOADABLE_FILES:
            fpath = os.path.join(PROJECT_DIR, fname)
            if os.path.isfile(fpath):
                zf.write(fpath, arcname=f"multimodal_studio/{fname}")
    return buf.getvalue()


async def download_project_zip(request: Request) -> Response:
    data = _build_project_zip_bytes()
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="multimodal_studio_project.zip"'},
    )


async def download_single_file(request: Request) -> Response:
    filename = request.path_params.get("filename", "")
    media_type = DOWNLOADABLE_FILES.get(filename)
    if not media_type:
        return JSONResponse({"error": f"File '{filename}' is not available for download."}, status_code=404)
    fpath = os.path.join(PROJECT_DIR, filename)
    if not os.path.isfile(fpath):
        return JSONResponse({"error": f"File '{filename}' not found on disk."}, status_code=404)
    with open(fpath, "rb") as fh:
        content = fh.read()
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


routes = [
    Route("/", homepage, methods=["GET"]),
    Route("/health", health, methods=["GET"]),
    Route("/openapi.json", openapi_spec, methods=["GET"]),
    Route("/download/project.zip", download_project_zip, methods=["GET"]),
    Route("/download/{filename:str}", download_single_file, methods=["GET"]),
    Route("/api/text", handle_text, methods=["POST"]),
    Route("/api/image", handle_image, methods=["POST"]),
    Route("/api/audio", handle_audio, methods=["POST"]),
    Route("/api/video", handle_video, methods=["POST"]),
    Route("/api/analyze", handle_analyze, methods=["POST"]),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(debug=False, routes=routes, middleware=middleware)

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT") or os.environ.get("BACKEND_PORT") or "8000")
    uvicorn.run(app, host=host, port=port)
