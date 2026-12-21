
"""
TRUSTLENS — Explainable Multimodal & Audio-First Deepfake Investigation Dashboard

Run from the project root:
    python -m streamlit run app.py

Uses your trained audio model from train.py alongside visual frame/face
inspection, synthetic-speech/voice-cloning acoustic indicators, and
audio-visual lip-motion consistency checks.

All outputs are screening indicators for research/education,
not forensic or legal proof.
"""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


import os

# Disable OpenCL before importing OpenCV
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

try:
    import cv2

    # Force CPU-based video processing
    cv2.ocl.setUseOpenCL(False)

    # Avoid unnecessary OpenCV threading issues
    cv2.setNumThreads(1)

    print("OpenCV version:", cv2.__version__)
    print("OpenCL enabled:", cv2.ocl.useOpenCL())

except Exception as exc:
    cv2 = None
    print("OpenCV initialization failed:", exc)


from config import (
    DATASET_ROOT,
    MODEL_PATH,
    METRICS_PATH,
    INVENTORY_PATH,
    UPLOAD_DIR,
)

from trustlens.features import extract_from_bytes, FEATURE_NAMES


# ---------------------------------------------------------------------
# TRUSTLENS DESIGN
# ---------------------------------------------------------------------

st.markdown(
    """
<style>
/* TRUSTLENS GLOBAL THEME — one continuous midnight-blue interface */
:root {
  --tl-bg: #0B1728;
  --tl-panel: #112A45;
  --tl-panel-2: #163657;
  --tl-border: #315779;
  --tl-text: #F4F8FF;
  --tl-muted: #C4D5E8;
  --tl-accent: #69B9F2;
}
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stMain"],
.main, .block-container {
  background: var(--tl-bg) !important;
  color: var(--tl-text) !important;
}
.block-container {
  max-width: 1500px !important;
  width: 96% !important;
  padding-top: 1.6rem !important;
  padding-bottom: 3rem !important;
}
/* Consistent typography across every page */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li,
.stApp small, .stApp div, .stApp input, .stApp textarea,
.stApp button, .stApp select {
  font-family: "Segoe UI", Arial, sans-serif !important;
}
.stApp p, .stApp li { color: var(--tl-muted) !important; line-height: 1.6 !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
  color: var(--tl-text) !important; font-weight: 750 !important;
}
.stApp h1 { font-size: 2rem !important; }
.stApp h2 { font-size: 1.65rem !important; }
.stApp h3 { font-size: 1.25rem !important; }
.stApp hr { border-color: var(--tl-border) !important; }
/* Sidebar uses the same palette, not a separate white/black theme */
section[data-testid="stSidebar"] {
  background: #091426 !important; border-right: 1px solid var(--tl-border) !important;
}
section[data-testid="stSidebar"] * { color: var(--tl-text) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  background: var(--tl-panel) !important; border: 1px solid var(--tl-border) !important;
  border-radius: 9px !important; padding: 8px 11px !important; margin: 4px 0 !important;
}
/* All project cards share one panel colour and border */
.section-card, .mod-card, .info-card, .metric-card, .hero,
.banner-safe, .banner-danger, .banner-warn {
  box-sizing: border-box !important; background: var(--tl-panel) !important;
  color: var(--tl-text) !important; border: 1px solid var(--tl-border) !important;
  border-radius: 14px !important; padding: 20px !important;
  margin: 0 0 16px 0 !important; box-shadow: 0 5px 16px rgba(0,0,0,.16) !important;
}
.section-card *, .mod-card *, .info-card *, .metric-card *, .hero *,
.banner-safe *, .banner-danger *, .banner-warn * { color: var(--tl-text) !important; }
.hero { background: linear-gradient(115deg, #12345A, #112A45) !important; padding: 26px !important; }
.hero-kicker { color: #9BCBFA !important; font-size: 12px !important; letter-spacing: 1.4px; font-weight: 800; }
.hero-title { color: #FFFFFF !important; font-size: 36px !important; font-weight: 850 !important; }
.hero-subtitle { color: #D7E8FA !important; font-size: 16px !important; }
/* Metric tiles */
div[data-testid="stMetric"] {
  background: var(--tl-panel) !important; border: 1px solid var(--tl-border) !important;
  border-radius: 13px !important; padding: 16px !important;
}
div[data-testid="stMetric"] * { color: var(--tl-text) !important; }
div[data-testid="stMetricLabel"] { color: var(--tl-muted) !important; }
div[data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 850 !important; }
/* Buttons */
.stButton > button, .stDownloadButton > button,
div[data-testid="stFileUploader"] button {
  background: #174D80 !important; color: #FFFFFF !important;
  border: 1px solid #5793CA !important; border-radius: 9px !important;
  font-weight: 750 !important; min-height: 42px !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: #21669F !important; border-color: #8CCBFA !important;
}
/* Inputs also stay dark so there are no white patches in the interface */
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input, [data-testid="stDateInput"] input,
[data-baseweb="input"] input, [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
  background: #0D2036 !important; color: #F4F8FF !important;
  -webkit-text-fill-color: #F4F8FF !important; border: 1px solid var(--tl-border) !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder { color: #AFC3D9 !important; -webkit-text-fill-color: #AFC3D9 !important; }
[data-baseweb="popover"], [data-baseweb="menu"] { background: #102943 !important; }
[data-baseweb="popover"] *, [data-baseweb="menu"] * { color: #F4F8FF !important; }
.stTextInput label, .stTextArea label, .stSelectbox label,
.stNumberInput label, .stMultiSelect label, .stDateInput label,
.stFileUploader label { color: var(--tl-text) !important; font-weight: 650 !important; }
/* Upload dropzone */
div[data-testid="stFileUploader"], div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploaderDropzone"], section[data-testid="stFileUploaderDropzone"] {
  background: var(--tl-panel) !important; color: var(--tl-text) !important;
  border: 1px dashed #6792B8 !important; border-radius: 12px !important;
}
div[data-testid="stFileUploader"] * { color: var(--tl-text) !important; }
/* Tabs, expanders, alerts, tables, JSON and code blocks */
.stTabs [data-baseweb="tab-list"], [data-testid="stExpander"],
[data-testid="stForm"], details, [data-testid="stAlert"],
[data-testid="stJson"], [data-testid="stDataFrame"], [data-testid="stTable"],
.stCode, pre, code {
  background: var(--tl-panel) !important; color: var(--tl-text) !important;
  border-color: var(--tl-border) !important; border-radius: 10px !important;
}
.stTabs button, [data-testid="stExpander"] summary { color: var(--tl-text) !important; font-weight: 700 !important; }
[data-testid="stCaptionContainer"], .stCaption { color: #B6C9DE !important; }
.stApp a { color: #82C9FF !important; }
.mod-card { min-height: 235px !important; height: 100% !important; }
.mod-card h4 { font-size: 18px !important; line-height: 1.35 !important; margin-top: 0 !important; }
.mod-card ul { padding-left: 19px !important; }
.mod-card li { margin-bottom: 6px !important; font-size: 13px !important; }
.mod-card .pill { display: inline-block; background: #245783 !important; color: #FFFFFF !important;
  border: 1px solid #5D8CB4; border-radius: 18px; padding: 4px 10px; font-size: 12px; font-weight: 750; }
.banner-safe { border-left: 5px solid #36C98F !important; }
.banner-danger { border-left: 5px solid #F07878 !important; }
.banner-warn { border-left: 5px solid #F3C45C !important; }
::-webkit-scrollbar { width: 9px; }
::-webkit-scrollbar-track { background: #091426; }
::-webkit-scrollbar-thumb { background: #315779; border-radius: 10px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# HELPERS & MEDIA EXTRACTION
# ---------------------------------------------------------------------

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


def safe_read_json(path: Path) -> dict:
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
            return value if isinstance(value, dict) else {}
    except Exception:
        pass

    return {}


def load_model_bundle():
    """Load the trained model while supporting common bundle formats."""

    path = Path(MODEL_PATH)

    if not path.exists():
        return None, None, {}, f"Model file not found: {path}"

    try:
        bundle = joblib.load(path)

        model = bundle
        names = list(FEATURE_NAMES)
        embedded_metrics = {}

        if isinstance(bundle, dict):
            for key in ("model", "pipeline", "classifier", "estimator"):
                if key in bundle and hasattr(bundle[key], "predict"):
                    model = bundle[key]
                    break

            stored_names = bundle.get("feature_names") or bundle.get("features")

            if stored_names:
                names = list(stored_names)

            if isinstance(bundle.get("metrics"), dict):
                embedded_metrics = dict(bundle["metrics"])

        if not hasattr(model, "predict"):
            return (
                None,
                None,
                {},
                "The saved file does not contain a compatible trained model.",
            )

        return model, names, embedded_metrics, None

    except Exception as exc:
        return None, None, {}, f"Could not load model: {exc}"


def load_metrics(embedded_metrics: dict | None = None) -> dict:

    file_metrics = safe_read_json(Path(METRICS_PATH))

    if file_metrics:
        return file_metrics

    return embedded_metrics or {}


def load_inventory() -> pd.DataFrame:

    path = Path(INVENTORY_PATH)

    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            pass

    root = Path(DATASET_ROOT)
    rows = []

    extensions = AUDIO_EXTS | VIDEO_EXTS

    fake_words = {
        "fake",
        "fakes",
        "spoof",
        "spoofs",
        "synthetic",
        "generated",
        "deepfake",
        "cloned",
    }

    real_words = {
        "real",
        "genuine",
        "bonafide",
        "bona_fide",
        "authentic",
        "human",
        "original",
    }

    if root.exists():

        for file in root.rglob("*"):

            if file.is_file() and file.suffix.lower() in extensions:

                parts = {part.lower() for part in file.parts}

                label = "UNKNOWN"

                if parts & fake_words:
                    label = "FAKE"

                elif parts & real_words:
                    label = "REAL"

                rows.append(
                    {
                        "Filename": file.name,
                        "Type": (
                            "VIDEO"
                            if file.suffix.lower() in VIDEO_EXTS
                            else "AUDIO"
                        ),
                        "Path": str(file),
                        "Label": label,
                        "Size_MB": round(
                            file.stat().st_size / (1024 * 1024), 3
                        ),
                    }
                )

    return pd.DataFrame(rows)


def extract_wav_bytes_from_video(video_path: Path) -> bytes | None:
    """Extract 16 kHz mono WAV audio from a video file."""

    with tempfile.TemporaryDirectory() as tmpdir:

        out_wav = Path(tmpdir) / "extracted_audio.wav"

        # 1. Try system FFmpeg
        try:

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(out_wav),
            ]

            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )

            if (
                res.returncode == 0
                and out_wav.exists()
                and out_wav.stat().st_size > 44
            ):
                return out_wav.read_bytes()

        except Exception:
            pass

        # 2. Try imageio_ffmpeg
        try:

            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(out_wav),
            ]

            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )

            if (
                res.returncode == 0
                and out_wav.exists()
                and out_wav.stat().st_size > 44
            ):
                return out_wav.read_bytes()

        except Exception:
            pass

        # 3. Try librosa fallback
        try:

            sig, sr = librosa.load(
                str(video_path),
                sr=16000,
                mono=True,
            )

            if sig is not None and sig.size > 0:

                import soundfile as sf

                buf = io.BytesIO()

                sf.write(
                    buf,
                    sig,
                    sr,
                    format="WAV",
                )

                return buf.getvalue()

        except Exception:
            pass

    return None


# ---------------------------------------------------------------------
# VIDEO VISUAL ANALYSIS — CORRECTED
# ---------------------------------------------------------------------

def analyze_video_visuals(
    video_path: Path,
    max_frames: int = 120,
) -> dict:
    """
    Visual screening and lower-face movement extraction.

    Note:
    Mouth movement is estimated using changes between sampled lower-face
    image regions. It is a basic research indicator, not precise lip reading.
    """

    if cv2 is None:

        return {
            "available": False,
            "visual_score": None,
            "face_ratio": 0.0,
            "duration_sec": 0.0,
            "resolution": "Unknown",
            "fps": 0.0,
            "notes": [
                "OpenCV is not installed; visual inspection skipped."
            ],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
        }

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        return {
            "available": False,
            "visual_score": None,
            "face_ratio": 0.0,
            "duration_sec": 0.0,
            "resolution": "Unknown",
            "fps": 0.0,
            "notes": ["Could not decode video stream."],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
        }

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS) or 25.0
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
    )

    duration = (
        float(total_frames / fps)
        if fps > 0 and total_frames > 0
        else 0.0
    )

    if total_frames <= 0:

        cap.release()

        return {
            "available": False,
            "visual_score": None,
            "face_ratio": 0.0,
            "duration_sec": duration,
            "resolution": f"{width}x{height}",
            "fps": fps,
            "notes": ["Video contains zero readable frames."],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
        }

    indices = np.linspace(
        0,
        max(total_frames - 1, 0),
        num=min(max_frames, total_frames),
        dtype=int,
    )

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    frames_rgb = []
    timestamps = []
    mouth_activity = []

    sharpness_vals = []
    hf_ratios = []

    faces_found = 0

    # IMPORTANT: Initialize previous mouth image before the loop.
    prev_mouth_roi = None

    for idx in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(idx),
        )

        ok, frame = cap.read()

        if not ok or frame is None:
            continue

        ts = (
            round(float(idx / fps), 2)
            if fps > 0
            else 0.0
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(48, 48),
        )

        roi_gray = gray
        mouth_val = 0.0

        # Reset for every frame.
        mouth_roi = None

        if len(faces) > 0:

            faces_found += 1

            # Select the largest detected face.
            fx, fy, fw, fh = sorted(
                faces,
                key=lambda box: box[2] * box[3],
                reverse=True,
            )[0]

            roi_gray = gray[
                fy:fy + fh,
                fx:fx + fw,
            ]

            # Approximate lower-face / mouth region.
            mouth_roi = roi_gray[
                int(0.62 * fh):int(0.92 * fh),
                int(0.22 * fw):int(0.78 * fw),
            ]

            if mouth_roi.size > 0:

                mouth_small = cv2.resize(
                    mouth_roi,
                    (64, 32),
                )

                if prev_mouth_roi is None:

                    mouth_val = 0.0

                else:

                    difference = cv2.absdiff(
                        mouth_small,
                        prev_mouth_roi,
                    )

                    mouth_val = float(
                        np.mean(difference) / 255.0
                    )

                prev_mouth_roi = mouth_small.copy()

            else:

                mouth_val = 0.0
                prev_mouth_roi = None

            cv2.rectangle(
                rgb,
                (fx, fy),
                (fx + fw, fy + fh),
                (239, 68, 68),
                3,
            )

            cv2.putText(
                rgb,
                "Face ROI",
                (fx, max(20, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (239, 68, 68),
                2,
            )

        else:

            # Do not compare mouth crops across missing-face frames.
            prev_mouth_roi = None
            mouth_val = 0.0

        # Frame sharpness indicator.
        lap_var = float(
            cv2.Laplacian(
                roi_gray,
                cv2.CV_64F,
            ).var()
        )

        sharpness_vals.append(lap_var)

        # High-frequency texture indicator.
        resized_roi = cv2.resize(
            roi_gray,
            (128, 128),
        ).astype(np.float32)

        f_shift = np.fft.fftshift(
            np.fft.fft2(resized_roi)
        )

        mag = np.abs(f_shift) + 1e-6

        ch, cw = (
            mag.shape[0] // 2,
            mag.shape[1] // 2,
        )

        yg, xg = np.ogrid[
            :mag.shape[0],
            :mag.shape[1],
        ]

        dist = np.sqrt(
            (xg - cw) ** 2
            + (yg - ch) ** 2
        )

        hf_ratio = float(
            np.sum(mag[dist > 36])
            / (np.sum(mag) + 1e-6)
        )

        hf_ratios.append(hf_ratio)

        frames_rgb.append(rgb)
        timestamps.append(ts)
        mouth_activity.append(mouth_val)

    cap.release()

    if not frames_rgb:

        return {
            "available": False,
            "visual_score": None,
            "face_ratio": 0.0,
            "duration_sec": duration,
            "resolution": f"{width}x{height}",
            "fps": fps,
            "notes": [
                "Unable to extract frames for visual screening."
            ],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
        }

    face_ratio = faces_found / len(frames_rgb)

    sharp_jitter = float(
        np.std(sharpness_vals)
        / (np.mean(sharpness_vals) + 1e-6)
    )

    hf_mean = float(
        np.mean(hf_ratios)
    )

    jitter_risk = float(
        np.clip(
            (sharp_jitter - 0.35) / 0.85,
            0.0,
            1.0,
        )
    )

    hf_risk = float(
        np.clip(
            abs(hf_mean - 0.32) / 0.25,
            0.0,
            1.0,
        )
    )

    visual_score = float(
        np.clip(
            0.55 * jitter_risk
            + 0.45 * hf_risk,
            0.08,
            0.92,
        )
    )

    notes = [
        (
            f"Face detected in {face_ratio:.0%} "
            f"of {len(frames_rgb)} sampled frames."
        ),
        (
            f"Facial texture sharpness jitter: {sharp_jitter:.2f} "
            f"| High-frequency ratio: {hf_mean:.2f}."
        ),
    ]

    if face_ratio < 0.25:

        notes.append(
            "Low face visibility; visual findings have higher uncertainty."
        )

    elif visual_score >= 0.55:

        notes.append(
            "Frame-level facial texture/boundary inconsistencies detected."
        )

    else:

        notes.append(
            "Facial texture and frame transitions appear consistent."
        )

    return {
        "available": True,
        "visual_score": round(visual_score, 3),
        "face_ratio": round(face_ratio, 3),
        "duration_sec": round(duration, 2),
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "notes": notes,
        "frames": frames_rgb,
        "timestamps": timestamps,
        "mouth_activity": mouth_activity,
    }


# ---------------------------------------------------------------------
# VOICE CLONING AND AUDIO-VISUAL SYNC
# ---------------------------------------------------------------------

def analyze_voice_cloning_and_sync(
    audio_bytes: bytes,
    mouth_activity: list[float],
) -> dict:
    """
    Computes acoustic indicators and a basic audio-visual consistency score.

    The current sync method compares normalized signal patterns. It is
    not a timestamp-calibrated lip-sync detector.
    """

    sig, sr = librosa.load(
        io.BytesIO(audio_bytes),
        sr=16000,
        mono=True,
        duration=30,
    )

    if sig.size < sr * 0.4:

        return {
            "vc_score": 0.5,
            "vc_notes": [
                "Clip too short (<0.4s) for reliable voice-cloning screening."
            ],
            "av_mismatch": 0.5 if mouth_activity else None,
            "av_notes": [
                "Insufficient duration for lip-speech synchronization check."
            ],
        }

    flatness = float(
        np.mean(
            librosa.feature.spectral_flatness(y=sig)
        )
    )

    zcr = float(
        np.mean(
            librosa.feature.zero_crossing_rate(y=sig)
        )
    )

    rms = librosa.feature.rms(y=sig)[0]

    rms_cv = float(
        np.std(rms)
        / (np.mean(rms) + 1e-6)
    )

    env_uniformity = float(
        np.clip(
            1.0 - min(rms_cv, 1.3) / 1.3,
            0.0,
            1.0,
        )
    )

    flat_cue = float(
        np.clip(
            flatness / 0.12,
            0.0,
            1.0,
        )
    )

    vc_score = float(
        np.clip(
            0.55 * env_uniformity
            + 0.45 * flat_cue,
            0.06,
            0.94,
        )
    )

    vc_notes = [
        (
            f"Prosody/energy variation (RMS CV): {rms_cv:.2f} "
            f"| Spectral flatness: {flatness:.3f}."
        ),
        f"Zero-crossing rate: {zcr:.3f}.",
        (
            "Indicative synthetic-speech signal only — "
            "not definitive proof of voice cloning."
        ),
    ]

    av_mismatch = None

    av_notes = [
        "No video track supplied; audio-visual sync not applicable."
    ]

    if (
        mouth_activity
        and len(mouth_activity) >= 4
        and len(rms) >= 4
    ):

        m_arr = np.asarray(
            mouth_activity,
            dtype=np.float32,
        )

        a_arr = np.interp(
            np.linspace(0, 1, len(m_arr)),
            np.linspace(0, 1, len(rms)),
            rms,
        )

        if (
            np.std(m_arr) > 1e-5
            and np.std(a_arr) > 1e-5
        ):

            corr = float(
                np.corrcoef(m_arr, a_arr)[0, 1]
            )

            if np.isnan(corr):
                corr = 0.0

            av_mismatch = float(
                np.clip(
                    (0.35 - corr) / 0.75,
                    0.06,
                    0.94,
                )
            )

            av_notes = [
                (
                    "Lower-face movement vs. speech-energy "
                    f"correlation: {corr:.2f}."
                ),
                (
                    "Dubbing, compression, head movement, and "
                    "sampling differences can also cause apparent mismatch."
                ),
            ]

        else:

            av_mismatch = 0.5

            av_notes = [
                "Low mouth/speech variance; synchronization check inconclusive."
            ]

    return {
        "vc_score": round(vc_score, 3),
        "vc_notes": vc_notes,
        "av_mismatch": (
            round(av_mismatch, 3)
            if av_mismatch is not None
            else None
        ),
        "av_notes": av_notes,
    }


# ---------------------------------------------------------------------
# AUDIO MODEL
# ---------------------------------------------------------------------

def extract_feature_vector(audio_bytes: bytes) -> np.ndarray:

    result = extract_from_bytes(audio_bytes)

    vector = np.asarray(
        result,
        dtype=np.float64,
    ).reshape(1, -1)

    if not np.isfinite(vector).all():

        raise ValueError(
            "Audio feature extraction produced invalid numeric values."
        )

    return vector


def predict_audio(model, audio_bytes: bytes):

    vector = extract_feature_vector(audio_bytes)

    expected = getattr(
        model,
        "n_features_in_",
        None,
    )

    if (
        expected is not None
        and vector.shape[1] != int(expected)
    ):

        raise ValueError(
            f"Feature mismatch: model expects {expected} features, "
            f"but extractor returned {vector.shape[1]}. "
            "Retrain with `python train.py`."
        )

    prediction = model.predict(vector)[0]

    probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(vector)[0]

        classes = list(
            getattr(model, "classes_", [])
        )

        if classes:

            probability = {
                str(lbl): float(prob)
                for lbl, prob in zip(classes, probabilities)
            }

    label_text = str(prediction).upper()

    if label_text in {
        "1",
        "FAKE",
        "SPOOF",
        "SYNTHETIC",
    }:

        label_text = "FAKE"

    elif label_text in {
        "0",
        "REAL",
        "GENUINE",
        "BONAFIDE",
    }:

        label_text = "REAL"

    return label_text, probability, vector


def probability_for_fake(probability: dict | None):

    if not probability:
        return None

    for key, value in probability.items():

        if key.upper() in {
            "1",
            "FAKE",
            "SPOOF",
            "SYNTHETIC",
        }:

            return float(value)

    return None


# ---------------------------------------------------------------------
# MULTIMODAL DECISION FUSION
# ---------------------------------------------------------------------

def fuse_multimodal_decision(
    audio_fake_prob: float | None,
    vc_score: float | None,
    visual_score: float | None,
    av_mismatch: float | None,
) -> dict:

    branches = {}
    weights = {}

    if audio_fake_prob is not None:

        branches["Audio Model"] = audio_fake_prob
        weights["Audio Model"] = 0.40

    if vc_score is not None:

        branches["Voice Cloning"] = vc_score
        weights["Voice Cloning"] = 0.25

    if visual_score is not None:

        branches["Visual"] = visual_score
        weights["Visual"] = 0.20

    if av_mismatch is not None:

        branches["Audio-Visual Sync"] = av_mismatch
        weights["Audio-Visual Sync"] = 0.15

    if not branches:

        return {
            "combined_score": None,
            "verdict": "Uncertain - review needed",
            "tone": "warn",
            "review_default": "Pending",
            "summary": (
                "No modality scores could be computed; "
                "manual review is required."
            ),
        }

    w_sum = sum(weights.values())

    combined = float(
        sum(
            branches[k] * (weights[k] / w_sum)
            for k in branches
        )
    )

    vals = list(branches.values())

    spread = (
        float(np.max(vals) - np.min(vals))
        if len(vals) > 1
        else 0.0
    )

    borderline = abs(combined - 0.50) < 0.08

    if spread > 0.45 or borderline:

        return {
            "combined_score": round(combined, 3),
            "verdict": "Uncertain - review needed",
            "tone": "warn",
            "review_default": "Pending",
            "summary": (
                "Conflicting evidence across modalities or borderline "
                "confidence detected. Human verification is recommended "
                "before drawing conclusions."
            ),
        }

    if combined >= 0.55:

        return {
            "combined_score": round(combined, 3),
            "verdict": "Potentially manipulated",
            "tone": "danger",
            "review_default": "Pending",
            "summary": (
                "Multiple screening indicators point toward synthetic speech, "
                "audio artifacts, or audio-visual manipulation. "
                "Manual review is recommended."
            ),
        }

    return {
        "combined_score": round(combined, 3),
        "verdict": "Likely authentic",
        "tone": "safe",
        "review_default": "Not required",
        "summary": (
            "Audio, voice-cloning, and available visual/synchronization "
            "indicators appear largely consistent with authentic media."
        ),
    }


# ---------------------------------------------------------------------
# AUDIO VISUALIZATION
# ---------------------------------------------------------------------

def make_audio_plots(audio_bytes: bytes):

    signal, sr = librosa.load(
        io.BytesIO(audio_bytes),
        sr=22050,
        mono=True,
        duration=30,
    )

    if signal.size == 0:

        raise ValueError(
            "The audio track appears to be empty."
        )

    plt.style.use("dark_background")

    fig_wave, ax = plt.subplots(
        figsize=(10, 2.5)
    )

    times = np.arange(len(signal)) / sr

    ax.plot(
        times,
        signal,
        color="#38bdf8",
        linewidth=0.65,
    )

    ax.set_title(
        "Extracted Speech Waveform",
        color="#f1f5f9",
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.18)

    fig_wave.tight_layout()

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_mels=64,
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max,
    )

    fig_mel, ax2 = plt.subplots(
        figsize=(10, 3.0)
    )

    image = librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=ax2,
    )

    ax2.set_title(
        "Mel Spectrogram (Acoustic Frequency Evidence)",
        color="#f1f5f9",
    )

    fig_mel.colorbar(
        image,
        ax=ax2,
        format="%+2.0f dB",
    )

    fig_mel.tight_layout()

    return signal, sr, fig_wave, fig_mel


def score_tone(score: float | None) -> tuple[str, str]:

    if score is None:
        return "neutral", "Not Available"

    if score >= 0.58:
        return "danger", f"Suspicious ({score * 100:.1f}%)"

    if score >= 0.42:
        return "warn", f"Uncertain ({score * 100:.1f}%)"

    return "safe", f"Consistent / Low Risk ({score * 100:.1f}%)"


def render_hero():

    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">
            AVTENet-Inspired Multimodal Screening • Student Research Prototype
          </div>

          <div class="hero-title">
            🛡️ TrustLens
          </div>

          <div class="hero-subtitle">
            Explainable Multimodal Deepfake Detection &amp;
            Digital Trust Protection — supporting MP4 video + audio
            investigation, voice-cloning indicators, and
            uncertainty-aware reporting.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# GLOBAL STATE
# ---------------------------------------------------------------------

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

if "review_status_map" not in st.session_state:
    st.session_state.review_status_map = {}


model, model_feature_names, embedded_metrics, model_error = (
    load_model_bundle()
)

metrics = load_metrics(embedded_metrics)
inventory = load_inventory()


# ---------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------

with st.sidebar:

    st.markdown("## 🛡️ TrustLens")

    st.caption("See the Evidence. Build Trust.")

    st.divider()

    st.markdown("### 📌 MAIN MENU")

    page = st.radio(
        "Select a feature:",
        [
            "Dashboard",
            "Media Investigation (Video & Audio)",
            "Dataset Explorer",
            "Explainable AI",
            "Model Evaluation",
            "About TrustLens",
        ],
        label_visibility="visible",
    )

    feature_info = {
        "Dashboard": (
            "📊 View project overview and system statistics."
        ),
        "Media Investigation (Video & Audio)": (
            "🎬 Upload media and analyse deepfake indicators."
        ),
        "Dataset Explorer": (
            "📁 Explore indexed REAL, FAKE and UNKNOWN files."
        ),
        "Explainable AI": (
            "🧠 Understand which audio features influence the model."
        ),
        "Model Evaluation": (
            "📈 View model performance and evaluation metrics."
        ),
        "About TrustLens": (
            "ℹ️ Learn about the project and its technology."
        ),
    }

    st.markdown("### 💡 SELECTED FEATURE")

    st.markdown(
        f"""
        <div style="
            background-color: #263B60;
            border: 1px solid #6483AD;
            border-radius: 12px;
            padding: 18px;
            margin-top: 10px;
            margin-bottom: 20px;
            color: #FFFFFF;
            font-size: 16px;
            font-weight: 600;
            line-height: 1.7;
        ">
            {feature_info[page]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### ⚙️ SYSTEM STATUS")

    if model is not None:

        st.markdown(
            """
            <div style="
                background-color: #263B60;
                border: 1px solid #6483AD;
                border-radius: 12px;
                padding: 14px;
                color: white;
                font-weight: 600;
            ">
                ✓ Trained Audio Model Loaded
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            """
            <div style="
                background-color: #263B60;
                border: 1px solid #6483AD;
                border-radius: 12px;
                padding: 14px;
                color: white;
                font-weight: 600;
            ">
                ⚠ Audio Model Not Loaded
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------

if page == "Dashboard":

    render_hero()

    st.subheader("System Overview")

    total_files = len(inventory)

    real_count = (
        int(
            (
                inventory["Label"].astype(str).str.upper()
                == "REAL"
            ).sum()
        )
        if not inventory.empty and "Label" in inventory
        else 0
    )

    fake_count = (
        int(
            (
                inventory["Label"].astype(str).str.upper()
                == "FAKE"
            ).sum()
        )
        if not inventory.empty and "Label" in inventory
        else 0
    )

    unknown_count = max(
        total_files - real_count - fake_count,
        0,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Indexed Media Files", total_files)
    c2.metric("REAL Labelled", real_count)
    c3.metric("FAKE Labelled", fake_count)
    c4.metric("UNKNOWN Labelled", unknown_count)

    st.markdown("### Multimodal Screening Architecture")

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="section-card">
              <h3>🎬 MP4 Video &amp; Visual Evidence (VN)</h3>
              <p>
                Accepts MP4, MOV, AVI, and MKV files, extracts
                the audio stream for deepfake classification,
                detects facial ROIs, and inspects frame-level
                sharpness and frequency artifacts.
              </p>
            </div>

            <div class="section-card">
              <h3>🎙️ Voice-Cloning &amp; Synthetic Speech</h3>
              <p>
                Combines your trained MFCC/spectral classifier
                with prosody, energy modulation, and spectral
                flatness indicators to flag synthetic speech.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:

        st.markdown(
            """
            <div class="section-card">
              <h3>🔗 Audio-Visual Consistency (AVN)</h3>
              <p>
                Compares lower-face movement across sampled
                frames against the extracted speech energy
                envelope to flag possible timing mismatches.
              </p>
            </div>

            <div class="section-card">
              <h3>⚖️ Uncertainty &amp; Human Review</h3>
              <p>
                Color-coded verdicts distinguish
                <b>Likely authentic</b>,
                <b>Potentially manipulated</b>, and
                <b>Uncertain - review needed</b>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model_error:
        st.warning(model_error)


# ---------------------------------------------------------------------
# MEDIA INVESTIGATION
# ---------------------------------------------------------------------

elif page == "Media Investigation (Video & Audio)":

    render_hero()

    st.subheader(
        "Upload MP4 Video or Audio for Multimodal Verification"
    )

    st.write(
        "Supported formats: **MP4, MOV, AVI, MKV** "
        "(video + audio) and **WAV, MP3, FLAC, OGG, M4A, AAC** "
        "(audio)."
    )

    uploaded = st.file_uploader(
        "Drag & drop or choose a video/audio file",
        type=[
            "mp4",
            "mov",
            "avi",
            "mkv",
            "wav",
            "mp3",
            "flac",
            "ogg",
            "m4a",
            "aac",
        ],
        key="media_upload",
    )

    if uploaded is not None:

        ext = Path(uploaded.name).suffix.lower()

        is_video = ext in VIDEO_EXTS

        raw_bytes = uploaded.getvalue()

        if is_video:
            st.video(raw_bytes)
        else:
            st.audio(raw_bytes)

        st.caption(
            f"File: **{uploaded.name}** • "
            f"Type: **{'Video' if is_video else 'Audio'}** • "
            f"Size: **{len(raw_bytes) / (1024 * 1024):.2f} MB**"
        )

        if st.button(
            "🔍 Run TrustLens Multimodal Analysis",
            type="primary",
            width="stretch",
        ):

            if model is None:

                st.error(
                    "No trained audio model found. "
                    "Run `python train.py` first."
                )

            else:

                with st.spinner(
                    "Extracting streams, analysing visual/acoustic "
                    "cues, and fusing evidence..."
                ):

                    temp_path = None

                    try:

                        Path(UPLOAD_DIR).mkdir(
                            parents=True,
                            exist_ok=True,
                        )

                        temp_path = (
                            Path(UPLOAD_DIR)
                            / (
                                f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
                                f"{Path(uploaded.name).name}"
                            )
                        )

                        temp_path.write_bytes(raw_bytes)

                        if is_video:

                            visual_info = analyze_video_visuals(
                                temp_path
                            )

                            audio_bytes = (
                                extract_wav_bytes_from_video(
                                    temp_path
                                )
                            )

                        else:

                            visual_info = {
                                "available": False,
                                "visual_score": None,
                                "face_ratio": 0.0,
                                "duration_sec": 0.0,
                                "resolution": "Audio-only",
                                "fps": 0.0,
                                "notes": [
                                    "Audio-only upload; visual branch not applicable."
                                ],
                                "frames": [],
                                "timestamps": [],
                                "mouth_activity": [],
                            }

                            audio_bytes = raw_bytes

                        if audio_bytes is None:

                            audio_label = "NO_AUDIO"
                            probabilities = None
                            fake_prob = None
                            feat_count = 0

                            vc_sync = {
                                "vc_score": None,
                                "vc_notes": [
                                    "No audio track detected inside this video file."
                                ],
                                "av_mismatch": None,
                                "av_notes": [
                                    "Audio-visual sync unavailable without an audio stream."
                                ],
                            }

                        else:

                            (
                                audio_label,
                                probabilities,
                                feat_vec,
                            ) = predict_audio(
                                model,
                                audio_bytes,
                            )

                            fake_prob = probability_for_fake(
                                probabilities
                            )

                            if fake_prob is None:

                                fake_prob = (
                                    0.80
                                    if audio_label == "FAKE"
                                    else 0.20
                                )

                            feat_count = int(
                                feat_vec.shape[1]
                            )

                            vc_sync = (
                                analyze_voice_cloning_and_sync(
                                    audio_bytes,
                                    visual_info.get(
                                        "mouth_activity",
                                        [],
                                    ),
                                )
                            )

                        fusion = fuse_multimodal_decision(
                            audio_fake_prob=fake_prob,
                            vc_score=vc_sync["vc_score"],
                            visual_score=visual_info["visual_score"],
                            av_mismatch=vc_sync["av_mismatch"],
                        )

                        st.session_state.last_analysis = {
                            "filename": uploaded.name,
                            "is_video": is_video,
                            "audio_bytes": audio_bytes,
                            "audio_label": audio_label,
                            "probabilities": probabilities,
                            "fake_prob": fake_prob,
                            "feature_count": feat_count,
                            "visual_info": visual_info,
                            "vc_sync": vc_sync,
                            "fusion": fusion,
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                        }

                        st.success(
                            "Multimodal analysis completed."
                        )

                    except Exception as exc:

                        st.error(
                            f"Analysis failed: {exc}"
                        )

                        st.exception(exc)

                    finally:

                        if temp_path and temp_path.exists():

                            try:
                                temp_path.unlink()
                            except Exception:
                                pass

    # -------------------------------------------------------------
    # DISPLAY ANALYSIS RESULTS
    # -------------------------------------------------------------

    res = st.session_state.last_analysis

    if res:

        st.divider()

        fusion = res["fusion"]

        tone = fusion["tone"]

        combined_pct = (
            f"{fusion['combined_score'] * 100:.1f}%"
            if fusion["combined_score"] is not None
            else "N/A"
        )

        # OVERALL VERDICT BANNER
        st.markdown(
            f"""
            <div class="banner-{tone}">
              <p class="banner-title-{tone}">
                Verification Result: {fusion['verdict']}
              </p>

              <p style="margin:6px 0 4px 0; font-size:1.02rem;">
                <b>Combined Risk Score:</b> {combined_pct}
                &nbsp;|&nbsp;
                <b>Recommended Status:</b> {fusion['review_default']}
              </p>

              <p style="margin:0;">
                {fusion['summary']}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------------------------------------------------------
        # HORIZONTAL MODALITY-WISE EVIDENCE CARDS
        # All four explanations are displayed side-by-side.
        # ---------------------------------------------------------

        st.subheader("Modality-Wise Evidence Breakdown")

        v_info = res["visual_info"]
        vc_info = res["vc_sync"]

        v_tone, v_badge = score_tone(v_info["visual_score"])
        a_tone, a_badge = score_tone(res["fake_prob"])
        vc_tone, vc_badge = score_tone(vc_info["vc_score"])
        av_tone, av_badge = score_tone(vc_info["av_mismatch"])

        a_notes = [
            f"Classifier output: <b>{res['audio_label']}</b>.",
            f"Features evaluated: {res['feature_count']} MFCC/spectral descriptors.",
            "Output is a model screening estimate, not a forensic conclusion.",
        ]

        evidence_cards = [
            ("👁️ Visual Evidence (VN)", v_tone, v_badge, v_info["notes"]),
            ("🎧 Audio Evidence (AN)", a_tone, a_badge, a_notes),
            ("🗣️ Voice-Cloning Indicator", vc_tone, vc_badge, vc_info["vc_notes"]),
            ("🔗 Audio-Visual Sync (AVN)", av_tone, av_badge, vc_info["av_notes"]),
        ]

        evidence_cols = st.columns(4, gap="medium")
        for col, (heading, card_tone, badge_text, notes) in zip(evidence_cols, evidence_cards):
            bullet_html = "".join(f"<li>{note}</li>" for note in notes)
            with col:
                st.markdown(
                    f"""
                    <div class="mod-card mod-{card_tone}">
                        <h4>{heading}</h4>
                        <span class="pill pill-{card_tone}">{badge_text}</span>
                        <ul>{bullet_html}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ---------------------------------------------------------
        # EXPLAINABLE EVIDENCE INSPECTOR
        # ---------------------------------------------------------

        st.subheader(
            "Explainable Evidence Inspector"
        )

        tab_audio, tab_video, tab_probs = st.tabs(
            [
                "Waveform & Mel Spectrogram",
                "Sampled Video Frames & Lip-Motion Timeline",
                "Model Class Scores & Metadata",
            ]
        )

        # AUDIO TAB

        with tab_audio:

            if res["audio_bytes"]:

                try:

                    (
                        _,
                        _,
                        fig_wave,
                        fig_mel,
                    ) = make_audio_plots(
                        res["audio_bytes"]
                    )

                    st.pyplot(
                        fig_wave,
                        width="stretch",
                    )

                    st.pyplot(
                        fig_mel,
                        width="stretch",
                    )

                    plt.close(fig_wave)
                    plt.close(fig_mel)

                except Exception as exc:

                    st.warning(
                        f"Could not render audio plots: {exc}"
                    )

            else:

                st.warning(
                    "No audio track was found in this video."
                )

        # VIDEO TAB

        with tab_video:

            if v_info["frames"]:

                st.write(
                    f"Resolution: **{v_info['resolution']}** "
                    f"• FPS: **{v_info['fps']}** "
                    f"• Duration: **{v_info['duration_sec']}s**"
                )

                cols = st.columns(4)

                for idx, frame in enumerate(
                    v_info["frames"][:8]
                ):

                    ts_lbl = (
                        v_info["timestamps"][idx]
                        if idx < len(v_info["timestamps"])
                        else 0.0
                    )

                    cols[idx % 4].image(
                        frame,
                        caption=f"t = {ts_lbl}s",
                        width="stretch",
                    )

                if (
                    v_info["mouth_activity"]
                    and v_info["timestamps"]
                ):

                    plt.style.use("dark_background")

                    fig_lip, ax_lip = plt.subplots(
                        figsize=(10, 2.5)
                    )

                    ax_lip.plot(
                        v_info["timestamps"][
                            :len(v_info["mouth_activity"])
                        ],
                        v_info["mouth_activity"],
                        color="#f59e0b",
                        marker="o",
                        linewidth=1.5,
                    )

                    ax_lip.set_title(
                        "Mouth / Lower-Face Movement Timeline",
                        color="#f1f5f9",
                    )

                    ax_lip.set_xlabel(
                        "Time (seconds)"
                    )

                    ax_lip.set_ylabel(
                        "Mouth ROI Variation"
                    )

                    ax_lip.grid(alpha=0.2)

                    fig_lip.tight_layout()

                    st.pyplot(
                        fig_lip,
                        width="stretch",
                    )

                    plt.close(fig_lip)

            else:

                st.info(
                    "No video frames available "
                    "(audio-only upload or unreadable frames)."
                )

        # MODEL SCORES TAB

        with tab_probs:

            if res["probabilities"]:

                prob_df = pd.DataFrame(
                    [
                        {
                            "Class": k,
                            "Probability": v,
                        }
                        for k, v in res["probabilities"].items()
                    ]
                )

                st.bar_chart(
                    prob_df.set_index("Class")
                )

            st.json(
                {
                    "file_name": res["filename"],
                    "media_type": (
                        "Video + Audio"
                        if res["is_video"]
                        else "Audio"
                    ),
                    "resolution": v_info["resolution"],
                    "duration_sec": v_info["duration_sec"],
                    "face_detection_ratio": v_info["face_ratio"],
                    "analysed_at": res["timestamp"],
                }
            )

        # ---------------------------------------------------------
        # HUMAN REVIEW AND REPORT DOWNLOAD
        # ---------------------------------------------------------

        st.subheader(
            "Human-in-the-Loop Verification"
        )

        review_options = [
            "Not required",
            "Pending",
            "Reviewed",
            "Inconclusive",
        ]

        saved_status = (
            st.session_state.review_status_map.get(
                res["filename"],
                fusion["review_default"],
            )
        )

        chosen_status = st.selectbox(
            "Reviewer decision (recorded independently of automated prediction):",
            review_options,
            index=(
                review_options.index(saved_status)
                if saved_status in review_options
                else 1
            ),
        )

        st.session_state.review_status_map[
            res["filename"]
        ] = chosen_status

        export_payload = {
            "file_name": res["filename"],
            "timestamp": res["timestamp"],
            "overall_assessment": fusion["verdict"],
            "combined_score": fusion["combined_score"],
            "review_status": chosen_status,
            "modality_scores": {
                "visual_score": v_info["visual_score"],
                "audio_fake_score": res["fake_prob"],
                "voice_cloning_indicator": vc_info["vc_score"],
                "audio_visual_mismatch": vc_info["av_mismatch"],
            },
            "disclaimer": (
                "Screening output for research/educational demonstration; "
                "not forensic or legal proof."
            ),
        }

        st.download_button(
            "⬇️ Download Full TrustLens Evidence Report (JSON)",
            data=json.dumps(
                export_payload,
                indent=2,
            ),
            file_name=(
                f"trustlens_report_"
                f"{Path(res['filename']).stem}.json"
            ),
            mime="application/json",
        )


# ---------------------------------------------------------------------
# DATASET EXPLORER
# ---------------------------------------------------------------------

elif page == "Dataset Explorer":

    render_hero()

    st.subheader("Dataset Explorer")

    st.write(
        f"Dataset directory: `{DATASET_ROOT}`"
    )

    if inventory.empty:

        st.warning(
            "No indexed media files found. "
            "Check `DATASET_ROOT` in `config.py`."
        )

    else:

        labels = (
            inventory["Label"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.upper()
        )

        counts = (
            labels.value_counts()
            .rename_axis("Label")
            .reset_index(name="Files")
        )

        x1, x2, x3 = st.columns(3)

        x1.metric(
            "Total Indexed Files",
            len(inventory),
        )

        x2.metric(
            "REAL",
            int((labels == "REAL").sum()),
        )

        x3.metric(
            "FAKE",
            int((labels == "FAKE").sum()),
        )

        st.bar_chart(
            counts.set_index("Label")
        )

        st.dataframe(
            inventory,
            width="stretch",
            hide_index=True,
        )


# ---------------------------------------------------------------------
# EXPLAINABLE AI
# ---------------------------------------------------------------------

elif page == "Explainable AI":

    render_hero()

    st.subheader(
        "Model Feature Importance & Explainability"
    )

    if model is None:

        st.warning(
            model_error
            or "Run `python train.py` before viewing feature importance."
        )

    else:

        estimator = model

        if hasattr(model, "named_steps"):

            for step in reversed(
                list(model.named_steps.values())
            ):

                if hasattr(step, "feature_importances_"):

                    estimator = step
                    break

        if hasattr(estimator, "feature_importances_"):

            importances = np.asarray(
                estimator.feature_importances_
            )

            names = list(
                model_feature_names or FEATURE_NAMES
            )

            if len(names) != len(importances):

                names = [
                    f"Feature {i + 1}"
                    for i in range(len(importances))
                ]

            imp_df = (
                pd.DataFrame(
                    {
                        "Feature": names,
                        "Importance": importances,
                    }
                )
                .sort_values(
                    "Importance",
                    ascending=False,
                )
                .head(20)
            )

            st.bar_chart(
                imp_df.set_index("Feature")
            )

            st.dataframe(
                imp_df,
                width="stretch",
                hide_index=True,
            )

        else:

            st.info(
                "Loaded estimator does not expose "
                "`feature_importances_`."
            )


# ---------------------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------------------

elif page == "Model Evaluation":

    render_hero()

    st.subheader(
        "Training & Held-Out Evaluation Metrics"
    )

    if not metrics:

        st.warning(
            f"Metrics file not found at `{METRICS_PATH}`. "
            "Run `python train.py` first."
        )

    else:

        metric_items = []

        for key, value in metrics.items():

            if (
                isinstance(value, (int, float))
                and any(
                    w in key.lower()
                    for w in (
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                    )
                )
            ):

                disp = (
                    value * 100
                    if value <= 1.0
                    else value
                )

                metric_items.append(
                    (
                        key.replace("_", " ").title(),
                        disp,
                    )
                )

        if metric_items:

            cols = st.columns(
                min(len(metric_items), 4)
            )

            for idx, (name, val) in enumerate(
                metric_items
            ):

                cols[idx % len(cols)].metric(
                    name,
                    f"{val:.2f}%",
                )

        st.json(metrics)


# ---------------------------------------------------------------------
# ABOUT TRUSTLENS
# ---------------------------------------------------------------------

elif page == "About TrustLens":

    render_hero()

    st.subheader("About TrustLens")

    st.markdown(
        """
        **TrustLens: Explainable Multimodal Deepfake Detection and
        Digital Trust Protection** is an AVTENet-inspired student
        mini-project prototype developed at the Department of
        Computer Science and Engineering (Artificial Intelligence),
        Maharaja Institute of Technology Mysore.

        - **Visual Branch (VN):** Face ROI detection, frame-level
          sharpness/frequency screening, and sampled frame display.

        - **Audio Branch (AN):** MFCC and spectral feature
          classification via your trained model (`train.py`).

        - **Voice-Cloning Indicator:** Acoustic prosody/energy
          and spectral flatness screening reported cautiously
          as a synthetic-speech indicator.

        - **Audio-Visual Consistency (AVN):** Basic comparison
          between lower-face movement and speech energy.

        - **Uncertainty & Human Review:** Flags conflicting or
          borderline cases as `Uncertain - review needed`
          for manual inspection.

        **Important:** TrustLens is a student research prototype.
        Its visual, voice-cloning, and synchronization scores are
        screening indicators and should not be treated as verified
        forensic conclusions.
        """
    )
