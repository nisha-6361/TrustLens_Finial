"""
TRUSTLENS — Explainable Multimodal & Audio-First Deepfake Investigation Dashboard

Run from the project root:
    python -m streamlit run app.py

Uses your trained audio model from train.py alongside visual frame/face
inspection, synthetic-speech/voice-cloning acoustic indicators, and
audio-visual lip-motion consistency checks. All outputs are screening
indicators for research/education, not forensic or legal proof.
"""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from config import (
    DATASET_ROOT,
    MODEL_PATH,
    METRICS_PATH,
    INVENTORY_PATH,
    UPLOAD_DIR,
    AUDIO_EXTENSIONS,
)

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# Disable OpenCL to prevent GPU cleanup errors

# OpenCV setup
cv2 = None

try:
    import cv2
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    print("OpenCV loaded successfully")
except Exception as e:
    cv2 = None
   
from trustlens.features import extract_from_bytes, FEATURE_NAMES

# Optional advanced forensic modules.
# Import only from the trustlens package (the modules are located in trustlens/).
try:
    from trustlens.features import analyze_audio_forensics
except ImportError:
    analyze_audio_forensics = None

try:
    from trustlens.video_forensics import analyze_video_forensics
except ImportError:
    analyze_video_forensics = None




st.markdown("""
<style>

/* ===== TRUSTLENS DARK BLUE THEME ===== */

:root {
    color-scheme: dark;
    --tl-bg: #071426;
    --tl-panel: #102746;
    --tl-panel-2: #153354;
    --tl-panel-3: #1B3D63;
    --tl-border: #31577F;
    --tl-text: #F4F8FF;
    --tl-muted: #C4D4E8;
    --tl-accent: #3B82F6;
    --tl-accent-hover: #2563EB;
}

/* Main background and text */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main, .block-container {
    background: var(--tl-bg) !important;
    color: var(--tl-text) !important;
}

.stApp p, .stApp label, .stApp span,
.stApp li, .stApp div,
.stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp h5, .stApp h6 {
    color: var(--tl-text);
}

[data-testid="stCaptionContainer"],
.stCaption, .muted {
    color: var(--tl-muted) !important;
}

/* Sidebar */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background: #0D2039 !important;
}

section[data-testid="stSidebar"] * {
    color: var(--tl-text) !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: var(--tl-panel) !important;
    border: 1px solid var(--tl-border) !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    margin-bottom: 7px !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: var(--tl-panel-3) !important;
}

/* Hero header */
.hero {
    background: linear-gradient(
        120deg, #102746 0%, #173B65 58%, #102746 100%
    ) !important;
    border: 1px solid #3B6592;
    border-radius: 18px;
    padding: 26px 28px;
    margin: 4px 0 22px 0;
    box-shadow: 0 10px 28px rgba(0,0,0,0.20);
}

.hero-kicker {
    color: #9FC5F5 !important;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.hero-title {
    color: #FFFFFF !important;
    font-size: 2.35rem;
    font-weight: 800;
    margin: 8px 0;
}

.hero-subtitle {
    color: #D7E6F8 !important;
    font-size: 1rem;
    line-height: 1.65;
}

/* Cards, forms and expanders */
.section-card, .mod-card,
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stForm"],
details,
[data-testid="stExpander"] {
    background: var(--tl-panel) !important;
    color: var(--tl-text) !important;
    border: 1px solid var(--tl-border) !important;
    border-radius: 14px !important;
}

.section-card, .mod-card {
    padding: 18px 20px;
    margin-bottom: 16px;
}

.section-card *, .mod-card * {
    color: var(--tl-text) !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] details {
    background: var(--tl-panel) !important;
    color: var(--tl-text) !important;
}

/* Result banners */
.banner-safe, .banner-warn, .banner-danger {
    background: var(--tl-panel) !important;
    color: var(--tl-text) !important;
    border: 1px solid var(--tl-border) !important;
    border-radius: 14px !important;
    padding: 18px !important;
}

.banner-title-safe, .banner-title-warn,
.banner-title-danger {
    color: #FFFFFF !important;
    font-weight: 800;
    font-size: 1.15rem;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
div[data-testid="stFileUploader"] button,
button[kind="primary"],
button[kind="secondary"] {
    background: var(--tl-accent) !important;
    color: #FFFFFF !important;
    border: 1px solid #75A8F5 !important;
    border-radius: 10px !important;
    min-height: 42px;
    padding: 9px 17px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
div[data-testid="stFileUploader"] button:hover {
    background: var(--tl-accent-hover) !important;
    border-color: #B7D4FF !important;
    color: #FFFFFF !important;
}

/* Text inputs and text areas */
.stApp input, .stApp textarea,
[data-baseweb="input"],
[data-baseweb="textarea"],
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    background: var(--tl-panel-2) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: 1px solid var(--tl-border) !important;
    border-radius: 8px !important;
    caret-color: #FFFFFF !important;
}

.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #B8CBE2 !important;
    -webkit-text-fill-color: #B8CBE2 !important;
}

/* Select boxes and dropdowns */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-baseweb="select"] > div,
[data-baseweb="input"] > div {
    background: var(--tl-panel-2) !important;
    color: #FFFFFF !important;
    border-color: var(--tl-border) !important;
}

[data-baseweb="select"] *,
[data-baseweb="popover"] *,
[role="listbox"], [role="option"] {
    color: #FFFFFF !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[data-baseweb="select"] ul {
    background: var(--tl-panel) !important;
    border: 1px solid var(--tl-border) !important;
}

[role="option"] {
    background: var(--tl-panel) !important;
}

[role="option"]:hover,
[aria-selected="true"] {
    background: var(--tl-panel-3) !important;
}

[data-baseweb="tag"] {
    background: #24558A !important;
    color: #FFFFFF !important;
}

/* Date picker, radio buttons and checkboxes */
[data-baseweb="calendar"],
[data-baseweb="calendar"] *,
[data-baseweb="popover"] {
    background-color: var(--tl-panel) !important;
    color: #FFFFFF !important;
}

.stApp [role="radiogroup"] label,
.stApp [data-testid="stCheckbox"] label {
    color: var(--tl-text) !important;
}

.stApp [role="radio"],
.stApp [role="checkbox"] {
    accent-color: var(--tl-accent) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    background: var(--tl-panel) !important;
    color: var(--tl-muted) !important;
    border-radius: 8px 8px 0 0 !important;
    font-weight: 700 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--tl-panel-3) !important;
    color: #FFFFFF !important;
}

div[data-baseweb="tab-highlight"] {
    background: #60A5FA !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: var(--tl-panel) !important;
    border: 1px solid var(--tl-border) !important;
    border-radius: 13px !important;
    padding: 15px !important;
}

div[data-testid="stMetric"] * {
    color: #FFFFFF !important;
}

/* Alerts and status messages */

/* ===== FORCE ALL STREAMLIT MESSAGE BOXES TO BLUE ===== */

/* Success, info, warning and error message containers */
.stApp div[data-testid="stAlert"],
.stApp div[data-testid="stAlert"] > div,
.stApp div[data-testid="stNotification"],
.stApp div[data-testid="stException"],
.stApp [data-baseweb="notification"],
.stApp [role="alert"] {
    background-color: #102746 !important;
    background: #102746 !important;
    color: #FFFFFF !important;
    border: 1px solid #31577F !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

/* Remove pale backgrounds from inner message elements */
.stApp div[data-testid="stAlert"] *,
.stApp div[data-testid="stNotification"] *,
.stApp div[data-testid="stException"] *,
.stApp [data-baseweb="notification"] *,
.stApp [role="alert"] * {
    color: #FFFFFF !important;
    border-color: #31577F !important;
}

/* Streamlit exception and traceback panels */
.stApp div[data-testid="stException"] pre,
.stApp div[data-testid="stException"] code,
.stApp div[data-testid="stAlert"] pre,
.stApp div[data-testid="stAlert"] code {
    background-color: #0B1B30 !important;
    color: #EAF2FF !important;
}

/* Keep icons visible */
.stApp div[data-testid="stAlert"] svg,
.stApp div[data-testid="stNotification"] svg {
    color: #60A5FA !important;
    fill: #60A5FA !important;
}

}

/* File uploader */

/* ===== FORCE UPLOADER DROPZONE TO DARK BLUE ===== */

/* Main white rectangle */
.stApp [data-testid="stFileUploaderDropzone"],
.stApp [data-testid="stFileUploaderDropzone"]:hover,
.stApp [data-testid="stFileUploaderDropzone"] > div,
.stApp [data-testid="stFileUploader"] section {
    background: #102746 !important;
    background-color: #102746 !important;
    background-image: none !important;
    border: 1px solid #4776AA !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

/* Make inner areas transparent so blue shows through */
.stApp [data-testid="stFileUploaderDropzone"] * {
    background-color: transparent !important;
    color: #FFFFFF !important;
}

/* Keep the Upload button blue */
.stApp [data-testid="stFileUploader"] button {
    background: #3B82F6 !important;
    background-color: #3B82F6 !important;
    color: #FFFFFF !important;
    border: 1px solid #75A8F5 !important;
    border-radius: 10px !important;
}

/* File uploader instructions */
.stApp [data-testid="stFileUploader"] small,
.stApp [data-testid="stFileUploader"] p,
.stApp [data-testid="stFileUploader"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Remove white pseudo-element backgrounds */
.stApp [data-testid="stFileUploaderDropzone"]::before,
.stApp [data-testid="stFileUploaderDropzone"]::after {
    background: #102746 !important;
}


/* ===== FULL BLUE UPLOAD BOX ===== */

.stApp [data-testid="stFileUploader"],
.stApp [data-testid="stFileUploader"] > div,
.stApp [data-testid="stFileUploader"] section,
.stApp [data-testid="stFileUploaderDropzone"],
.stApp [data-testid="stFileUploaderDropzone"] > div,
.stApp [data-testid="stFileUploaderDropzone"] > div > div {
    background: #102746 !important;
    background-color: #102746 !important;
    color: #FFFFFF !important;
    border: 1px solid #4776AA !important;
    border-radius: 12px !important;
}

/* Upload instructions and file information */
.stApp [data-testid="stFileUploader"] *,
.stApp [data-testid="stFileUploaderDropzone"] * {
    color: #FFFFFF !important;
}

/* Upload buttons */
.stApp [data-testid="stFileUploader"] button {
    background: #3B82F6 !important;
    color: #FFFFFF !important;
    border: 1px solid #75A8F5 !important;
    border-radius: 9px !important;
}

/* Hover */
.stApp [data-testid="stFileUploader"] button:hover {
    background: #2563EB !important;
}


/* All text inside uploader */
.stApp [data-testid="stFileUploader"] *,
.stApp [data-testid="stFileUploaderDropzone"] * {
    color: #FFFFFF !important;
}

/* Browse and upload buttons */
.stApp [data-testid="stFileUploader"] button {
    background: #3B82F6 !important;
    color: #FFFFFF !important;
    border: 1px solid #75A8F5 !important;
    border-radius: 9px !important;
}

/* Hover effect */
.stApp [data-testid="stFileUploader"] button:hover {
    background: #2563EB !important;
}

/* Upload icon */
.stApp [data-testid="stFileUploader"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

/* Make uploader file-size and supported-format text visible */
.stApp [data-testid="stFileUploader"] small,
.stApp [data-testid="stFileUploader"] p,
.stApp [data-testid="stFileUploader"] span,
.stApp [data-testid="stFileUploader"] label,
.stApp [data-testid="stFileUploaderDropzoneInstructions"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Keep the upload information area dark blue */
.stApp [data-testid="stFileUploader"] {
    background-color: #102746 !important;
    color: #FFFFFF !important;
}

/* Tables and dataframes */
div[data-testid="stDataFrame"],
div[data-testid="stTable"],
[data-testid="stDataFrame"] > div {
    background: var(--tl-panel) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--tl-border) !important;
    border-radius: 10px !important;
}

div[data-testid="stTable"] table,
div[data-testid="stTable"] th,
div[data-testid="stTable"] td {
    background: var(--tl-panel) !important;
    color: #FFFFFF !important;
    border-color: var(--tl-border) !important;
}

/* JSON and code blocks */
div[data-testid="stJson"],
div[data-testid="stJson"] *,
.stCode, pre, code {
    background: var(--tl-panel) !important;
    color: #EAF2FF !important;
    border-color: var(--tl-border) !important;
}

/* Progress bars */
[data-testid="stProgress"] > div > div {
    background: var(--tl-panel-3) !important;
}

[data-testid="stProgress"] [role="progressbar"] > div {
    background: var(--tl-accent) !important;
}

/* Links and separators */
a, a:visited {
    color: #93C5FD !important;
}

hr {
    border-color: var(--tl-border) !important;
}

/* ===== FIX WHITE ALERT AND ERROR BOXES ===== */

[data-testid="stAlert"],
[data-testid="stNotification"],
[data-testid="stException"],
.stException {
    background: #102746 !important;
    color: #F4F8FF !important;
    border: 1px solid #31577F !important;
    border-radius: 12px !important;
}

/* Make all text inside these boxes readable */
[data-testid="stAlert"] *,
[data-testid="stNotification"] *,
[data-testid="stException"] *,
.stException * {
    color: #F4F8FF !important;
}

/* Dark background for error traceback/code */
[data-testid="stException"] pre,
[data-testid="stException"] code,
.stException pre,
.stException code {
    background: #0B1B30 !important;
    color: #EAF2FF !important;
}

/* Keep notification icons visible */
[data-testid="stAlert"] svg,
[data-testid="stNotification"] svg {
    fill: #60A5FA !important;
}

</style>
""", unsafe_allow_html=True)

#-------------------------------------------------------------------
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
            return None, None, {}, "The saved file does not contain a compatible trained model."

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
        "fake", "fakes", "spoof", "spoofs",
        "synthetic", "generated", "deepfake", "cloned"
    }

    real_words = {
        "real", "genuine", "bonafide", "bona_fide",
        "authentic", "human", "original"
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

                rows.append({
                    "Filename": file.name,
                    "Type": "VIDEO" if file.suffix.lower() in VIDEO_EXTS else "AUDIO",
                    "Path": str(file),
                    "Label": label,
                    "Size_MB": round(
                        file.stat().st_size / (1024 * 1024), 3
                    ),
                })

    return pd.DataFrame(rows)


def extract_wav_bytes_from_video(video_path: Path) -> bytes | None:
    """Extract 16 kHz mono WAV audio from an MP4/MOV/AVI/MKV file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_wav = Path(tmpdir) / "extracted_audio.wav"

        # 1. Try system ffmpeg first
        try:
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", "16000",
                "-f", "wav", str(out_wav),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
            if res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 44:
                return out_wav.read_bytes()
        except Exception:
            pass

        # 2. Fallback: imageio_ffmpeg binary if installed via pip
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe, "-y", "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", "16000",
                "-f", "wav", str(out_wav),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
            if res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 44:
                return out_wav.read_bytes()
        except Exception:
            pass

        # 3. Fallback: librosa/audioread directly on the video file
        try:
            sig, sr = librosa.load(str(video_path), sr=16000, mono=True)
            if sig is not None and sig.size > 0:
                import soundfile as sf
                buf = io.BytesIO()
                sf.write(buf, sig, sr, format="WAV")
                return buf.getvalue()
        except Exception:
            pass

    return None


def analyze_video_visuals(video_path: Path, max_frames: int = 48) -> dict:
    """
    Visual Network (VN) screening & lip-motion trajectory extraction
    for MP4/MOV/AVI/MKV files.
    """
    if cv2 is None:
        return {
            "available": False,
            "visual_score": None,
            "face_ratio": 0.0,
            "duration_sec": 0.0,
            "resolution": "Unknown",
            "fps": 0.0,
            "notes": ["OpenCV is not installed; visual inspection skipped."],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
            "frame_risks": [],
            "suspicious_segments": [],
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
            "frame_risks": [],
            "suspicious_segments": [],
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = float(total_frames / fps) if fps > 0 and total_frames > 0 else 0.0

    if total_frames <= 0:
        cap.release()
        return {
            "available": False,
            "visual_score": None,
            "face_ratio": 0.0,
            "duration_sec": duration,
            "resolution": f"{w}x{h}",
            "fps": fps,
            "notes": ["Video contains zero readable frames."],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
            "frame_risks": [],
            "suspicious_segments": [],
        }

    indices = np.linspace(0, max(total_frames - 1, 0), num=min(max_frames, total_frames), dtype=int)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    frames_rgb = []
    timestamps = []
    mouth_activity = []
    sharpness_vals = []
    hf_ratios = []
    faces_found = 0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        ts = round(float(idx / fps), 2) if fps > 0 else 0.0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(48, 48))
        roi_gray = gray
        if len(faces) > 0:
            faces_found += 1
            fx, fy, fw, fh = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
            roi_gray = gray[fy : fy + fh, fx : fx + fw]
            mouth_roi = roi_gray[int(0.62 * fh) : int(0.92 * fh), int(0.22 * fw) : int(0.78 * fw)]
            mouth_val = float(np.std(mouth_roi)) if mouth_roi.size > 0 else 0.0
            cv2.rectangle(rgb, (fx, fy), (fx + fw, fy + fh), (239, 68, 68), 3)
            cv2.putText(
                rgb, "Face ROI", (fx, max(20, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (239, 68, 68), 2,
            )
        else:
            mouth_val = float(np.std(gray[int(0.6 * gray.shape[0]) :, :]))

        lap_var = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
        sharpness_vals.append(lap_var)

        f_shift = np.fft.fftshift(np.fft.fft2(cv2.resize(roi_gray, (128, 128)).astype(np.float32)))
        mag = np.abs(f_shift) + 1e-6
        ch, cw = mag.shape[0] // 2, mag.shape[1] // 2
        yg, xg = np.ogrid[: mag.shape[0], : mag.shape[1]]
        dist = np.sqrt((xg - cw) ** 2 + (yg - ch) ** 2)
        hf_ratios.append(float(np.sum(mag[dist > 36]) / (np.sum(mag) + 1e-6)))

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
            "resolution": f"{w}x{h}",
            "fps": fps,
            "notes": ["Unable to extract frames for visual screening."],
            "frames": [],
            "timestamps": [],
            "mouth_activity": [],
            "frame_risks": [],
            "suspicious_segments": [],
        }

    face_ratio = faces_found / len(frames_rgb)
    sharp_jitter = float(np.std(sharpness_vals) / (np.mean(sharpness_vals) + 1e-6))
    hf_mean = float(np.mean(hf_ratios))

    jitter_risk = float(np.clip((sharp_jitter - 0.35) / 0.85, 0.0, 1.0))
    hf_risk = float(np.clip(abs(hf_mean - 0.32) / 0.25, 0.0, 1.0))
    visual_score = float(np.clip(0.55 * jitter_risk + 0.45 * hf_risk, 0.08, 0.92))

    # Time-localised screening: compare each sampled frame with this video's
    # own median texture/frequency profile. This is a heuristic anomaly flag,
    # not a trained frame-level deepfake classifier.
    sharp_arr = np.asarray(sharpness_vals, dtype=float)
    hf_arr = np.asarray(hf_ratios, dtype=float)

    def robust_deviation(values):
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = max(1.4826 * mad, float(np.std(values)) * 0.25, 1e-6)
        return np.clip(np.abs(values - median) / (4.0 * scale), 0.0, 1.0)

    sharp_dev = robust_deviation(sharp_arr)
    hf_dev = robust_deviation(hf_arr)
    frame_risks = np.clip(0.55 * sharp_dev + 0.45 * hf_dev, 0.0, 1.0)

    # A threshold is used to shortlist frames for human inspection.
    suspicious_flags = frame_risks >= 0.75
    suspicious_segments = []
    flagged_indices = np.where(suspicious_flags)[0].tolist()
    if flagged_indices:
        groups = [[flagged_indices[0]]]
        for frame_index in flagged_indices[1:]:
            if frame_index <= groups[-1][-1] + 1:
                groups[-1].append(frame_index)
            else:
                groups.append([frame_index])

        if len(timestamps) > 1:
            sample_gap = float(np.median(np.diff(timestamps)))
        else:
            sample_gap = 0.0

        for group in groups:
            first_i, last_i = group[0], group[-1]
            start_sec = max(0.0, float(timestamps[first_i]) - sample_gap / 2)
            end_sec = min(duration, float(timestamps[last_i]) + sample_gap / 2)
            suspicious_segments.append({
                "start_sec": round(start_sec, 2),
                "end_sec": round(end_sec, 2),
                "peak_risk": round(float(np.max(frame_risks[group])), 3),
                "frame_indices": group,
            })

    notes = [
        f"Face detected in {face_ratio:.0%} of {len(frames_rgb)} sampled frames.",
        f"Facial texture sharpness jitter: {sharp_jitter:.2f} | High-freq ratio: {hf_mean:.2f}.",
        "Time ranges are heuristic visual-anomaly candidates and require human review.",
    ]
    if face_ratio < 0.25:
        notes.append("Low face visibility; visual findings have higher uncertainty.")
    elif visual_score >= 0.55:
        notes.append("Frame-level facial texture/boundary inconsistencies detected.")
    else:
        notes.append("Facial texture & frame transitions appear consistent.")

    if suspicious_segments:
        notes.append(f"{len(suspicious_segments)} potential time interval(s) shortlisted for review.")
    else:
        notes.append("No sampled interval crossed the visual-anomaly review threshold.")

    return {
        "available": True,
        "visual_score": round(visual_score, 3),
        "face_ratio": round(face_ratio, 3),
        "duration_sec": round(duration, 2),
        "resolution": f"{w}x{h}",
        "fps": round(fps, 2),
        "notes": notes,
        "frames": frames_rgb,
        "timestamps": timestamps,
        "mouth_activity": mouth_activity,
        "frame_risks": [round(float(x), 3) for x in frame_risks],
        "suspicious_segments": suspicious_segments,
    }


def analyze_voice_cloning_and_sync(audio_bytes: bytes, mouth_activity: list[float]) -> dict:
    """
    Computes dedicated Voice-Cloning / Synthetic-Speech acoustic cues
    (spectral flatness, pitch/energy modulation, ZCR) + Audio-Visual
    lip-speech correlation when video mouth motion is available.
    """
    sig, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True, duration=30)
    if sig.size < sr * 0.4:
        return {
            "vc_score": 0.5,
            "vc_notes": ["Clip too short (<0.4s) for reliable voice-cloning screening."],
            "av_mismatch": 0.5 if mouth_activity else None,
            "av_notes": ["Insufficient duration for lip-speech synchronization check."],
        }

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=sig)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=sig)))
    rms = librosa.feature.rms(y=sig)[0]
    rms_cv = float(np.std(rms) / (np.mean(rms) + 1e-6))

    # Synthetic vocoders often show smoother energy envelopes and distinct spectral flatness
    env_uniformity = float(np.clip(1.0 - min(rms_cv, 1.3) / 1.3, 0.0, 1.0))
    flat_cue = float(np.clip(flatness / 0.12, 0.0, 1.0))
    vc_score = float(np.clip(0.55 * env_uniformity + 0.45 * flat_cue, 0.06, 0.94))

    vc_notes = [
        f"Prosody/energy variation (RMS CV): {rms_cv:.2f} | Spectral flatness: {flatness:.3f}.",
        f"Zero-crossing rate: {zcr:.3f}.",
        "Indicative synthetic-speech signal only—not definitive proof of voice cloning.",
    ]

    av_mismatch = None
    av_notes = ["No video track supplied; audio-visual sync not applicable."]
    if mouth_activity and len(mouth_activity) >= 4 and len(rms) >= 4:
        m_arr = np.asarray(mouth_activity, dtype=np.float32)
        a_arr = np.interp(
            np.linspace(0, 1, len(m_arr)),
            np.linspace(0, 1, len(rms)),
            rms,
        )
        if np.std(m_arr) > 1e-5 and np.std(a_arr) > 1e-5:
            corr = float(np.corrcoef(m_arr, a_arr)[0, 1])
            if np.isnan(corr):
                corr = 0.0
            av_mismatch = float(np.clip((0.35 - corr) / 0.75, 0.06, 0.94))
            av_notes = [
                f"Lip-motion vs. speech-energy correlation: {corr:.2f}.",
                "Note: dubbing, compression, or head motion can also cause timing mismatch.",
            ]
        else:
            av_mismatch = 0.5
            av_notes = ["Low mouth/speech variance; synchronization check inconclusive."]

    return {
        "vc_score": round(vc_score, 3),
        "vc_notes": vc_notes,
        "av_mismatch": round(av_mismatch, 3) if av_mismatch is not None else None,
        "av_notes": av_notes,
    }


def extract_feature_vector(audio_bytes: bytes) -> np.ndarray:
    result = extract_from_bytes(audio_bytes)
    vector = np.asarray(result, dtype=np.float64).reshape(1, -1)
    if not np.isfinite(vector).all():
        raise ValueError("Audio feature extraction produced invalid numeric values.")
    return vector


def predict_audio(model, audio_bytes: bytes):
    vector = extract_feature_vector(audio_bytes)
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and vector.shape[1] != int(expected):
        raise ValueError(
            f"Feature mismatch: model expects {expected} features, "
            f"but extractor returned {vector.shape[1]}. Retrain with `python train.py`."
        )

    prediction = model.predict(vector)[0]
    probability = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]
        classes = list(getattr(model, "classes_", []))
        if classes:
            probability = {str(lbl): float(prob) for lbl, prob in zip(classes, probabilities)}

    label_text = str(prediction).upper()
    if label_text in {"1", "FAKE", "SPOOF", "SYNTHETIC"}:
        label_text = "FAKE"
    elif label_text in {"0", "REAL", "GENUINE", "BONAFIDE"}:
        label_text = "REAL"

    return label_text, probability, vector


def probability_for_fake(probability: dict | None):
    if not probability:
        return None
    for key, value in probability.items():
        if key.upper() in {"1", "FAKE", "SPOOF", "SYNTHETIC"}:
            return float(value)
    return None


def fuse_multimodal_decision(
    audio_fake_prob: float | None,
    vc_score: float | None,
    visual_score: float | None,
    av_mismatch: float | None,
) -> dict:
    """
    Combine available screening scores and explicitly recommend human review.
    Scores are heuristic screening indicators, not calibrated forensic probabilities.
    """
    branches = {}
    weights = {}

    if audio_fake_prob is not None:
        branches["Audio Model"] = float(audio_fake_prob)
        weights["Audio Model"] = 0.40
    if vc_score is not None:
        branches["Voice Cloning"] = float(vc_score)
        weights["Voice Cloning"] = 0.25
    if visual_score is not None:
        branches["Visual"] = float(visual_score)
        weights["Visual"] = 0.20
    if av_mismatch is not None:
        branches["Audio-Visual Sync"] = float(av_mismatch)
        weights["Audio-Visual Sync"] = 0.15

    def result(score, verdict, tone, required, reason, summary):
        return {
            "combined_score": round(float(score), 3) if score is not None else None,
            "verdict": verdict,
            "tone": tone,
            "review_default": "Required" if required else "Not required",
            "human_review_required": bool(required),
            "review_reason": reason,
            "summary": summary,
        }

    if not branches:
        return result(
            None, "Uncertain - review needed", "warn", True,
            "No usable modality scores were available. Human inspection is required.",
            "TrustLens could not obtain sufficient evidence for an automated screening assessment.",
        )

    weight_sum = sum(weights.values())
    combined = sum(branches[k] * (weights[k] / weight_sum) for k in branches)
    vals = list(branches.values())
    spread = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
    borderline = abs(combined - 0.50) < 0.08

    if spread > 0.45 or borderline:
        return result(
            combined, "Uncertain - review needed", "warn", True,
            "The available modality indicators conflict or the combined score is near the decision boundary. Human verification is recommended.",
            "The evidence is not sufficiently consistent for a confident screening conclusion.",
        )
    if combined >= 0.55:
        return result(
            combined, "Potentially manipulated", "danger", True,
            "The combined screening indicators suggest possible manipulation. A human reviewer should inspect the media and supporting evidence.",
            "Potential manipulation indicators were found. This is a screening result, not proof.",
        )
    return result(
        combined, "Likely authentic", "safe", False,
        "The available screening indicators appear more consistent with authentic media. Additional human review is not automatically recommended; review can still be performed.",
        "The available indicators appear largely consistent with authentic media. Automated screening cannot guarantee authenticity.",
    )


def make_audio_plots(audio_bytes: bytes):
    signal, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050, mono=True, duration=30)
    if signal.size == 0:
        raise ValueError("The audio track appears to be empty.")

    plt.style.use("dark_background")
    fig_wave, ax = plt.subplots(figsize=(10, 2.5))
    times = np.arange(len(signal)) / sr
    ax.plot(times, signal, color="#38bdf8", linewidth=0.65)
    ax.set_title("Extracted Speech Waveform", color="#f1f5f9")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.18)
    fig_wave.tight_layout()

    mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig_mel, ax2 = plt.subplots(figsize=(10, 3.0))
    image = librosa.display.specshow(
        mel_db, sr=sr, x_axis="time", y_axis="mel", cmap="magma", ax=ax2
    )
    ax2.set_title("Mel Spectrogram (Acoustic Frequency Evidence)", color="#f1f5f9")
    fig_mel.colorbar(image, ax=ax2, format="%+2.0f dB")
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
          <div class="hero-kicker">AVTENet-Inspired Multimodal Screening • Student Research Prototype</div>
          <div class="hero-title">🛡️ TrustLens</div>
          <div class="hero-subtitle">
            Explainable Multimodal Deepfake Detection &amp; Digital Trust Protection —
            supporting MP4 video + audio investigation, voice-cloning indicators, and uncertainty-aware reporting.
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

model, model_feature_names, embedded_metrics, model_error = load_model_bundle()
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
        label_visibility="visible"
    )

    feature_info = {
        "Dashboard": "📊 View project overview and system statistics.",
        "Media Investigation (Video & Audio)": "🎬 Upload media and analyse deepfake indicators.",
        "Dataset Explorer": "📁 Explore indexed REAL, FAKE and UNKNOWN files.",
        "Explainable AI": "🧠 Understand which audio features influence the model.",
        "Model Evaluation": "📈 View model performance and evaluation metrics.",
        "About TrustLens": "ℹ️ Learn about the project and its technology."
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
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### ⚙️ SYSTEM STATUS")

    
     
    if model is not None:
        st.markdown("""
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
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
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
        """, unsafe_allow_html=True)
   

    
# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------

if page == "Dashboard":
    render_hero()
    st.subheader("System Overview")

    total_files = len(inventory)
    real_count = int((inventory["Label"].astype(str).str.upper() == "REAL").sum()) if not inventory.empty and "Label" in inventory else 0
    fake_count = int((inventory["Label"].astype(str).str.upper() == "FAKE").sum()) if not inventory.empty and "Label" in inventory else 0
    unknown_count = max(total_files - real_count - fake_count, 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Media Files", total_files)
    c2.metric("REAL Labelled", real_count)
    c3.metric("FAKE Labelled", fake_count)
    c4.metric("UNKNOWN Labelled", unknown_count)

    # Latest analysed video: show time-localised visual anomaly candidates.
    latest = st.session_state.last_analysis

    if latest and latest.get("is_video"):
        latest_visual = latest.get("visual_info", {})
        st.markdown("### 🎯 Latest Video — Suspicious Time Range Review")
        st.caption(f"Video: {latest.get('filename', 'Uploaded video')} | Analysed: {latest.get('timestamp', '')}")
        segments = latest_visual.get("suspicious_segments", [])
        if segments:
            segment_rows = [
                {
                    "Start Time (sec)": item["start_sec"],
                    "End Time (sec)": item["end_sec"],
                    "Peak Visual Anomaly Indicator": f"{item['peak_risk'] * 100:.1f}%",
                }
                for item in segments
            ]
            st.dataframe(pd.DataFrame(segment_rows), hide_index=True, width="stretch")
            choices = [
                f"{i + 1}. {item['start_sec']:.2f}s – {item['end_sec']:.2f}s"
                for i, item in enumerate(segments)
            ]
            selected_label = st.selectbox("Select a time range to inspect:", choices, key="dashboard_segment_choice")
            selected_index = choices.index(selected_label)
            selected_segment = segments[selected_index]
            if st.button("▶ View Selected Suspicious Time Range", key="dashboard_view_segment"):
                st.session_state["show_dashboard_segment"] = selected_index
            if st.session_state.get("show_dashboard_segment") == selected_index:
                st.write(f"**Reviewing {selected_segment['start_sec']:.2f}s to {selected_segment['end_sec']:.2f}s**")
                for frame_index in selected_segment.get("frame_indices", []):
                    if frame_index < len(latest_visual.get("frames", [])):
                        frame_time = latest_visual["timestamps"][frame_index]
                        st.image(
                            latest_visual["frames"][frame_index],
                            caption=f"Potential visual anomaly candidate at {frame_time:.2f} seconds",
                            width=360,
                        )
            st.warning("These are visual-anomaly candidates from sampled frames, not confirmed deepfake timestamps. Please inspect the video manually.")
        else:
            st.info("No sampled time interval crossed the current visual-anomaly review threshold. This does not prove the video is authentic.")
    else:
        st.info("Upload and analyse a video in Media Investigation. Its latest time-range results will appear here on the Dashboard.")

    st.markdown("### Multimodal Screening Architecture")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="section-card">
              <h3>🎬 MP4 Video &amp; Visual Evidence (VN)</h3>
              <p class="muted">Accepts MP4, MOV, AVI, and MKV files, extracts the audio stream
              for deepfake classification, detects facial ROIs, and inspects frame-level
              sharpness &amp; frequency artifacts.</p>
            </div>
            <div class="section-card">
              <h3>🎙️ Voice-Cloning &amp; Synthetic Speech</h3>
              <p class="muted">Combines your trained MFCC/spectral classifier with prosody,
              energy modulation, and spectral flatness indicators to flag synthetic speech.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="section-card">
              <h3>🔗 Audio-Visual Consistency (AVN)</h3>
              <p class="muted">Compares lower-face mouth opening variation across sampled
              frames against the extracted speech energy envelope to flag timing mismatches.</p>
            </div>
            <div class="section-card">
              <h3>⚖️ Uncertainty &amp; Human Review</h3>
              <p class="muted">Color-coded verdicts distinguish <b>Likely authentic</b> (Green),
              <b>Potentially manipulated</b> (Red), and <b>Uncertain - review needed</b> (Amber).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model_error:
        st.warning(model_error)


# ---------------------------------------------------------------------
# MEDIA INVESTIGATION (VIDEO & AUDIO)
# ---------------------------------------------------------------------

elif page == "Media Investigation (Video & Audio)":
    render_hero()
    st.subheader("Upload MP4 Video or Audio for Multimodal Verification")
    st.write("Supported formats: **MP4, MOV, AVI, MKV** (video + audio) and **WAV, MP3, FLAC, OGG, M4A, AAC** (audio).")

    uploaded = st.file_uploader(
        "Drag & drop or choose a video/audio file",
        type=["mp4", "mov", "avi", "mkv", "wav", "mp3", "flac", "ogg", "m4a", "aac"],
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

        st.caption(f"File: **{uploaded.name}** • Type: **{'Video' if is_video else 'Audio'}** • Size: **{len(raw_bytes) / (1024 * 1024):.2f} MB**")

        if st.button("🔍 Run TrustLens Multimodal Analysis", type="primary", width="stretch"):
            if model is None:
                st.error("No trained audio model found. Run `python train.py` first.")
            else:
                with st.spinner("Extracting streams, analysing visual/acoustic cues, and fusing evidence..."):
                    temp_path = None
                    try:
                        Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
                        temp_path = Path(UPLOAD_DIR) / f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(uploaded.name).name}"
                        temp_path.write_bytes(raw_bytes)

                        if is_video:
                            visual_info = analyze_video_visuals(temp_path)
                            audio_bytes = extract_wav_bytes_from_video(temp_path)
                        else:
                            visual_info = {
                                "available": False,
                                "visual_score": None,
                                "face_ratio": 0.0,
                                "duration_sec": 0.0,
                                "resolution": "Audio-only",
                                "fps": 0.0,
                                "notes": ["Audio-only upload; visual branch not applicable."],
                                "frames": [],
                                "timestamps": [],
                                "mouth_activity": [],
                                "frame_risks": [],
                                "suspicious_segments": [],
                            }
                            audio_bytes = raw_bytes

                        # ----------------------------------------------------
                        # ADVANCED AUDIO AND VIDEO FORENSIC ANALYSIS
                        # ----------------------------------------------------
                        audio_forensics_info = {
                            "available": False,
                            "notes": ["Advanced audio forensic module is unavailable."],
                        }
                        video_forensics_info = {
                            "available": False,
                            "notes": ["Advanced video forensic module is unavailable."],
                        }

                        if audio_bytes is not None and analyze_audio_forensics is not None:
                            try:
                                audio_forensics_info = analyze_audio_forensics(
                                    audio_bytes, window_seconds=0.5
                                )
                            except Exception as forensic_error:
                                audio_forensics_info = {
                                    "available": False,
                                    "notes": [f"Audio forensic analysis failed: {forensic_error}"],
                                }
                        elif audio_bytes is not None:
                            audio_forensics_info["notes"] = [
                                "Could not import analyze_audio_forensics. Check the trustlens/features.py module."
                            ]

                        if is_video and analyze_video_forensics is not None:
                            try:
                                video_forensics_info = analyze_video_forensics(
                                    temp_path, interval_seconds=1.0, max_frames=300
                                )
                            except Exception as forensic_error:
                                video_forensics_info = {
                                    "available": False,
                                    "notes": [f"Video forensic analysis failed: {forensic_error}"],
                                }
                        elif is_video:
                            video_forensics_info["notes"] = [
                                "Could not import analyze_video_forensics. Check trustlens/video_forensics.py."
                            ]

                        if audio_bytes is None:
                            audio_label = "NO_AUDIO"
                            probabilities = None
                            fake_prob = None
                            feat_count = 0
                            vc_sync = {
                                "vc_score": None,
                                "vc_notes": ["No audio track detected inside this video file."],
                                "av_mismatch": None,
                                "av_notes": ["Audio-visual sync unavailable without an audio stream."],
                            }
                        else:
                            audio_label, probabilities, feat_vec = predict_audio(model, audio_bytes)
                            fake_prob = probability_for_fake(probabilities)
                            if fake_prob is None:
                                fake_prob = 0.80 if audio_label == "FAKE" else 0.20
                            feat_count = int(feat_vec.shape[1])
                            vc_sync = analyze_voice_cloning_and_sync(
                                audio_bytes, visual_info.get("mouth_activity", [])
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
                            "audio_forensics": audio_forensics_info,
                            "video_forensics": video_forensics_info,
                            "fusion": fusion,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        }
                        st.success("Multimodal analysis completed.")
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")
                        st.exception(exc)
                    finally:
                        if temp_path and temp_path.exists():
                            try:
                                temp_path.unlink()
                            except Exception:
                                pass

    res = st.session_state.last_analysis
    if res:
        st.divider()
        fusion = res["fusion"]
        tone = fusion["tone"]
        combined_pct = f"{fusion['combined_score'] * 100:.1f}%" if fusion["combined_score"] is not None else "N/A"

        # 1. Color-Coded Overall Verdict Banner
        st.markdown(
            f"""
            <div class="banner-{tone}">
              <p class="banner-title-{tone}">Verification Result: {fusion['verdict']}</p>
              <p style="margin:6px 0 4px 0; font-size:1.02rem;">
                <b>Combined Risk Score:</b> {combined_pct} &nbsp;|&nbsp;
                <b>Recommended Status:</b> {fusion.get('review_default', 'Required')}
              </p>
              <p class="muted" style="margin:0;">{fusion['summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Color-Coded Modality-Wise Evidence Cards (2 x 2 layout)
        st.subheader("Modality-Wise Evidence Breakdown")

        v_info = res["visual_info"]
        vc_info = res["vc_sync"]

        c_visual, c_audio = st.columns(2, gap="medium")
        v_tone, v_badge = score_tone(v_info["visual_score"])
        a_tone, a_badge = score_tone(res["fake_prob"])

        with c_visual:
            v_bullets = "".join(f"<li>{n}</li>" for n in v_info["notes"])
            st.markdown(
                f"""
                <div class="mod-card mod-{v_tone}">
                  <h4>👁️ Visual Evidence (VN)</h4>
                  <span class="pill pill-{v_tone}">{v_badge}</span>
                  <ul class="muted" style="padding-left:18px; margin-top:6px; line-height:1.7;">{v_bullets}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        a_notes = [
            f"Classifier output: <b>{res['audio_label']}</b>.",
            f"Features evaluated: {res['feature_count']} MFCC/spectral descriptors.",
            "Trained model screening estimate.",
        ]
        with c_audio:
            a_bullets = "".join(f"<li>{n}</li>" for n in a_notes)
            st.markdown(
                f"""
                <div class="mod-card mod-{a_tone}">
                  <h4>🎧 Audio Evidence (AN)</h4>
                  <span class="pill pill-{a_tone}">{a_badge}</span>
                  <ul class="muted" style="padding-left:18px; margin-top:6px; line-height:1.7;">{a_bullets}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        c_voice, c_sync = st.columns(2, gap="medium")
        vc_tone, vc_badge = score_tone(vc_info["vc_score"])

        with c_voice:
            vc_bullets = "".join(f"<li>{n}</li>" for n in vc_info["vc_notes"])
            st.markdown(
                f"""
                <div class="mod-card mod-{vc_tone}">
                  <h4>🗣️ Voice Cloning Indicator</h4>
                  <span class="pill pill-{vc_tone}">{vc_badge}</span>
                  <ul class="muted" style="padding-left:18px; margin-top:6px; line-height:1.7;">{vc_bullets}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        av_tone, av_badge = score_tone(vc_info["av_mismatch"])
        with c_sync:
            av_bullets = "".join(f"<li>{n}</li>" for n in vc_info["av_notes"])
            st.markdown(
                f"""
                <div class="mod-card mod-{av_tone}">
                  <h4>🔗 Audio-Visual Sync (AVN)</h4>
                  <span class="pill pill-{av_tone}">{av_badge}</span>
                  <ul class="muted" style="padding-left:18px; margin-top:6px; line-height:1.7;">{av_bullets}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 3. Upgraded Visual, Lip-Sync & Acoustic Evidence Tabs
        st.subheader("Explainable Evidence Inspector")
        tab_audio, tab_video, tab_probs = st.tabs([
            "Waveform & Mel Spectrogram",
            "Sampled Video Frames & Lip-Motion Timeline",
            "Model Class Scores & Metadata",
        ])

        with tab_audio:
            if res["audio_bytes"]:
                try:
                    _, _, fig_wave, fig_mel = make_audio_plots(res["audio_bytes"])
                    st.pyplot(fig_wave, width="stretch")
                    st.pyplot(fig_mel, width="stretch")
                    plt.close(fig_wave)
                    plt.close(fig_mel)
                except Exception as exc:
                    st.warning(f"Could not render audio plots: {exc}")
            else:
                st.warning("No audio track was found in this video.")

        with tab_video:
            if v_info["frames"]:
                st.write(f"Resolution: **{v_info['resolution']}** • FPS: **{v_info['fps']}** • Duration: **{v_info['duration_sec']}s**")
                cols = st.columns(4)
                for idx, frame in enumerate(v_info["frames"][:8]):
                    ts_lbl = v_info["timestamps"][idx] if idx < len(v_info["timestamps"]) else 0.0
                    cols[idx % 4].image(frame, caption=f"t = {ts_lbl}s", width="stretch")

                st.markdown("#### Potentially Suspicious Time Ranges")
                video_segments = v_info.get("suspicious_segments", [])
                if video_segments:
                    for seg_no, segment in enumerate(video_segments, start=1):
                        st.write(
                            f"**Candidate {seg_no}: {segment['start_sec']:.2f}s – "
                            f"{segment['end_sec']:.2f}s** | Peak indicator: "
                            f"{segment['peak_risk'] * 100:.1f}%"
                        )
                        for frame_index in segment.get("frame_indices", []):
                            if frame_index < len(v_info["frames"]):
                                st.image(
                                    v_info["frames"][frame_index],
                                    caption=f"Sampled frame at {v_info['timestamps'][frame_index]:.2f}s",
                                    width=320,
                                )
                else:
                    st.info("No sampled interval crossed the visual-anomaly review threshold.")
                st.caption("Time ranges are heuristic visual-anomaly candidates, not proof of manipulation.")

                if v_info["mouth_activity"] and v_info["timestamps"]:
                    plt.style.use("dark_background")
                    fig_lip, ax_lip = plt.subplots(figsize=(10, 2.5))
                    ax_lip.plot(
                        v_info["timestamps"][: len(v_info["mouth_activity"])],
                        v_info["mouth_activity"],
                        color="#f59e0b",
                        marker="o",
                        linewidth=1.5,
                    )
                    ax_lip.set_title("Mouth / Lower-Face Movement Timeline", color="#f1f5f9")
                    ax_lip.set_xlabel("Time (seconds)")
                    ax_lip.set_ylabel("Mouth ROI Variation")
                    ax_lip.grid(alpha=0.2)
                    fig_lip.tight_layout()
                    st.pyplot(fig_lip, width="stretch")
                    plt.close(fig_lip)
            else:
                st.info("No video frames available (audio-only upload or unreadable frames).")

        with tab_probs:
            if res["probabilities"]:
                prob_df = pd.DataFrame(
                    [{"Class": k, "Probability": v} for k, v in res["probabilities"].items()]
                )
                st.bar_chart(prob_df.set_index("Class"))
            st.json({
                "file_name": res["filename"],
                "media_type": "Video + Audio" if res["is_video"] else "Audio",
                "resolution": v_info["resolution"],
                "duration_sec": v_info["duration_sec"],
                "face_detection_ratio": v_info["face_ratio"],
                "analysed_at": res["timestamp"],
            })

        # --------------------------------------------------------------
        # ADVANCED FORENSIC RESULTS - MEDIA INVESTIGATION PRESENTATION
        # --------------------------------------------------------------
        st.divider()
        st.markdown("## 🔬 Advanced Forensic Analysis")
        st.caption("Detailed audio/video screening indicators for presentation and human review. Scores are heuristic indicators, not proof of manipulation.")
        # --------------------------------------------------------------
        # ADVANCED FORENSIC RESULTS
        # --------------------------------------------------------------
        if res:
            audio_forensics = res.get("audio_forensics", {})
            video_forensics = res.get("video_forensics", {})

            st.markdown("### 🎧 Audio Forensics")
            if audio_forensics.get("available", False):
                audio_col1, audio_col2 = st.columns(2)
                with audio_col1:
                    st.metric("Audio Duration", f"{audio_forensics.get('duration_sec', 0):.2f} sec")
                with audio_col2:
                    st.metric("Audio Sample Rate", f"{audio_forensics.get('sample_rate', 0)} Hz")

                audio_times = audio_forensics.get("timestamps", [])
                audio_scores = audio_forensics.get("anomaly_scores", [])
                if len(audio_times) > 0 and len(audio_times) == len(audio_scores):
                    audio_chart_df = pd.DataFrame({
                        "Time (seconds)": audio_times,
                        "Anomaly Score": audio_scores,
                    }).set_index("Time (seconds)")
                    st.markdown("#### 📈 Audio Anomaly Score Over Time")
                    st.line_chart(audio_chart_df)

                audio_segments = audio_forensics.get("suspicious_segments", [])
                if audio_segments:
                    st.markdown("#### ⚠️ Suspicious Audio Segments")
                    st.dataframe(pd.DataFrame(audio_segments), width="stretch", hide_index=True)
                else:
                    st.info("No suspicious audio segments were returned by this module.")

                audio_notes = audio_forensics.get("notes", [])
                if audio_notes:
                    with st.expander("Audio Forensic Notes"):
                        for note in audio_notes:
                            st.write(f"• {note}")
            else:
                st.warning("Advanced audio forensic analysis is unavailable.")
                for note in audio_forensics.get("notes", []):
                    st.write(note)

            if res.get("is_video"):
                st.markdown("### 🎥 Video Forensics")
                if video_forensics.get("available", False):
                    vcol1, vcol2, vcol3 = st.columns(3)
                    with vcol1:
                        st.metric("Video Duration", f"{video_forensics.get('duration_sec', 0):.2f} sec")
                    with vcol2:
                        st.metric("Sampled Frames", video_forensics.get("sampled_frame_count", 0))
                    with vcol3:
                        st.metric("Face Visibility Ratio", f"{video_forensics.get('face_visibility_ratio', 0) * 100:.1f}%")

                    video_segments = video_forensics.get("suspicious_segments", [])
                    if video_segments:
                        st.markdown("#### ⚠️ Suspicious Video Time Ranges")
                        st.dataframe(pd.DataFrame(video_segments), width="stretch", hide_index=True)
                    else:
                        st.info("No suspicious video segments were returned by this module.")

                    video_frames = video_forensics.get("frames", [])
                    if video_frames:
                        st.markdown("#### 🖼️ Sampled Video Frame Evidence")
                        frame_rows = []
                        for frame in video_frames[:50]:
                            frame_rows.append({
                                "Frame": frame.get("frame_index"),
                                "Timestamp (sec)": frame.get("timestamp_sec"),
                                "Face Count": frame.get("face_count"),
                                "Sharpness": frame.get("sharpness"),
                                "Brightness": frame.get("brightness"),
                                "Anomaly Score": frame.get("anomaly_score"),
                                "Suspicious": frame.get("suspicious"),
                            })
                        st.dataframe(pd.DataFrame(frame_rows), width="stretch", hide_index=True)
                        for frame in video_frames[:5]:
                            preview = frame.get("preview")
                            if preview is not None:
                                st.image(
                                    preview,
                                    caption=f"Frame {frame.get('frame_index')} at {frame.get('timestamp_sec')} seconds",
                                    width=350,
                                )

                    video_notes = video_forensics.get("notes", [])
                    if video_notes:
                        with st.expander("Video Forensic Notes"):
                            for note in video_notes:
                                st.write(f"• {note}")
                else:
                    st.warning("Advanced video forensic analysis is unavailable.")
                    for note in video_forensics.get("notes", []):
                        st.write(note)
            st.divider()


        # 4. AI Human-Verification Recommendation + Independent Reviewer Status
        st.subheader("Human-in-the-Loop Verification")

        if fusion.get("human_review_required", True):
            st.warning(
                "**AI recommendation: HUMAN VERIFICATION REQUIRED**\\n\\n"
                + fusion.get("review_reason", fusion.get("summary", "Manual review is recommended."))
            )
        else:
            st.success(
                "**AI recommendation: HUMAN VERIFICATION NOT REQUIRED**\\n\\n"
                + fusion.get("review_reason", fusion.get("summary", "No additional review is automatically recommended."))
            )

        st.markdown("### Human Reviewer Status")
        st.caption(
            "This is the human reviewer's record, separate from the AI recommendation. "
            "It remains Pending until a person actually reviews the media."
        )

        review_options = ["Pending", "Reviewed", "Inconclusive"]
        saved_status = st.session_state.review_status_map.get(res["filename"], "Pending")
        chosen_status = st.selectbox(
            "Reviewer decision:",
            review_options,
            index=review_options.index(saved_status) if saved_status in review_options else 0,
            key=f"review_status_{Path(res['filename']).stem}",
        )
        st.session_state.review_status_map[res["filename"]] = chosen_status

        export_payload = {
            "project": "TrustLens",
            "file_name": res["filename"],
            "timestamp": res["timestamp"],
            "overall_assessment": fusion["verdict"],
            "combined_score": fusion["combined_score"],
            "ai_human_verification_required": fusion.get("human_review_required", True),
            "ai_review_reason": fusion.get("review_reason", fusion.get("summary", "")),
            "human_reviewer_status": chosen_status,
            "potential_visual_anomaly_time_ranges": v_info.get("suspicious_segments", []),
            "modality_scores": {
                "visual_score": v_info.get("visual_score"),
                "audio_fake_score": res.get("fake_prob"),
                "voice_cloning_indicator": vc_info.get("vc_score"),
                "audio_visual_mismatch": vc_info.get("av_mismatch"),
            },
            "disclaimer": (
                "TrustLens provides research/educational screening indicators. "
                "Automated scores are not forensic or legal proof."
            ),
        }

        st.markdown("### Download Investigation Report")
        json_bytes = json.dumps(export_payload, indent=2, ensure_ascii=False).encode("utf-8")
        safe_stem = Path(res["filename"]).stem

        # Create a formatted PDF report. ReportLab is an optional dependency.
        pdf_bytes = None
        pdf_error = None
        try:
            from reportlab.lib import colors
            from reportlab.lib.enums import TA_CENTER
            from reportlab.lib.pagesizes import letter
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from xml.sax.saxutils import escape as xml_escape

            pdf_buffer = io.BytesIO()
            pdf_doc = SimpleDocTemplate(
                pdf_buffer, pagesize=letter,
                rightMargin=0.55 * inch, leftMargin=0.55 * inch,
                topMargin=0.55 * inch, bottomMargin=0.55 * inch,
            )
            styles = getSampleStyleSheet()
            title_style = ParagraphStyle(
                "TLTitle", parent=styles["Title"], fontSize=20,
                alignment=TA_CENTER, textColor=colors.HexColor("#17365D"),
                spaceAfter=6,
            )
            heading_style = ParagraphStyle(
                "TLHeading", parent=styles["Heading2"], fontSize=12,
                textColor=colors.HexColor("#17365D"), spaceBefore=12, spaceAfter=6,
            )
            body_style = ParagraphStyle(
                "TLBody", parent=styles["BodyText"], fontSize=9, leading=12,
            )

            def pdf_cell(value):
                if value is None:
                    value = "Not available"
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                return Paragraph(xml_escape(str(value)), body_style)

            story = [
                Paragraph("TRUSTLENS", title_style),
                Paragraph("Multimodal Deepfake Investigation Report", body_style),
                Spacer(1, 14),
                Paragraph("1. Investigation Summary", heading_style),
            ]
            summary_rows = [
                ["Field", "Result"],
                ["File name", pdf_cell(res["filename"])],
                ["Analysis time", pdf_cell(res["timestamp"])],
                ["Overall assessment", pdf_cell(fusion["verdict"])],
                ["Combined screening score", pdf_cell(
                    f"{fusion['combined_score'] * 100:.1f}%" if fusion["combined_score"] is not None else "N/A"
                )],
                ["AI recommends human verification", pdf_cell(
                    "REQUIRED" if fusion.get("human_review_required", True) else "NOT REQUIRED"
                )],
                ["Human reviewer status", pdf_cell(chosen_status)],
            ]
            summary_table = Table(summary_rows, colWidths=[2.2 * inch, 4.8 * inch], repeatRows=1)
            summary_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#E8EEF5")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C5D0DC")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story.extend([summary_table, Paragraph("2. Verification Explanation", heading_style)])
            story.append(Paragraph(xml_escape(fusion.get("review_reason", fusion.get("summary", ""))), body_style))
            story.append(Paragraph("3. Modality-Wise Evidence", heading_style))
            modality_rows = [
                ["Modality", "Screening score"],
                ["Visual evidence", pdf_cell(v_info.get("visual_score"))],
                ["Audio evidence", pdf_cell(res.get("fake_prob"))],
                ["Voice-cloning indicator", pdf_cell(vc_info.get("vc_score"))],
                ["Audio-visual mismatch", pdf_cell(vc_info.get("av_mismatch"))],
            ]
            modality_table = Table(modality_rows, colWidths=[3.5 * inch, 3.5 * inch], repeatRows=1)
            modality_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C5D0DC")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story.extend([modality_table, Paragraph("4. Visual Anomaly Time Ranges", heading_style)])
            story.append(pdf_cell(v_info.get("suspicious_segments", [])))
            story.extend([
                Paragraph("5. Disclaimer", heading_style),
                Paragraph(xml_escape(export_payload["disclaimer"]), body_style),
                Spacer(1, 14),
                Paragraph("Generated by TrustLens - Explainable Multimodal Deepfake Investigation Dashboard", body_style),
            ])
            pdf_doc.build(story)
            pdf_bytes = pdf_buffer.getvalue()
            pdf_buffer.close()
        except ImportError:
            pdf_error = "PDF support is not installed. Run: python -m pip install reportlab"
        except Exception as exc:
            pdf_error = f"Could not create PDF report: {exc}"

        report_col_json, report_col_pdf = st.columns(2)
        with report_col_json:
            st.download_button(
                "⬇️ Download JSON Report",
                data=json_bytes,
                file_name=f"TrustLens_{safe_stem}_Report.json",
                mime="application/json",
                use_container_width=True,
            )
        with report_col_pdf:
            if pdf_bytes:
                st.download_button(
                    "⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"TrustLens_{safe_stem}_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.info(pdf_error or "PDF generation is unavailable.")


# ---------------------------------------------------------------------
# DATASET EXPLORER
# ---------------------------------------------------------------------

elif page == "Dataset Explorer":
    render_hero()
    st.subheader("Dataset Explorer")
    st.write(f"Dataset directory: `{DATASET_ROOT}`")

    if inventory.empty:
        st.warning("No indexed media files found. Check `DATASET_ROOT` in `config.py`.")
    else:
        labels = inventory["Label"].fillna("UNKNOWN").astype(str).str.upper()
        counts = labels.value_counts().rename_axis("Label").reset_index(name="Files")
        x1, x2, x3 = st.columns(3)
        x1.metric("Total Indexed Files", len(inventory))
        x2.metric("REAL", int((labels == "REAL").sum()))
        x3.metric("FAKE", int((labels == "FAKE").sum()))
        st.bar_chart(counts.set_index("Label"))
        st.dataframe(inventory, width="stretch", hide_index=True)


# ---------------------------------------------------------------------
# EXPLAINABLE AI
# ---------------------------------------------------------------------

elif page == "Explainable AI":
    render_hero()
    st.subheader("Model Feature Importance & Explainability")

    if model is None:
        st.warning(model_error or "Run `python train.py` before viewing feature importance.")
    else:
        estimator = model
        if hasattr(model, "named_steps"):
            for step in reversed(list(model.named_steps.values())):
                if hasattr(step, "feature_importances_"):
                    estimator = step
                    break

        if hasattr(estimator, "feature_importances_"):
            importances = np.asarray(estimator.feature_importances_)
            names = list(model_feature_names or FEATURE_NAMES)
            if len(names) != len(importances):
                names = [f"Feature {i + 1}" for i in range(len(importances))]
            imp_df = (
                pd.DataFrame({"Feature": names, "Importance": importances})
                .sort_values("Importance", ascending=False)
                .head(20)
            )
            st.bar_chart(imp_df.set_index("Feature"))
            st.dataframe(imp_df, width="stretch", hide_index=True)
        else:
            st.info("Loaded estimator does not expose `feature_importances_`.")


# ---------------------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------------------

elif page == "Model Evaluation":
    render_hero()
    st.subheader("Training & Held-Out Evaluation Metrics")

    if not metrics:
        st.warning(f"Metrics file not found at `{METRICS_PATH}`. Run `python train.py` first.")
    else:
        metric_items = []
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and any(
                w in key.lower() for w in ("accuracy", "precision", "recall", "f1")
            ):
                disp = value * 100 if value <= 1.0 else value
                metric_items.append((key.replace("_", " ").title(), disp))

        if metric_items:
            cols = st.columns(min(len(metric_items), 4))
            for idx, (name, val) in enumerate(metric_items):
                cols[idx % len(cols)].metric(name, f"{val:.2f}%")

        st.json(metrics)


# ---------------------------------------------------------------------
# ABOUT
# ---------------------------------------------------------------------


elif page == "About TrustLens":
    render_hero()
    st.subheader("About TrustLens")
    st.markdown(
        """
        **TrustLens: Explainable Multimodal Deepfake Detection and Digital Trust Protection**
        is an AVTENet-inspired student mini-project prototype developed at the Department of
        Computer Science and Engineering (Artificial Intelligence), Maharaja Institute of Technology Mysore.

        - **Visual Branch (VN):** Face ROI detection, frame-level sharpness/frequency screening, and sampled frame display.
        - **Audio Branch (AN):** MFCC and spectral feature classification via your trained model (`train.py`).
        - **Voice-Cloning Indicator:** Acoustic prosody/energy and spectral flatness screening reported cautiously as a synthetic-speech indicator.
        - **Audio-Visual Consistency (AVN):** Correlation between lower-face mouth motion and speech energy over time.
        - **Uncertainty & Human Review:** Flags conflicting or borderline cases as `Uncertain - review needed` for manual inspection.
        """
    )