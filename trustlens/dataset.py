
from pathlib import Path
import pandas as pd

from config import AUDIO_EXTENSIONS, DATASET_ROOT
FAKE_NAMES = {
    "fake",
    "fakes",
    "spoof",
    "spoofs",
    "synthetic",
    "generated",
    "deepfake",
    "deepfakes",
    "ai_generated",
    "artificial",
    "cloned"
}

REAL_NAMES = {
    "real",
    "genuine",
    "bonafide",
    "bona_fide",
    "authentic",
    "human",
    "original"
}


def detect_label(file_path):

    # Check parent folder names, not arbitrary filename text.
    for folder in reversed(file_path.parent.parts):

        folder = folder.lower().replace(" ", "_").replace("-", "_")

        if folder in FAKE_NAMES:
            return "FAKE"

        if folder in REAL_NAMES:
            return "REAL"

    return "UNLABELLED"


def scan_dataset():

    if not Path(DATASET_ROOT).exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}"
        )

    records = []

    for file_path in Path(DATASET_ROOT).rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue

        label = detect_label(file_path)

        records.append({
            "Filename": file_path.name,
            "Path": str(file_path),
            "Label": label,
            "Size_MB": round(
                file_path.stat().st_size / (1024 * 1024), 3
            )
        })

    return pd.DataFrame(records)


def get_dataset_summary(df):

    if df.empty:
        return {
            "total": 0,
            "real": 0,
            "fake": 0,
            "unlabelled": 0
        }

    counts = df["Label"].value_counts()

    return {
        "total": len(df),
        "real": int(counts.get("REAL", 0)),
        "fake": int(counts.get("FAKE", 0)),
        "unlabelled": int(counts.get("UNLABELLED", 0))
    }
