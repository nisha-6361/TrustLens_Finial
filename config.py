
from pathlib import Path

# Existing dataset on your computer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset"
# Main project folders
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
UPLOAD_DIR = PROJECT_ROOT / "uploads"

MODEL_PATH = MODEL_DIR / "trustlens_audio_model.joblib"
METRICS_PATH = REPORT_DIR / "training_metrics.json"
INVENTORY_PATH = REPORT_DIR / "dataset_inventory.csv"

# Supported audio files
AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".aac"
}

# Audio processing settings
SAMPLE_RATE = 22050
CLIP_SECONDS = 5
N_MFCC = 40

# Create required folders automatically
for folder in [MODEL_DIR, REPORT_DIR, UPLOAD_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
