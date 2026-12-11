"""Shared paths, classes and audio/feature constants."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Dataset"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

for _d in (DATASET_DIR, MODELS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CLASSES = ["Piano", "Guitar", "Violin", "Flute", "Drums"]
SUPPORTED_EXTENSIONS = {".wav", ".mp3"}

# Audio preprocessing & segmentation parameters
SAMPLE_RATE = 22050
MIN_DURATION = 1.0
MAX_DURATION = 30.0
SEGMENT_SECONDS = 2.0
SEGMENT_HOP_SECONDS = 1.0
SILENCE_RMS_THRESHOLD = 0.01

# Frame-level feature extraction parameters (35 features/frame)
N_MFCC = 20
N_FFT = 2048
HOP_LENGTH = 512

# Reproducibility & saved artifact paths
RANDOM_STATE = 42
KNN_MODEL_PATH = MODELS_DIR / "knn_model.joblib"
RNN_MODEL_PATH = MODELS_DIR / "rnn_model.keras"
RNN_SCALER_PATH = MODELS_DIR / "rnn_scaler.npz"
RNN_HISTORY_PATH = MODELS_DIR / "rnn_history.json"
FEATURE_CACHE_PATH = MODELS_DIR / "features_cache.npz"
METRICS_PATH = MODELS_DIR / "metrics.json"
SPLIT_PATH = MODELS_DIR / "split.json"
