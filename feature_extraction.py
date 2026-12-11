"""Feature extraction (MFCC, Chroma, Spectral Centroid/Bandwidth, ZCR) and
dataset building with an on-disk cache."""
import hashlib
import random

import librosa
import numpy as np

from preprocessing import AudioError, preprocess_audio, segment_audio
from src.config import (
    CLASSES, DATASET_DIR, FEATURE_CACHE_PATH, HOP_LENGTH, N_FFT, N_MFCC,
    RANDOM_STATE, SAMPLE_RATE, SEGMENT_HOP_SECONDS, SEGMENT_SECONDS,
    SUPPORTED_EXTENSIONS,
)

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FEATURE_NAMES = (
    [f"mfcc_{i + 1}" for i in range(N_MFCC)]
    + [f"chroma_{p}" for p in PITCH_CLASSES]
    + ["spectral_centroid", "spectral_bandwidth", "zero_crossing_rate"]
)
N_FEATURES = len(FEATURE_NAMES)  # 35


class DatasetError(Exception):
    """Raised when the dataset is missing, empty or unusable for training."""


def extract_frame_features(segment, sr=SAMPLE_RATE):
    """Frame-by-frame features of one audio segment -> array (T, 35)."""
    mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    chroma = librosa.feature.chroma_stft(y=segment, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    centroid = librosa.feature.spectral_centroid(y=segment, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(segment, frame_length=N_FFT, hop_length=HOP_LENGTH)
    t = min(m.shape[1] for m in (mfcc, chroma, centroid, bandwidth, zcr))
    feats = np.vstack([mfcc[:, :t], chroma[:, :t], centroid[:, :t], bandwidth[:, :t], zcr[:, :t]])
    return np.nan_to_num(feats.T).astype(np.float32)


def extract_segment_features(segments, sr=SAMPLE_RATE):
    """Features for many segments -> array (n_segments, T, 35)."""
    return np.stack([extract_frame_features(s, sr) for s in segments]).astype(np.float32)


def summarize_sequences(x_seq):
    """Collapse time: mean and std of every feature -> (n_segments, 70). Used by KNN."""
    return np.concatenate([x_seq.mean(axis=1), x_seq.std(axis=1)], axis=1)


# --------------------------------------------------------------------------
# Dataset handling
# --------------------------------------------------------------------------
def list_dataset_files(max_files_per_class=None):
    """Return [(Path, class_index)] for every supported file in Dataset/<Class>/."""
    rng = random.Random(RANDOM_STATE)
    entries = []
    for idx, cls in enumerate(CLASSES):
        folder = DATASET_DIR / cls
        files = []
        if folder.exists():
            files = sorted(p for p in folder.rglob("*")
                           if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
        if max_files_per_class and len(files) > max_files_per_class:
            files = sorted(rng.sample(files, max_files_per_class))
        entries.extend((p, idx) for p in files)
    return entries


def dataset_counts():
    """Number of audio files per instrument (for dashboards)."""
    counts = {}
    for cls in CLASSES:
        folder = DATASET_DIR / cls
        counts[cls] = 0 if not folder.exists() else sum(
            1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    return counts


def _signature(entries):
    h = hashlib.md5()
    h.update(f"{SAMPLE_RATE}|{SEGMENT_SECONDS}|{SEGMENT_HOP_SECONDS}|{N_MFCC}|{N_FFT}|{HOP_LENGTH}".encode())
    for p, idx in entries:
        st = p.stat()
        h.update(f"{p.relative_to(DATASET_DIR).as_posix()}:{st.st_size}:{int(st.st_mtime)}:{idx}".encode())
    return h.hexdigest()


def build_dataset(force=False, max_files_per_class=None, progress=None):
    """Extract features for the whole dataset (cached until files change).

    Returns a dict:
        X_seq     (n_segments, T, 35)  frame-level feature sequences
        y         (n_segments,)        class index of each segment
        file_ids  (n_segments,)        index of the source file of each segment
        files     (n_files,)           relative path of each source file
        skipped   list[str]            files that could not be used (+ reason)
    `progress(i, total, name)` is called after every file when given.
    """
    entries = list_dataset_files(max_files_per_class)
    if not entries:
        raise DatasetError(
            "The Dataset folder has no audio files. Add WAV/MP3 files to "
            "Dataset/<Instrument>/ first (see README).")
    sig = _signature(entries)
    if not force and FEATURE_CACHE_PATH.exists():
        try:
            with np.load(FEATURE_CACHE_PATH, allow_pickle=False) as z:
                if str(z["signature"]) == sig:
                    return {"X_seq": z["X_seq"], "y": z["y"], "file_ids": z["file_ids"],
                            "files": z["files"], "skipped": [str(s) for s in z["skipped"]]}
        except Exception:
            pass  # corrupted cache -> rebuild

    x_list, y_list, id_list, files, skipped = [], [], [], [], []
    total = len(entries)
    for i, (path, label) in enumerate(entries, start=1):
        rel = path.relative_to(DATASET_DIR).as_posix()
        try:
            pre = preprocess_audio(path)
            segs, _ = segment_audio(pre["processed"], pre["sr"])
            feats = extract_segment_features(segs, pre["sr"])
        except AudioError as exc:
            skipped.append(f"{rel}: {exc}")
        except Exception as exc:
            skipped.append(f"{rel}: unexpected error ({exc.__class__.__name__}: {exc})")
        else:
            files.append(rel)
            x_list.append(feats)
            y_list.append(np.full(len(feats), label, dtype=np.int64))
            id_list.append(np.full(len(feats), len(files) - 1, dtype=np.int64))
        if progress:
            progress(i, total, rel)

    if not x_list:
        raise DatasetError("None of the dataset files could be processed. First problems: "
                           + "; ".join(skipped[:3]))
    data = {
        "X_seq": np.concatenate(x_list), "y": np.concatenate(y_list),
        "file_ids": np.concatenate(id_list), "files": np.array(files),
        "skipped": skipped,
    }
    FEATURE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURE_CACHE_PATH, signature=np.array(sig), X_seq=data["X_seq"], y=data["y"],
        file_ids=data["file_ids"], files=data["files"],
        skipped=np.array(skipped, dtype=str))
    return data
