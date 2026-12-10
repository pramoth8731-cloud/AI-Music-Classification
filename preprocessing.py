"""Audio loading, noise reduction, normalisation and segmentation."""
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import uniform_filter

from src.config import (
    HOP_LENGTH, MAX_DURATION, MIN_DURATION, N_FFT, SAMPLE_RATE,
    SEGMENT_HOP_SECONDS, SEGMENT_SECONDS, SILENCE_RMS_THRESHOLD,
    SUPPORTED_EXTENSIONS,
)


class AudioError(Exception):
    """Raised when an audio file is invalid, unreadable, too short or silent."""


def load_audio(path):
    """Load an audio file as mono float32 at SAMPLE_RATE. Raises AudioError."""
    p = Path(path)
    if not p.exists():
        raise AudioError(f"File not found: {p.name}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioError(f"Unsupported format '{p.suffix}'. Use WAV or MP3.")
    try:
        y, sr = librosa.load(str(p), sr=SAMPLE_RATE, mono=True, duration=MAX_DURATION)
    except Exception as exc:  # decoder errors come in many shapes
        raise AudioError(
            f"Could not decode '{p.name}'. The file may be corrupted, or an MP3 "
            f"decoder (ffmpeg) is missing. ({exc.__class__.__name__})"
        ) from exc
    y = np.nan_to_num(np.asarray(y, dtype=np.float32))
    if y.size < MIN_DURATION * sr:
        raise AudioError(f"Audio is too short ({y.size / sr:.2f}s). Minimum is {MIN_DURATION:.0f}s.")
    if float(np.max(np.abs(y))) < 1e-4:
        raise AudioError("Audio appears to be silent.")
    return y, sr


def reduce_noise(y, sr=SAMPLE_RATE, noise_percentile=10, strength=1.0):
    """Spectral-gating noise reduction.

    The quietest frames are used as a noise profile; the profile is subtracted
    from the spectrum with a smoothed gain mask. If the recording has no
    noise-only moments (quiet frames are almost as loud as the loud ones), the
    estimate would be unreliable, so the signal is returned unchanged.

    Returns (cleaned_signal, applied: bool).
    """
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    if mag.shape[1] < 8:
        return y, False
    energy = mag.mean(axis=0)
    n_noise = max(2, int(mag.shape[1] * noise_percentile / 100))
    quiet = np.argsort(energy)[:n_noise]
    loud_ref = np.percentile(energy, 90) + 1e-10
    if energy[quiet].mean() / loud_ref > 0.5:
        return y, False
    noise_mean = mag[:, quiet].mean(axis=1, keepdims=True)
    noise_std = mag[:, quiet].std(axis=1, keepdims=True)
    floor = noise_mean + strength * noise_std
    gain = np.clip(1.0 - floor / (mag + 1e-10), 0.1, 1.0)
    gain = uniform_filter(gain, size=(3, 3))
    cleaned = librosa.istft(stft * gain, hop_length=HOP_LENGTH, length=len(y))
    return np.nan_to_num(cleaned).astype(np.float32), True


def normalize_audio(y, target_peak=0.95):
    """Peak-normalise the signal so that loudness does not influence features."""
    peak = float(np.max(np.abs(y)))
    if peak < 1e-8:
        return y
    return (y / peak * target_peak).astype(np.float32)


def preprocess_audio(path):
    """Full preprocessing: load -> noise reduction -> normalise -> trim silence.

    Returns a dict with the raw and processed signals and some metadata.
    """
    raw, sr = load_audio(path)
    cleaned, applied = reduce_noise(raw, sr)
    processed = normalize_audio(cleaned)
    trimmed, _ = librosa.effects.trim(processed, top_db=40)
    if trimmed.size >= MIN_DURATION * sr:
        processed = trimmed
    return {
        "raw": raw,
        "processed": processed,
        "sr": sr,
        "duration": float(len(raw) / sr),
        "noise_reduction_applied": bool(applied),
    }


def segment_audio(y, sr=SAMPLE_RATE):
    """Split audio into fixed-length overlapping segments (frames of analysis).

    Returns (segments[n, seg_len], start_times_in_seconds[n]). Silent segments
    are dropped. Raises AudioError if nothing audible remains.
    """
    seg_len = int(SEGMENT_SECONDS * sr)
    hop = int(SEGMENT_HOP_SECONDS * sr)
    if len(y) < seg_len:
        y = np.pad(y, (0, seg_len - len(y)))
    starts = list(range(0, len(y) - seg_len + 1, hop))
    if starts[-1] + seg_len < len(y) and (len(y) - starts[-1] - hop) > seg_len * 0.5:
        starts.append(len(y) - seg_len)  # keep the tail of the recording
    segments, times = [], []
    for s in starts:
        seg = y[s:s + seg_len]
        if float(np.sqrt(np.mean(seg ** 2))) >= SILENCE_RMS_THRESHOLD:
            segments.append(seg)
            times.append(s / sr)
    if not segments:
        raise AudioError("No audible segments found - the audio is (almost) silent.")
    return np.stack(segments).astype(np.float32), np.asarray(times)
