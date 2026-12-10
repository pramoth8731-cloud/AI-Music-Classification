"""Load the trained models and classify an audio file."""
import numpy as np

from feature_extraction import (
    FEATURE_NAMES, extract_frame_features, extract_segment_features, summarize_sequences,
)
from preprocessing import preprocess_audio, segment_audio
from src.config import CLASSES, KNN_MODEL_PATH, RNN_MODEL_PATH, RNN_SCALER_PATH

_CACHE = {}


class ModelNotTrainedError(Exception):
    """Raised when a trained model file does not exist yet."""


def available_models():
    return {"KNN": KNN_MODEL_PATH.exists(), "RNN": RNN_MODEL_PATH.exists() and RNN_SCALER_PATH.exists()}


def load_knn():
    if not KNN_MODEL_PATH.exists():
        raise ModelNotTrainedError("KNN model not trained yet. Run train_knn.py.")
    stamp = KNN_MODEL_PATH.stat().st_mtime
    if _CACHE.get("knn", (None,))[0] != stamp:
        import joblib
        _CACHE["knn"] = (stamp, joblib.load(KNN_MODEL_PATH))
    return _CACHE["knn"][1]


def load_rnn():
    if not (RNN_MODEL_PATH.exists() and RNN_SCALER_PATH.exists()):
        raise ModelNotTrainedError("RNN model not trained yet. Run train_rnn.py.")
    stamp = RNN_MODEL_PATH.stat().st_mtime
    if _CACHE.get("rnn", (None,))[0] != stamp:
        from tensorflow import keras
        scaler = np.load(RNN_SCALER_PATH)
        _CACHE["rnn"] = (stamp, {"model": keras.models.load_model(RNN_MODEL_PATH),
                                 "mean": scaler["mean"], "std": scaler["std"]})
    return _CACHE["rnn"][1]


def knn_predict_proba(x_seq):
    """Class probabilities (n_segments, n_classes) from the KNN model."""
    pipe = load_knn()["pipeline"]
    proba = pipe.predict_proba(summarize_sequences(x_seq))
    full = np.zeros((len(x_seq), len(CLASSES)))
    full[:, pipe.classes_.astype(int)] = proba
    return full


def rnn_predict_proba(x_seq):
    """Class probabilities (n_segments, n_classes) from the RNN model."""
    bundle = load_rnn()
    x = (x_seq - bundle["mean"]) / bundle["std"]
    return np.asarray(bundle["model"].predict(x, batch_size=64, verbose=0))


def _model_output(seg_proba):
    file_proba = seg_proba.mean(axis=0)
    idx = int(np.argmax(file_proba))
    return {
        "label": CLASSES[idx],
        "confidence": float(file_proba[idx]),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, file_proba)},
        "segment_labels": [CLASSES[i] for i in seg_proba.argmax(axis=1)],
        "segment_confidence": [float(v) for v in seg_proba.max(axis=1)],
    }


def predict_file(path):
    """Run the whole pipeline on one file.

    Raises AudioError (bad file) or ModelNotTrainedError (no model available).
    """
    pre = preprocess_audio(path)
    segments, starts = segment_audio(pre["processed"], pre["sr"])
    x_seq = extract_segment_features(segments, pre["sr"])
    full_features = extract_frame_features(pre["processed"], pre["sr"])

    result = {
        "raw": pre["raw"], "processed": pre["processed"], "sr": pre["sr"],
        "duration": pre["duration"], "noise_reduction_applied": pre["noise_reduction_applied"],
        "n_segments": int(len(segments)), "segment_starts": [float(s) for s in starts],
        "feature_names": FEATURE_NAMES, "feature_matrix": full_features,
        "feature_mean": full_features.mean(axis=0).tolist(),
        "feature_std": full_features.std(axis=0).tolist(),
        "knn": None, "rnn": None,
    }
    for key, fn in (("knn", knn_predict_proba), ("rnn", rnn_predict_proba)):
        try:
            result[key] = _model_output(fn(x_seq))
        except ModelNotTrainedError:
            result[key] = None
        except Exception as exc:  # e.g. TensorFlow missing / corrupted model file
            result[key] = {"error": f"{exc.__class__.__name__}: {exc}"}

    ok = {k: result[k] for k in ("knn", "rnn") if result[k] and "error" not in result[k]}
    if not ok:
        raise ModelNotTrainedError(
            "No trained model is available. Train the models first "
            "(python train_knn.py and python train_rnn.py, or use Dataset Manager > Train).")
    avg = np.mean([[m["probabilities"][c] for c in CLASSES] for m in ok.values()], axis=0)
    idx = int(np.argmax(avg))
    result["final"] = {
        "label": CLASSES[idx], "confidence": float(avg[idx]),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, avg)},
        "method": "Average of KNN and RNN probabilities" if len(ok) == 2
                  else f"{next(iter(ok)).upper()} only (other model unavailable)",
    }
    result["agreement"] = (ok["knn"]["label"] == ok["rnn"]["label"]) if len(ok) == 2 else None
    return result
