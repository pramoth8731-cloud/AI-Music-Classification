"""Model evaluation: accuracy, precision, recall, F1 and confusion matrices.

Models are evaluated ONLY on the held-out test files (see src/data_utils.py),
both per segment and per file (segment probabilities averaged per recording).
Usage:  python evaluation.py
"""
import json
from datetime import datetime

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
)

import prediction
from feature_extraction import DatasetError, build_dataset
from src.config import CLASSES, METRICS_PATH
from src.data_utils import split_dataset


def compute_metrics(y_true, y_pred):
    labels = list(range(len(CLASSES)))
    out = {"accuracy": float(accuracy_score(y_true, y_pred)), "n_samples": int(len(y_true))}
    for avg in ("weighted", "macro"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                     average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out["per_class"] = {
        cls: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i, cls in enumerate(CLASSES)
    }
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def aggregate_by_file(proba, file_ids, y):
    uniq = np.unique(file_ids)
    file_proba = np.stack([proba[file_ids == u].mean(axis=0) for u in uniq])
    file_y = np.array([y[file_ids == u][0] for u in uniq])
    return file_proba, file_y


def load_metrics():
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text())
        except (OSError, ValueError):
            return {}
    return {}


def evaluate_model(name, data=None):
    """Evaluate 'KNN' or 'RNN' on the test files, store results, return them."""
    if name not in ("KNN", "RNN"):
        raise ValueError("name must be 'KNN' or 'RNN'")
    data = data or build_dataset()
    _, test_d = split_dataset(data)
    if len(test_d["y"]) == 0:
        raise DatasetError("The test set is empty.")
    fn = prediction.knn_predict_proba if name == "KNN" else prediction.rnn_predict_proba
    proba = fn(test_d["X_seq"])
    seg_pred = proba.argmax(axis=1)
    file_proba, file_y = aggregate_by_file(proba, test_d["file_ids"], test_d["y"])

    entry = {
        "segment": compute_metrics(test_d["y"], seg_pred),
        "file": compute_metrics(file_y, file_proba.argmax(axis=1)),
        "n_test_files": int(len(file_y)),
        "n_test_segments": int(len(test_d["y"])),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    metrics = load_metrics()
    metrics[name] = entry
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=1))

    try:  # store in MySQL too (optional - ignored if the database is offline)
        import database
        for level in ("file", "segment"):
            database.save_model_metrics(name, level, entry[level])
    except Exception:
        pass
    return entry


def evaluate_all():
    """Evaluate every trained model; returns the metrics dict."""
    data = build_dataset()
    for name, ok in prediction.available_models().items():
        if ok:
            evaluate_model(name, data=data)
    return load_metrics()


if __name__ == "__main__":
    results = evaluate_all()
    if not results:
        print("No trained models found. Run train_knn.py / train_rnn.py first.")
    for model, entry in results.items():
        for level in ("file", "segment"):
            m = entry[level]
            print(f"{model} [{level}-level, n={m['n_samples']}] accuracy={m['accuracy']:.3f} "
                  f"precision={m['precision_weighted']:.3f} recall={m['recall_weighted']:.3f} "
                  f"f1={m['f1_weighted']:.3f}")
