"""Train the KNN classifier on summarised (mean/std) audio features.

Usage:  python train_knn.py [--max-files-per-class N] [--rebuild-features]
"""
import argparse
from datetime import datetime

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evaluation
from feature_extraction import build_dataset, summarize_sequences
from src.config import CLASSES, KNN_MODEL_PATH
from src.data_utils import split_dataset


def train(max_files_per_class=None, progress=None, force_features=False):
    """Train, save and evaluate the KNN model. Returns a summary dict."""
    data = build_dataset(force=force_features, max_files_per_class=max_files_per_class,
                         progress=progress)
    train_d, _ = split_dataset(data)
    x_train = summarize_sequences(train_d["X_seq"])
    y_train, groups = train_d["y"], train_d["file_ids"]

    ks = [k for k in (3, 5, 7, 9, 11, 15) if k < len(x_train) * 0.5] or [1, 3]
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    grid = GridSearchCV(
        pipe,
        {"knn__n_neighbors": ks, "knn__weights": ["uniform", "distance"],
         "knn__metric": ["euclidean", "manhattan"]},
        cv=GroupKFold(n_splits=min(5, len(np.unique(groups)))),  # folds never share a file
        scoring="accuracy", n_jobs=1,
    )
    grid.fit(x_train, y_train, groups=groups)

    KNN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": grid.best_estimator_, "classes": CLASSES,
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in grid.best_params_.items()},
        "cv_accuracy": float(grid.best_score_),
        "n_train_segments": int(len(x_train)),
        "n_train_files": int(len(np.unique(groups))),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }, KNN_MODEL_PATH)

    metrics = evaluation.evaluate_model("KNN", data=data)
    return {
        "model": "KNN", "best_params": grid.best_params_, "cv_accuracy": float(grid.best_score_),
        "test_accuracy_file_level": metrics["file"]["accuracy"],
        "test_accuracy_segment_level": metrics["segment"]["accuracy"],
        "skipped_files": data["skipped"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the KNN instrument classifier")
    ap.add_argument("--max-files-per-class", type=int, default=None)
    ap.add_argument("--rebuild-features", action="store_true")
    args = ap.parse_args()

    def cli_progress(i, total, name):
        if i % 25 == 0 or i == total:
            print(f"  features: {i}/{total} files", flush=True)

    summary = train(args.max_files_per_class, cli_progress, args.rebuild_features)
    print("\nKNN training finished")
    for k, v in summary.items():
        if k != "skipped_files":
            print(f"  {k}: {v}")
    if summary["skipped_files"]:
        print(f"  {len(summary['skipped_files'])} file(s) skipped, e.g. {summary['skipped_files'][0]}")
