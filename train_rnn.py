"""Train the RNN (Bidirectional LSTM) on frame-level feature sequences.

Usage:  python train_rnn.py [--epochs 60] [--batch-size 32] [--max-files-per-class N]
"""
import argparse
import json
from datetime import datetime

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import evaluation
from feature_extraction import build_dataset
from src.config import CLASSES, RANDOM_STATE, RNN_HISTORY_PATH, RNN_MODEL_PATH, RNN_SCALER_PATH
from src.data_utils import split_dataset


def build_rnn(input_shape, n_classes):
    """Bi-LSTM -> LSTM -> Dense classifier over the sequence of audio frames."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Dropout(0.3),
        layers.LSTM(32),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train(epochs=60, batch_size=32, max_files_per_class=None, progress=None,
          epoch_callback=None, force_features=False):
    """Train, save and evaluate the RNN model. Returns a summary dict."""
    from tensorflow import keras

    keras.utils.set_random_seed(RANDOM_STATE)
    data = build_dataset(force=force_features, max_files_per_class=max_files_per_class,
                         progress=progress)
    train_d, _ = split_dataset(data)
    x, y, fids = train_d["X_seq"], train_d["y"], train_d["file_ids"]

    # hold out some TRAINING files for validation (still never touches the test files)
    uniq, first = np.unique(fids, return_index=True)
    try:
        _, val_files = train_test_split(uniq, test_size=0.15, stratify=y[first], random_state=RANDOM_STATE)
    except ValueError:
        _, val_files = train_test_split(uniq, test_size=0.15, random_state=RANDOM_STATE)
    val_mask = np.isin(fids, val_files)
    x_tr, y_tr, x_val, y_val = x[~val_mask], y[~val_mask], x[val_mask], y[val_mask]

    mean = x_tr.reshape(-1, x_tr.shape[-1]).mean(axis=0)
    std = x_tr.reshape(-1, x_tr.shape[-1]).std(axis=0) + 1e-8
    x_tr, x_val = (x_tr - mean) / std, (x_val - mean) / std

    present = np.unique(y_tr)
    weights = compute_class_weight("balanced", classes=present, y=y_tr)
    class_weight = {int(c): float(w) for c, w in zip(present, weights)}

    model = build_rnn(x_tr.shape[1:], len(CLASSES))
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    if epoch_callback:
        callbacks.append(keras.callbacks.LambdaCallback(
            on_epoch_end=lambda ep, logs: epoch_callback(ep + 1, epochs, dict(logs or {}))))
    history = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=epochs,
                        batch_size=batch_size, class_weight=class_weight,
                        callbacks=callbacks, verbose=0 if epoch_callback else 2)

    RNN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(RNN_MODEL_PATH)
    np.savez(RNN_SCALER_PATH, mean=mean, std=std)
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items() if k != "learning_rate" and k != "lr"}
    hist["trained_at"] = datetime.now().isoformat(timespec="seconds")
    RNN_HISTORY_PATH.write_text(json.dumps(hist))

    metrics = evaluation.evaluate_model("RNN", data=data)
    return {
        "model": "RNN", "epochs_run": len(history.history["loss"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "test_accuracy_file_level": metrics["file"]["accuracy"],
        "test_accuracy_segment_level": metrics["segment"]["accuracy"],
        "skipped_files": data["skipped"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the RNN instrument classifier")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-files-per-class", type=int, default=None)
    ap.add_argument("--rebuild-features", action="store_true")
    args = ap.parse_args()

    def cli_progress(i, total, name):
        if i % 25 == 0 or i == total:
            print(f"  features: {i}/{total} files", flush=True)

    summary = train(args.epochs, args.batch_size, args.max_files_per_class,
                    cli_progress, None, args.rebuild_features)
    print("\nRNN training finished")
    for k, v in summary.items():
        if k != "skipped_files":
            print(f"  {k}: {v}")
    if summary["skipped_files"]:
        print(f"  {len(summary['skipped_files'])} file(s) skipped, e.g. {summary['skipped_files'][0]}")
