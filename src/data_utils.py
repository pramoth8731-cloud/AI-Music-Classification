"""Leak-free file-grouped train/test split utilities."""
import json
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, SPLIT_PATH


def _slice(data, mask):
    return {
        "X_seq": data["X_seq"][mask],
        "y": data["y"][mask],
        "file_ids": data["file_ids"][mask],
    }


def split_dataset(data, test_size=0.2):
    """Split segments by whole source file (80% train, 20% test).

    Segments from the same recording never appear in both train and test.
    """
    fids = data["file_ids"]
    y = data["y"]
    uniq, first_idx = np.unique(fids, return_index=True)
    file_labels = y[first_idx]

    if len(uniq) < 2:
        raise ValueError("At least 2 usable audio files are required for a train/test split.")

    try:
        train_files, test_files = train_test_split(
            uniq,
            test_size=test_size,
            stratify=file_labels,
            random_state=RANDOM_STATE,
        )
    except ValueError:
        train_files, test_files = train_test_split(
            uniq,
            test_size=max(1, int(round(len(uniq) * test_size))),
            random_state=RANDOM_STATE,
        )

    train_mask = np.isin(fids, train_files)
    test_mask = np.isin(fids, test_files)

    files = data.get("files")
    if files is not None:
        SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_PATH.write_text(json.dumps({
            "train_files": [str(files[int(i)]) for i in train_files],
            "test_files": [str(files[int(i)]) for i in test_files],
        }, indent=2))

    return _slice(data, train_mask), _slice(data, test_mask)
