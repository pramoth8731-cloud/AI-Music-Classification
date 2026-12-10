"""Copy audio from a downloaded dataset into Dataset/<Instrument>/.

Two layouts are supported:

  --layout folders   SOURCE contains sub-folders named like the instruments
                     (Piano, guitar, VIOLIN ... - case-insensitive).
  --layout irmas     SOURCE is the IRMAS training folder, whose sub-folders are
                     pia (Piano), gac (acoustic guitar), vio (Violin), flu (Flute).

Examples:
  python import_dataset.py --source "D:/downloads/my_audio" --layout folders
  python import_dataset.py --source "D:/IRMAS-TrainingData" --layout irmas --max-per-class 300
"""
import argparse
import random
import shutil
from pathlib import Path

from src.config import CLASSES, DATASET_DIR, RANDOM_STATE, SUPPORTED_EXTENSIONS

IRMAS_MAP = {"pia": "Piano", "gac": "Guitar", "vio": "Violin", "flu": "Flute"}


def collect(source, layout):
    mapping = IRMAS_MAP if layout == "irmas" else {c.lower(): c for c in CLASSES}
    found = {c: [] for c in CLASSES}
    for folder in source.iterdir():
        if folder.is_dir() and folder.name.lower() in mapping:
            cls = mapping[folder.name.lower()]
            found[cls] += [p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--layout", choices=["folders", "irmas"], default="folders")
    ap.add_argument("--max-per-class", type=int, default=None, help="random sample size per instrument")
    args = ap.parse_args()
    if not args.source.is_dir():
        raise SystemExit(f"Source folder not found: {args.source}")

    rng = random.Random(RANDOM_STATE)
    for cls, files in collect(args.source, args.layout).items():
        if args.max_per_class and len(files) > args.max_per_class:
            files = rng.sample(files, args.max_per_class)
        dest_dir = DATASET_DIR / cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in files:
            dest = dest_dir / f.name
            n = 1
            while dest.exists():
                dest = dest_dir / f"{f.stem}_{n}{f.suffix}"
                n += 1
            shutil.copy2(f, dest)
            copied += 1
        print(f"{cls:7s}: copied {copied} file(s)" if files else f"{cls:7s}: nothing found in source")


if __name__ == "__main__":
    main()
