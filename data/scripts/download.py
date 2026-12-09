"""Download SST-2 and build the processed train/dev/test splits.

Usage::

    python data/scripts/download.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing import build_splits, dataset_stats  # noqa: E402

if __name__ == "__main__":
    splits = build_splits()
    print(dataset_stats(splits).to_string(index=False))
