"""Data loading and preprocessing for SST-2.

SST-2 (Socher et al., 2013, via GLUE) has 67,349 labelled training *phrases* and
872 labelled validation sentences; the official test labels are hidden. We
therefore use:

* ``train`` : GLUE train minus a stratified held-out ``dev`` split
* ``dev``   : 2,000 examples carved from train (model selection / early stopping)
* ``test``  : the 872 GLUE validation sentences (never used for any decision)

The text is already lower-cased and tokenized (e.g. ``"it 's a charming film"``),
so preprocessing is light: whitespace normalisation and a word-level vocabulary
for the non-transformer models.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from models.utils import PROJECT_ROOT

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PAD, UNK = "<pad>", "<unk>"
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lower-case and collapse whitespace. Keeps punctuation (it carries sentiment, e.g. '!')."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return _WS.sub(" ", text.strip().lower())


def tokenize(text: str) -> list[str]:
    """Whitespace tokenizer (SST-2 is pre-tokenized)."""
    return normalize_text(text).split()


def download_sst2(raw_dir: Path = RAW_DIR) -> None:
    """Download GLUE SST-2 from the Hugging Face hub into ``raw_dir`` as CSV."""
    from datasets import load_dataset

    raw_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("stanfordnlp/sst2")
    for split in ("train", "validation"):
        ds[split].to_pandas()[["sentence", "label"]].to_csv(raw_dir / f"sst2_{split}.csv", index=False)


def build_splits(dev_size: int = 2000, seed: int = 42, raw_dir: Path = RAW_DIR,
                 out_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Create train/dev/test CSVs (columns: ``text``, ``label``) and return them."""
    if not (raw_dir / "sst2_train.csv").exists():
        download_sst2(raw_dir)
    train = pd.read_csv(raw_dir / "sst2_train.csv").rename(columns={"sentence": "text"})
    test = pd.read_csv(raw_dir / "sst2_validation.csv").rename(columns={"sentence": "text"})
    for df in (train, test):
        df["text"] = df["text"].astype(str).map(normalize_text)
    train = train[train["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)

    # stratified dev split
    rng = np.random.default_rng(seed)
    dev_idx: list[int] = []
    for label, grp in train.groupby("label"):
        n = round(dev_size * len(grp) / len(train))
        dev_idx.extend(rng.choice(grp.index.to_numpy(), size=n, replace=False).tolist())
    dev = train.loc[dev_idx].reset_index(drop=True)
    train = train.drop(index=dev_idx).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "dev": dev, "test": test}
    for name, df in splits.items():
        df[["text", "label"]].to_csv(out_dir / f"{name}.csv", index=False)
    return splits


def load_splits(out_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load processed splits, building them first if needed."""
    if not (out_dir / "train.csv").exists():
        return build_splits(out_dir=out_dir)
    return {s: pd.read_csv(out_dir / f"{s}.csv", keep_default_na=False) for s in ("train", "dev", "test")}


class Vocab:
    """Word-level vocabulary mapping tokens to integer ids (0=pad, 1=unk)."""

    def __init__(self, itos: Sequence[str]) -> None:
        """Build the word->index map from an index->word list (0 = pad, 1 = unk)."""
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1, max_size: int | None = None) -> "Vocab":
        """Build from an iterable of raw texts, keeping tokens with ``freq >= min_freq``."""
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        return cls([PAD, UNK] + words)

    def __len__(self) -> int:
        """Vocabulary size."""
        return len(self.itos)

    def __contains__(self, word: str) -> bool:
        """Whether the word is in the vocabulary."""
        return word in self.stoi

    def encode(self, text: str, max_len: int) -> list[int]:
        """Token ids, truncated to ``max_len`` (at least one token, so empty input -> [unk])."""
        ids = [self.stoi.get(t, 1) for t in tokenize(text)[:max_len]]
        return ids or [1]

    def batch_encode(self, texts: Sequence[str], max_len: int) -> np.ndarray:
        """Right-padded ``(N, L)`` id matrix where L is the longest (<= max_len) sequence."""
        encoded = [self.encode(t, max_len) for t in texts]
        L = max(len(e) for e in encoded)
        out = np.zeros((len(encoded), L), dtype=np.int64)
        for i, e in enumerate(encoded):
            out[i, : len(e)] = e
        return out


def dataset_stats(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Size, class balance and length statistics per split (for the README/report)."""
    rows = []
    for name, df in splits.items():
        lens = df["text"].map(lambda t: len(t.split()))
        rows.append({
            "split": name, "n": len(df), "pos_frac": round(df["label"].mean(), 3),
            "mean_len": round(lens.mean(), 1), "median_len": int(lens.median()), "max_len": int(lens.max()),
        })
    return pd.DataFrame(rows)
