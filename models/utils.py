"""Shared utilities: seeding, config loading, timing and a common classifier interface.

Every classifier in this project (TF-IDF, CNN, BiLSTM, Transformer, and defended
wrappers) implements :class:`TextClassifier`. Attacks only ever call
``predict_proba`` on a list of strings, which makes them *black-box* and
model-agnostic, exactly like real-world attackers querying an API.
"""
from __future__ import annotations

import json
import os
import random
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        pass


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as pretty JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o: Any) -> Any:
    """Make numpy scalars and arrays JSON-serialisable."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serializable: {type(o)}")


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Context manager measuring wall-clock seconds into ``result['seconds']``."""
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def dir_size_mb(path: str | Path) -> float:
    """Total size of the files under ``path`` in megabytes."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


class TextClassifier(ABC):
    """Common interface for all sentiment classifiers (binary: 0=negative, 1=positive)."""

    name: str = "classifier"

    @abstractmethod
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(N, 2)`` array of class probabilities."""

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Return hard labels (argmax of :meth:`predict_proba`)."""
        return self.predict_proba(texts).argmax(axis=1)

    def num_parameters(self) -> int:
        """Number of trainable parameters (0 if not meaningful)."""
        return 0


class QueryCounter(TextClassifier):
    """Wraps a classifier and counts how many sentences were sent to it.

    Used to report the *query budget* of each attack (a cost metric).
    """

    def __init__(self, model: TextClassifier) -> None:
        """Wrap `model` and start counting queries at zero."""
        self.model = model
        self.name = model.name
        self.queries = 0

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Forward to the wrapped model and add len(texts) to the query count."""
        self.queries += len(texts)
        return self.model.predict_proba(texts)

    def reset(self) -> None:
        """Reset the query count to zero."""
        self.queries = 0
