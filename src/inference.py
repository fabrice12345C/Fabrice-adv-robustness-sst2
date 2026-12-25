"""Inference helpers: prediction with timing, word-importance explanations and live attacks.

Used by the Streamlit demo (``app.py``) and usable from the command line::

    python src/inference.py --model distilbert "a gorgeous , witty , seductive movie ."
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from models.utils import PROJECT_ROOT, TextClassifier, load_config, timer  # noqa: E402
from src.preprocessing import normalize_text  # noqa: E402

LABELS = ("negative", "positive")
MAX_CHARS = 1000


class InvalidInputError(ValueError):
    """Raised for empty, non-text or overly long inputs (shown to the demo user)."""


def validate_input(text: object) -> str:
    """Normalise and validate a user-provided sentence."""
    if not isinstance(text, str):
        raise InvalidInputError("Input must be text.")
    text = normalize_text(text)
    if not text:
        raise InvalidInputError("Please enter a non-empty sentence.")
    if len(text) > MAX_CHARS:
        raise InvalidInputError(f"Input is too long ({len(text)} characters, max {MAX_CHARS}).")
    if not any(c.isalpha() for c in text):
        raise InvalidInputError("Input must contain at least one word.")
    return tokenize_like_sst(text)


def tokenize_like_sst(text: str) -> str:
    """Match the SST-2 tokenisation the models were trained on (``don't`` -> ``do n't``)."""
    from src.attacks import ptb_style

    return ptb_style(text)


@dataclass
class Prediction:
    """Output of `predict`: label, class probabilities and latency."""
    text: str
    label: str
    confidence: float
    probs: np.ndarray
    latency_ms: float


def predict(model: TextClassifier, text: str) -> Prediction:
    """Classify one sentence and measure latency."""
    text = validate_input(text)
    with timer() as t:
        probs = model.predict_proba([text])[0]
    k = int(probs.argmax())
    return Prediction(text, LABELS[k], float(probs[k]), probs, 1000 * t["seconds"])


def word_importance(model: TextClassifier, text: str) -> list[tuple[str, float]]:
    """Leave-one-out importance: change in P(positive) when each word is removed.

    Positive score = the word pushes towards *positive*; negative = towards *negative*.
    This is the same signal the attacks use to decide which words to perturb first.
    """
    words = text.split()
    variants = [text] + [" ".join(words[:i] + words[i + 1:]) or "." for i in range(len(words))]
    p = model.predict_proba(variants)[:, 1]
    return [(w, float(p[0] - p[i + 1])) for i, w in enumerate(words)]


def main() -> None:
    """Command-line entry point: classify one sentence."""
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default="distilbert")
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    from src.evaluation import make_model

    model = make_model(load_config(PROJECT_ROOT / args.config), args.model)
    pred = predict(model, args.text)
    print(f"{pred.label} ({pred.confidence:.3f}) in {pred.latency_ms:.1f} ms")
    for w, s in word_importance(model, pred.text):
        print(f"{w:>15s} {s:+.3f}")


if __name__ == "__main__":
    main()
