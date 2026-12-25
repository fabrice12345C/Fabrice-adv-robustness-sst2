"""Defenses against adversarial text perturbations.

1. **Random data augmentation** (:func:`augment_random`) - add copies of training
   examples with random typos and random WordNet synonyms. Cheap: needs no model.
2. **Adversarial training** (:func:`generate_adversarial_examples`) - attack the
   trained model on part of the training set and add the successful adversarial
   examples (with their *original* labels) to the training data, then retrain
   (Goodfellow et al., 2015; Jin et al., 2020).
3. **Input sanitisation** (:class:`SpellCorrectedClassifier`) - a word-recognition
   front-end that maps out-of-vocabulary tokens back to the closest frequent
   in-vocabulary word before classification (Pruthi et al., 2019). No retraining.
"""
from __future__ import annotations

import random
import string
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
from tqdm import tqdm

from models.utils import TextClassifier
from src.attacks import _LOOKALIKE, GreedyWordAttack, SynonymAttack, char_variants


# --------------------------------------------------------------------------- 1. augmentation
def random_char_noise(text: str, rng: random.Random, p: float = 0.15) -> str:
    """Apply a random single-edit typo to each alphabetic word (len>=3) with probability ``p``."""
    words = text.split()
    for i, w in enumerate(words):
        if len(w) >= 3 and w.isalpha() and rng.random() < p:
            v = char_variants(w, rng, k=1)
            if v:
                words[i] = v[0]
    return " ".join(words)


def random_synonym_swap(text: str, rng: random.Random, syn: SynonymAttack, p: float = 0.15) -> str:
    """Replace each content word with a random same-POS WordNet synonym with probability ``p``."""
    words = text.split()
    ctx = syn.prepare(words)
    for i in range(len(words)):
        if syn.attackable(words, i) and rng.random() < p:
            cands = syn.candidates(words, i, ctx)
            if cands:
                words[i] = rng.choice(cands[:5])
    return " ".join(words)


def augment_random(texts: Sequence[str], labels: Sequence[int], frac: float = 0.5, p: float = 0.15,
                   seed: int = 0, mode: str = "both") -> tuple[list[str], list[int]]:
    """Return the original data plus ``frac`` * N noisy copies.

    ``mode``: ``"both"`` (half typos, half synonyms), ``"char"`` (typos only) or ``"synonym"``.
    """
    if mode not in ("both", "char", "synonym"):
        raise ValueError(f"unknown augmentation mode {mode!r}")
    rng = random.Random(seed)
    syn = SynonymAttack()
    idx = rng.sample(range(len(texts)), int(frac * len(texts)))
    new_t, new_y = list(texts), list(labels)
    for k, i in enumerate(tqdm(idx, desc="augment", mininterval=5)):
        t = texts[i]
        use_char = mode == "char" or (mode == "both" and k % 2 == 0)
        aug = random_char_noise(t, rng, p) if use_char else random_synonym_swap(t, rng, syn, p)
        if aug != t:
            new_t.append(aug)
            new_y.append(labels[i])
    return new_t, new_y


# --------------------------------------------------------------------------- 2. adversarial training
def generate_adversarial_examples(model: TextClassifier, attacks: Iterable[GreedyWordAttack],
                                  texts: Sequence[str], labels: Sequence[int]) -> tuple[list[str], list[int], dict]:
    """Attack ``model`` on (texts, labels) with each attack in turn (round-robin over examples).

    Returns the successful adversarial texts, their *true* labels and summary statistics.
    """
    attacks = list(attacks)
    adv_t, adv_y, stats = [], [], Counter()
    for k, (t, y) in enumerate(tqdm(list(zip(texts, labels)), desc="adv-gen", mininterval=10)):
        atk = attacks[k % len(attacks)]
        r = atk.attack(model, t, int(y))
        stats[f"{atk.name}_{r.status}"] += 1
        if r.status == "success":
            adv_t.append(r.perturbed_text)
            adv_y.append(int(y))
    return adv_t, adv_y, dict(stats)


# --------------------------------------------------------------------------- 3. spell correction
class SpellCorrector:
    """Frequency-based word recogniser (Norvig-style, edit distance 1 + look-alike digits).

    Each out-of-vocabulary alphabetic(ish) token is replaced by the most frequent
    training-vocabulary word at edit distance 1. In-vocabulary words are left
    untouched, which is precisely the loophole adaptive attackers exploit
    (a typo that produces *another valid word*, e.g. ``bad -> bud``).
    """

    _UNLEET = {v: k for k, v in _LOOKALIKE.items() if k not in ("i",)}  # '1' -> 'l'

    def __init__(self, texts: Iterable[str], min_freq: int = 2) -> None:
        """Build the word-frequency dictionary from the (clean) training texts."""
        counts = Counter(w for t in texts for w in t.split())
        self.freq = {w: c for w, c in counts.items() if c >= min_freq}
        self._memo: dict[str, str] = {}

    def _edits1(self, w: str) -> set[str]:
        """All strings one edit away from w (Norvig: deletes, transposes, replaces, inserts)."""
        letters = string.ascii_lowercase
        splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        deletes = [a + b[1:] for a, b in splits if b]
        swaps = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
        replaces = [a + c + b[1:] for a, b in splits if b for c in letters]
        inserts = [a + c + b for a, b in splits for c in letters]
        return set(deletes + swaps + replaces + inserts)

    def correct_word(self, w: str) -> str:
        """Return w if known, else its most frequent known neighbour (after un-leeting), else w."""
        if w in self.freq or not any(c.isalpha() for c in w):
            return w
        if w in self._memo:
            return self._memo[w]
        unleet = "".join(self._UNLEET.get(c, c) for c in w)
        if unleet in self.freq:
            best = unleet
        else:
            cands = [c for c in self._edits1(unleet) if c in self.freq]
            best = max(cands, key=lambda c: self.freq[c]) if cands else w
        self._memo[w] = best
        return best

    def __call__(self, text: str) -> str:
        """Spell-correct every token of a tokenized sentence."""
        return " ".join(self.correct_word(w) for w in text.split())


class SpellCorrectedClassifier(TextClassifier):
    """Defense wrapper: sanitise the input with :class:`SpellCorrector`, then classify."""

    def __init__(self, model: TextClassifier, corrector: SpellCorrector) -> None:
        """Put the spell corrector in front of `model`."""
        self.model, self.corrector = model, corrector
        self.name = f"{model.name}+spell"

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Correct the texts, then return the wrapped model's probabilities."""
        return self.model.predict_proba([self.corrector(t) for t in texts])

    def num_parameters(self) -> int:
        """Same as the wrapped model (the corrector has no trainable parameters)."""
        return self.model.num_parameters()
