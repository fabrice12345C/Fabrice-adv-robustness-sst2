"""Black-box adversarial attacks on text classifiers (implemented from scratch).

Three granularities, as asked in the project brief:

* :class:`CharAttack`       - character-level typos (swap / delete / insert /
  keyboard-neighbour / look-alike substitution), in the spirit of DeepWordBug
  (Gao et al., 2018).
* :class:`SynonymAttack`    - word-level synonym substitution with WordNet,
  part-of-speech and sentence-similarity constraints, in the spirit of
  TextFooler (Jin et al., 2020).
* :class:`ParaphraseAttack` - sentence-level paraphrasing by back-translation
  (English -> French/German -> English with MarianMT), in the spirit of
  SCPN/back-translation attacks (Iyyer et al., 2018).

The word/char attacks share a greedy search (:class:`GreedyWordAttack`):

1. **Rank** words by importance = drop in the true-class probability when the
   word is deleted (leave-one-out, 1 batched query per word). The ``ranking``
   argument can be set to ``"random"`` for the ablation study.
2. **Perturb** words in that order. For each word, query all candidate
   replacements in one batch; if one flips the label, stop (success). Otherwise
   keep the candidate that lowers the true-class probability most.
3. **Budget**: at most ``max_perturb_ratio`` of the words may change.

All attacks only call ``model.predict_proba``: they never see gradients.
"""
from __future__ import annotations

import json
import math
import random
import string
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from models.utils import PROJECT_ROOT, QueryCounter, TextClassifier

# --------------------------------------------------------------------------- resources
_NLTK_PACKAGES = {
    "corpora/wordnet": "wordnet", "corpora/omw-1.4": "omw-1.4", "corpora/stopwords": "stopwords",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
    "corpora/opinion_lexicon": "opinion_lexicon",
}


def ensure_nltk() -> None:
    """Download the NLTK resources used by the attacks/analysis if missing."""
    import nltk

    for path, pkg in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def stopwords() -> set[str]:
    """Return the NLTK English stop-word list (protected from substitution)."""
    ensure_nltk()
    from nltk.corpus import stopwords as sw

    # Stop-words (incl. negations like "not" and contrast words like "but") are never
    # synonym-swapped: replacing them almost always changes the meaning.
    return set(sw.words("english")) | {"'s", "n't", "'re", "'ve", "'ll", "'d", "-lrb-", "-rrb-", "--", "..."}


class SentenceEncoder:
    """Sentence embeddings (all-MiniLM-L6-v2, mean pooling) used as a semantic-similarity constraint.

    This plays the role of the Universal Sentence Encoder used by TextFooler.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Load the sentence-transformer model; embeddings are cached per sentence."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.net = AutoModel.from_pretrained(model_name).eval()
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Return L2-normalised mean-pooled embeddings, computing only uncached sentences."""
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt")
            with self.torch.no_grad():
                h = self.net(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            emb = self.torch.nn.functional.normalize(emb, dim=-1).numpy()
            self._cache.update(zip(chunk, emb))
        if len(self._cache) > 200_000:  # keep memory bounded during long runs
            self._cache.clear()
            return self.encode(texts, batch_size)
        return np.stack([self._cache[t] for t in texts])

    def similarity(self, ref: str, texts: Sequence[str]) -> np.ndarray:
        """Cosine similarity between ``ref`` and each of ``texts``."""
        if not texts:
            return np.zeros(0)
        e = self.encode([ref, *texts])
        return e[1:] @ e[0]


# --------------------------------------------------------------------------- result
@dataclass
class AttackResult:
    """Outcome of attacking one example."""

    attack: str
    original_text: str
    perturbed_text: str
    label: int
    original_pred: int
    perturbed_pred: int
    original_conf: float  # probability of the true label before the attack
    perturbed_conf: float  # probability of the true label after the attack
    status: str  # "success" | "failed" | "skipped" (model already wrong on the clean input)
    num_queries: int
    perturb_ratio: float
    semantic_sim: float
    changes: list[tuple[int, str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return the result as a plain dict (one JSONL line)."""
        return asdict(self)


# --------------------------------------------------------------------------- greedy word-level search
class GreedyWordAttack:
    """Greedy importance-ranked substitution search. Subclasses define :meth:`candidates`."""

    name = "greedy"

    def __init__(self, max_perturb_ratio: float = 0.3, ranking: str = "importance",
                 encoder: SentenceEncoder | None = None, sim_threshold: float = 0.0,
                 max_candidates: int = 10, seed: int = 0) -> None:
        """Configure the perturbation budget, word ranking, similarity constraint and candidate count."""
        if ranking not in ("importance", "random"):
            raise ValueError("ranking must be 'importance' or 'random'")
        self.max_perturb_ratio, self.ranking = max_perturb_ratio, ranking
        self.encoder, self.sim_threshold, self.max_candidates = encoder, sim_threshold, max_candidates
        self.rng = random.Random(seed)

    # -- to override -----------------------------------------------------------------
    def attackable(self, words: list[str], i: int) -> bool:
        """Whether position ``i`` may be perturbed."""
        return any(c.isalpha() for c in words[i])

    def candidates(self, words: list[str], i: int, context: dict) -> list[str]:
        """Return replacement candidates for word i (implemented by subclasses)."""
        raise NotImplementedError

    def prepare(self, words: list[str]) -> dict:
        """Per-sentence precomputation (e.g. POS tags). Returned dict is passed to :meth:`candidates`."""
        return {}

    # -- search ----------------------------------------------------------------------
    def attack(self, model: TextClassifier, text: str, label: int) -> AttackResult:
        """Greedily perturb the most important words until the prediction flips or the budget is spent."""
        counter = model if isinstance(model, QueryCounter) else QueryCounter(model)
        counter.reset()
        words = text.split()
        p0 = counter.predict_proba([text])[0]
        pred0 = int(p0.argmax())
        if pred0 != label or not words:
            return self._result(text, text, label, pred0, pred0, p0[label], p0[label], "skipped", counter, [], words)

        positions = [i for i in range(len(words)) if self.attackable(words, i)]
        if self.ranking == "importance" and positions:
            deleted = [" ".join(words[:i] + words[i + 1:]) or "." for i in positions]
            scores = p0[label] - counter.predict_proba(deleted)[:, label]
            positions = [positions[j] for j in np.argsort(-scores, kind="stable")]
        else:
            self.rng.shuffle(positions)

        budget = max(1, math.floor(self.max_perturb_ratio * len(words)))
        ctx = self.prepare(words)
        current, cur_conf, changes = list(words), p0[label], []
        for i in positions:
            if len(changes) >= budget:
                break
            cands = [c for c in self.candidates(current, i, ctx) if c and c != current[i]][: self.max_candidates]
            if not cands:
                continue
            texts = [" ".join(current[:i] + [c] + current[i + 1:]) for c in cands]
            if self.encoder is not None and self.sim_threshold > 0:
                sims = self.encoder.similarity(text, texts)
                keep = sims >= self.sim_threshold
                cands = [c for c, k in zip(cands, keep) if k]
                texts = [t for t, k in zip(texts, keep) if k]
                if not texts:
                    continue
            probs = counter.predict_proba(texts)
            flipped = np.nonzero(probs.argmax(1) != label)[0]
            if len(flipped):
                j = int(flipped[np.argmin(probs[flipped, label])])
                changes.append((i, current[i], cands[j]))
                current[i] = cands[j]
                return self._result(text, " ".join(current), label, pred0, int(probs[j].argmax()),
                                    p0[label], probs[j, label], "success", counter, changes, words)
            j = int(np.argmin(probs[:, label]))
            if probs[j, label] < cur_conf:
                changes.append((i, current[i], cands[j]))
                current[i], cur_conf = cands[j], probs[j, label]
        final = " ".join(current)
        return self._result(text, final, label, pred0, pred0, p0[label], cur_conf, "failed", counter, changes, words)

    def _result(self, text: str, final: str, label: int, pred0: int, pred1: int, c0: float, c1: float,
                status: str, counter: QueryCounter, changes: list[tuple[int, str, str]],
                words: list[str]) -> AttackResult:
        """Build the AttackResult (semantic similarity, perturbation ratio, query count)."""
        sim = 1.0
        if self.encoder is not None and final != text:
            sim = float(self.encoder.similarity(text, [final])[0])
        return AttackResult(self.name, text, final, int(label), int(pred0), int(pred1), float(c0), float(c1),
                            status, counter.queries, len(changes) / max(1, len(words)), sim,
                            [(int(i), a, b) for i, a, b in changes])


# --------------------------------------------------------------------------- char-level
_KEYBOARD = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl",
    "p": "ol", "a": "qsz", "s": "awdz", "d": "sefx", "f": "drgc", "g": "fthv", "h": "gyjb", "j": "hukn",
    "k": "jilm", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm",
    "m": "njk",
}
_LOOKALIKE = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "@", "s": "$", "t": "7", "g": "9"}


def char_variants(word: str, rng: random.Random, k: int = 8) -> list[str]:
    """Up to ``k`` distinct single-edit typos of ``word`` (first/last letters kept when possible)."""
    if len(word) < 2:
        return []
    inner = range(1, len(word) - 1) if len(word) > 3 else range(len(word))
    out: set[str] = set()
    for i in inner:
        if i + 1 < len(word):
            out.add(word[:i] + word[i + 1] + word[i] + word[i + 2:])  # swap
        out.add(word[:i] + word[i + 1:])  # delete
        c = word[i]
        if c in _KEYBOARD:
            out.add(word[:i] + rng.choice(_KEYBOARD[c]) + word[i + 1:])  # keyboard typo
        if c in _LOOKALIKE:
            out.add(word[:i] + _LOOKALIKE[c] + word[i + 1:])  # visual look-alike
        out.add(word[:i] + rng.choice(string.ascii_lowercase) + word[i:])  # insert
    out.discard(word)
    cands = sorted(out)
    rng.shuffle(cands)
    return cands[:k]


class CharAttack(GreedyWordAttack):
    """Character-level typo attack (DeepWordBug-style)."""

    name = "char"

    def attackable(self, words: list[str], i: int) -> bool:
        """Only alphabetic words of length >= 3 are perturbed."""
        return len(words[i]) >= 3 and words[i].isalpha()

    def candidates(self, words: list[str], i: int, context: dict) -> list[str]:
        """Return up to max_candidates character-level variants of word i."""
        return char_variants(words[i], self.rng, self.max_candidates)


# --------------------------------------------------------------------------- word-level
def _wordnet_pos(tag: str) -> str | None:
    """Map a Penn Treebank POS tag to the WordNet POS code, or None."""
    return {"J": "a", "V": "v", "N": "n", "R": "r"}.get(tag[:1])


class SynonymAttack(GreedyWordAttack):
    """Word-level WordNet synonym substitution with POS and sentence-similarity constraints."""

    name = "synonym"

    def __init__(self, *args, sim_threshold: float = 0.8, **kwargs) -> None:
        """Load WordNet and the stop-word list; enforce the sentence-similarity threshold."""
        super().__init__(*args, sim_threshold=sim_threshold, **kwargs)
        ensure_nltk()
        self._stop = stopwords()
        self._cache: dict[tuple[str, str | None], list[str]] = {}

    def attackable(self, words: list[str], i: int) -> bool:
        """Alphabetic non-stopwords are eligible for substitution."""
        w = words[i]
        return w.isalpha() and w not in self._stop and len(w) > 1

    def prepare(self, words: list[str]) -> dict:
        """POS-tag the sentence once so synonyms keep the original part of speech."""
        import nltk

        return {"pos": [t for _, t in nltk.pos_tag(words)]}

    def synonyms(self, word: str, pos: str | None) -> list[str]:
        """Single-word WordNet synonyms with the same coarse POS (ordered by sense frequency)."""
        key = (word, pos)
        if key not in self._cache:
            from nltk.corpus import wordnet as wn

            syns: list[str] = []
            for syn in wn.synsets(word, pos=pos) if pos else []:
                for lemma in syn.lemmas():
                    name = lemma.name().lower()
                    if "_" not in name and "-" not in name and name != word and name not in syns:
                        syns.append(name)
            self._cache[key] = syns
        return self._cache[key]

    def candidates(self, words: list[str], i: int, context: dict) -> list[str]:
        """Return WordNet synonyms of word i with the same part of speech."""
        return self.synonyms(words[i], _wordnet_pos(context["pos"][i]))


# --------------------------------------------------------------------------- sentence-level
def ptb_style(text: str) -> str:
    """Lower-case and tokenize like SST (``doesn't`` -> ``does n't``, punctuation split)."""
    from nltk.tokenize import TreebankWordTokenizer

    return " ".join(TreebankWordTokenizer().tokenize(text.lower()))


def sst_to_plain(text: str) -> str:
    """Rough detokenization of SST text before feeding it to a translation model."""
    for a, b in ((" n't", "n't"), (" 's", "'s"), (" 're", "'re"), (" 've", "'ve"), (" 'll", "'ll"),
                 (" 'd", "'d"), (" ,", ","), (" .", "."), (" !", "!"), (" ?", "?"), (" :", ":"), (" ;", ";"),
                 ("-lrb- ", "("), (" -rrb-", ")"), ("`` ", '"'), (" ''", '"')):
        text = text.replace(a, b)
    return text


class BackTranslator:
    """Generates paraphrases by round-trip translation through pivot languages (MarianMT)."""

    def __init__(self, pivots: Sequence[str] = ("fr", "de"), n_forward: int = 3, n_back: int = 2) -> None:
        """Load the MarianMT en->pivot and pivot->en models for each pivot language."""
        from transformers import MarianMTModel, MarianTokenizer

        self.models = {}
        for p in pivots:
            fwd, bwd = f"Helsinki-NLP/opus-mt-en-{p}", f"Helsinki-NLP/opus-mt-{p}-en"
            self.models[p] = (MarianTokenizer.from_pretrained(fwd), MarianMTModel.from_pretrained(fwd).eval(),
                              MarianTokenizer.from_pretrained(bwd), MarianMTModel.from_pretrained(bwd).eval())
        self.n_forward, self.n_back = n_forward, n_back

    def _translate(self, tok: Any, model: Any, texts: list[str], n: int) -> list[list[str]]:
        """Translate `texts` with beam search and return the n best outputs per input."""
        import torch

        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            out = model.generate(**enc, num_beams=max(4, n), num_return_sequences=n, max_new_tokens=96)
        dec = tok.batch_decode(out, skip_special_tokens=True)
        return [dec[i * n:(i + 1) * n] for i in range(len(texts))]

    def paraphrase(self, texts: Sequence[str], batch_size: int = 16) -> list[list[str]]:
        """For each SST-style input, a de-duplicated list of SST-style paraphrases (original excluded)."""
        results: list[list[str]] = [[] for _ in texts]
        for s in range(0, len(texts), batch_size):
            chunk = [sst_to_plain(t) for t in texts[s:s + batch_size]]
            for ftok, fmod, btok, bmod in self.models.values():
                pivots = self._translate(ftok, fmod, chunk, self.n_forward)
                flat = [p for ps in pivots for p in ps]
                backs = self._translate(btok, bmod, flat, self.n_back)
                for j in range(len(chunk)):
                    group = backs[j * self.n_forward:(j + 1) * self.n_forward]
                    results[s + j].extend(ptb_style(b) for bs in group for b in bs)
        return [[p for p in dict.fromkeys(r) if p != t] for r, t in zip(results, texts)]


PARAPHRASE_CACHE = PROJECT_ROOT / "data" / "processed" / "paraphrases.json"


def load_or_build_paraphrases(texts: Sequence[str], path: Path = PARAPHRASE_CACHE) -> dict[str, list[str]]:
    """Paraphrases are model-independent, so we generate them once and cache them on disk."""
    cache: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [t for t in dict.fromkeys(texts) if t not in cache]
    if missing:
        bt = BackTranslator()
        for s in range(0, len(missing), 64):
            chunk = missing[s:s + 64]
            cache.update(zip(chunk, bt.paraphrase(chunk)))
            path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            print(f"paraphrased {min(s + 64, len(missing))}/{len(missing)}", flush=True)
    return cache


class ParaphraseAttack:
    """Sentence-level attack: try every back-translation paraphrase that stays semantically close."""

    name = "paraphrase"

    def __init__(self, paraphrases: dict[str, list[str]], encoder: SentenceEncoder,
                 sim_threshold: float = 0.8) -> None:
        """Store the cached paraphrases and the similarity constraint."""
        self.paraphrases, self.encoder, self.sim_threshold = paraphrases, encoder, sim_threshold

    def attack(self, model: TextClassifier, text: str, label: int) -> AttackResult:
        """Try each paraphrase that passes the similarity filter; succeed if one flips the prediction."""
        counter = model if isinstance(model, QueryCounter) else QueryCounter(model)
        counter.reset()
        p0 = counter.predict_proba([text])[0]
        pred0 = int(p0.argmax())

        def result(final: str, pred1: int, c1: float, status: str, sim: float) -> AttackResult:
            """Build the AttackResult for the chosen paraphrase."""
            ratio = _word_change_ratio(text, final)
            return AttackResult(self.name, text, final, int(label), pred0, int(pred1), float(p0[label]),
                                float(c1), status, counter.queries, ratio, float(sim))

        if pred0 != label:
            return result(text, pred0, p0[label], "skipped", 1.0)
        cands = self.paraphrases.get(text, [])
        if not cands:
            return result(text, pred0, p0[label], "failed", 1.0)
        sims = self.encoder.similarity(text, cands)
        keep = [i for i in range(len(cands)) if sims[i] >= self.sim_threshold]
        if not keep:
            return result(text, pred0, p0[label], "failed", 1.0)
        texts = [cands[i] for i in keep]
        probs = counter.predict_proba(texts)
        flipped = np.nonzero(probs.argmax(1) != label)[0]
        if len(flipped):
            j = int(flipped[np.argmax(sims[keep][flipped])])  # most faithful flipping paraphrase
            return result(texts[j], probs[j].argmax(), probs[j, label], "success", sims[keep][j])
        j = int(np.argmin(probs[:, label]))
        return result(texts[j], probs[j].argmax(), probs[j, label], "failed", sims[keep][j])


def _word_change_ratio(a: str, b: str) -> float:
    """Word-level edit distance between ``a`` and ``b``, normalised by the length of ``a``."""
    x, y = a.split(), b.split()
    prev = list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        cur = [i] + [0] * len(y)
        for j in range(1, len(y) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x[i - 1] != y[j - 1]))
        prev = cur
    return prev[-1] / max(1, len(x))


def build_attack(kind: str, encoder: SentenceEncoder | None = None, paraphrases: dict | None = None,
                 **kwargs) -> GreedyWordAttack | ParaphraseAttack:
    """Factory used by the experiment scripts and the demo."""
    if kind == "char":
        return CharAttack(encoder=encoder, **kwargs)
    if kind == "synonym":
        return SynonymAttack(encoder=encoder, **kwargs)
    if kind == "paraphrase":
        if paraphrases is None or encoder is None:
            raise ValueError("paraphrase attack needs cached paraphrases and an encoder")
        return ParaphraseAttack(paraphrases, encoder, **kwargs)
    raise ValueError(f"unknown attack {kind!r}")
