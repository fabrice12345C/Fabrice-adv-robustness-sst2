"""Baseline classifiers: TF-IDF + logistic regression, TextCNN and BiLSTM.

* :class:`TfidfLogReg` - linear bag-of-n-grams model (word or character n-grams).
* :class:`TextCNN`     - Kim (2014) convolutional sentence classifier.
* :class:`BiLSTMClassifier` - bidirectional LSTM with max-pooling over time.
* :class:`NeuralTextClassifier` - training/inference wrapper around the two
  PyTorch modules, implementing the shared :class:`TextClassifier` interface.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from models.utils import TextClassifier, set_seed
from src.preprocessing import Vocab


# --------------------------------------------------------------------------- TF-IDF
class TfidfLogReg(TextClassifier):
    """TF-IDF features + L2 logistic regression.

    Args:
        analyzer: ``"word"`` (1-2 grams) or ``"char_wb"`` (2-5 character n-grams; an
            ablation that is naturally more tolerant to typos).
        C: inverse regularisation strength.
    """

    def __init__(self, analyzer: str = "word", C: float = 4.0, name: str | None = None) -> None:
        """Word (1-2)-gram or character (2-5)-gram TF-IDF features feeding a logistic regression."""
        ngram = (1, 2) if analyzer == "word" else (2, 5)
        self.vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2,
                                          sublinear_tf=True, token_pattern=r"\S+")
        self.clf = LogisticRegression(C=C, max_iter=2000)
        self.name = name or f"tfidf_{analyzer}"

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfLogReg":
        """Fit the vectorizer and the classifier on the training texts."""
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, labels)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return class probabilities, shape (n, 2)."""
        return self.clf.predict_proba(self.vectorizer.transform(list(texts)))

    def num_parameters(self) -> int:
        """Number of logistic-regression weights (coefficients + intercept)."""
        return int(self.clf.coef_.size + self.clf.intercept_.size)

    def save(self, path: str | Path) -> None:
        """Pickle the fitted model to `path/model.pkl`."""
        Path(path).mkdir(parents=True, exist_ok=True)
        with open(Path(path) / "model.pkl", "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "TfidfLogReg":
        """Load a model pickled by `save`."""
        with open(Path(path) / "model.pkl", "rb") as f:
            return pickle.load(f)


# --------------------------------------------------------------------------- PyTorch modules
class TextCNN(nn.Module):
    """Kim (2014): parallel 1-D convolutions of several widths + max-over-time pooling."""

    def __init__(self, vocab_size: int, emb_dim: int = 128, n_filters: int = 100,
                 kernel_sizes: Sequence[int] = (3, 4, 5), dropout: float = 0.5, n_classes: int = 2) -> None:
        """Build embedding, parallel convolutions (one per kernel size) and the output layer."""
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, k) for k in self.kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(self.kernel_sizes), n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:  # ids: (B, L)
        """Map token ids (B, L) to logits (B, 2): convolution, ReLU, max-over-time pooling."""
        # pad so the widest kernel always fits (short phrases are common in SST-2)
        if ids.size(1) < max(self.kernel_sizes):
            ids = F.pad(ids, (0, max(self.kernel_sizes) - ids.size(1)))
        x = self.embedding(ids).transpose(1, 2)  # (B, E, L)
        pooled = [F.relu(conv(x)).amax(dim=2) for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM; the hidden states are max-pooled over (non-pad) time steps."""

    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 128, layers: int = 1,
                 dropout: float = 0.3, n_classes: int = 2) -> None:
        """Build embedding, bidirectional LSTM and the output layer."""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Map token ids (B, L) to logits (B, 2) using masked max pooling over the BiLSTM states."""
        mask = ids != 0
        h, _ = self.lstm(self.embedding(ids))  # (B, L, 2H)
        h = h.masked_fill(~mask.unsqueeze(-1), -1e4)
        return self.fc(self.dropout(h.amax(dim=1)))


# --------------------------------------------------------------------------- wrapper
class NeuralTextClassifier(TextClassifier):
    """Train / predict wrapper for :class:`TextCNN` and :class:`BiLSTMClassifier`."""

    ARCHS = {"cnn": TextCNN, "bilstm": BiLSTMClassifier}

    def __init__(self, arch: str, vocab: Vocab, max_len: int = 64, name: str | None = None,
                 **arch_kwargs) -> None:
        """Wrap a TextCNN or BiLSTM network with its vocabulary and training loop."""
        if arch not in self.ARCHS:
            raise ValueError(f"unknown arch {arch!r}; choose from {list(self.ARCHS)}")
        self.arch, self.vocab, self.max_len, self.arch_kwargs = arch, vocab, max_len, arch_kwargs
        self.net = self.ARCHS[arch](len(vocab), **arch_kwargs)
        self.name = name or arch

    def fit(self, texts: Sequence[str], labels: Sequence[int], dev: tuple[Sequence[str], Sequence[int]] | None = None,
            epochs: int = 5, batch_size: int = 64, lr: float = 1e-3, seed: int = 42, verbose: bool = True) -> dict:
        """Adam training; keeps the epoch with the best dev accuracy. Returns a history dict."""
        set_seed(seed)
        X = self.vocab.batch_encode(texts, self.max_len)
        y = np.asarray(labels)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        best_acc, best_state, history = -1.0, None, []
        for ep in range(epochs):
            self.net.train()
            perm = np.random.permutation(len(y))
            total = 0.0
            for i in range(0, len(y), batch_size):
                idx = perm[i:i + batch_size]
                batch = torch.from_numpy(_trim(X[idx]))
                loss = F.cross_entropy(self.net(batch), torch.from_numpy(y[idx]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            rec = {"epoch": ep + 1, "train_loss": total / len(y)}
            if dev is not None:
                rec["dev_acc"] = float((self.predict(dev[0]) == np.asarray(dev[1])).mean())
                if rec["dev_acc"] > best_acc:
                    best_acc = rec["dev_acc"]
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            history.append(rec)
            if verbose:
                print(f"[{self.name}] {rec}")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return {"history": history, "best_dev_acc": best_acc}

    @torch.no_grad()
    def predict_proba(self, texts: Sequence[str], batch_size: int = 512) -> np.ndarray:
        """Return class probabilities, shape (n, 2), predicted in batches."""
        self.net.eval()
        out = []
        for i in range(0, len(texts), batch_size):
            ids = torch.from_numpy(self.vocab.batch_encode(texts[i:i + batch_size], self.max_len))
            out.append(F.softmax(self.net(ids), dim=-1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 2))

    def num_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def save(self, path: str | Path) -> None:
        """Save weights, architecture and vocabulary to `path/model.pt`."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": self.arch, "itos": self.vocab.itos, "max_len": self.max_len,
                    "arch_kwargs": self.arch_kwargs, "state": self.net.state_dict(), "name": self.name},
                   path / "model.pt")

    @classmethod
    def load(cls, path: str | Path) -> "NeuralTextClassifier":
        """Rebuild a classifier from a directory written by `save`."""
        ckpt = torch.load(Path(path) / "model.pt", map_location="cpu")
        model = cls(ckpt["arch"], Vocab(ckpt["itos"]), ckpt["max_len"], ckpt["name"], **ckpt["arch_kwargs"])
        model.net.load_state_dict(ckpt["state"])
        model.net.eval()
        return model


def _trim(ids: np.ndarray) -> np.ndarray:
    """Drop all-padding columns on the right (dynamic padding speeds up training ~3x)."""
    nonpad = (ids != 0).any(axis=0)
    last = int(np.nonzero(nonpad)[0].max()) + 1 if nonpad.any() else 1
    return ids[:, :last]
