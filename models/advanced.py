"""Pre-trained Transformer classifier (DistilBERT / BERT / RoBERTa family).

Fine-tunes a Hugging Face ``AutoModelForSequenceClassification`` with AdamW, a
linear warm-up/decay schedule and dynamic padding. Runs on CPU (this project was
developed without a GPU) but uses CUDA automatically when available.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from models.utils import TextClassifier, set_seed


def get_device() -> torch.device:
    """Return the CUDA device if available, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TransformerClassifier(TextClassifier):
    """Wrapper exposing ``fit`` / ``predict_proba`` for a sequence-classification transformer."""

    def __init__(self, model_name: str = "distilbert-base-uncased", max_len: int = 64,
                 name: str | None = None, _load_from: str | Path | None = None) -> None:
        """Load a pre-trained encoder with a fresh 2-way classification head."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        src = str(_load_from) if _load_from else model_name
        self.model_name, self.max_len = model_name, max_len
        self.tokenizer = AutoTokenizer.from_pretrained(src)
        self.net = AutoModelForSequenceClassification.from_pretrained(src, num_labels=2)
        self.device = get_device()
        self.net.to(self.device)
        self.name = name or model_name.split("/")[-1]

    def _encode(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenize a batch of texts (truncate to max_len, pad to the longest)."""
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_len,
                             padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def fit(self, texts: Sequence[str], labels: Sequence[int], dev: tuple[Sequence[str], Sequence[int]] | None = None,
            epochs: int = 1, batch_size: int = 32, lr: float = 3e-5, warmup: float = 0.06,
            weight_decay: float = 0.01, seed: int = 42, eval_every: int | None = None,
            verbose: bool = True) -> dict:
        """Fine-tune; evaluates on ``dev`` every ``eval_every`` steps and keeps the best checkpoint.

        Examples are bucketed by length (shuffled within chunks) so that batches have
        similar lengths: on CPU this roughly halves the training time.
        """
        from transformers import get_linear_schedule_with_warmup

        set_seed(seed)
        texts, y = list(texts), np.asarray(labels)
        steps_per_epoch = math.ceil(len(y) / batch_size)
        total_steps = steps_per_epoch * epochs
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [
            {"params": [p for n, p in self.net.named_parameters() if not any(nd in n for nd in no_decay)],
             "weight_decay": weight_decay},
            {"params": [p for n, p in self.net.named_parameters() if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=lr)
        sched = get_linear_schedule_with_warmup(opt, int(warmup * total_steps), total_steps)
        eval_every = eval_every or steps_per_epoch
        lengths = np.array([len(t.split()) for t in texts])
        best_acc, best_state, history, step, t0 = -1.0, None, [], 0, time.time()

        for ep in range(epochs):
            batches = _length_bucketed_batches(lengths, batch_size, np.random.default_rng(seed + ep))
            running = 0.0
            for idx in batches:
                self.net.train()
                enc = self._encode([texts[i] for i in idx])
                out = self.net(**enc, labels=torch.as_tensor(y[idx], device=self.device))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                running += out.loss.item()
                if step % eval_every == 0 or step == total_steps:
                    rec = {"step": step, "epoch": ep + 1, "train_loss": running / max(1, eval_every),
                           "elapsed_s": round(time.time() - t0, 1)}
                    running = 0.0
                    if dev is not None:
                        rec["dev_acc"] = float((self.predict(dev[0]) == np.asarray(dev[1])).mean())
                        if rec["dev_acc"] > best_acc:
                            best_acc = rec["dev_acc"]
                            best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    history.append(rec)
                    if verbose:
                        print(f"[{self.name}] {rec}", flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return {"history": history, "best_dev_acc": best_acc}

    @torch.no_grad()
    def predict_proba(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Return class probabilities, shape (n, 2); texts are sorted by length to reduce padding."""
        self.net.eval()
        texts = list(texts)
        if not texts:
            return np.zeros((0, 2))
        # sort by length for efficient batching, then restore order
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 2), dtype=np.float32)
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            logits = self.net(**self._encode([texts[j] for j in idx])).logits
            out[idx] = F.softmax(logits.float(), dim=-1).cpu().numpy()
        return out

    def num_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def save(self, path: str | Path) -> None:
        """Save weights, tokenizer and a meta.txt (model_name, max_len, name) to `path`."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.net.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "meta.txt").write_text(f"{self.model_name}\n{self.max_len}\n{self.name}\n")

    @classmethod
    def load(cls, path: str | Path) -> "TransformerClassifier":
        """Rebuild a classifier from a directory written by `save`."""
        model_name, max_len, name = (Path(path) / "meta.txt").read_text().splitlines()[:3]
        return cls(model_name, int(max_len), name, _load_from=path)


def _length_bucketed_batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator,
                             chunk_batches: int = 50) -> list[np.ndarray]:
    """Shuffle, then sort by length inside chunks of ``chunk_batches`` batches, then shuffle batches."""
    perm = rng.permutation(len(lengths))
    chunk = batch_size * chunk_batches
    batches = []
    for s in range(0, len(perm), chunk):
        part = perm[s:s + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches.extend(part[i:i + batch_size] for i in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches
