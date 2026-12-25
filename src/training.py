"""Train a classifier (optionally with a defense) from ``configs/config.yaml``.

Usage::

    python src/training.py --model tfidf_word
    python src/training.py --model distilbert --defense augment
    python src/training.py --model distilbert --defense adv      # needs the plain model first

Checkpoints go to ``models/checkpoints/<model>[__<defense>]`` and a JSON log with
training time, parameter count and dev accuracy to ``results/training/``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from models.baseline import NeuralTextClassifier, TfidfLogReg  # noqa: E402
from models.utils import PROJECT_ROOT, TextClassifier, dir_size_mb, load_config, save_json, set_seed, timer  # noqa: E402
from src.preprocessing import Vocab, load_splits  # noqa: E402


def run_name(model_key: str, defense: str = "none") -> str:
    """Directory / result name for a (model, defense) pair, e.g. ``distilbert__adv``."""
    return model_key if defense in ("none", None) else f"{model_key}__{defense}"


def checkpoint_dir(cfg: dict, name: str) -> Path:
    """Directory where the checkpoint of run `name` is stored."""
    return PROJECT_ROOT / cfg["paths"]["checkpoints"] / name


def load_model(cfg: dict, name: str) -> TextClassifier:
    """Load a trained checkpoint by run name (model type is read from the config)."""
    key = name.split("__")[0]
    mcfg = cfg["models"][key]
    path = checkpoint_dir(cfg, name)
    if mcfg["type"] == "tfidf":
        model = TfidfLogReg.load(path)
    elif mcfg["type"] == "neural":
        model = NeuralTextClassifier.load(path)
    else:
        from models.advanced import TransformerClassifier

        model = TransformerClassifier.load(path)
    model.name = name
    return model


def build_model(cfg: dict, key: str, train_texts: list[str], name: str) -> TextClassifier:
    """Instantiate an untrained model from its config entry."""
    mcfg = cfg["models"][key]
    if mcfg["type"] == "tfidf":
        return TfidfLogReg(mcfg["analyzer"], mcfg["C"], name=name)
    if mcfg["type"] == "neural":
        vocab = Vocab.build(train_texts, min_freq=mcfg["min_freq"])
        return NeuralTextClassifier(mcfg["arch"], vocab, mcfg["max_len"], name=name, **mcfg["params"])
    from models.advanced import TransformerClassifier

    return TransformerClassifier(mcfg["model_name"], mcfg["max_len"], name=name)


def fit_model(model: TextClassifier, cfg: dict, key: str, texts: list[str], labels: list[int],
              dev: tuple[list[str], list[int]]) -> dict:
    """Train a model with the hyper-parameters of its config entry (dev set used for early stopping)."""
    mcfg = cfg["models"][key]
    if mcfg["type"] == "tfidf":
        model.fit(texts, labels)
        return {"best_dev_acc": float((model.predict(dev[0]) == np.asarray(dev[1])).mean())}
    if mcfg["type"] == "neural":
        return model.fit(texts, labels, dev, epochs=mcfg["epochs"], batch_size=mcfg["batch_size"],
                         lr=mcfg["lr"], seed=cfg["seed"])
    return model.fit(texts, labels, dev, epochs=mcfg["epochs"], batch_size=mcfg["batch_size"], lr=mcfg["lr"],
                     seed=cfg["seed"], eval_every=mcfg.get("eval_every"))


def training_data(cfg: dict, key: str) -> tuple[list[str], list[int], tuple[list[str], list[int]]]:
    """Train texts/labels (subsampled if ``train_subset`` is set) and the dev split."""
    splits = load_splits()
    train = splits["train"]
    n = cfg["models"][key].get("train_subset")
    if n:
        train = train.sample(n=n, random_state=cfg["seed"])
    return train["text"].tolist(), train["label"].tolist(), (splits["dev"]["text"].tolist(),
                                                            splits["dev"]["label"].tolist())


def train(cfg: dict, key: str, defense: str = "none", vocab_from_clean: bool = True) -> dict:
    """Train ``key`` with ``defense`` in {none, augment[_char|_syn], adv}; save checkpoint and log.

    ``vocab_from_clean=False`` builds the word vocabulary from the augmented data instead
    (ablation: noisy tokens then get their own embeddings, which *hurts* robustness).
    """
    set_seed(cfg["seed"])
    name = run_name(key, defense)
    texts, labels, dev = training_data(cfg, key)
    clean_texts = list(texts)  # vocabulary is built from clean text only (see report, ablation A4)
    extra: dict = {}

    if defense.startswith("augment"):
        from src.defenses import augment_random

        d = cfg["defenses"]["augment"]
        mode = {"augment": "both", "augment_char": "char", "augment_syn": "synonym"}[defense]
        texts, labels = augment_random(texts, labels, frac=d["frac"], p=d["p"], seed=cfg["seed"], mode=mode)
    elif defense == "adv":
        from src.attacks import CharAttack, SynonymAttack, SentenceEncoder
        from src.defenses import generate_adversarial_examples

        d, a = cfg["defenses"]["adv_train"], cfg["attack"]
        base = load_model(cfg, key)
        enc = SentenceEncoder()
        attacks = {"char": CharAttack(a["max_perturb_ratio"], max_candidates=a["max_candidates"], seed=cfg["seed"]),
                   "synonym": SynonymAttack(a["max_perturb_ratio"], encoder=enc, max_candidates=a["max_candidates"],
                                            sim_threshold=a["synonym_sim_threshold"], seed=cfg["seed"])}
        rng = np.random.default_rng(cfg["seed"] + 1)
        idx = rng.choice(len(texts), size=d["n_examples"], replace=False)
        with timer() as t_gen:
            adv_t, adv_y, stats = generate_adversarial_examples(
                base, [attacks[k] for k in d["attacks"]], [texts[i] for i in idx], [labels[i] for i in idx])
        extra = {"adv_generation": stats, "n_adversarial": len(adv_t), "adv_gen_seconds": t_gen["seconds"]}
        print(f"adversarial examples: {len(adv_t)} {stats}", flush=True)
        save_json({"texts": adv_t, "labels": adv_y}, PROJECT_ROOT / "data" / "processed" / f"adv_train_{key}.json")
        texts, labels = texts + adv_t, labels + adv_y
    elif defense != "none":
        raise ValueError(f"unknown defense {defense!r}")

    model = build_model(cfg, key, clean_texts if vocab_from_clean else texts, name)
    with timer() as t:
        hist = fit_model(model, cfg, key, texts, labels, dev)
    path = checkpoint_dir(cfg, name)
    model.save(path)
    log = {"name": name, "model": key, "defense": defense, "n_train": len(texts), "train_seconds": t["seconds"],
           "num_parameters": model.num_parameters(), "size_mb": dir_size_mb(path), **hist, **extra}
    save_json(log, PROJECT_ROOT / cfg["paths"]["results"] / "training" / f"{name}.json")
    print(f"[done] {name}: dev_acc={hist.get('best_dev_acc'):.4f} time={t['seconds']:.0f}s", flush=True)
    return log


def main() -> None:
    """Command-line entry point: train one or more models with a given defense."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model", required=True, nargs="+", help="model key(s) from the config")
    ap.add_argument("--defense", default="none", choices=["none", "augment", "augment_char", "augment_syn", "adv"])
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / args.config)
    for key in args.model:
        train(cfg, key, args.defense)


if __name__ == "__main__":
    main()
