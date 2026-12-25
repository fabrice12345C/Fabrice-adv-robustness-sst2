"""Evaluation: clean metrics, robustness under attack, and statistical tests.

Metrics (following the project brief and TextAttack conventions):

* **Clean accuracy / macro-F1** on the 872-sentence test set (+ 95% bootstrap CI).
* **Attack success rate (ASR)** = successes / (successes + failures), i.e. among
  the attacked examples that the model originally classified correctly.
* **Adversarial accuracy** = examples still correct after the attack / all attacked
  examples (the "accuracy under attack"; skipped = already wrong counts as wrong).
* **Perturbation rate**, **#queries** and **semantic similarity** (MiniLM cosine)
  of successful adversarial examples - cost and quality of the attack.

Significance: paired bootstrap CIs and McNemar's exact test on per-example
correctness (both compare systems evaluated on *the same* examples).

Usage::

    python src/evaluation.py clean  --models tfidf_word cnn distilbert
    python src/evaluation.py attack --models distilbert --attacks char synonym paraphrase
    python src/evaluation.py attack --models distilbert --attacks synonym --ranking random --tag rank_random
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from tqdm import tqdm  # noqa: E402

from models.utils import PROJECT_ROOT, TextClassifier, load_config, save_json, set_seed, timer  # noqa: E402
from src.preprocessing import load_splits  # noqa: E402

if TYPE_CHECKING:
    from src.attacks import GreedyWordAttack, ParaphraseAttack


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of a per-example 0/1 (or real) vector."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """CI of mean(a) - mean(b) for paired per-example scores, plus a two-sided bootstrap p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(a.mean() - b.mean()), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "p_value": float(min(1.0, p))}


def mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Exact McNemar test on paired correctness vectors (H0: both systems err equally often)."""
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return {"a_only_correct": n10, "b_only_correct": n01, "p_value": float(p)}


# --------------------------------------------------------------------------- clean evaluation
def clean_metrics(model: TextClassifier, texts: list[str], labels: list[int]) -> tuple[dict, np.ndarray]:
    """Accuracy (with CI), macro-F1 and latency on clean data. Also returns the class probabilities."""
    with timer() as t:
        probs = model.predict_proba(texts)
    preds = probs.argmax(1)
    correct = preds == np.asarray(labels)
    lo, hi = bootstrap_ci(correct)
    return {"accuracy": float(correct.mean()), "acc_ci_low": lo, "acc_ci_high": hi,
            "macro_f1": float(f1_score(labels, preds, average="macro")),
            "ms_per_example": 1000 * t["seconds"] / len(texts)}, probs


# --------------------------------------------------------------------------- attack evaluation
def attack_subset(cfg: dict) -> pd.DataFrame:
    """The fixed random subset of the test set every model is attacked on."""
    test = load_splits()["test"]
    n = min(cfg["attack"]["n_examples"], len(test))
    return test.sample(n=n, random_state=cfg["seed"]).reset_index(drop=True)


def summarize_attack(results: list[dict]) -> dict:
    """Aggregate per-example attack results into the metrics described in the module docstring."""
    status = np.array([r["status"] for r in results])
    succ = [r for r in results if r["status"] == "success"]
    n_s, n_f = int((status == "success").sum()), int((status == "failed").sum())
    robust = status == "failed"
    lo, hi = bootstrap_ci(robust)
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
    return {
        "n": len(results), "clean_acc": float((status != "skipped").mean()),
        "adv_acc": float(robust.mean()), "adv_acc_ci_low": lo, "adv_acc_ci_high": hi,
        "attack_success_rate": n_s / max(1, n_s + n_f),
        "avg_perturb_ratio": mean([r["perturb_ratio"] for r in succ]),
        "avg_queries": mean([r["num_queries"] for r in results if r["status"] != "skipped"]),
        "avg_semantic_sim": mean([r["semantic_sim"] for r in succ]),
    }


def run_attack(model: TextClassifier, attack: GreedyWordAttack | ParaphraseAttack, df: pd.DataFrame, out_path: Path) -> list[dict]:
    """Attack every example of ``df``; results are streamed to a JSONL file (resumable)."""
    done: list[dict] = []
    if out_path.exists():
        done = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for i in tqdm(range(len(done), len(df)), desc=out_path.stem, mininterval=15):
            r = attack.attack(model, df.text[i], int(df.label[i])).to_dict()
            f.write(json.dumps(r) + "\n")
            f.flush()
            done.append(r)
    return done


def make_model(cfg: dict, name: str) -> TextClassifier:
    """Load a run by name; a ``+spell`` suffix wraps it with the spell-correction defense."""
    from src.training import load_model

    if name.endswith("+spell"):
        from src.defenses import SpellCorrectedClassifier, SpellCorrector

        base = load_model(cfg, name[: -len("+spell")])
        model = SpellCorrectedClassifier(base, SpellCorrector(load_splits()["train"]["text"]))
        model.name = name
        return model
    return load_model(cfg, name)


def main() -> None:
    """Command-line entry point: clean evaluation or attack runs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["clean", "attack"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--attacks", nargs="+", default=["char", "synonym", "paraphrase"])
    ap.add_argument("--ranking", default="importance", choices=["importance", "random"])
    ap.add_argument("--max-ratio", type=float, default=None, help="override max_perturb_ratio")
    ap.add_argument("--sim-threshold", type=float, default=None, help="override synonym/paraphrase threshold")
    ap.add_argument("--n", type=int, default=None, help="override number of attacked examples")
    ap.add_argument("--tag", default="", help="suffix for result files (ablations)")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / args.config)
    set_seed(cfg["seed"])
    res_dir = PROJECT_ROOT / cfg["paths"]["results"]

    if args.mode == "clean":
        test = load_splits()["test"]
        for name in args.models:
            model = make_model(cfg, name)
            metrics, probs = clean_metrics(model, test.text.tolist(), test.label.tolist())
            save_json({"name": name, **metrics}, res_dir / "clean" / f"{name}.json")
            np.save(res_dir / "clean" / f"{name}_probs.npy", probs)
            print(name, {k: round(v, 4) for k, v in metrics.items()}, flush=True)
        return

    from src.attacks import SentenceEncoder, build_attack, load_or_build_paraphrases

    a = cfg["attack"]
    if args.n:
        a["n_examples"] = args.n
    df = attack_subset(cfg)
    enc = SentenceEncoder()
    paraphrases = load_or_build_paraphrases(df.text.tolist()) if "paraphrase" in args.attacks else None
    ratio = args.max_ratio if args.max_ratio is not None else a["max_perturb_ratio"]
    for name in args.models:
        model = make_model(cfg, name)
        for kind in args.attacks:
            if kind == "paraphrase":
                thr = args.sim_threshold if args.sim_threshold is not None else a["paraphrase_sim_threshold"]
                attack = build_attack(kind, enc, paraphrases, sim_threshold=thr)
            else:
                kw = dict(max_perturb_ratio=ratio, ranking=args.ranking, max_candidates=a["max_candidates"],
                          seed=cfg["seed"])
                if kind == "synonym":
                    kw["sim_threshold"] = args.sim_threshold if args.sim_threshold is not None else a["synonym_sim_threshold"]
                attack = build_attack(kind, enc, **kw)
            stem = f"{name}__{kind}" + (f"__{args.tag}" if args.tag else "")
            with timer() as t:
                results = run_attack(model, attack, df, res_dir / "attacks" / f"{stem}.jsonl")
            summary = {"model": name, "attack": kind, "tag": args.tag, **summarize_attack(results),
                       "seconds": t["seconds"]}
            save_json(summary, res_dir / "attacks" / f"{stem}.summary.json")
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
