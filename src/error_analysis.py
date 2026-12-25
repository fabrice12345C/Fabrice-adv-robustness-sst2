"""Error analysis: categorise clean misclassifications and successful adversarial examples.

Two error populations for a given model (default: DistilBERT, our best model):

1. **Clean errors** - test sentences the model gets wrong without any attack.
2. **Adversarial errors** - successful attacks (char / synonym / paraphrase).

Categories are assigned by transparent rules built on the Hu & Liu (2004) opinion
lexicon, negation/contrast cue lists, the training vocabulary and POS tags, so the
categorisation is reproducible. Each error gets one *primary* category (first rule
that fires, in the priority order below) and all matching *tags* (multi-label).
A sample is exported for manual validation of the rules.

Usage: ``python src/error_analysis.py [--model distilbert]``
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models.utils import PROJECT_ROOT, load_config, save_json  # noqa: E402
from src.preprocessing import load_splits  # noqa: E402

NEGATIONS = {"not", "n't", "no", "never", "nothing", "neither", "nor", "none", "without", "hardly", "barely",
             "nobody", "nowhere", "cannot", "lack", "lacks", "lacking"}
CONTRAST = {"but", "although", "though", "yet", "however", "despite", "while", "whereas", "nevertheless",
            "even", "still", "unfortunately", "instead"}
INTENSIFIERS = {"too", "so", "very", "really", "most", "more", "less", "least", "enough", "much", "only", "just"}


class Lexicon:
    """Hu & Liu opinion lexicon (+ simple polarity lookups)."""

    def __init__(self) -> None:
        """Load the Hu & Liu opinion lexicon (positive and negative word sets)."""
        from nltk.corpus import opinion_lexicon

        from src.attacks import ensure_nltk

        ensure_nltk()
        self.pos, self.neg = set(opinion_lexicon.positive()), set(opinion_lexicon.negative())

    def polarity(self, w: str) -> int:
        """Return +1 for a positive word, -1 for a negative word, 0 otherwise."""
        return 1 if w in self.pos else -1 if w in self.neg else 0

    def counts(self, text: str) -> tuple[int, int]:
        """Return the number of positive and negative lexicon words in the text."""
        ws = text.split()
        return sum(w in self.pos for w in ws), sum(w in self.neg for w in ws)


# --------------------------------------------------------------------------- clean errors
CLEAN_PRIORITY = ["negation", "contrast", "mixed_polarity", "no_sentiment_words", "opposite_polarity_words",
                  "rare_words", "other"]


def categorize_clean(text: str, label: int, conf_wrong: float, lex: Lexicon, vocab_freq: Counter) -> dict:
    """Rule-based tags for a clean misclassification (``conf_wrong`` = P(predicted wrong class))."""
    ws = text.split()
    npos, nneg = lex.counts(text)
    tags = []
    if NEGATIONS & set(ws):
        tags.append("negation")
    if CONTRAST & set(ws):
        tags.append("contrast")
    if npos and nneg:
        tags.append("mixed_polarity")
    if npos + nneg == 0:
        tags.append("no_sentiment_words")  # implicit sentiment, irony, world knowledge
    if (label == 1 and nneg > npos) or (label == 0 and npos > nneg):
        tags.append("opposite_polarity_words")  # surface words point to the wrong class
    if any(vocab_freq.get(w, 0) < 3 and w.isalpha() for w in ws):
        tags.append("rare_words")
    primary = next((c for c in CLEAN_PRIORITY if c in tags), "other")
    return {"primary": primary, "tags": "|".join(tags), "length": len(ws), "conf_wrong": conf_wrong,
            "high_conf_error": conf_wrong > 0.95, "long": len(ws) > 30}


# --------------------------------------------------------------------------- adversarial errors
def categorize_adversarial(r: dict, lex: Lexicon, vocab: set[str], tagger: Callable[[list[str]], list[tuple[str, str]]]) -> dict:
    """Rule-based category for a successful attack result dict."""
    a = r["attack"]
    changes = r.get("changes") or []
    orig_words = [c[1] for c in changes]
    new_words = [c[2] for c in changes]
    hit_sentiment = any(lex.polarity(w) != 0 for w in orig_words)
    out = {"n_changes": len(changes), "hit_sentiment_word": hit_sentiment}

    if a == "char":
        creates_real_word = any(w in vocab for w in new_words)
        if creates_real_word:
            primary = "typo_creates_valid_word"
        elif len(changes) == 1 and hit_sentiment:
            primary = "single_typo_on_sentiment_word"
        elif hit_sentiment:
            primary = "multiple_typos_incl_sentiment_word"
        else:
            primary = "typos_on_neutral_words_only"
    elif a == "synonym":
        flips = [lex.polarity(o) * lex.polarity(n) < 0 or (lex.polarity(o) != 0 and lex.polarity(n) == 0
                 and lex.polarity(o) == (1 if r["label"] == 1 else -1)) for o, n in zip(orig_words, new_words)]
        polarity_reversal = any(lex.polarity(o) * lex.polarity(n) < 0 for o, n in zip(orig_words, new_words))
        intro_opposite = any(lex.polarity(n) == (-1 if r["label"] == 1 else 1) for n in new_words)
        # grammaticality: did the POS tag change at a substituted position?
        o_tags = [t for _, t in tagger(r["original_text"].split())]
        p_tags = [t for _, t in tagger(r["perturbed_text"].split())]
        pos_mismatch = any(i < len(o_tags) and i < len(p_tags) and o_tags[i] != p_tags[i] for i, _, _ in changes)
        out["pos_mismatch"] = pos_mismatch
        if polarity_reversal or intro_opposite:
            primary = "label_changing_substitution"  # invalid adversarial example
        elif any(flips):
            primary = "sentiment_word_weakened"
        elif hit_sentiment:
            primary = "same_polarity_synonym"  # genuine model brittleness
        elif pos_mismatch:
            primary = "ungrammatical_substitution"
        else:
            primary = "neutral_word_substitution"  # spurious reliance on non-sentiment words
    else:  # paraphrase
        o, p = r["original_text"].split(), r["perturbed_text"].split()
        neg_o, neg_p = sum(w in NEGATIONS for w in o), sum(w in NEGATIONS for w in p)
        sent_o = {w for w in o if lex.polarity(w)}
        sent_p = {w for w in p if lex.polarity(w)}
        if neg_o != neg_p:
            primary = "negation_changed"
        elif sent_o - sent_p and not (sent_p - sent_o):
            primary = "sentiment_words_dropped"
        elif sent_o != sent_p:
            primary = "sentiment_words_replaced"
        elif r["semantic_sim"] < 0.85:
            primary = "meaning_drift"
        else:
            primary = "faithful_paraphrase"  # same sentiment words, model still flips
    out["primary"] = primary
    return out


# --------------------------------------------------------------------------- reporting
def describe_bins(df: pd.DataFrame, col: str, bins: list[float], labels: list[str]) -> dict:
    """Count rows and error rate per bin of a numeric column."""
    cut = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    return df.groupby(cut, observed=False)["success"].agg(["mean", "count"]).round(3).to_dict(orient="index")


def plot_categories(counts: dict[str, Counter], path: Path) -> None:
    """Horizontal bars of primary categories, one panel per error population (single series each)."""
    panels = [(k, v) for k, v in counts.items() if v]
    ncols = 2
    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.5, 3.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax, (name, c) in zip(axes, panels):
        items = c.most_common()[::-1]
        ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items], color="#257de0", height=0.6)
        for i, (_, v) in enumerate(items):
            ax.text(v, i, f" {v}", va="center", fontsize=8, color="#191919")
        ax.set_title(f"{name} (n={sum(c.values())})", loc="left", fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", color="#e5e5e5")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Categorize the clean and adversarial errors of a model and write tables, examples and figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert")
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    res = PROJECT_ROOT / cfg["paths"]["results"]
    out_dir = res / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    import nltk

    lex = Lexicon()
    splits = load_splits()
    vocab_freq = Counter(w for t in splits["train"].text for w in t.split())
    vocab = set(vocab_freq)

    # ---- 1. clean errors
    test = splits["test"]
    probs = np.load(res / "clean" / f"{args.model}_probs.npy")
    pred = probs.argmax(1)
    wrong = np.nonzero(pred != test.label.to_numpy())[0]
    clean_rows = []
    for i in wrong:
        t, y = test.text[i], int(test.label[i])
        clean_rows.append({"text": t, "label": y, "pred": int(pred[i]),
                           **categorize_clean(t, y, float(probs[i, pred[i]]), lex, vocab_freq)})
    clean = pd.DataFrame(clean_rows)
    clean.to_csv(out_dir / f"{args.model}_clean_errors.csv", index=False)

    # base rates of the same tags on correctly classified sentences (is the tag over-represented in errors?)
    right = np.nonzero(pred == test.label.to_numpy())[0]
    base = Counter()
    for i in right:
        base.update(categorize_clean(test.text[i], int(test.label[i]), 0.0, lex, vocab_freq)["tags"].split("|"))
    err_tags = Counter(tag for ts in clean.tags for tag in ts.split("|") if tag)
    tag_rates = {tag: {"in_errors_%": round(100 * err_tags[tag] / max(1, len(clean)), 1),
                       "in_correct_%": round(100 * base[tag] / max(1, len(right)), 1)}
                 for tag in CLEAN_PRIORITY[:-1]}

    # ---- 2. adversarial errors (successful attacks) + success-rate breakdowns
    adv_rows, all_rows = [], []
    for atk in ["char", "synonym", "paraphrase"]:
        p = res / "attacks" / f"{args.model}__{atk}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["status"] == "skipped":
                continue
            all_rows.append({"attack": atk, "success": r["status"] == "success", "label": r["label"],
                             "length": len(r["original_text"].split()), "orig_conf": r["original_conf"]})
            if r["status"] == "success":
                cat = categorize_adversarial(r, lex, vocab, nltk.pos_tag)
                adv_rows.append({"attack": atk, "original": r["original_text"], "adversarial": r["perturbed_text"],
                                 "label": r["label"], "changes": json.dumps(r["changes"]),
                                 "semantic_sim": r["semantic_sim"], "perturb_ratio": r["perturb_ratio"], **cat})
    adv = pd.DataFrame(adv_rows)
    adv.to_csv(out_dir / f"{args.model}_adversarial_errors.csv", index=False)
    allr = pd.DataFrame(all_rows)

    summary: dict = {"model": args.model, "n_clean_errors": len(clean), "n_adversarial_errors": len(adv),
                     "clean_primary": clean.primary.value_counts().to_dict() if len(clean) else {},
                     "clean_tag_rates": tag_rates,
                     "clean_high_conf_errors": int(clean.high_conf_error.sum()) if len(clean) else 0}
    if len(adv):
        summary["adversarial_primary"] = {a: g.primary.value_counts().to_dict() for a, g in adv.groupby("attack")}
        summary["changed_word_is_sentiment_word_%"] = {
            a: round(100 * g.hit_sentiment_word.mean(), 1) for a, g in adv[adv.attack != "paraphrase"].groupby("attack")}
    if len(allr):
        summary["success_by_length"] = {a: describe_bins(g, "length", [0, 10, 20, 30, 100],
                                                         ["1-10", "11-20", "21-30", ">30"]) for a, g in allr.groupby("attack")}
        summary["success_by_confidence"] = {a: describe_bins(g, "orig_conf", [0.5, 0.9, 0.99, 1.0],
                                                             ["0.5-0.9", "0.9-0.99", ">0.99"]) for a, g in allr.groupby("attack")}
        summary["success_by_label"] = {a: g.groupby("label").success.mean().round(3).to_dict()
                                       for a, g in allr.groupby("attack")}
    save_json(summary, out_dir / f"{args.model}_summary.json")

    # ---- examples per category (for the report) + a manual-validation sample
    ex = {}
    for name, df in [("clean", clean)] + [(a, g) for a, g in adv.groupby("attack")] if len(adv) else [("clean", clean)]:
        ex[name] = {cat: g.head(3).drop(columns=[c for c in ("tags",) if c in g]).to_dict(orient="records")
                    for cat, g in df.groupby("primary")}
    save_json(ex, out_dir / f"{args.model}_examples.json")
    manual = out_dir / f"{args.model}_synonym_manual_sample.csv"
    if len(adv) and not manual.exists():  # never overwrite a manually annotated sample
        adv[adv.attack == "synonym"].sample(frac=1, random_state=0).head(50)[
            ["original", "adversarial", "label", "primary"]].assign(label_preserved="", note="").to_csv(
            manual, index=False)

    counts = {"Clean errors": Counter(clean.primary)} if len(clean) else {}
    for a, g in adv.groupby("attack") if len(adv) else []:
        counts[f"{a} attack"] = Counter(g.primary)
    plot_categories(counts, PROJECT_ROOT / cfg["paths"]["figures"] / f"error_categories_{args.model}.png")
    print(json.dumps({k: summary[k] for k in summary if k in ("n_clean_errors", "n_adversarial_errors",
                                                              "clean_primary", "adversarial_primary")}, indent=1))


if __name__ == "__main__":
    main()
