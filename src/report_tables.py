"""Aggregate all results into report tables, significance tests and figures.

Outputs:
* ``results/tables/*.csv``  - main robustness table, defenses, ablations, significance
* ``figures/*.png``         - charts used in the report and the demo

Usage: ``python src/report_tables.py``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models.utils import PROJECT_ROOT, load_config  # noqa: E402
from src.evaluation import mcnemar, paired_bootstrap_diff  # noqa: E402
from src.preprocessing import load_splits  # noqa: E402

CFG = load_config(PROJECT_ROOT / "configs" / "config.yaml")
RES = PROJECT_ROOT / CFG["paths"]["results"]
FIG = PROJECT_ROOT / CFG["paths"]["figures"]
TAB = RES / "tables"
ATTACKS = ["char", "synonym", "paraphrase"]
BASE = ["tfidf_word", "tfidf_char", "cnn", "bilstm", "bert_mini", "distilbert"]
# validated categorical palette (fixed order: clean, char, synonym, paraphrase)
COLORS = {"clean": "#257de0", "char": "#f47230", "synonym": "#00b894", "paraphrase": "#f2a600"}
TEXT, GRID = "#191919", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True})


# --------------------------------------------------------------------------- loading
def load_summary(model: str, attack: str, tag: str = "") -> dict | None:
    """Load an attack summary JSON, or None if the run is missing."""
    p = RES / "attacks" / (f"{model}__{attack}" + (f"__{tag}" if tag else "") + ".summary.json")
    return json.loads(p.read_text()) if p.exists() else None


def load_attack_rows(model: str, attack: str, tag: str = "") -> list[dict] | None:
    """Load the per-example attack results (JSONL), or None if the run is missing."""
    p = RES / "attacks" / (f"{model}__{attack}" + (f"__{tag}" if tag else "") + ".jsonl")
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_clean(model: str) -> dict | None:
    """Load the clean-evaluation metrics of a model, or None."""
    p = RES / "clean" / f"{model}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_train(model: str) -> dict:
    """Load the training log (time, parameters) of a model; '+spell' uses its base model."""
    p = RES / "training" / f"{model.replace('+spell', '')}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def pct(x: float | None) -> float | None:
    """Convert a fraction to a percentage rounded to 0.1, keeping None/NaN as None."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * x, 1)


# --------------------------------------------------------------------------- tables
def robustness_table(models: list[str]) -> pd.DataFrame:
    """Build the robustness table: clean metrics and per-attack adversarial accuracy/ASR."""
    rows = []
    for m in models:
        c, tr = load_clean(m), load_train(m)
        if c is None:
            continue
        row = {"model": m, "params_M": round(tr.get("num_parameters", 0) / 1e6, 2),
               "train_min": round(tr.get("train_seconds", 0) / 60, 1),
               "ms/ex": round(c["ms_per_example"], 2),
               "clean_acc": pct(c["accuracy"]), "clean_ci": f"[{pct(c['acc_ci_low'])}, {pct(c['acc_ci_high'])}]",
               "macro_f1": pct(c["macro_f1"])}
        for a in ATTACKS:
            s = load_summary(m, a)
            if s:
                row[f"{a}_adv_acc"] = pct(s["adv_acc"])
                row[f"{a}_ASR"] = pct(s["attack_success_rate"])
                row[f"{a}_pert"] = pct(s["avg_perturb_ratio"])
                row[f"{a}_queries"] = round(s["avg_queries"], 1)
                row[f"{a}_sim"] = round(s["avg_semantic_sim"], 3) if not np.isnan(s["avg_semantic_sim"]) else None
        rows.append(row)
    return pd.DataFrame(rows)


def significance_table(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """McNemar + paired bootstrap for clean accuracy and per-attack adversarial accuracy."""
    test_y = load_splits()["test"].label.to_numpy()
    rows = []
    for a_name, b_name in pairs:
        pa, pb = RES / "clean" / f"{a_name}_probs.npy", RES / "clean" / f"{b_name}_probs.npy"
        if pa.exists() and pb.exists():
            ca, cb = np.load(pa).argmax(1) == test_y, np.load(pb).argmax(1) == test_y
            rows.append({"A": a_name, "B": b_name, "metric": "clean_acc", **_sig(ca, cb)})
        for atk in ATTACKS:
            ra, rb = load_attack_rows(a_name, atk), load_attack_rows(b_name, atk)
            if ra and rb and len(ra) == len(rb):
                ca = np.array([r["status"] == "failed" for r in ra])
                cb = np.array([r["status"] == "failed" for r in rb])
                rows.append({"A": a_name, "B": b_name, "metric": f"{atk}_adv_acc", **_sig(ca, cb)})
    return pd.DataFrame(rows)


def _sig(ca: np.ndarray, cb: np.ndarray) -> dict:
    """Paired bootstrap difference and McNemar p-value for two correctness vectors."""
    d = paired_bootstrap_diff(ca, cb)
    mc = mcnemar(ca, cb)
    return {"acc_A": pct(ca.mean()), "acc_B": pct(cb.mean()), "diff_pts": pct(d["diff"]),
            "ci95_pts": f"[{pct(d['ci_low'])}, {pct(d['ci_high'])}]", "mcnemar_p": float(f"{mc['p_value']:.3g}"),
            "significant_0.05": mc["p_value"] < 0.05}


def ablation_table() -> pd.DataFrame:
    """Build the ablation table (ranking, budget, similarity threshold)."""
    rows = []
    for m in ["cnn", "bert_mini", "distilbert"]:
        for a in ["char", "synonym", "paraphrase"]:
            variants = [("default", "")]
            if a != "paraphrase":
                variants += [("ranking=random", "rank_random")] + [(f"budget={r}", f"budget{r}") for r in ("0.1", "0.2", "0.5")]
            if a != "char":
                variants += [(f"sim>={s}", f"sim{s}") for s in ("0.7", "0.9")]
            for label, tag in variants:
                s = load_summary(m, a, tag)
                if s:
                    rows.append({"model": m, "attack": a, "variant": label, "adv_acc": pct(s["adv_acc"]),
                                 "ASR": pct(s["attack_success_rate"]), "pert": pct(s["avg_perturb_ratio"]),
                                 "queries": round(s["avg_queries"], 1),
                                 "sim": round(s["avg_semantic_sim"], 3) if not np.isnan(s["avg_semantic_sim"]) else None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def grouped_bars(df: pd.DataFrame, title: str, fname: str) -> None:
    """Clean vs adversarial accuracy per model (one group per model, one bar per condition)."""
    if df.empty:
        return
    series = [("clean", "clean_acc", "Clean")] + [(a, f"{a}_adv_acc", f"Under {a} attack") for a in ATTACKS]
    series = [s for s in series if s[1] in df.columns]
    x = np.arange(len(df))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(df) + 2), 3.8))
    for k, (key, col, label) in enumerate(series):
        vals = df[col].fillna(0).to_numpy()
        bars = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w - 0.02, color=COLORS[key], label=label,
                      edgecolor="white", linewidth=1)
        if key != "clean":  # selective direct labels: adversarial accuracy values only
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7,
                        color=TEXT)
    ax.set_xticks(x, df["model"], rotation=20, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.legend(ncol=len(series), frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


def budget_curves(abl: pd.DataFrame) -> None:
    """Adversarial accuracy vs perturbation budget (A2), one panel per attack."""
    if abl.empty:
        return
    model_colors = {"cnn": "#257de0", "bert_mini": "#f47230", "distilbert": "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    for ax, a in zip(axes, ["char", "synonym"]):
        ends: list[tuple[float, float, str]] = []
        for m, col in model_colors.items():
            pts = []
            for r, label in [(0.1, "budget=0.1"), (0.2, "budget=0.2"), (0.3, "default"), (0.5, "budget=0.5")]:
                hit = abl[(abl.model == m) & (abl.attack == a) & (abl.variant == label)]
                if len(hit):
                    pts.append((r, hit.adv_acc.iloc[0]))
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "-o", color=col, lw=2, ms=6, mec="white", mew=1.5, label=m)
                ends.append((xs[-1], ys[-1], m))
        # direct end labels, nudged apart so they never collide (min. 4 points apart)
        placed: list[float] = []
        for x_end, y_end, m in sorted(ends, key=lambda e: e[1]):
            y_lab = max([y_end] + [p + 4 for p in placed])
            placed.append(y_lab)
            ax.annotate(m, (x_end, y_end), xytext=(x_end + 0.015, y_lab), textcoords="data", fontsize=8,
                        va="center", color=TEXT)
        ax.set_title(f"{a} attack", loc="left", fontsize=10)
        ax.set_xlabel("Max. fraction of words perturbed")
        ax.set_xticks([0.1, 0.2, 0.3, 0.5])
        ax.set_xlim(0.05, 0.62)
    axes[0].set_ylabel("Adversarial accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ablation_budget.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Write all tables (CSV) and figures (PNG)."""
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    main_t = robustness_table(BASE)
    main_t.to_csv(TAB / "1_main_robustness.csv", index=False)
    grouped_bars(main_t, "Clean vs. adversarial accuracy on SST-2 (500 attacked test sentences)", "main_robustness.png")

    defended = ["cnn", "cnn__augment", "cnn__augment_char", "cnn__augment_syn", "cnn__adv", "cnn+spell",
                "distilbert", "distilbert__augment", "distilbert__adv", "distilbert+spell", "distilbert__adv+spell"]
    def_t = robustness_table(defended)
    def_t.to_csv(TAB / "2_defenses.csv", index=False)
    grouped_bars(def_t, "Defenses: clean vs. adversarial accuracy (adaptive attacks)", "defenses.png")

    pairs = [("distilbert", m) for m in BASE if m != "distilbert"] + \
            [(d, "distilbert") for d in ["distilbert__augment", "distilbert__adv", "distilbert+spell",
                                         "distilbert__adv+spell"]] + \
            [(d, "cnn") for d in ["cnn__augment", "cnn__augment_char", "cnn__augment_syn", "cnn__adv", "cnn+spell"]] + \
            [("tfidf_char", "tfidf_word"), ("distilbert", "bert_mini")]
    significance_table(pairs).to_csv(TAB / "3_significance.csv", index=False)

    abl = ablation_table()
    abl.to_csv(TAB / "4_ablations.csv", index=False)
    budget_curves(abl)

    hp = RES / "hparams.csv"
    if hp.exists():
        pd.read_csv(hp).to_csv(TAB / "5_hyperparameters.csv", index=False)
    print(main_t.to_string(index=False))
    print(def_t.to_string(index=False))


if __name__ == "__main__":
    main()
