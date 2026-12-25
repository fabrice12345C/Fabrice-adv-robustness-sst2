"""Transfer (non-adaptive) evaluation of defenses.

The main evaluation attacks every defended model *directly* (adaptive attack: the
attacker queries the defended pipeline). Here we measure the weaker but common
*transfer* setting: the successful adversarial sentences found against an
undefended source model are simply fed to each defended model.

Comparing the two settings shows how much of a defense's apparent benefit
survives an attacker who knows about it (cf. Athalye et al., 2018).

Usage: ``python src/transfer_eval.py [--source distilbert]`` -> ``results/tables/6_transfer.csv``
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models.utils import PROJECT_ROOT, load_config  # noqa: E402
from src.evaluation import bootstrap_ci, make_model  # noqa: E402


def main() -> None:
    """Feed the source model's successful adversarial texts to the defended models."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="distilbert")
    ap.add_argument("--targets", nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    res = PROJECT_ROOT / cfg["paths"]["results"]
    src = args.source.split("__")[0]
    targets = args.targets or [args.source] + [f"{src}__augment", f"{src}__adv", f"{src}+spell", f"{src}__adv+spell"]

    rows = []
    for atk in ["char", "synonym", "paraphrase"]:
        p = res / "attacks" / f"{args.source}__{atk}.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        succ = [r for r in recs if r["status"] == "success"]
        if not succ:
            continue
        texts = [r["perturbed_text"] for r in succ]
        labels = np.array([r["label"] for r in succ])
        for t in targets:
            if not (PROJECT_ROOT / cfg["paths"]["checkpoints"] / t.replace("+spell", "")).exists():
                continue
            correct = make_model(cfg, t).predict(texts) == labels
            lo, hi = bootstrap_ci(correct)
            adaptive = res / "attacks" / f"{t}__{atk}.summary.json"
            rows.append({"attack": atk, "target": t, "n_adv_examples": len(succ),
                         "transfer_recovered_%": round(100 * correct.mean(), 1),
                         "ci95": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                         "adaptive_ASR_%": round(100 * json.loads(adaptive.read_text())["attack_success_rate"], 1)
                         if adaptive.exists() else None})
            print(rows[-1], flush=True)
    out = res / "tables" / "6_transfer.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
