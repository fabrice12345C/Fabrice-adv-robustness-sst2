"""Reproduce every experiment of the report, in order. Finished steps are skipped.

Usage::

    python run_experiments.py              # everything (~8-10 h on an 8-core CPU, ~1-2 h on a GPU)
    python run_experiments.py --phase attacks
    python run_experiments.py --dry-run    # print the commands only

Phases:
  train     baselines, transformers and defended models
  clean     clean test-set evaluation of every model
  attacks   char / synonym / paraphrase attacks on every model and defense
  ablations attack ranking, perturbation budget, similarity threshold
  report    tables, figures, significance tests and error analysis
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
CKPT = ROOT / "models" / "checkpoints"

BASE_MODELS = ["tfidf_word", "tfidf_char", "cnn", "bilstm", "bert_mini", "distilbert"]
DEFENDED = ["cnn__augment", "cnn__augment_char", "cnn__augment_syn", "cnn__adv", "cnn+spell",
            "distilbert__augment", "distilbert__adv", "distilbert+spell", "distilbert__adv+spell"]
ATTACKS = ["char", "synonym", "paraphrase"]


def train_steps() -> list[tuple[Path, list[str]]]:
    """Training steps: the base models, then the defended variants."""
    steps = [(CKPT / m, ["src/training.py", "--model", m]) for m in BASE_MODELS]
    for run in [d for d in DEFENDED if "+spell" not in d]:
        model, defense = run.split("__")
        steps.append((CKPT / run, ["src/training.py", "--model", model, "--defense", defense]))
    return steps


def clean_steps() -> list[tuple[Path, list[str]]]:
    """Clean-evaluation steps for every base and defended model."""
    return [(RES / "clean" / f"{m}.json", ["src/evaluation.py", "clean", "--models", m])
            for m in BASE_MODELS + DEFENDED]


def attack_steps() -> list[tuple[Path, list[str]]]:
    """Attack steps: every model against the char, synonym and paraphrase attacks."""
    return [(RES / "attacks" / f"{m}__{a}.summary.json", ["src/evaluation.py", "attack", "--models", m, "--attacks", a])
            for m in BASE_MODELS + DEFENDED for a in ATTACKS]


def ablation_steps() -> list[tuple[Path, list[str]]]:
    """Ablation steps: A1 random ranking, A2 perturbation budget, A3 similarity threshold."""
    steps = []
    # A1: word-importance ranking vs random order
    for m in ["cnn", "bert_mini", "distilbert"]:
        for a in ["char", "synonym"]:
            steps.append((RES / "attacks" / f"{m}__{a}__rank_random.summary.json",
                          ["src/evaluation.py", "attack", "--models", m, "--attacks", a, "--ranking", "random",
                           "--tag", "rank_random"]))
    # A2: perturbation budget
    for m in ["cnn", "bert_mini", "distilbert"]:
        for a in ["char", "synonym"]:
            for r in ["0.1", "0.2", "0.5"]:
                steps.append((RES / "attacks" / f"{m}__{a}__budget{r}.summary.json",
                              ["src/evaluation.py", "attack", "--models", m, "--attacks", a, "--max-ratio", r,
                               "--tag", f"budget{r}"]))
    # A3: semantic-similarity constraint of the synonym / paraphrase attacks
    for m in ["cnn", "bert_mini", "distilbert"]:
        for a in ["synonym", "paraphrase"]:
            for s in ["0.7", "0.9"]:
                steps.append((RES / "attacks" / f"{m}__{a}__sim{s}.summary.json",
                              ["src/evaluation.py", "attack", "--models", m, "--attacks", a, "--sim-threshold", s,
                               "--tag", f"sim{s}"]))
    return steps


def report_steps() -> list[tuple[Path | None, list[str]]]:
    """Final steps: hyper-parameter search, transfer evaluation, tables/figures, error analysis."""
    return [(RES / "hparams.csv", ["src/hparam_search.py"]), (None, ["src/transfer_eval.py"]),
            (None, ["src/report_tables.py"]), (None, ["src/error_analysis.py"])]


PHASES = {"train": train_steps, "clean": clean_steps, "attacks": attack_steps, "ablations": ablation_steps,
          "report": report_steps}


def main() -> None:
    """Parse the phases to run and execute every step whose output is missing."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", nargs="+", choices=list(PHASES), default=list(PHASES))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for phase in args.phase:
        for done_marker, cmd in PHASES[phase]():
            if done_marker is not None and done_marker.exists():
                continue
            print(f"\n>>> [{phase}] python {' '.join(cmd)}", flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
