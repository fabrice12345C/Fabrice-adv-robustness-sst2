"""Small hyper-parameter searches on the dev split, justifying the values in config.yaml.

* TF-IDF + LR : regularisation C
* TextCNN     : learning rate x dropout
* BERT-mini   : learning rate (1 epoch on a 20k subset to fit the CPU budget)

DistilBERT is not tuned (one CPU run = ~20 min); we use the standard
fine-tuning recipe (lr 3e-5, batch 32, linear warm-up 6%) from Devlin et al. (2019)
and Sanh et al. (2019), and state this as a limitation.

Usage: ``python src/hparam_search.py`` -> ``results/hparams.csv``
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models.baseline import NeuralTextClassifier, TfidfLogReg  # noqa: E402
from models.utils import PROJECT_ROOT, load_config, set_seed, timer  # noqa: E402
from src.preprocessing import Vocab, load_splits  # noqa: E402


def main() -> None:
    """Grid-search the main hyper-parameters of TF-IDF, CNN and BERT-mini on the dev set."""
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    set_seed(cfg["seed"])
    s = load_splits()
    tr_t, tr_y = s["train"].text.tolist(), s["train"].label.tolist()
    dev_t, dev_y = s["dev"].text.tolist(), np.asarray(s["dev"].label)
    rows = []

    for C in [0.25, 0.5, 1, 2, 4, 8, 16]:
        m = TfidfLogReg("word", C).fit(tr_t, tr_y)
        rows.append({"model": "tfidf_word", "params": f"C={C}", "dev_acc": (m.predict(dev_t) == dev_y).mean()})
        print(rows[-1], flush=True)

    vocab = Vocab.build(tr_t)
    for lr, dp in itertools.product([3e-4, 1e-3, 3e-3], [0.3, 0.5]):
        m = NeuralTextClassifier("cnn", vocab, 64, dropout=dp)
        h = m.fit(tr_t, tr_y, (dev_t, dev_y), epochs=3, lr=lr, seed=cfg["seed"], verbose=False)
        rows.append({"model": "cnn", "params": f"lr={lr},dropout={dp}", "dev_acc": h["best_dev_acc"]})
        print(rows[-1], flush=True)

    from models.advanced import TransformerClassifier

    sub = s["train"].sample(20000, random_state=cfg["seed"])
    for lr in [3e-5, 1e-4, 3e-4]:
        m = TransformerClassifier(cfg["models"]["bert_mini"]["model_name"])
        with timer() as t:
            h = m.fit(sub.text.tolist(), sub.label.tolist(), (dev_t, dev_y), epochs=1, lr=lr, verbose=False)
        rows.append({"model": "bert_mini", "params": f"lr={lr} (20k, 1 ep)", "dev_acc": h["best_dev_acc"],
                     "seconds": t["seconds"]})
        print(rows[-1], flush=True)

    out = PROJECT_ROOT / cfg["paths"]["results"] / "hparams.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
