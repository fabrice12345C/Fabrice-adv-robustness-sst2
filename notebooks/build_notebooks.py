"""Generate (and optionally execute) the two notebooks from code, so they stay in sync with ``src/``.

Usage::

    python notebooks/build_notebooks.py            # write the .ipynb files
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option('display.max_colwidth', 120)"""


def nb(cells: list[str]) -> nbf.NotebookNode:
    """Build a notebook from strings; a 'md:' prefix marks a markdown cell, others are code."""
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return book


exploration = nb([
    "md:# 1. Data exploration — SST-2\nWhat the data looks like, and which properties matter for adversarial robustness.",
    SETUP,
    "from src.preprocessing import load_splits, dataset_stats\nsplits = load_splits()\ndataset_stats(splits)",
    "md:**Observation.** Train items are *phrases* (median 7 words) parsed out of the SST trees, while the test set "
    "has full sentences (median 19 words). Many dev phrases are sub-phrases of training sentences, so dev accuracy "
    "is optimistic: we only use it for model selection and report everything on the test set.",
    "fig, ax = plt.subplots(figsize=(7,3))\nfor name in ['train','test']:\n"
    "    splits[name].text.str.split().str.len().plot.hist(bins=40, alpha=.6, density=True, ax=ax, label=name)\n"
    "ax.set_xlabel('words'); ax.legend(); ax.set_title('Length distribution'); plt.show()",
    "splits['test'].sample(8, random_state=1)",
    "md:## Sentiment-word coverage\nHow many test sentences contain an explicit opinion word (Hu & Liu lexicon)? "
    "Attacks target exactly these words, so this bounds how 'easy' word-level attacks can be.",
    "from src.error_analysis import Lexicon, NEGATIONS, CONTRAST\nlex = Lexicon()\nt = splits['test']\n"
    "c = t.text.map(lex.counts)\nprint('has opinion word: %.1f%%' % (100*np.mean([p+n>0 for p,n in c])))\n"
    "print('has negation   : %.1f%%' % (100*t.text.map(lambda s: bool(NEGATIONS & set(s.split()))).mean()))\n"
    "print('has contrast   : %.1f%%' % (100*t.text.map(lambda s: bool(CONTRAST & set(s.split()))).mean()))",
    "md:## Vocabulary coverage\nTest words unseen in training become `<unk>` for the CNN/BiLSTM: typo attacks "
    "exploit exactly this.",
    "from collections import Counter\nvocab = Counter(w for s in splits['train'].text for w in s.split())\n"
    "toks = [w for s in t.text for w in s.split()]\nprint('test tokens OOV: %.2f%%' % (100*np.mean([w not in vocab for w in toks])))\n"
    "print('train vocab size:', len(vocab))",
    "md:## What the attacks produce\nOne example of each attack on the trained CNN (fast to query).",
    "from src.evaluation import make_model\nfrom models.utils import load_config\nfrom src.attacks import CharAttack, SynonymAttack\n"
    "cfg = load_config(ROOT/'configs/config.yaml'); cnn = make_model(cfg, 'cnn')\n"
    "s = \"the acting , costumes , music , cinematography and sound are all astounding given the production 's austere locales .\"\n"
    "for atk in [CharAttack(seed=0), SynonymAttack(sim_threshold=0)]:\n"
    "    r = atk.attack(cnn, s, 1); print(atk.name, r.status, '|', r.perturbed_text, '| P(pos):', round(r.perturbed_conf,3))",
])

analysis = nb([
    "md:# 2. Results analysis\nLoads the result tables produced by `run_experiments.py` / `src/report_tables.py` "
    "and the error analysis from `src/error_analysis.py`.",
    SETUP,
    "tab = ROOT/'results'/'tables'\nmain = pd.read_csv(tab/'1_main_robustness.csv'); main",
    "md:## Robustness of the architectures",
    "from IPython.display import Image\nImage(str(ROOT/'figures'/'main_robustness.png'))",
    "md:## Defenses",
    "pd.read_csv(tab/'2_defenses.csv')",
    "Image(str(ROOT/'figures'/'defenses.png'))",
    "md:## Statistical significance (paired: same test sentences)\nMcNemar's exact test on per-example "
    "correctness + paired-bootstrap 95% CI of the accuracy difference (percentage points).",
    "pd.read_csv(tab/'3_significance.csv')",
    "md:## Ablations",
    "abl = pd.read_csv(tab/'4_ablations.csv'); abl",
    "Image(str(ROOT/'figures'/'ablation_budget.png'))",
    "md:## Error analysis (DistilBERT)",
    "summ = json.load(open(ROOT/'results'/'error_analysis'/'distilbert_summary.json'))\n"
    "print(json.dumps({k: summ[k] for k in ['n_clean_errors','n_adversarial_errors','clean_primary','adversarial_primary']}, indent=1))",
    "pd.DataFrame(summ['clean_tag_rates']).T.rename_axis('tag')",
    "Image(str(ROOT/'figures'/'error_categories_distilbert.png'))",
    "adv = pd.read_csv(ROOT/'results'/'error_analysis'/'distilbert_adversarial_errors.csv')\n"
    "adv.groupby(['attack','primary']).head(1)[['attack','primary','original','adversarial']]",
])

if __name__ == "__main__":
    nbf.write(exploration, HERE / "exploration.ipynb")
    nbf.write(analysis, HERE / "analysis.ipynb")
    print("written")
