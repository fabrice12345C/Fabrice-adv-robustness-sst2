# Adversarial Robustness for Text Classification

*NLP final project, option 10: attacking and defending sentiment classifiers on SST-2.*

**Author:** Fabrice Afopa (CentraleSupélec) · **Report:** [report.pdf](report.pdf)

## Overview

Sentiment classifiers are accurate on clean benchmarks, but a few changes that a human barely notices can fool them: a typo (`terrible → terrib1e`), a synonym (`film → picture`) or a paraphrase. This project measures how fragile different architectures are and which defenses help.

**Approach.** I implemented three **black-box attacks from scratch** that work against any model through its predicted probabilities:

- **char**: DeepWordBug-style typos (swap, delete, insert, keyboard and look-alike characters)
- **synonym**: TextFooler-style WordNet synonyms, constrained by part of speech and sentence-encoder similarity
- **paraphrase**: back-translation through French and German with MarianMT

The char and synonym attacks share a greedy search. Words are ranked by how much deleting them lowers the true-class probability, and the most important ones are perturbed first, within a budget of 30 % of the words.

The attacks are run against **6 architectures**: TF-IDF with word and with character n-grams, TextCNN, BiLSTM, BERT-mini and DistilBERT. They are also run against **3 defenses**: random noisy data augmentation, adversarial training and a spell-correction front-end. Defenses are always evaluated with **adaptive** attacks, meaning the attacker queries the defended pipeline itself.

**Analysis.** Paired significance tests (McNemar, paired bootstrap) are used throughout. The 3 ablations cover word ranking, perturbation budget and the similarity constraint, plus a defense-component ablation. A reproducible error analysis categorizes more than 100 clean and adversarial errors.

**Key findings** (details in [`report.pdf`](report.pdf)):

- **Every model is fragile.** Changing about 12 % of the words cuts accuracy by 55–75 points under the typo and synonym attacks.
- **Clean accuracy does not predict typo robustness.** DistilBERT is the most accurate model (89.7 %) but less robust to typos than a BiLSTM (17.2 vs 23.4 %, p = 0.002), because typos shatter its sub-word tokens.
- **Pre-training does help against synonyms and paraphrases:** DistilBERT gains +11 to +19 points under these attacks.
- **The best defense against typos is spell correction plus adversarial training.** It raises DistilBERT's accuracy under the typo attack from 17.2 % to **48.6 %** with no clean-accuracy cost.
- **Adaptive evaluation matters.** Under transfer attacks the spell checker seems to block 90 % of typo attacks, but an adaptive attacker still succeeds 52 % of the time.
- **Many "successful" synonym attacks are not valid.** By manual check of 50 of them, 13 (26 %) do not keep the original label.


## Installation

**Prerequisites:** Python 3.10+ (developed with 3.12), about 4 GB of disk. A GPU is optional: the whole project was developed on an 8-core laptop CPU, and CUDA is used automatically when available.

```bash
git clone https://github.com/fabrice12345C/Fabrice-adv-robustness-sst2.git
cd Fabrice-adv-robustness-sst2
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "from src.attacks import ensure_nltk; ensure_nltk()"   # WordNet, POS tagger, opinion lexicon
```

## Dataset

**SST-2** (Stanford Sentiment Treebank, binary; Socher et al., 2013), from the GLUE benchmark on the Hugging Face hub (`stanfordnlp/sst2`).

| split | source | size | % positive | median length (words) |
|---|---|---:|---:|---:|
| train | GLUE train, de-duplicated, minus dev | 64,978 phrases | 55.7 | 7 |
| dev | stratified sample of GLUE train | 2,000 phrases | 55.8 | 7 |
| test | GLUE validation (official test labels are hidden) | 872 sentences | 50.9 | 19 |

- **Preprocessing:** the text is already lower-cased and tokenized (`does n't`), so I only normalize whitespace. User input in the demo is re-tokenized the same way with NLTK's Treebank tokenizer.
- **Attack set:** all attacks run on the same fixed random subset of 500 test sentences (seed 42), which allows paired tests between models.

Download and build the splits:

```bash
python data/scripts/download.py
```

## Model Architecture

| model | description | params |
|---|---|---:|
| `tfidf_word` | TF-IDF word 1–2-grams + logistic regression (C=4) | 0.08 M |
| `tfidf_char` | TF-IDF char 2–5-grams + logistic regression | 0.06 M |
| `cnn` | Kim (2014) TextCNN: 128-d embeddings, filters 3/4/5 × 100, max-pool, dropout 0.5 | 2.05 M |
| `bilstm` | BiLSTM 128×2, masked max-pooling, dropout 0.3 | 2.16 M |
| `bert_mini` | `google/bert_uncased_L-4_H-256_A-4`, fine-tuned 2 epochs, lr 1e-4 | 11.2 M |
| `distilbert` | `distilbert-base-uncased`, fine-tuned 1 epoch on 30k examples, lr 3e-5 | 67.0 M |

**Defenses** (suffixes in model names):

- `__augment`: half of the training set gets a noisy copy (random typos or synonyms, p = 0.15 per word). The ablation variants `__augment_char` and `__augment_syn` use only one noise type.
- `__adv`: adversarial training. The trained model is attacked on 3,000 training examples (char and synonym), and it is retrained on the clean data plus the successful adversarial examples.
- `+spell`: a spell-correction front-end (Pruthi et al., 2019) maps each out-of-vocabulary token to the most frequent training word at edit distance 1.

**Hyperparameter tuning:** `python src/hparam_search.py` tunes C for TF-IDF, lr × dropout for the CNN and lr for BERT-mini on the dev split; results are in `results/tables/5_hyperparameters.csv`. DistilBERT uses the standard recipe (lr 3e-5, batch 32, 6 % warm-up), because one CPU run takes about 20 minutes. All hyperparameters live in [`configs/config.yaml`](configs/config.yaml).

## Training

```bash
python src/training.py --model tfidf_word tfidf_char cnn bilstm bert_mini distilbert
python src/training.py --model distilbert --defense augment       # or: adv, augment_char, augment_syn
```

To reproduce every experiment, table and figure in the report (skipping finished steps):

```bash
python run_experiments.py          # ~8-10 h on an 8-core CPU (about 1-2 h on a GPU)
python run_experiments.py --phase report
```

## Evaluation

```bash
python src/evaluation.py clean  --models distilbert cnn
python src/evaluation.py attack --models distilbert --attacks char synonym paraphrase
python src/report_tables.py     # tables -> results/tables, figures -> figures/
python src/error_analysis.py    # error categories -> results/error_analysis
```

**Metrics, and why I use them:**

- **Clean accuracy** and **macro-F1**: the test set is balanced, so both tell the same story; F1 guards against one-class collapse.
- **Attack success rate (ASR)**: among sentences the model got right, the share that the attack flips. This measures how easy the model is to fool.
- **Adversarial accuracy**: accuracy after the attack, over all 500 sentences. This is the main robustness metric, because it penalizes a model both for being wrong on clean input and for being fooled.
- **Perturbation rate, #queries and semantic similarity** of successful attacks. These measure how costly and how natural the attack is: an attack that needs 40 % of the words changed is less worrying than one that needs a single typo.
- **95 % bootstrap CIs**, plus **McNemar's exact test** and a **paired bootstrap** for comparing two systems on the same sentences.

### Results

Clean accuracy is on the 872 test sentences; adversarial accuracy is on the 500 attacked sentences. ASR is in parentheses.

| model | clean acc. | char adv. acc. (ASR) | synonym adv. acc. (ASR) | paraphrase adv. acc. (ASR) |
|---|---:|---:|---:|---:|
| TF-IDF word + LR | 80.5 | 27.4 (65.8) | 34.6 (56.8) | 66.2 (17.2) |
| TF-IDF char + LR | 81.8 | 16.0 (80.3) | 25.8 (68.3) | 67.4 (17.2) |
| TextCNN | 80.8 | 20.0 (75.1) | 27.8 (65.3) | 62.4 (22.2) |
| BiLSTM | 83.4 | 23.4 (71.8) | 26.0 (68.7) | 65.8 (20.7) |
| BERT-mini | 86.4 | 11.0 (87.1) | 33.4 (60.7) | 74.6 (12.2) |
| DistilBERT | **89.7** | 17.2 (80.8) | 44.6 (50.2) | 81.2 (9.4) |
| DistilBERT + adv. training | 90.4 | 26.4 (70.9) | **48.2** (46.8) | 80.4 (11.3) |
| DistilBERT + spell-correction | 89.3 | 42.6 (52.2) | 42.8 (52.0) | 80.8 (9.4) |
| DistilBERT + adv. training + spell | 90.3 | **48.6** (46.2) | 45.6 (49.6) | 80.4 (11.1) |

![results](figures/main_robustness.png)

All tables are in `results/tables/`:

1. main robustness
2. defenses
3. significance tests
4. ablations
5. hyperparameters
6. transfer evaluation

The error analysis is in `results/error_analysis/`.


## Demo

```bash
streamlit run app.py
```

The demo has four tabs:

1. **Classify & explain**: prediction, confidence, inference time, and word-importance highlighting.
2. **Attack lab**: launch any attack live, see the changed words highlighted, and test whether a defended model resists the same adversarial sentence.
3. **Batch**: upload a .txt or .csv file and classify every line.
4. **Results**: the tables and figures from the experiments.

The sidebar shows the model size and parameter count. Empty, symbol-only or overly long inputs are rejected with a message.

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

Then open http://localhost:8501. If `models/checkpoints/` is present in the build context, the trained models are baked into the image. Otherwise the build downloads SST-2 and trains the two fast models (TF-IDF and CNN, about 3 minutes) so the demo works out of the box.

## Tests

```bash
pytest -q
```

The suite has 24 unit tests covering preprocessing (including a train/test leakage check), model forward passes, save and load, the attacks (budget, skip logic, ranking), the defenses and the evaluation metrics and statistics.

## Notebooks

`notebooks/exploration.ipynb` (dataset statistics, attack walk-through) and `notebooks/analysis.ipynb` (results, figures, error examples) are stored executed, so they can be read on GitHub directly. To regenerate them (needs Jupyter, not required by the demo):

```bash
pip install jupyter
python notebooks/build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## Project Structure

```
adv-robustness/
├── data/
│   ├── raw/                  # downloaded SST-2 (git-ignored)
│   ├── processed/            # train/dev/test CSVs, cached paraphrases, adversarial training data
│   └── scripts/download.py
├── models/
│   ├── baseline.py           # TF-IDF+LR, TextCNN, BiLSTM (+ training wrapper)
│   ├── advanced.py           # Transformer fine-tuning wrapper (DistilBERT, BERT-mini)
│   ├── utils.py              # seeding, config, common TextClassifier interface, query counter
│   └── checkpoints/          # trained models (git-ignored)
├── src/
│   ├── transfer_eval.py      # non-adaptive (transfer) evaluation of defenses
│   ├── preprocessing.py      # loading, splits, vocabulary
│   ├── attacks.py            # char / synonym / paraphrase attacks (greedy search, constraints)
│   ├── defenses.py           # augmentation, adversarial training, spell-correction front-end
│   ├── training.py           # train any model (+ defense) from the config
│   ├── evaluation.py         # clean & adversarial metrics, bootstrap, McNemar
│   ├── hparam_search.py      # dev-set hyperparameter searches
│   ├── report_tables.py      # tables, significance tests, figures
│   ├── error_analysis.py     # rule-based error categorization
│   └── inference.py          # prediction, word importance, input validation
├── notebooks/
│   ├── exploration.ipynb     # dataset analysis
│   ├── analysis.ipynb        # results & error analysis
│   └── build_notebooks.py
├── configs/config.yaml
├── tests/test_model.py
├── results/                  # JSON/CSV results, tables, error analysis
├── figures/
├── report/                   # report source (Markdown) + build script
├── app.py                    # Streamlit demo
├── run_experiments.py        # reproduces everything
├── Dockerfile
├── requirements.txt
├── README.md
└── report.pdf
```

## Future Work

- **Scale.** Fine-tune BERT-base and RoBERTa-base on the full training set on a GPU, and attack all 872 test sentences with several seeds.
- **Stronger attacks.** Add context-aware candidates from a masked language model (BERT-Attack, BAE), beam or genetic search instead of greedy search, and a polarity-aware constraint that rejects label-changing "synonyms" (see the error analysis).
- **Stronger defenses.** Certified robustness with interval bound propagation (Jia et al., 2019), embedding-space adversarial training (FreeLB), and a learned word-recognition model instead of edit distance.
- **Human evaluation.** Have several annotators check label preservation and fluency of the adversarial examples.

## References

See the reference list in `report.pdf`. The main ones: Socher et al. (2013), Kim (2014), Goodfellow et al. (2015), Gao et al. (2018), Ren et al. (2019), Jin et al. (2020), Morris et al. (2020a, b), Pruthi et al. (2019), Jia et al. (2019), Sanh et al. (2019).

## Use of AI tools

With the instructor's agreement (AI tools may be used freely, provided the student knows the project), this project was built with extensive help from an AI coding assistant (Claude Code). The assistant wrote most of the code, ran the experiments and drafted the report and the 50 manual annotations; the author reviewed the methodology, results, annotations and analyses and can explain every component.
