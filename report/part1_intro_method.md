## 1. Introduction

Neural text classifiers reach high accuracy on benchmarks yet can be fooled by changes that leave the meaning intact for a human reader: a typo (*"terrible" → "terrib1e"*), a synonym (*"film" → "picture"*), or a paraphrase. Such *adversarial examples* (Szegedy et al., 2014; Goodfellow et al., 2015) matter whenever a model is deployed where users have an incentive to evade it (spam, toxicity and review moderation) or simply produce noisy text. Unlike images, text is discrete, so perturbations must be searched combinatorially and must respect lexical, grammatical and semantic constraints (Morris et al., 2020b).

This project builds a complete robustness benchmark for binary sentiment classification on SST-2 (Socher et al., 2013). We study three research questions:

- **RQ1. Architecture.** How robust are models of increasing capacity (TF-IDF + logistic regression, TextCNN, BiLSTM, BERT-mini and DistilBERT) to character-, word- and sentence-level attacks, and is clean accuracy predictive of robustness?
- **RQ2. Defenses.** How much robustness do adversarial training, random noisy data augmentation and an input spell-correction front-end buy, at what clean-accuracy cost, and against which attack?
- **RQ3. Failure modes.** *Why* do attacks succeed? Are adversarial examples truly label-preserving, and which linguistic phenomena explain the clean errors of the best model?

Our contributions are: (i) from-scratch, model-agnostic black-box implementations of three attacks with a shared greedy search; (ii) a controlled comparison of 6 architectures and 8 defended variants on the same 500 attacked sentences, with paired significance tests; (iii) ablations of the attack search (word ranking, perturbation budget, similarity constraint) and of the defense components; and (iv) a rule-based, reproducible error analysis of more than 100 clean and adversarial errors, validated on a manually inspected sample.

## 2. Related work

**Adversarial examples in NLP.** Jia and Liang (2017) showed that reading-comprehension systems are fooled by distracting sentences. HotFlip (Ebrahimi et al., 2018) uses gradients to flip characters (white-box). DeepWordBug (Gao et al., 2018) scores tokens with black-box queries and applies character edits; Belinkov and Bisk (2018) show that natural and synthetic noise break NMT. At the word level, Alzantot et al. (2018) use a genetic algorithm over embedding neighbours, PWWS (Ren et al., 2019) combines word saliency with WordNet synonyms, and TextFooler (Jin et al., 2020) ranks words by deletion importance and filters synonyms with counter-fitted embeddings (Mrkšić et al., 2016) and a sentence encoder. BERT-Attack (Li et al., 2020) and BAE (Garg and Ramakrishnan, 2020) generate context-aware candidates with a masked language model. Sentence-level attacks paraphrase the whole input, e.g. with syntactically controlled paraphrase networks (Iyyer et al., 2018). TextAttack (Morris et al., 2020a) unifies these as *goal function + constraints + transformation + search*, the decomposition we follow. Morris et al. (2020b) show that many published adversarial examples do not preserve semantics, which motivates our validity analysis.

**Defenses.** Adversarial training augments training data with adversarial examples (Goodfellow et al., 2015). In NLP, discrete adversarial training (Jin et al., 2020) and embedding-space adversarial training such as FreeLB (Zhu et al., 2020) improve robustness at some cost in accuracy. Pruthi et al. (2019) place a word-recognition model in front of the classifier to undo misspellings. Certified defenses bound the worst case over all synonym substitutions with interval bound propagation (Jia et al., 2019; Huang et al., 2019); they are exact but restrict the architecture and lower clean accuracy. AdvGLUE (Wang et al., 2021) shows that large pre-trained models remain vulnerable.

**Models.** We compare a linear bag-of-n-grams baseline, Kim's (2014) CNN, a BiLSTM (Hochreiter and Schmidhuber, 1997), and pre-trained Transformers (Devlin et al., 2019): BERT-mini (Turc et al., 2019) and DistilBERT (Sanh et al., 2019).

## 3. Methodology

### 3.1 Data

SST-2 (GLUE, Wang et al., 2019) contains movie-review snippets labelled positive or negative. Training items are 67,349 phrases taken from parse trees (median 7 words); after de-duplication we hold out a stratified dev split of 2,000 phrases for model selection, leaving 64,978 for training. Official test labels are hidden, so we use the 872 GLUE validation sentences (median 19 words, 50.9 % positive) as our **test set**, which is never used for any decision. The text is already lower-cased and tokenized (`does n't`); preprocessing only normalises whitespace. Demo inputs are re-tokenized the same way with NLTK's Treebank tokenizer. Attacks are run on a fixed random subset of **500 test sentences**, identical for every model, which allows paired tests.

### 3.2 Models

- **TF-IDF + LR**: word 1–2-grams (`tfidf_word`) or character 2–5-grams (`tfidf_char`), sublinear TF, L2 logistic regression (C = 4).
- **TextCNN** (Kim, 2014): 128-d randomly initialised embeddings; filters of width 3/4/5 (100 each), ReLU, max-over-time pooling, dropout 0.5.
- **BiLSTM**: 128-d embeddings, 1 bidirectional layer (128 per direction), masked max-pooling over time, dropout 0.3.
- **BERT-mini** (4 layers, hidden size 256, 11 M parameters) and **DistilBERT-base-uncased** (6 layers, 66 M): pre-trained encoders with a classification head on `[CLS]`.

The CNN and BiLSTM are trained with Adam (lr 1e-3, batch 64, 4 epochs), keeping the epoch with the best dev accuracy. Transformers use AdamW (weight decay 0.01), a linear schedule with 6 % warm-up, gradient clipping at 1.0 and dynamic padding with length bucketing. BERT-mini: lr 1e-4, 2 epochs on all data. DistilBERT: lr 3e-5, 1 epoch on a fixed 30 k-example subset (CPU budget, about 20 min per run), with dev evaluation every 250 steps. All runs are seeded (42).

### 3.3 Attacks

All attacks are **black-box**: they only query `predict_proba`, and we count queries. An attack is attempted only on sentences the model classifies correctly; *success* means the prediction flips.

**Greedy search (char and synonym).** (1) Rank the words by *deletion importance* <i>I<sub>i</sub> = p<sub>y</sub>(x) − p<sub>y</sub>(x without word i)</i>, at a cost of one batched query of <i>n</i> sentences. (2) Visit the words in decreasing importance. For each word, build up to 10 candidates and query them in one batch. If any candidate flips the label, return it; otherwise keep the candidate that most lowers <i>p<sub>y</sub></i>, if it lowers it at all. (3) Stop when at most 30 % of the words have been changed.

- **Char (DeepWordBug-style).** Transformations: adjacent swap, deletion, insertion, keyboard-neighbour substitution and look-alike substitution (`o→0`, `l→1`, `a→@`). For words of 4 or more letters the first and last letters are kept. Only alphabetic words of length ≥ 3 are attacked.
- **Synonym (TextFooler-style).** Candidates are single-word WordNet (Miller, 1995) lemmas sharing the word's coarse POS tag (NLTK tagger). Stop-words, including negations, are never replaced. A candidate sentence is kept only if its cosine similarity to the original under a sentence encoder (all-MiniLM-L6-v2; Reimers and Gurevych, 2019) is ≥ 0.8.
- **Paraphrase (sentence-level).** Back-translation with MarianMT (Tiedemann and Thottingal, 2020) through French and German (3 forward × 2 backward beams, giving up to 12 paraphrases per sentence), re-tokenized SST-style. Paraphrases with similarity < 0.8 are discarded. The attack succeeds if any remaining paraphrase flips the label; among those, the most similar one is reported. Paraphrases are model-independent and cached.

### 3.4 Defenses

- **Random augmentation (`__augment`)**: 50 % of the training examples get one noisy copy. Half of the copies receive random typos (p = 0.15 per word) and half random WordNet synonyms (p = 0.15). The ablation variants `__augment_char` and `__augment_syn` use only one noise type.
- **Adversarial training (`__adv`)**: attack the trained model on 3,000 random training examples (alternating char and synonym attacks), add the successful adversarial examples with their *original* labels to the training set, and retrain from scratch.
- **Spell-correction front-end (`+spell`)**, after Pruthi et al. (2019): every out-of-vocabulary token is mapped to the most frequent training word at edit distance 1, after undoing look-alike digits. The classifier is unchanged.

We always evaluate defenses with **adaptive** attacks: the attacker queries the defended pipeline itself, not the undefended model.

### 3.5 Metrics and statistics

We report **clean accuracy** and macro-F1 on the 872 test sentences. On the 500 attacked sentences we report **attack success rate** (ASR = successes / attacked), **adversarial accuracy** (fraction still correct after the attack; already-wrong sentences count as wrong), mean **perturbation rate** (words changed / length), mean **#queries**, and mean **semantic similarity** of successful adversarial examples. 95 % confidence intervals come from a percentile bootstrap (2,000 resamples). Two systems are compared on the same sentences with **McNemar's exact test** and a **paired-bootstrap CI** of the accuracy difference (Dietterich, 1998).
