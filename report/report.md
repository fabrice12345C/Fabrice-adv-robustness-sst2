# Attacking and Defending Sentiment Classifiers: A Robustness Study on SST-2

<div class="authors"><strong>Fabrice Afopa</strong><br>NLP Final Project, option 10: Adversarial Robustness for Text Classification<br>CentraleSupélec · December 2026</div>

<div class="abstract" markdown="1">

**Abstract.** Text classifiers that reach high accuracy on benchmarks can be fooled by small, meaning-preserving perturbations. We present a controlled robustness study of binary sentiment classification on SST-2. We implement from scratch three black-box attacks: character-level typos, WordNet synonym substitution with part-of-speech and sentence-encoder constraints, and back-translation paraphrasing, and use them to evaluate six architectures (TF-IDF with word or character n-grams, TextCNN, BiLSTM, BERT-mini and DistilBERT) and eight defended variants (random noise augmentation, adversarial training and a spell-correction front-end) on the same 500 test sentences, with paired significance tests. All models lose 55–75 accuracy points to perturbations of about 12 % of the words. Pre-trained Transformers are markedly more robust to synonyms and paraphrases, but *not* to typos: sub-word tokenization makes DistilBERT significantly less robust to character attacks than a BiLSTM. Combining spell correction with adversarial training nearly triples DistilBERT's accuracy under character attacks (17.2 → 48.6 %) without hurting clean accuracy. Ablations show that the importance-based word ranking, the perturbation budget and the similarity constraint drive attack success. An error analysis of 719 errors reveals that residual clean errors are mostly pragmatic (irony, implicit judgements) and that about a quarter of "successful" synonym attacks do not preserve the gold label.

</div>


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


## 4. Experiments

### 4.1 Setup

All experiments ran on one 8-core laptop CPU (Ryzen 7 8845HS, 15 GB RAM, no GPU), which explains the DistilBERT training subset and the 500-sentence attack set. Every model is attacked on the same 500 sentences with the same seed, and every defense is attacked adaptively. `run_experiments.py` reproduces every number below.

### 4.2 RQ1: Robustness of the architectures

**Table 1.** Clean test accuracy (872 sentences, 95 % bootstrap CI) and adversarial accuracy (500 attacked sentences) for each attack. ASR = attack success rate; pert. = mean fraction of words changed by successful attacks.

| model | params | clean acc. | char adv. acc. (ASR) | synonym adv. acc. (ASR) | paraphrase adv. acc. (ASR) |
|---|---:|---:|---:|---:|---:|
| TF-IDF word + LR | 0.08 M | 80.5 [77.9, 83.1] | 27.4 (65.8) | 34.6 (56.8) | 66.2 (17.2) |
| TF-IDF char + LR | 0.06 M | 81.8 [79.2, 84.3] | **16.0** (80.3) | 25.8 (68.3) | 67.4 (17.2) |
| TextCNN | 2.05 M | 80.8 [78.3, 83.4] | 20.0 (75.1) | 27.8 (65.3) | 62.4 (22.2) |
| BiLSTM | 2.16 M | 83.4 [81.1, 85.8] | 23.4 (71.8) | 26.0 (68.7) | 65.8 (20.7) |
| BERT-mini | 11.2 M | 86.4 [84.1, 88.5] | **11.0** (87.1) | 33.4 (60.7) | 74.6 (12.2) |
| DistilBERT | 67.0 M | **89.7** [87.7, 91.6] | 17.2 (80.8) | **44.6** (50.2) | **81.2** (9.4) |

![main](../figures/main_robustness.png){: style="width:88%"}

*Figure 1. Clean accuracy and accuracy under each attack, per model.*

**Every model is fragile.** Changing about 12–14 % of the words removes 55–75 points of accuracy for the character and synonym attacks. A successful attack typically needs 1–3 edited words and 25–50 queries (Table 1 in `results/tables`).

**Clean accuracy does not predict typo robustness.** DistilBERT is the most accurate model (+6.3 points over the BiLSTM, McNemar p < 10⁻⁵). Yet it is *less* robust to character attacks than the BiLSTM: 17.2 vs 23.4 %, a difference of −6.2 points with 95 % CI [−10.0, −2.2] and p = 0.002. BERT-mini is the most fragile model of all (11.0 %). We attribute this to WordPiece tokenization. A typo such as `funny → fjnny` turns one well-known token into several rare sub-word pieces (`f ##jn ##ny`; similarly `bettrer → bet ##tre ##r`), whose representation is far from the original word and, as Section 5 shows, biased towards the negative class. In contrast, a word-level model sees every typo as the same `<unk>` token, whose embedding is close to neutral.

**Pre-training buys robustness to *meaning-preserving* changes.** For synonyms and paraphrases, robustness grows with pre-training and model size. DistilBERT beats every non-pre-trained model by 10–19 points under the synonym attack and by 14–19 points under the paraphrase attack (all p < 10⁻⁴), and it beats BERT-mini by 11.2 and 6.6 points. Pre-trained contextual representations already place synonyms and rephrasings close together.

**Character n-grams hurt.** We expected `tfidf_char` to tolerate typos. It is instead significantly *less* robust than `tfidf_word` to both char (−11.4 points, p < 10⁻⁷) and synonym attacks (−8.8, p < 10⁻⁴). For the word model, a misspelled word is out of vocabulary: it simply *disappears*, so the attacker can only remove evidence. Character n-grams let the attacker *add* evidence: a typo creates new n-grams that can carry the opposite polarity.

**Paraphrases are the weakest attack** (ASR 9–22 %), because back-translation cannot be steered: the attacker only gets about 8 candidates and many of them are near copies. They are also the least controlled attack (pert. ≈ 31–35 %), and Section 5 shows that many of the successful ones change the meaning.

### 4.3 RQ2: Defenses

**Table 2.** Defenses (adaptive attacks). Δ = change in adversarial accuracy vs. the undefended model; \* = McNemar p < 0.05.

| model | clean acc. | char adv. acc. | Δ | synonym adv. acc. | Δ | paraphrase adv. acc. | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| DistilBERT | 89.7 | 17.2 | – | 44.6 | – | 81.2 | – |
| + random augmentation | 89.9 | 19.8 | +2.6 | 46.0 | +1.4 | 78.8 | −2.4 |
| + adversarial training | 90.4 | 26.4 | **+9.2\*** | 48.2 | **+3.6\*** | 80.4 | −0.8 |
| + spell-correction | 89.3 | 42.6 | **+25.4\*** | 42.8 | −1.8 | 80.8 | −0.4 |
| + adv. training + spell | 90.3 | **48.6** | **+31.4\*** | 45.6 | +1.0 | 80.4 | −0.8 |
| TextCNN | 80.8 | 20.0 | – | 27.8 | – | 62.4 | – |
| + random augmentation | 80.3 | 20.4 | +0.4 | 23.2 | −4.6\* | 63.4 | +1.0 |
| + adversarial training | 80.6 | 17.4 | −2.6 | 26.2 | −1.6 | 58.8 | −3.6 |
| + spell-correction | 79.8 | 29.8 | **+9.8\*** | 24.6 | −3.2\* | 60.6 | −1.8 |

![defenses](../figures/defenses.png){: style="width:92%"}

*Figure 2. Clean and adversarial accuracy of the defended models.*

**No defense costs clean accuracy.** No clean-accuracy difference is significant (all |Δ| ≤ 1 point, p > 0.05).

**The spell-correction front-end is the most effective defense against typos.** It adds 25.4 points to DistilBERT and 9.8 to the CNN, at no training cost. It cannot be complete, though: in the adaptive setting the attacker learns to produce typos that land on *another valid word* (`bad → bed`, `and → ad`), which the corrector leaves untouched. It also does nothing for synonyms, which are valid words by construction, and slightly helps the attacker there, probably because the corrector rewrites rare-but-valid WordNet synonyms that are absent from the training vocabulary into other frequent words.

**Adversarial training helps DistilBERT but not the CNN.** For DistilBERT it significantly improves char (+9.2) and synonym (+3.6) robustness, and stacked with spell correction it reaches the best char robustness (48.6 %, almost 3× the baseline). For the word-level CNN it does nothing. With the vocabulary fixed on the clean training set, every new typo still maps to `<unk>`, so training on the attacker's past typos teaches nothing about its next ones. Sub-word models can generalise across typos because the noisy pieces are shared.

**Random augmentation is too weak.** Its gains are not significant for DistilBERT and it even *hurts* the CNN's synonym robustness (−4.6). Random noise rarely hits the few high-importance words the attacker targets, so the model learns to ignore noise on unimportant words, which does not help.

**A design pitfall (see A4).** Our first CNN defense runs built the vocabulary from the *augmented* data. Random typos then became vocabulary entries with their own, poorly trained embeddings, and character-noise augmentation *dropped* char robustness from 20.0 to 10.6 %, with adversarial training at 16.2 %. Restricting the vocabulary to clean text removed the drop. This shows that *how* noisy data is integrated matters as much as adding it.

**Adaptive vs. transfer evaluation.** We also fed the adversarial sentences that fooled the *undefended* DistilBERT to each defended model (`src/transfer_eval.py`). In this transfer setting the defenses look far stronger than they are:

| defense | char: transfer recovered | char: adaptive ASR | synonym: transfer recovered | synonym: adaptive ASR |
|---|---:|---:|---:|---:|
| random augmentation | 47.0 % | 78.0 % | 37.3 % | 48.8 % |
| adversarial training | 53.3 % | 70.9 % | 35.6 % | 46.8 % |
| spell-correction | 89.8 % | 52.2 % | 15.1 % | 52.0 % |
| adv. training + spell | 91.7 % | 46.2 % | 39.1 % | 49.6 % |

*Transfer recovered* is the share of transferred adversarial sentences the defended model now classifies correctly (n = 362 char, 225 synonym). *Adaptive ASR* is the attack success rate when the attacker queries the defended model directly. For example, the spell corrector undoes 90 % of the transferred typo attacks, yet an adaptive attacker still fools it on 52 % of the sentences. Random augmentation "recovers" 47 % of the transferred char attacks but lowers the adaptive ASR by under 3 points. Evaluating only against transferred examples would therefore overstate every defense, which is why all our main results are adaptive (cf. Athalye et al., 2018).


### 4.4 Ablation studies

All ablations attack CNN, BERT-mini and DistilBERT on the same 500 sentences; Table 4 lists the full numbers (`results/tables/4_ablations.csv`).

**A1. Word-importance ranking vs. random order.** Replacing the deletion-importance ranking with a random visiting order weakens every attack, most strongly on Transformers. DistilBERT's char adversarial accuracy rises from 17.2 to 39.8 % (ASR 80.8 → 55.6 %), and BERT-mini's from 11.0 to 22.4 %. The random-order attacks also need more edits (pert. 12.4 → 17.2 %) and produce less similar sentences (0.83 → 0.76). For the CNN's synonym attack the ranking barely matters (27.8 vs 28.8 %). The importance ranking is therefore the key component that makes a cheap black-box attack effective: a few words carry most of a Transformer's decision.

**A2. Perturbation budget.** Robustness drops monotonically with the budget. Allowing only 10 % of the words to change roughly halves the ASR: DistilBERT keeps 50.2 % (char) and 65.4 % (synonym) adversarial accuracy. For synonyms the curve saturates after 30 % (44.6 % at 0.3 vs 44.2 % at 0.5), because the attack runs out of valid candidates rather than budget. For typos it keeps falling: at a budget of 0.5, BERT-mini retains only 2.8 % accuracy. A 30 % budget, our default and that of TextFooler, is therefore already near the maximum strength of the synonym attack.

![budget](../figures/ablation_budget.png){: style="width:82%"}

*Figure 4. Adversarial accuracy vs. maximum fraction of perturbed words (A2).*

**A3. Semantic-similarity constraint.** Loosening the sentence-encoder threshold from 0.8 to 0.7 makes the synonym attack stronger (DistilBERT adversarial accuracy 44.6 → 37.6 %) but less faithful (similarity 0.896 → 0.863). Tightening it to 0.9 weakens the attack (56.6 %; similarity 0.940). The paraphrase attack follows the same trend (79.4 / 81.2 / 84.6 %). Reported robustness is thus highly sensitive to the constraint, so constraint values must be reported, and attacks with different constraints cannot be compared directly. Section 5 shows that even 0.8 lets many label-changing substitutions through.

**A4. Defense components.** (i) *Noise type.* For the CNN, typo-only augmentation gives the best char robustness (22.4 % vs 20.0 %, not significant) and synonym-only augmentation the best synonym robustness among the augmentations (26.6 %), but none beats the undefended model significantly. (ii) *Vocabulary.* Building the CNN vocabulary from the augmented data instead of clean text dropped char robustness to 10.6 % (augment_char) and 16.2 % (adv), as described in Section 4.3. (iii) *Stacking.* Combining adversarial training with spell correction is additive for typos (+9.2 and +25.4 points separately, +31.4 together).

**Hyperparameters.** The dev-set searches (`results/tables/5_hyperparameters.csv`) show flat optima. For TF-IDF, C ∈ [2, 16] gives 92.5–92.8 % dev accuracy, and our C = 4 is within 0.3 points of the best. For the CNN, all learning rates in [1e-3, 3e-3] with dropout 0.3–0.5 give 90.7–91.2 % (ours: 91.0 %). For BERT-mini in a 1-epoch, 20 k-example budget, the larger learning rate 3e-4 was best (87.9 % vs 86.5 % at our 1e-4). Our final run used 1e-4 for 2 epochs on all the data instead, which reached 92.7 % dev accuracy. DistilBERT was not tuned (one run costs about 25 CPU-minutes), so we used the standard fine-tuning recipe.


## 5. Error analysis

We analyse two populations for DistilBERT, our best model: its **90 clean errors** on the 872 test sentences and its **629 successful adversarial examples** (362 char, 225 synonym, 42 paraphrase), **719 errors** in total. Each error receives one primary category from transparent, reproducible rules (`src/error_analysis.py`) built on the Hu & Liu (2004) opinion lexicon (6,789 words), negation and contrast cue lists, the training vocabulary and POS tags. A random sample of 50 synonym attacks was checked by hand to validate the rules.

![errors](../figures/error_categories_distilbert.png){: style="width:95%"}

*Figure 3. Primary error categories for DistilBERT, per population.*

### 5.1 Clean errors (n = 90)

| category (rule) | # | % of errors | tag rate in errors | tag rate in correct |
|---|---:|---:|---:|---:|
| negation (`not`, `n't`, `never`, …) | 21 | 23.3 | 23.3 % | 24.4 % |
| contrast (`but`, `though`, `yet`, …) | 20 | 22.2 | 28.9 % | 23.1 % |
| sentiment words of the opposite polarity dominate | 14 | 15.6 | **36.7 %** | **16.8 %** |
| no lexicon sentiment word at all | 13 | 14.4 | **23.3 %** | **11.5 %** |
| mixed polarity | 11 | 12.2 | 30.0 % | 34.4 % |
| rare words (train freq. < 3) | 6 | 6.7 | 57.8 % | 56.9 % |
| other | 5 | 5.6 | – | – |

The *primary* counts alone are misleading: negation is the largest category, yet negation appears in correct predictions just as often (24.4 %), so **DistilBERT handles negation well**. The informative comparison is the tag rate in errors vs. in correct predictions. Two phenomena are strongly over-represented among errors:

1. **Surface sentiment words that point the wrong way** (36.7 % vs 16.8 %): irony and sarcasm (`hilariously inept and ridiculous .`, labelled positive), concessions (`if … 'solaris' is a failure it is a glorious failure .`, labelled positive), and dark subject matter in positive reviews (`… racial prejudice in its ugly and diverse forms .`).
2. **Sentences without explicit sentiment words** (23.3 % vs 11.5 %), whose polarity comes from world knowledge or pragmatics, e.g. `if you believe any of this , i can make you a real deal on leftover enron stock …` (negative) or `holden caulfield did it better .` (negative).

Contrast is mildly over-represented (28.9 % vs 23.1 %). The model sometimes weighs the wrong clause: `this one is definitely one to skip , even for horror movie fanatics .` We also flag **14 errors made with confidence > 0.95**. Reading them, several look like debatable or noisy gold labels, e.g. `this riveting world war ii moral suspense story deals with the shadow side of american culture …`, labelled *negative*. Label noise thus caps attainable accuracy.

**Insight.** DistilBERT's residual errors are mostly about *pragmatics*, not syntax: irony, implied judgements and world knowledge. These are exactly the cases where a polarity lexicon also fails, which suggests the model still leans on lexical sentiment cues. This lexical reliance is what the attacks exploit.

### 5.2 Adversarial errors (n = 629)

**Attacks hit sentiment words.** 62.7 % of char attacks and 56.4 % of synonym attacks modify at least one lexicon sentiment word. The deletion-importance ranking finds them without any lexicon. The remaining attacks only touch neutral words, e.g. `it confirms fincher 's status … → confeirms … woh` flips a positive review. These reveal **spurious reliance on non-sentiment tokens**, and they are the most worrying kind of failure.

**Character attacks (n = 362).**

| category | # | % |
|---|---:|---:|
| several typos, including a sentiment word | 135 | 37.3 |
| typos on neutral words only | 117 | 32.3 |
| a single typo on a sentiment word | 63 | 17.4 |
| a typo that creates another valid word (`and → ad`, `too → to`) | 47 | 13.0 |

In 17.4 % of cases *one* typo is enough: `a painfully funny ode to bad behavior . → fjnny` (positive → negative) or `… better suited for the small screen . → bettrer` (negative → positive). Typos are **asymmetric**: they flip 92.6 % of correctly classified *positive* sentences but only 68.2 % of *negative* ones. Garbled sub-word pieces push DistilBERT towards *negative*, plausibly because unusual, broken text co-occurs with negative reviews in pre-training and fine-tuning data. Success also grows with sentence length (58 % for 1–10 words, 92 % for > 30), because longer sentences offer more attack positions and a larger 30 % budget. It is lower for very confident predictions on the synonym attack (85 % if p < 0.9 vs 34 % if p > 0.99).

**Synonym attacks (n = 225): many are not valid adversarial examples.**

| category | # | % |
|---|---:|---:|
| label-changing substitution (antonym or opposite-polarity word introduced) | 70 | 31.1 |
| sentiment word weakened (replaced by a neutral word) | 56 | 24.9 |
| ungrammatical substitution (POS changes) | 46 | 20.4 |
| neutral-word substitution | 33 | 14.7 |
| same-polarity synonym | 20 | 8.9 |

WordNet returns lemmas of *all* senses of a word, so `amazing → awful` (both senses of "awe-inspiring"), `artfully → disingenuously` (the "crafty" sense) and `sensitive → sore` pass both the POS and the sentence-similarity constraints (MiniLM cosine ≥ 0.8). **Manual validation of 50 random synonym attacks** found that **13/50 (26 %) do not preserve the original label** for a human reader: they flip or destroy the sentiment (`held my interest → throw my interest`, `not that big a deal → not that bad a mess`, `put you off the idea → set you off the theme`). We judged the whole sentence, so a damaged sentiment word does not invalidate an example when the rest of the sentence still carries the label (`a sore , extraordinarily well-acted drama` stays positive). Our rule flags only 5 of the 13 invalid examples (precision 5/12, recall 5/13): lexicon-based rules miss contextual meaning changes. The practical consequence is that **the raw synonym ASR overstates the model's fragility**. Correcting for validity, DistilBERT's synonym ASR of 50.2 % becomes roughly 37 % *genuine* successes. This confirms Morris et al. (2020b): a sentence encoder is not a sufficient constraint on its own. In addition, 20 % of successful substitutions are ungrammatical (`delivers → deport`, `nails → nab`), because WordNet lemmas are not inflected.

**Paraphrase attacks (n = 42).** Only **11 (26 %)** are faithful paraphrases that keep the same sentiment words, e.g. `looks and feels like a project better suited for the small screen .` → `… that is better suited to the small screen .`, which flips the prediction to positive. The others change sentiment-bearing content. In some, back-translation alters the polarity itself: `it 's not that big a deal → it 's not that bad`, and `a film that 's neither → a film that is both` (negation lost). In others it swaps a word for one with a different connotation: `gritty → sordid`. Back-translation therefore yields few attacks, and most of them would also change a human's judgement.

### 5.3 Failure modes and how to fix them

1. **Lexical shortcuts.** Both clean and adversarial errors show reliance on individual sentiment words. Fix: counterfactual or contrastive training data (e.g. minimal pairs with negation and irony), and larger pre-trained models.
2. **Sub-word fragmentation under typos.** Fix: input sanitisation (our spell corrector), character-aware or byte-level models, and adversarial training, which works for sub-word models (+9.2 points).
3. **Spurious tokens.** One third of the char attacks never touch a sentiment word. Fix: adversarial training on neutral-word perturbations and regularising attribution towards sentiment words.
4. **Evaluation validity.** The attacks themselves fail in systematic ways: WordNet sense errors and uncontrolled back-translation. Fix: a polarity-preserving constraint (reject candidates whose lexicon polarity differs), masked-language-model candidates, and human validation of a sample, which we did for 50 examples.

## 6. Discussion

**Insights.** Robustness is multi-dimensional. The ranking of models under typo attacks (BiLSTM > DistilBERT > BERT-mini) is the reverse of their ranking under meaning-preserving attacks. Defenses must therefore match the threat: an input-sanitising front-end is the cheapest and strongest defense against typos, while adversarial training is the only one that also helps against synonyms, and only for sub-word models. Defenses must also be evaluated adaptively and with significance tests. Several "improvements" we measured, such as the augmentation effects, are within noise.

**Limitations.** (i) CPU budget: DistilBERT was fine-tuned on 30 k of the 65 k training examples for one epoch, larger models (BERT-base, RoBERTa) were not run, and attacks cover 500 of the 872 test sentences. (ii) We used one seed per configuration, so our confidence intervals capture test-set sampling noise but not training variance. (iii) We ran many pairwise tests and did not correct for multiple comparisons. The key effects (p < 10⁻⁵) survive a Bonferroni correction, the borderline ones (p ≈ 0.01–0.05) may not. (iv) Our dev set contains sub-phrases of training sentences, so dev accuracy (≈ 92–93 %) is optimistic; all reported numbers use the test set. (v) The error categories are rule-based and only one annotator validated the synonym sample.

**Ethical considerations.** Attack code can be misused to evade moderation systems such as toxicity or spam filters. We study sentiment, a low-stakes task, release no new attack technique beyond published ones, and pair every attack with defenses. Conversely, robustness evaluations that overstate success, through invalid adversarial examples, can lead to unnecessary or harmful model changes, which is why we report validity-adjusted numbers. SST-2 contains English movie reviews only: conclusions may not transfer to other languages, dialects or noisier user-generated text, whose writers would be disproportionately affected by typo-sensitive models.

## 7. Conclusion and future work

We built a from-scratch black-box attack framework and benchmarked six sentiment classifiers and eight defended variants on SST-2. All models lose 55–75 accuracy points to small character or word perturbations. Pre-trained Transformers are much more robust to synonyms and paraphrases but *not* to typos, where sub-word tokenization makes them even more fragile than an LSTM. A spell-correction front-end combined with adversarial training nearly triples DistilBERT's accuracy under typo attacks (17.2 → 48.6 %) at no clean-accuracy cost. Error analysis shows that the residual clean errors are pragmatic (irony, implicit judgements) and that 38 % of "successful" synonym attacks are not label-preserving.

With more resources we would: fine-tune larger models on the full data with several seeds; add masked-language-model attacks (BERT-Attack, BAE) and a polarity constraint; evaluate certified defenses (interval bound propagation; Jia et al., 2019) and embedding-space adversarial training (FreeLB); and run a multi-annotator human study of adversarial validity and fluency.


## Use of AI tools

With the instructor's agreement (AI tools may be used freely, provided the student knows the project), this project was built with extensive help from an AI coding assistant (Claude Code). The assistant wrote most of the code, ran the experiments and drafted the report and the 50 manual annotations of Section 5.2; the author reviewed the methodology, results, annotations and analyses and can explain every component.

<div class="refs" markdown="1">

## References

Alzantot, M., Sharma, Y., Elgohary, A., Ho, B.-J., Srivastava, M., and Chang, K.-W. (2018). Generating natural language adversarial examples. *EMNLP*.

Athalye, A., Carlini, N., and Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. *ICML*.

Belinkov, Y. and Bisk, Y. (2018). Synthetic and natural noise both break neural machine translation. *ICLR*.

Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep bidirectional Transformers for language understanding. *NAACL*.

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7).

Ebrahimi, J., Rao, A., Lowd, D., and Dou, D. (2018). HotFlip: White-box adversarial examples for text classification. *ACL*.

Gao, J., Lanchantin, J., Soffa, M. L., and Qi, Y. (2018). Black-box generation of adversarial text sequences to evade deep learning classifiers. *IEEE Security and Privacy Workshops*.

Garg, S. and Ramakrishnan, G. (2020). BAE: BERT-based adversarial examples for text classification. *EMNLP*.

Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). Explaining and harnessing adversarial examples. *ICLR*.

Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8).

Hu, M. and Liu, B. (2004). Mining and summarizing customer reviews. *KDD*.

Huang, P.-S., Stanforth, R., Welbl, J., Dyer, C., Yogatama, D., Gowal, S., Dvijotham, K., and Kohli, P. (2019). Achieving verified robustness to symbol substitutions via interval bound propagation. *EMNLP*.

Iyyer, M., Wieting, J., Gimpel, K., and Zettlemoyer, L. (2018). Adversarial example generation with syntactically controlled paraphrase networks. *NAACL*.

Jia, R. and Liang, P. (2017). Adversarial examples for evaluating reading comprehension systems. *EMNLP*.

Jia, R., Raghunathan, A., Göksel, K., and Liang, P. (2019). Certified robustness to adversarial word substitutions. *EMNLP*.

Jin, D., Jin, Z., Zhou, J. T., and Szolovits, P. (2020). Is BERT really robust? A strong baseline for natural language attack on text classification and entailment. *AAAI*.

Kim, Y. (2014). Convolutional neural networks for sentence classification. *EMNLP*.

Li, L., Ma, R., Guo, Q., Xue, X., and Qiu, X. (2020). BERT-ATTACK: Adversarial attack against BERT using BERT. *EMNLP*.

Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM*, 38(11).

Morris, J., Lifland, E., Yoo, J. Y., Grigsby, J., Jin, D., and Qi, Y. (2020a). TextAttack: A framework for adversarial attacks, data augmentation, and adversarial training in NLP. *EMNLP: System Demonstrations*.

Morris, J., Lifland, E., Lanchantin, J., Ji, Y., and Qi, Y. (2020b). Reevaluating adversarial examples in natural language. *Findings of EMNLP*.

Mrkšić, N., Ó Séaghdha, D., Thomson, B., Gašić, M., Rojas-Barahona, L., Su, P.-H., Vandyke, D., Wen, T.-H., and Young, S. (2016). Counter-fitting word vectors to linguistic constraints. *NAACL*.

Pruthi, D., Dhingra, B., and Lipton, Z. C. (2019). Combating adversarial misspellings with robust word recognition. *ACL*.

Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.

Ren, S., Deng, Y., He, K., and Che, W. (2019). Generating natural language adversarial examples through probability weighted word saliency. *ACL*.

Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *NeurIPS EMC² Workshop*.

Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., and Potts, C. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. *EMNLP*.

Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., and Fergus, R. (2014). Intriguing properties of neural networks. *ICLR*.

Tiedemann, J. and Thottingal, S. (2020). OPUS-MT: Building open translation services for the world. *EAMT*.

Turc, I., Chang, M.-W., Lee, K., and Toutanova, K. (2019). Well-read students learn better: On the importance of pre-training compact models. *arXiv:1908.08962*.

Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., and Bowman, S. R. (2019). GLUE: A multi-task benchmark and analysis platform for natural language understanding. *ICLR*.

Wang, B., Xu, C., Wang, S., Gan, Z., Cheng, Y., Gao, J., Awadallah, A. H., and Li, B. (2021). Adversarial GLUE: A multi-task benchmark for robustness evaluation of language models. *NeurIPS Datasets and Benchmarks*.

Zhu, C., Cheng, Y., Gan, Z., Sun, S., Goldstein, T., and Liu, J. (2020). FreeLB: Enhanced adversarial training for natural language understanding. *ICLR*.

</div>
