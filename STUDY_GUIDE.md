# Study guide: know your project inside out

Read it in order. Each part ends with **questions you should be able to answer**; the answers are in the folded blocks.

---

## 0. The story in 60 seconds

1. **Problem.** Sentiment classifiers are accurate, but tiny changes fool them: a typo, a synonym, a rephrasing.
2. **What I built.**
   - 3 attacks, written from scratch: typos (*char*), synonyms (*synonym*) and rephrasing (*paraphrase*).
   - 6 models, from simple to strong: TF-IDF (word or character n-grams), CNN, BiLSTM, BERT-mini, DistilBERT.
   - 3 defenses: noisy data augmentation, adversarial training and a spell-checker in front of the model.
3. **Headline results.**
   - Every model collapses under typos and synonyms, losing 55–75 accuracy points.
   - The best model (DistilBERT, 89.7 % clean) resists synonyms and paraphrases much better, but **is worse than a BiLSTM against typos**, because typos break its sub-word tokens.
   - Spell-checker + adversarial training raises DistilBERT's accuracy under typo attack from **17 % to 49 %** without losing clean accuracy.
   - **38 % of "successful" synonym attacks change the meaning**, so they aren't real attacks.

---

## 1. Data: SST-2

- Movie-review snippets, labelled positive or negative. We have 65k training *phrases* (median 7 words) and 872 test *sentences* (median 19 words).
- The official test labels are hidden, so I use the GLUE **validation** set as the test set and carve my own dev set (2,000 phrases) out of train.
- All attacks run on the **same 500 test sentences**. That makes the comparisons *paired*: we compare models on the same sentences, which is what makes McNemar's test valid.

<details><summary>Q: Why is the dev accuracy (~93 %) higher than the test accuracy (~90 %)?</summary>
The dev phrases come from the same parse trees as the training phrases, so many of them are sub-phrases of training sentences. That leaks information. I use dev only to pick checkpoints, never to report results.
</details>

<details><summary>Q: Why only 500 attacked sentences?</summary>
Computing budget. Everything runs on a laptop CPU, and an attack costs 25–50 model calls per sentence. 500 is enough for ±4-point confidence intervals.
</details>

---

## 2. Models (`models/`)

| model | idea in one line |
|---|---|
| TF-IDF + logistic regression | counts weighted words (or character pieces) and draws a linear boundary |
| TextCNN (Kim 2014) | slides 3-, 4- and 5-word windows over word embeddings and keeps the strongest signal |
| BiLSTM | reads the sentence in both directions and max-pools the hidden states |
| BERT-mini / DistilBERT | Transformers pre-trained on huge text corpora, then fine-tuned on SST-2 |

- **Common interface.** Every model exposes `predict_proba(list_of_texts)`. The attacks only use that, so they are **black-box**: they never see gradients or weights, just like an attacker querying an API.
- **Word-level vs sub-word.** The CNN and BiLSTM map unknown words to a single `<unk>` token. DistilBERT splits unknown words into sub-word pieces: `fjnny` → `f ##jn ##ny`. *This difference explains most of the results.*

<details><summary>Q: Why DistilBERT and not BERT-base or RoBERTa?</summary>
CPU budget. DistilBERT keeps about 97 % of BERT's quality at about 60 % of the size, and one training run already takes about 25 minutes on the laptop.
</details>

<details><summary>Q: How were hyperparameters chosen?</summary>
By a small grid search on the dev set: C for TF-IDF, learning rate × dropout for the CNN, learning rate for BERT-mini (`src/hparam_search.py`). DistilBERT uses the standard recipe from the papers (lr 3e-5, warm-up 6 %), because each run costs about 25 minutes.
</details>

---

## 3. Attacks (`src/attacks.py`), the core of the project

**Greedy search, shared by the char and synonym attacks:**
1. **Rank words by importance.** Delete each word in turn and measure how much the model's confidence in the true label drops. The biggest drop is the most important word.
2. **Perturb the most important word first.** Try up to 10 candidate replacements, all queried in one batch.
3. If one candidate flips the prediction, we're done: **success**. Otherwise keep the candidate that lowered confidence the most, and move to the next word.
4. **Budget:** at most 30 % of the words may change.

| attack | candidates | constraint |
|---|---|---|
| **char** | typos: swap two letters, delete, insert, keyboard neighbour, look-alike (`o→0`) | first and last letters kept |
| **synonym** | WordNet synonyms with the same part of speech | stop-words and negations are never changed; sentence similarity ≥ 0.8 (MiniLM encoder) |
| **paraphrase** | back-translation EN→FR/DE→EN with MarianMT | similarity ≥ 0.8 |

**Metrics**
- **Clean accuracy:** accuracy without any attack.
- **Attack success rate (ASR):** of the sentences the model got right, the share the attack flips.
- **Adversarial accuracy:** accuracy *after* the attack, over all 500 sentences. **This is the main robustness metric.**
- **Perturbation rate, queries, similarity:** how expensive and how natural the attack is.

<details><summary>Q: Why black-box rather than gradient (white-box) attacks?</summary>
Black-box attacks work on any model, including TF-IDF, which has no useful gradient. They are also the realistic threat model: an attacker usually only sees an API's outputs.
</details>

<details><summary>Q: What's the difference between ASR and adversarial accuracy?</summary>
ASR only counts the sentences the model got right in the first place. Adversarial accuracy counts every sentence, so it also penalizes the model for being wrong on clean input. That makes adversarial accuracy the fairer way to compare models.
</details>

<details><summary>Q: Did you copy TextAttack?</summary>
No. I implemented the attacks myself, following the TextAttack *decomposition* (goal + constraints + transformation + search) and the ideas of TextFooler and DeepWordBug, which I cite.
</details>

---

## 4. Defenses (`src/defenses.py`)

1. **Random augmentation.** Add noisy copies of training sentences, with random typos or random synonyms. Cheap, needs no model.
2. **Adversarial training.** Attack the trained model on 3,000 training sentences, add the successful adversarial sentences *with their correct labels* to the training data, then retrain.
3. **Spell-correction front-end.** Before classification, replace every unknown word with the most frequent known word that is one edit away. No retraining needed.

- **Adaptive evaluation:** we attack the *defended* system itself, so the attacker knows about the defense. This is the strict, honest test.
- **Transfer evaluation:** reuse the sentences that fooled the undefended model. This is weaker, and reported as a complement.

<details><summary>Q: Why doesn't the spell checker fully stop typo attacks?</summary>
The attacker adapts. It finds typos that produce *another real word* (`and → ad`, `bad → bed`), which the spell checker leaves alone. And it does nothing against synonyms, which are real words by design.
</details>

<details><summary>Q: Why does adversarial training help DistilBERT but not the CNN?</summary>
For the CNN, every new typo becomes `<unk>`, so learning from the attacker's *past* typos says nothing about its *next* ones. DistilBERT sees typos as shared sub-word pieces, so it can generalize from them.
</details>

<details><summary>Q: What was the "vocabulary bug" (ablation A4)?</summary>
At first, the CNN's vocabulary was built from the *augmented* data. Random typos then got their own, badly trained word vectors, and robustness got *worse* (20 % → 11 %). Building the vocabulary from clean text only fixed it. This is a good example of "how I adapted": the professor said negative results are fine if explained.
</details>

---

## 5. Key results, which you must be able to say without notes

| | clean | typo attack | synonym attack | paraphrase attack |
|---|---|---|---|---|
| DistilBERT | 89.7 | 17.2 | 44.6 | 81.2 |
| BiLSTM | 83.4 | 23.4 | 26.0 | 65.8 |
| DistilBERT + adversarial training + spell-checker | 90.3 | **48.6** | 45.6 | 80.4 |

1. **Higher clean accuracy does not mean more robust:** DistilBERT is less robust to typos than the BiLSTM (p = 0.002).
2. **Pre-training helps against meaning-preserving attacks:** synonyms +11 to +19 points, paraphrases +7 to +19 points.
3. **Character n-grams *hurt*:** a typo removes evidence from a word model, but *adds* new misleading evidence to a character model.
4. **Typos push DistilBERT toward "negative":** they flip 93 % of positive sentences but only 68 % of negative ones.

**Statistics:**
- **McNemar's test:** compares two models on the same sentences, counting only the sentences where they disagree.
- **Bootstrap:** resample the test sentences 2,000 times to get a 95 % confidence interval.

<details><summary>Q: Your results use one seed. Is that a problem?</summary>
Partly. My confidence intervals capture test-set noise but not training noise, and I state this as a limitation. The main effects have p < 10⁻⁵, so they won't flip. The borderline ones (p ≈ 0.01–0.05) might.
</details>

### Ablations: what makes the attack work?

| ablation | what changed | effect on DistilBERT |
|---|---|---|
| A1: ranking | perturb words in random order instead of by importance | typo attack much weaker: 17 % → 40 % adversarial accuracy |
| A2: budget | allow 10 / 20 / 30 / 50 % of words to change | 10 % budget halves success; synonyms stop improving after 30 % (run out of candidates) |
| A3: similarity | encoder threshold 0.7 / 0.8 / 0.9 | looser threshold = stronger attack but less faithful sentences |
| A4: defense parts | noise type, vocabulary, stacking defenses | typo-only noise helps typos most; noisy vocabulary hurts; spell + adversarial training stack up |

**Transfer vs adaptive.** The spell checker blocks 90 % of the typos *crafted against the undefended model*. But an attacker who targets the spell-checked model directly still wins 52 % of the time. **Lesson: always test defenses with adaptive attacks.**

<details><summary>Q: Which single component of the attack matters most?</summary>
The importance ranking (A1). Without it, the typo attack on DistilBERT drops from 81 % to 56 % success, and it needs more edits.
</details>

---

## 6. Error analysis (`src/error_analysis.py`)

- **What was categorized:** 719 errors in total, made up of 90 clean errors and 629 successful attacks on DistilBERT.
- **How:** with transparent rules built on a sentiment lexicon (Hu & Liu), negation and contrast word lists, and part-of-speech tags.

**Main findings**
- **Negation is NOT DistilBERT's problem.** Negation appears as often in correct predictions as in errors.
- **The real problems:**
  - *Irony*, or surface words that point the wrong way: "hilariously inept", labelled positive.
  - *No sentiment words at all*, so the polarity depends on world knowledge: "…a real deal on leftover enron stock".
- **Some gold labels look wrong.** 14 errors were made with confidence above 95 %.
- **Synonym attacks:** WordNet mixes word senses (`amazing → awful`, `artfully → disingenuously`). By hand, **only 31 of 50 (62 %) preserve the label.** My rule catches only 8 of the 19 invalid ones.

<details><summary>Q: How did you validate your categories?</summary>
By manually checking 50 random synonym attacks and comparing my verdict with the rule's: precision 8/12, recall 8/19. **You** should re-check these 50 yourself: the file is `results/error_analysis/distilbert_synonym_manual_sample.csv`.
</details>

---

## 7. Hands-on checklist (do these yourself)

- [ ] `pytest -q` and see 19 tests pass.
- [ ] `streamlit run app.py`, then attack "the acting , costumes , music , cinematography and sound are all astounding given the production 's austere locales ." with *Character typos*. One typo flips it.
- [ ] Open `results/tables/` and find the numbers of section 5 above.
- [ ] Read `src/attacks.py`, function `GreedyWordAttack.attack`: it's about 40 lines and the heart of the project.
- [ ] Re-check 10 rows of the manual synonym sample.
