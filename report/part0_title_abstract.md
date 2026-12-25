# Attacking and Defending Sentiment Classifiers: A Robustness Study on SST-2

<div class="authors"><strong>Fabrice Afopa</strong><br>NLP Final Project, option 10: Adversarial Robustness for Text Classification<br>CentraleSupélec · December 2026</div>

<div class="abstract" markdown="1">

**Abstract.** Text classifiers that reach high accuracy on benchmarks can be fooled by small, meaning-preserving perturbations. We present a controlled robustness study of binary sentiment classification on SST-2. We implement from scratch three black-box attacks: character-level typos, WordNet synonym substitution with part-of-speech and sentence-encoder constraints, and back-translation paraphrasing, and use them to evaluate six architectures (TF-IDF with word or character n-grams, TextCNN, BiLSTM, BERT-mini and DistilBERT) and eight defended variants (random noise augmentation, adversarial training and a spell-correction front-end) on the same 500 test sentences, with paired significance tests. All models lose 55–75 accuracy points to perturbations of about 12 % of the words. Pre-trained Transformers are markedly more robust to synonyms and paraphrases, but *not* to typos: sub-word tokenization makes DistilBERT significantly less robust to character attacks than a BiLSTM. Combining spell correction with adversarial training nearly triples DistilBERT's accuracy under character attacks (17.2 → 48.6 %) without hurting clean accuracy. Ablations show that the importance-based word ranking, the perturbation budget and the similarity constraint drive attack success. An error analysis of 719 errors reveals that residual clean errors are mostly pragmatic (irony, implicit judgements) and that about a quarter of "successful" synonym attacks do not preserve the gold label.

</div>
