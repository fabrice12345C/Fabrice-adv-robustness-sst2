# Questions to ask in class

Project: **#10 Adversarial Robustness for Text Classification** (SST-2). Questions are ordered by priority.

## Must ask (they change what we do)

1. **Deadline.** When are the repo, report and video due? Is there a deadline for the topic choice / proposal?
2. **AI assistance.** The brief says both "you must not submit work done primarily by AI assistants" and "you are welcome to use coding agents (Claude Code, Copilot…)". How much is acceptable? Should we **disclose** coding-agent use in the report/README (e.g. a short "Use of AI tools" section)?
   *(We plan to disclose. Ask openly; it protects you.)*
3. **GPU access.** The brief offers the university GPU servers. Can we get access, and how? Right now everything runs on a laptop CPU, which forces:
   - DistilBERT fine-tuned on a 30k-example subset (1 epoch) instead of the full 67k,
   - attacks evaluated on 500 test sentences instead of all 872,
   - no BERT-base / RoBERTa-base runs.
   Is that acceptable as long as it is justified, or does he expect full-scale runs?
4. **Attack libraries.** The brief lists TextAttack / OpenAttack under "Attack Libraries to Use". We **implemented our own attacks** (char-level, TextFooler-style synonym, back-translation paraphrase), which also respects "don't only call libraries". Is that fine, or should we *also* run the TextAttack recipes (TextFooler, DeepWordBug) as a reference point?
5. **Certified defenses (IBP / CROWN).** They are listed under "suggested approaches". Optional, or expected? (We have adversarial training, data augmentation and a spell-correction front-end.)
6. **"Categorize 100+ errors".** Do successful *adversarial examples* count as errors, or does he want 100+ *clean* misclassifications? (Our best model only makes ~80 clean errors on the 872 test sentences.) Is rule-based categorization plus a manually checked sample acceptable, or does he want everything labelled by hand?

## Good to ask (they optimize the grade)

7. **Statistical significance.** Are McNemar's test and paired-bootstrap confidence intervals enough, or does he want several random seeds per model?
8. **Test set.** SST-2's official test labels are hidden, so we use the GLUE *validation* set (872 sentences) as the test set and carve our own dev set out of train. OK?
9. **Report.** Is there a template (LaTeX/ACL style)? Do the 5–10 pages include figures and tables? Should the error analysis really be ≥ 2 full pages?
10. **Human evaluation.** For adversarial examples, "semantic preservation" is usually checked by humans. Is a small self-annotated sample (e.g. 50 examples) enough?
11. **Video.** Is a recorded live demo expected inside the 10–15 min video? Are slides required? Is there a Q&A afterwards, or just the video?
12. **Repository.** Public GitHub, or private with him invited? (Trained models are large, about 0.5 GB, so the repo will not contain them. Is "train with one command / Docker builds and trains the small models" fine?)
13. **Grading.** How do the 100 points map to the "up to +5" bonus? Is there a minimum score for the bonus to count?

## Your one-line pitch (if he asks what you're doing)

> "I attack sentiment classifiers (TF-IDF, CNN, BiLSTM, BERT-mini, DistilBERT) with typos, synonyms and paraphrases that I implemented myself, measure how often each model can be fooled, then test three defenses (adversarial training, noisy data augmentation and a spell-checking front-end) and analyse why the attacks work."
