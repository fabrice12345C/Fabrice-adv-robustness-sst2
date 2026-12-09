# Video script (10–13 min)

Use this only if the video is required. Screen-record the demo (`streamlit run app.py`) and show `report.pdf` figures. Speak from the bullets; don't read them word for word.

| time | show | say |
|---|---|---|
| 0:00–1:00 | title slide / README | **Problem:** sentiment models are accurate but a single typo can fool them. **Goal:** measure how fragile different models are, and which defenses help. |
| 1:00–2:30 | report Fig. 1 table | **Setup:** SST-2 dataset, 6 models from TF-IDF to DistilBERT, 3 attacks I wrote myself (typo / synonym / paraphrase), all black-box: they only see the model's probabilities. Same 500 test sentences for every model so comparisons are paired. |
| 2:30–4:30 | **demo, Attack lab** | Type the "astounding" sentence, run *Character typos* → 99 % positive becomes negative with one typo. Show word-importance tab: the attack targets the most important word first. Run *Word synonyms* on the same sentence. |
| 4:30–6:00 | Fig. 1 | **Result 1:** every model loses 55–75 points. **Result 2:** DistilBERT is the most accurate but *worse than a BiLSTM against typos*, because typos split its sub-word tokens (`funny` → `f ##jn ##ny`). Pre-training does help against synonyms and paraphrases. |
| 6:00–8:00 | Fig. 2 + demo with `distilbert__adv+spell` | **Defenses:** spell-checker + adversarial training: 17 % → 49 % under typo attack, clean accuracy unchanged. Show the same attack failing on the defended model. Mention **adaptive vs transfer**: the spell-checker blocks 90 % of old attacks, but an attacker who adapts still wins 52 % of the time. |
| 8:00–9:00 | Fig. 4 (budget) | **Ablations:** importance ranking is the key ingredient; budget; similarity threshold. Mention the CNN vocabulary bug and how I fixed it (negative result, explained). |
| 9:00–11:00 | Fig. 3 + manual sample CSV | **Error analysis:** 719 errors. Clean errors = irony and implicit sentiment, not negation. Only 62 % of "successful" synonym attacks keep the label (`amazing → awful`): raw attack numbers overstate fragility. |
| 11:00–12:00 | report §6–7 | **Limitations:** CPU budget, one seed, rule-based categories. **Future work:** larger models, BERT-based attacks, certified defenses. Thank you. |

**Practice the three sentences you must never get wrong:**
1. "Higher clean accuracy did not mean more robustness: DistilBERT is less robust to typos than a BiLSTM."
2. "The best defense combined spell correction and adversarial training: 17 to 49 percent."
3. "Many successful synonym attacks are not valid: only 62 percent keep the meaning."
