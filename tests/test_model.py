"""Unit tests for preprocessing, models, attacks, defenses and metrics.

They use tiny synthetic data so the whole suite runs in seconds without
downloading anything (except NLTK resources for the synonym tests).

Run with ``pytest -q``.
"""
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.baseline import BiLSTMClassifier, NeuralTextClassifier, TextCNN, TfidfLogReg  # noqa: E402
from models.utils import QueryCounter, TextClassifier  # noqa: E402
from src.attacks import CharAttack, SynonymAttack, _word_change_ratio, char_variants, ptb_style  # noqa: E402
from src.defenses import SpellCorrectedClassifier, SpellCorrector, augment_random, random_char_noise  # noqa: E402
from src.evaluation import bootstrap_ci, clean_metrics, mcnemar, paired_bootstrap_diff, summarize_attack  # noqa: E402
from src.inference import InvalidInputError, validate_input, word_importance  # noqa: E402
from src.preprocessing import Vocab, build_splits, normalize_text, tokenize  # noqa: E402

TEXTS = ["a great and wonderful movie", "a terrible and boring movie", "great acting , wonderful story",
         "boring plot , terrible acting", "wonderful", "terrible"] * 5
LABELS = [1, 0, 1, 0, 1, 0] * 5


class KeywordModel(TextClassifier):
    """Deterministic toy classifier: positive iff it sees 'great'/'wonderful'."""

    name = "keyword"

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """P(positive) = sigmoid(2 * (#positive keywords - #negative keywords))."""
        out = []
        for t in texts:
            score = sum(w in ("great", "wonderful") for w in t.split()) - sum(w in ("terrible", "boring") for w in t.split())
            p = 1 / (1 + np.exp(-2 * score))
            out.append([1 - p, p])
        return np.array(out)


# --------------------------------------------------------------------------- preprocessing
def test_normalize_and_tokenize():
    assert normalize_text("  Hello   WORLD \n") == "hello world"
    assert tokenize("It 's  good") == ["it", "'s", "good"]
    with pytest.raises(TypeError):
        normalize_text(None)


def test_vocab_encoding_handles_unknown_and_padding():
    v = Vocab.build(["good movie", "bad movie"])
    assert v.encode("good xyz", 10) == [v.stoi["good"], 1]
    m = v.batch_encode(["good", "bad movie movie"], max_len=2)
    assert m.shape == (2, 2) and m[0, 1] == 0
    assert v.encode("", 5) == [1]  # empty input never produces an empty sequence


def test_ptb_style_matches_sst():
    assert ptb_style("It doesn't work!") == "it does n't work !"


# --------------------------------------------------------------------------- models
@pytest.mark.parametrize("cls,kw", [(TextCNN, {}), (BiLSTMClassifier, {})])
def test_forward_pass_shapes(cls, kw):
    net = cls(vocab_size=50, **kw)
    ids = torch.randint(1, 50, (4, 2))  # shorter than the widest CNN kernel on purpose
    ids[0, 1] = 0
    out = net(ids)
    assert out.shape == (4, 2) and torch.isfinite(out).all()


def test_neural_classifier_learns_toy_task(tmp_path):
    model = NeuralTextClassifier("cnn", Vocab.build(TEXTS), max_len=16, emb_dim=16, n_filters=8)
    model.fit(TEXTS, LABELS, epochs=15, batch_size=8, lr=0.01, verbose=False)
    assert (model.predict(TEXTS) == np.array(LABELS)).mean() == 1.0
    probs = model.predict_proba(["great movie"])
    assert probs.shape == (1, 2) and np.allclose(probs.sum(1), 1)
    model.save(tmp_path)
    reloaded = NeuralTextClassifier.load(tmp_path)
    assert np.allclose(reloaded.predict_proba(["great movie"]), probs, atol=1e-6)


def test_tfidf_probabilities():
    m = TfidfLogReg().fit(TEXTS, LABELS)
    p = m.predict_proba(["wonderful acting", "boring"])
    assert p.shape == (2, 2) and p[0, 1] > 0.5 > p[1, 1]


# --------------------------------------------------------------------------- attacks
def test_char_variants_are_single_edits():
    rng = random.Random(0)
    vs = char_variants("wonderful", rng, k=8)
    assert 0 < len(vs) <= 8 and "wonderful" not in vs
    assert all(abs(len(v) - len("wonderful")) <= 1 for v in vs)
    assert char_variants("a", rng) == []


def test_char_attack_flips_keyword_model():
    model = QueryCounter(KeywordModel())
    r = CharAttack(max_perturb_ratio=0.5, seed=0).attack(model, "a wonderful movie", 1)
    assert r.status == "success"
    assert r.perturbed_pred == 0 and r.num_queries > 0
    assert r.changes[0][1] == "wonderful"  # the importance ranking found the key word


def test_attack_skips_misclassified_input():
    r = CharAttack().attack(KeywordModel(), "a wonderful movie", 0)
    assert r.status == "skipped" and r.perturbed_text == r.original_text


def test_attack_respects_budget():
    r = CharAttack(max_perturb_ratio=0.0).attack(KeywordModel(), "great great great wonderful movie", 1)
    assert len(r.changes) <= 1  # budget floor is one word


def test_synonym_candidates_same_pos():
    syn = SynonymAttack()
    cands = syn.synonyms("movie", "n")
    assert "film" in cands and "movie" not in cands
    assert not syn.attackable(["not"], 0)  # stop-words / negations are protected


def test_word_change_ratio():
    assert _word_change_ratio("a b c d", "a b c d") == 0
    assert _word_change_ratio("a b c d", "a x c d") == 0.25


# --------------------------------------------------------------------------- defenses
def test_spell_corrector_restores_typos():
    sc = SpellCorrector(TEXTS)
    assert sc("a wonedrful movie") == "a wonderful movie"
    assert sc("a w0nderful movie") == "a wonderful movie"
    assert sc("terrible") == "terrible"  # in-vocabulary words are untouched


def test_spell_defense_blocks_simple_typo():
    defended = SpellCorrectedClassifier(KeywordModel(), SpellCorrector(TEXTS))
    assert defended.predict(["a wonderfl movie"])[0] == 1
    assert KeywordModel().predict(["a wonderfl movie"])[0] == 0


def test_augmentation_adds_labelled_copies():
    t, y = augment_random(TEXTS, LABELS, frac=0.5, p=1.0, seed=0, mode="char")
    assert len(t) == len(y) > len(TEXTS)
    assert random_char_noise("wonderful", random.Random(0), p=1.0) != "wonderful"


# --------------------------------------------------------------------------- metrics
def test_summarize_attack_metrics():
    rs = [{"status": "success", "perturb_ratio": 0.2, "num_queries": 10, "semantic_sim": 0.9},
          {"status": "failed", "perturb_ratio": 0.0, "num_queries": 20, "semantic_sim": 1.0},
          {"status": "skipped", "perturb_ratio": 0.0, "num_queries": 1, "semantic_sim": 1.0},
          {"status": "success", "perturb_ratio": 0.4, "num_queries": 30, "semantic_sim": 0.7}]
    s = summarize_attack(rs)
    assert s["clean_acc"] == 0.75
    assert s["adv_acc"] == 0.25
    assert s["attack_success_rate"] == pytest.approx(2 / 3)
    assert s["avg_perturb_ratio"] == pytest.approx(0.3)
    assert s["avg_queries"] == pytest.approx(20)


def test_statistics():
    x = np.array([1, 0] * 50)
    lo, hi = bootstrap_ci(x)
    assert lo < 0.5 < hi
    assert mcnemar([1, 1, 1, 0], [1, 1, 1, 0])["p_value"] == 1.0
    assert mcnemar([1] * 30, [0] * 30)["p_value"] < 1e-6
    d = paired_bootstrap_diff(np.ones(100), np.zeros(100))
    assert d["diff"] == 1.0 and d["p_value"] == 0.0


def test_input_validation():
    assert validate_input("I didn't LIKE it") == "i did n't like it"
    for bad in ["", "   ", "!!! ???", 42, "a" * 2000]:
        with pytest.raises(InvalidInputError):
            validate_input(bad)


# --------------------------------------------------------------------------- reproducibility & extras
def test_build_splits_dedups_and_stratifies(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    sents = [f"positive phrase {i}" for i in range(60)] + [f"negative phrase {i}" for i in range(40)]
    labels = [1] * 60 + [0] * 40
    import pandas as pd
    pd.DataFrame({"sentence": sents + sents[:10], "label": labels + labels[:10]}).to_csv(raw / "sst2_train.csv", index=False)
    pd.DataFrame({"sentence": ["held out"], "label": [1]}).to_csv(raw / "sst2_validation.csv", index=False)
    s = build_splits(dev_size=20, seed=0, raw_dir=raw, out_dir=tmp_path / "out")
    assert len(s["train"]) + len(s["dev"]) == 100           # duplicates removed
    assert set(s["train"].text).isdisjoint(s["dev"].text)   # no train/dev overlap
    assert s["dev"].label.mean() == pytest.approx(0.6)       # class ratio preserved


def test_processed_splits_have_no_test_leakage():
    proc = ROOT / "data" / "processed"
    if not (proc / "train.csv").exists():
        pytest.skip("processed splits not built")
    import pandas as pd
    tr, te = (pd.read_csv(proc / f"{n}.csv", keep_default_na=False) for n in ("train", "test"))
    assert set(tr.text).isdisjoint(te.text)
    assert len(te) == 872


def test_query_counter_counts_every_text():
    qc = QueryCounter(KeywordModel())
    qc.predict_proba(["great", "boring", "x"])
    qc.predict_proba(["y"])
    assert qc.queries == 4
    qc.reset()
    assert qc.queries == 0


def test_word_importance_ranks_sentiment_word_first():
    imp = word_importance(KeywordModel(), "the movie was wonderful")
    assert max(imp, key=lambda t: abs(t[1]))[0] == "wonderful"


def test_clean_metrics_on_known_model():
    texts = ["great", "boring", "great", "terrible"]
    metrics, probs = clean_metrics(KeywordModel(), texts, [1, 0, 0, 0])
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert probs.shape == (4, 2)
