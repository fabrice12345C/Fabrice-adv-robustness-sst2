"""Streamlit demo: attack and defend sentiment classifiers interactively.

Run with ``streamlit run app.py``.

Tabs:
1. **Classify & explain** - prediction, confidence, latency, word-importance highlighting.
2. **Attack lab**        - run a char / synonym / paraphrase attack live on any model,
   see the perturbed sentence with the changed words highlighted, and check whether
   a defended model resists the same adversarial sentence.
3. **Batch**             - upload a .txt/.csv file and classify every line.
4. **Results**           - the tables and figures from the experiments.
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from typing import TYPE_CHECKING

from models.utils import PROJECT_ROOT, TextClassifier, dir_size_mb, load_config, timer
from src.inference import LABELS, InvalidInputError, predict, validate_input, word_importance

if TYPE_CHECKING:
    from src.attacks import BackTranslator, SentenceEncoder

CFG = load_config(PROJECT_ROOT / "configs" / "config.yaml")
CKPT = PROJECT_ROOT / CFG["paths"]["checkpoints"]
RESULTS = PROJECT_ROOT / CFG["paths"]["results"]
FIGURES = PROJECT_ROOT / CFG["paths"]["figures"]

EXAMPLES = {
    "Clear positive": "a gorgeous , witty , seductive movie .",
    "Clear negative": "the plot is nothing but boilerplate clichés from start to finish .",
    "Negation": "i did n't think it was a bad movie at all .",
    "Contrast (but)": "the cast is wonderful , but the script is a total mess .",
    "Sarcasm": "oh great , another two hours of my life i will never get back .",
    "Typos (attack-like)": "a gorgeuos , wittty , seductive movie .",
}

st.set_page_config(page_title="Adversarial Robustness Lab", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------- cached resources
def available_models() -> list[str]:
    """List the trained checkpoints, best models first, plus the '+spell' variants."""
    names = sorted(p.name for p in CKPT.iterdir() if p.is_dir()) if CKPT.exists() else []
    order = ["distilbert", "bert_mini", "bilstm", "cnn", "tfidf_word", "tfidf_char"]
    names.sort(key=lambda n: (order.index(n.split("__")[0]) if n.split("__")[0] in order else 99, n))
    return names + [n + "+spell" for n in names if n.startswith(("distilbert", "cnn"))]


@st.cache_resource(show_spinner="Loading model…")
def get_model(name: str) -> TextClassifier:
    """Load a model once and cache it across Streamlit reruns."""
    from src.evaluation import make_model

    return make_model(CFG, name)


@st.cache_resource(show_spinner="Loading sentence encoder…")
def get_encoder() -> SentenceEncoder:
    """Load the MiniLM sentence encoder once (used by the synonym/paraphrase attacks)."""
    from src.attacks import SentenceEncoder

    return SentenceEncoder()


@st.cache_resource(show_spinner="Loading translation models (first time only)…")
def get_backtranslator() -> BackTranslator:
    """Load the MarianMT back-translation models once (paraphrase attack, slow on first call)."""
    from src.attacks import BackTranslator

    return BackTranslator(pivots=("fr",), n_forward=3, n_back=2)


def model_info(name: str, model: TextClassifier) -> dict:
    """Return the parameter count (millions) and checkpoint size (MB) shown in the sidebar."""
    base = name.replace("+spell", "")
    path = CKPT / base
    return {"parameters": f"{model.num_parameters() / 1e6:.2f} M", "size on disk": f"{dir_size_mb(path):.1f} MB"}


# --------------------------------------------------------------------------- rendering helpers
def highlight_importance(pairs: list[tuple[str, float]]) -> str:
    """Words coloured green (push positive) / red (push negative) by leave-one-out importance."""
    m = max((abs(s) for _, s in pairs), default=1) or 1
    spans = []
    for w, s in pairs:
        a = min(1.0, abs(s) / m) * 0.75
        color = f"rgba(34,139,34,{a:.2f})" if s > 0 else f"rgba(220,20,60,{a:.2f})"
        spans.append(f"<span title='{s:+.3f}' style='background:{color};padding:2px 4px;border-radius:4px;"
                     f"margin:1px;display:inline-block'>{html.escape(w)}</span>")
    return "<div style='font-size:1.15rem;line-height:2.1'>" + " ".join(spans) + "</div>"


def highlight_changes(original: str, perturbed: str) -> str:
    """Show the perturbed sentence with changed words highlighted."""
    import difflib

    a, b = original.split(), perturbed.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if tag == "equal":
            out.extend(html.escape(w) for w in b[j1:j2])
        else:
            if i2 > i1:
                out.append("<s style='color:#999'>" + html.escape(" ".join(a[i1:i2])) + "</s>")
            if j2 > j1:
                out.append("<b style='background:#ffd54f;padding:1px 4px;border-radius:4px'>"
                           + html.escape(" ".join(b[j1:j2])) + "</b>")
    return "<div style='font-size:1.15rem;line-height:2'>" + " ".join(out) + "</div>"


def prob_bar(probs: np.ndarray) -> None:
    """Draw a horizontal bar chart of the class probabilities."""
    st.bar_chart(pd.DataFrame({"probability": probs}, index=list(LABELS)), height=180, horizontal=True)


# --------------------------------------------------------------------------- UI
st.title("🛡️ Adversarial Robustness Lab — SST-2 sentiment")
st.caption("Attack text classifiers with typos, synonyms and paraphrases, and see which defenses hold up.")

models = available_models()
if not models:
    st.error("No trained models found in models/checkpoints. Run `python src/training.py --model ...` first.")
    st.stop()

with st.sidebar:
    st.header("Model")
    model_name = st.selectbox("Classifier", models, help="'__adv' = adversarial training, '__augment' = noisy "
                              "data augmentation, '+spell' = spell-correction front-end")
    model = get_model(model_name)
    st.json(model_info(model_name, model))
    st.header("Examples")
    example = st.radio("Load an example", list(EXAMPLES), index=0)

tab1, tab2, tab3, tab4 = st.tabs(["🔎 Classify & explain", "⚔️ Attack lab", "📄 Batch", "📊 Results"])

with tab1:
    text = st.text_area("Sentence", EXAMPLES[example], key="classify_text")
    if st.button("Classify", type="primary"):
        try:
            pred = predict(model, text)
        except InvalidInputError as e:
            st.warning(str(e))
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", pred.label)
            c2.metric("Confidence", f"{pred.confidence:.1%}")
            c3.metric("Inference time", f"{pred.latency_ms:.1f} ms")
            prob_bar(pred.probs)
            st.subheader("Why? Word importance (leave-one-out)")
            st.caption("Green words push towards positive, red towards negative. Hover for the score. "
                       "The attacks perturb the most important words first.")
            st.markdown(highlight_importance(word_importance(model, pred.text)), unsafe_allow_html=True)

with tab2:
    text2 = st.text_area("Sentence to attack", EXAMPLES[example], key="attack_text")
    c1, c2, c3 = st.columns(3)
    kind = c1.selectbox("Attack", ["char", "synonym", "paraphrase"],
                        format_func={"char": "Character typos", "synonym": "Word synonyms",
                                     "paraphrase": "Paraphrase (back-translation)"}.get)
    budget = c2.slider("Max. fraction of words changed", 0.05, 0.5, CFG["attack"]["max_perturb_ratio"], 0.05)
    defended_name = c3.selectbox("Compare with (defended model)", ["(none)"] + [m for m in models if m != model_name])
    if st.button("Launch attack", type="primary"):
        try:
            clean = validate_input(text2)
            label = int(model.predict([clean])[0])  # attack the model's own prediction
            from src.attacks import ParaphraseAttack, build_attack

            enc = get_encoder()
            if kind == "paraphrase":
                with st.spinner("Generating paraphrases…"):
                    paras = {clean: get_backtranslator().paraphrase([clean])[0]}
                attack = ParaphraseAttack(paras, enc, CFG["attack"]["paraphrase_sim_threshold"])
            else:
                kw = {"sim_threshold": CFG["attack"]["synonym_sim_threshold"]} if kind == "synonym" else {}
                attack = build_attack(kind, enc, max_perturb_ratio=budget, max_candidates=10, **kw)
            with timer() as t:
                r = attack.attack(model, clean, label)
        except InvalidInputError as e:
            st.warning(str(e))
        else:
            ok = r.status == "success"
            st.markdown(f"### {'💥 Attack succeeded' if ok else '🛡️ Attack failed'} — "
                        f"{LABELS[r.original_pred]} → {LABELS[r.perturbed_pred]}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"P({LABELS[label]}) before", f"{r.original_conf:.1%}")
            m2.metric(f"P({LABELS[label]}) after", f"{r.perturbed_conf:.1%}",
                      delta=f"{r.perturbed_conf - r.original_conf:+.1%}")
            m3.metric("Words changed", f"{r.perturb_ratio:.0%}")
            m4.metric("Model queries", r.num_queries, help=f"{t['seconds']:.1f} s")
            st.markdown("**Adversarial sentence**")
            st.markdown(highlight_changes(r.original_text, r.perturbed_text), unsafe_allow_html=True)
            st.caption(f"Semantic similarity to the original (MiniLM cosine): {r.semantic_sim:.3f}")
            if defended_name != "(none)" and r.perturbed_text != r.original_text:
                d = get_model(defended_name)
                pd_clean, pd_adv = d.predict_proba([clean])[0], d.predict_proba([r.perturbed_text])[0]
                st.markdown(f"**Transfer to `{defended_name}`**: clean → {LABELS[pd_clean.argmax()]} "
                            f"({pd_clean.max():.1%}), adversarial → {LABELS[pd_adv.argmax()]} ({pd_adv.max():.1%})")
                st.caption("This is a *transfer* test. Attacking the defended model directly (select it in the "
                           "sidebar) is the stronger, adaptive evaluation used in the report.")

with tab3:
    up = st.file_uploader("Upload a .txt (one sentence per line) or .csv (column 'text')", type=["txt", "csv"])
    if up is not None:
        try:
            if up.name.endswith(".csv"):
                df = pd.read_csv(up)
                if "text" not in df.columns:
                    raise InvalidInputError("CSV must have a 'text' column.")
                lines = df["text"].astype(str).tolist()
            else:
                lines = [l for l in up.read().decode("utf-8", errors="replace").splitlines() if l.strip()]
            if not lines:
                raise InvalidInputError("The file is empty.")
            if len(lines) > 2000:
                raise InvalidInputError("Please upload at most 2,000 lines.")
            valid, rows = [], []
            for l in lines:
                try:
                    valid.append(validate_input(l))
                except InvalidInputError as e:
                    rows.append({"text": l[:80], "prediction": f"invalid: {e}", "confidence": None})
            with timer() as t:
                probs = model.predict_proba(valid) if valid else np.zeros((0, 2))
            rows += [{"text": v, "prediction": LABELS[p.argmax()], "confidence": float(p.max())}
                     for v, p in zip(valid, probs)]
            st.metric("Throughput", f"{len(valid) / max(t['seconds'], 1e-9):.0f} sentences / s")
            st.dataframe(pd.DataFrame(rows), width="stretch")
        except InvalidInputError as e:
            st.warning(str(e))
        except Exception as e:  # malformed file
            st.error(f"Could not read the file: {e}")

with tab4:
    tables = sorted((RESULTS / "tables").glob("*.csv")) if (RESULTS / "tables").exists() else []
    if not tables:
        st.info("Run `python src/report_tables.py` to build the result tables.")
    for p in tables:
        st.subheader(p.stem.replace("_", " ").capitalize())
        st.dataframe(pd.read_csv(p), width="stretch")
    for p in sorted(FIGURES.glob("*.png")) if FIGURES.exists() else []:
        st.image(str(p), caption=p.stem)
