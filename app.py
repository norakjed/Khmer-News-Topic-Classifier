"""Demo: paste a Khmer headline and/or the article contents and get the predicted topic with a confidence value.

First create the model files (from the project root):
    python -m src.evaluate            # trains and saves models/logreg.joblib, svm.joblib, ann.joblib
Then start the app:
    streamlit run app.py
"""
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.clean import PHONE_RE, clean_body, norm
from src.data import MAX_CHARS
from src.evaluation import MODEL_NAMES, predict_with_confidence

MODEL_DIR = Path("models")
TOPIC_NAMES = {
    "politics": "Politics / នយោបាយ",
    "economy": "Economy / សេដ្ឋកិច្ច",
    "technology": "Technology / បច្ចេកវិទ្យា",
    "sports": "Sports / កីឡា",
    "society_health": "Society & health / សង្គម និងសុខភាព",
    "entertainment": "Entertainment / កម្សាន្ត",
}


def clean_input(headline, contents):
    """The cleaning that the training data went through (src/clean.py): Unicode NFC, zero-width
    characters, URLs, e-mail addresses, phone numbers, credit lines and copyright footers."""
    headline = PHONE_RE.sub(" ", norm(headline))   # training titles had no phone numbers; remove any pasted one
    return re.sub(r"\s+", " ", headline).strip(), clean_body(contents)[0].strip()


@st.cache_resource
def load_models():
    return {k: joblib.load(MODEL_DIR / f"{k}.joblib")
            for k in MODEL_NAMES if (MODEL_DIR / f"{k}.joblib").exists()}


st.set_page_config(page_title="Khmer News Topic Classifier", page_icon="📰")
st.title("Khmer News Topic Classifier")
st.caption("TF-IDF character n-grams with logistic regression, linear SVM or a small neural network.")

models = load_models()
if not models:
    st.error("No model files found. Run `python -m src.evaluate` from the project root first.")
    st.stop()

choice = st.radio("Model", list(models), format_func=MODEL_NAMES.get, horizontal=True,
                  index=list(models).index("ann") if "ann" in models else 0)
headline = st.text_area("Headline", height=80,
                        placeholder="បិទភ្ជាប់ចំណងជើង នៅទីនេះ...")
contents = st.text_area("Contents", height=220,
                        placeholder="បិទភ្ជាប់អត្ថបទព័ត៌មាន នៅទីនេះ...")
st.caption("Fill in the headline, the contents, or both. Both together are the most accurate. "
           "Phone numbers, e-mail addresses and links are removed automatically.")

if st.button("Predict topic", type="primary"):
    headline, contents = clean_input(headline, contents)
    if not headline and not contents:
        st.warning("Please paste a headline, the contents, or both (nothing is left after removing "
                   "phone numbers, e-mail addresses and links).")
        st.stop()
    # Same input as in training: headline + " " + contents, capped at MAX_CHARS characters.
    text = f"{headline} {contents}".strip()[:MAX_CHARS]
    used = "headline and contents" if headline and contents else ("headline only" if headline else "contents only")
    pred, conf, proba = predict_with_confidence(models[choice], [text])
    st.caption(f"Prediction based on: {used}")
    if used == "headline only":
        st.caption("Headlines alone carry less information, so expect lower accuracy than with the full article.")
    st.subheader(TOPIC_NAMES.get(pred[0], pred[0]))
    if choice == "svm":
        # A linear SVM gives scores, not probabilities, so show a ranking instead of percentages.
        order = proba.iloc[0].sort_values(ascending=False).index
        st.markdown("**Ranking of topics, most likely first**")
        st.markdown("\n".join(f"{i}. {TOPIC_NAMES.get(c, c)}" for i, c in enumerate(order, 1)))
        st.caption("Linear SVM does not give percentages, only a ranking from most to least likely topic.")
    else:
        st.metric("Confidence", f"{conf[0]:.0%}")
        if conf[0] < 0.5:
            st.info("Low confidence: the text may mix several topics or be too short.")
        chart = (pd.DataFrame({"topic": [TOPIC_NAMES.get(c, c) for c in proba.columns],
                               "probability": proba.iloc[0].values})
                 .sort_values("probability", ascending=False).set_index("topic"))
        st.bar_chart(chart)

st.divider()
st.caption("Trained on articles from DAP News, CEN and Kampuchea Thmey (weak labels from website "
           "sections). Results on other kinds of Khmer text may be worse.")
