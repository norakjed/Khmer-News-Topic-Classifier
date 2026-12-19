"""Demo: paste a Khmer headline and/or the article contents and get the predicted topic with a confidence value.

First create the model files (from the project root):
    python -m src.evaluate            # trains and saves models/logreg.joblib, svm.joblib, ann.joblib
Then start the app:
    streamlit run app.py
"""
import json
import re
from pathlib import Path

import altair as alt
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


def probability_chart(probs):
    """Bar chart of the topic probabilities in percent. Zooming and dragging only move the
    horizontal axis, so the bars always stay on the 0% baseline."""
    df = (pd.DataFrame({"topic": [TOPIC_NAMES.get(c, c) for c in probs.index],
                        "probability": probs.values})
          .sort_values("probability", ascending=False).reset_index(drop=True))
    n = len(df)
    # A numeric x position per bar (instead of a category axis) so the chart can be panned and zoomed.
    df["pos"] = range(n)
    df["start"], df["end"] = df["pos"] - 0.4, df["pos"] + 0.4
    # Two-line labels ("Politics" / "នយោបាយ") so that every topic name fits under its bar.
    labels = json.dumps([t.split(" / ") for t in df["topic"]], ensure_ascii=False)
    x_axis = alt.Axis(values=list(range(n)), labelExpr=f"{labels}[datum.value]", title=None,
                      grid=False, labelAngle=0, labelLimit=200, labelPadding=6,
                      labelOverlap=False, labelLineHeight=18)
    x_scale = alt.Scale(domain=[-0.5, n - 0.5], nice=False, zero=False)
    y = alt.Y("probability:Q", title="Probability",
              scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"))
    tooltip = [alt.Tooltip("topic:N", title="Topic"),
               alt.Tooltip("probability:Q", title="Probability", format=".1%")]

    zoom = alt.selection_interval(bind="scales", encodings=["x"])   # x only: the y-axis stays fixed
    bars = (alt.Chart(df).mark_bar(clip=True)
            .encode(x=alt.X("start:Q", scale=x_scale, axis=x_axis), x2="end:Q",
                    y=y, y2=alt.datum(0), tooltip=tooltip)   # y2 = 0: bars stand on the 0% line
            .add_params(zoom))
    dark = getattr(st.context, "theme", None) is not None and st.context.theme.type == "dark"
    text = (alt.Chart(df).mark_text(dy=-8, clip=True, fontSize=13,
                                    color="#fafafa" if dark else "#31333f")
            .encode(x="pos:Q", y=y, text=alt.Text("probability:Q", format=".1%")))
    return (bars + text).properties(height=360)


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
        st.altair_chart(probability_chart(proba.iloc[0]), use_container_width=True)
        st.caption("Scroll (or pinch) on the chart to zoom, drag to move left and right, "
                   "double-click to reset.")

st.divider()
st.caption("Trained on articles from DAP News, CEN and Kampuchea Thmey (weak labels from website "
           "sections). Results on other kinds of Khmer text may be worse.")
