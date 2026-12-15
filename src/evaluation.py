"""Shared evaluation code for all three models (logistic regression, linear SVM, ANN).

    from src.evaluation import MODELS, scores, per_class, per_source, plot_confusion

Metrics follow the project plan: per-class precision / recall / F1, macro-F1 as the main score,
accuracy and a confusion matrix. Per-source scores use only the classes that occur in that
source (CEN has no sports, Kampuchea Thmey has only sports), as in src/source_eval.py.
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)

from src.ann import make_best_ann  # noqa: E402
from src.classical import make_pipeline, make_text  # noqa: E402
from src.data import LABELS  # noqa: E402

# Final settings of each model, chosen by cross-validated macro-F1 on the training set
# (reports/classical_cv_results.csv and reports/ann_cv_results.csv).
MODELS = {
    "logreg": lambda: make_pipeline("logreg", 50.0, (2, 4)),
    "svm": lambda: make_pipeline("svm", 10.0, (2, 4)),
    "ann": make_best_ann,
}
MODEL_NAMES = {"logreg": "Logistic regression", "svm": "Linear SVM", "ann": "ANN (MLP)"}

LATIN = re.compile(r"[A-Za-z]")
KHMER = re.compile(r"[ក-៿]")


def latin_share(text: str) -> float:
    """Share of Latin letters among Latin + Khmer letters (0 = pure Khmer)."""
    lat, khm = len(LATIN.findall(text)), len(KHMER.findall(text))
    return lat / (lat + khm) if lat + khm else 0.0


def slim(pipe):
    """Drop what is only needed to continue training an MLP: the Adam optimiser state and the
    best-epoch weight copy (together about 3x the size of the weights; the ANN file shrinks from
    about 400 MB to about 100 MB). Predictions do not change. Other models are returned as they are."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "_optimizer"):
        clf._optimizer = None
    for a in ("_best_coefs", "_best_intercepts"):
        if hasattr(clf, a):
            delattr(clf, a)
    return pipe


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_with_confidence(pipe, texts):
    """Predicted labels and a confidence in [0, 1] for each text.

    Logistic regression and the ANN give real softmax probabilities. A linear SVM gives margins,
    so its 'confidence' is a softmax of the decision scores (useful for ranking, not calibrated).
    """
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        proba = pipe.predict_proba(texts)
    else:
        proba = softmax(pipe.decision_function(texts))
    classes = np.asarray(clf.classes_)
    return classes[proba.argmax(axis=1)], proba.max(axis=1), pd.DataFrame(proba, columns=classes)


def scores(y_true, y_pred):
    """Accuracy and macro-F1 over the classes present in y_true (None if only one class)."""
    present = [c for c in LABELS if c in set(y_true)]
    macro = None
    if len(present) > 1:
        macro = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    return {"rows": len(y_true), "classes_present": len(present),
            "accuracy": accuracy_score(y_true, y_pred), "macro_f1": macro}


def per_class(y_true, y_pred):
    present = [c for c in LABELS if c in set(y_true)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    return pd.DataFrame({"class": present, "precision": p, "recall": r, "f1": f, "support": s})


def per_source(df, pred_col="pred"):
    """One row per source with accuracy and macro-F1 over the classes that source has."""
    rows = []
    for src in sorted(df["source"].unique()):
        part = df[df["source"] == src]
        rows.append({"source": src, **scores(part["label"], part[pred_col])})
    return pd.DataFrame(rows)


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


__all__ = ["MODELS", "MODEL_NAMES", "make_text", "latin_share", "predict_with_confidence", "slim",
           "scores", "per_class", "per_source", "plot_confusion"]
