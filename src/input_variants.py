"""Headline-only and body-only versions of the classical model.

For each input ("title", "body"):
  1. tune model type, n-gram range and C with 5-fold CV on the TRAIN split
     (same grid as src/tune_classical.py),
  2. refit the best setting on the full train split and save it under a new name,
  3. on VALIDATION, compare it with the current title+body model, giving both
     the same input (e.g. headlines only).

The current model (models/classical_svm.joblib) is not changed.
The test set is NOT used.

    python -m src.input_variants
"""
import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.classical import cv_macro_f1, make_pipeline, make_text
from src.data import load_split

CURRENT_MODEL = "models/classical_svm.joblib"
NEW_INPUTS = ["title", "body"]
GRID = [(model, ngram, C)
        for model in ["logreg", "svm"]
        for ngram in [(1, 3), (2, 4)]
        for C in [0.1, 1.0, 10.0]]


def load_current_model(train):
    """The current final model: linear SVM, n-grams (2, 4), C=10, title + body."""
    if os.path.exists(CURRENT_MODEL):
        print(f"Loaded current model from {CURRENT_MODEL}")
        return joblib.load(CURRENT_MODEL)
    print(f"{CURRENT_MODEL} not found: refitting the same recipe in memory (not saved)")
    pipe = make_pipeline("svm", 10.0, (2, 4))
    pipe.fit(make_text(train, "title_body"), train["label"])
    return pipe


def scores(y, pred):
    return round(accuracy_score(y, pred), 4), round(f1_score(y, pred, average="macro"), 4)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train, val = load_split("train"), load_split("val")   # NOT the test set

    # 1. Cross-validation on the training set
    cv_rows = []
    best = {}
    for inp in NEW_INPUTS:
        for model, ngram, C in GRID:
            score = cv_macro_f1(model, C, ngram, inp)
            cv_rows.append([inp, model, str(ngram), C, round(score, 4)])
            print(f"input={inp:5s}  {model:6s}  ngram={ngram}  C={C:<4}  cv macro-F1={score:.4f}")
        best[inp] = max((r for r in cv_rows if r[0] == inp), key=lambda r: r[4])
        print(f"--> best for {inp}: {best[inp][1:]}\n")
    pd.DataFrame(cv_rows, columns=["input", "model", "ngram", "C", "cv_macro_f1"]) \
        .to_csv("reports/input_variants_cv_results.csv", index=False)

    # 2. Refit the best setting per input on the full train split and save
    current = load_current_model(train)
    comp_rows = []
    preds = pd.DataFrame({"id": val["id"], "label": val["label"]})
    for inp in NEW_INPUTS:
        _, model, ngram, C, cv = best[inp]
        pipe = make_pipeline(model, C, eval(ngram))
        pipe.fit(make_text(train, inp), train["label"])
        path = f"models/classical_{inp}_only.joblib"
        joblib.dump(pipe, path)

        # 3. Validation: new model vs current model, same input
        x_val = make_text(val, inp)
        new_pred, cur_pred = pipe.predict(x_val), current.predict(x_val)
        preds[f"pred_{inp}_only"] = new_pred
        preds[f"pred_current_on_{inp}"] = cur_pred
        comp_rows.append([inp, f"new {inp}-only ({model}, {ngram}, C={C})", path, cv, *scores(val["label"], new_pred)])
        comp_rows.append([inp, "current title+body (svm, (2, 4), C=10.0)", CURRENT_MODEL, None, *scores(val["label"], cur_pred)])

    # Reference: current model on its own input
    ref_pred = current.predict(make_text(val, "title_body"))
    preds["pred_current_on_title_body"] = ref_pred
    comp_rows.append(["title_body", "current title+body (svm, (2, 4), C=10.0)", CURRENT_MODEL, 0.903, *scores(val["label"], ref_pred)])

    comp = pd.DataFrame(comp_rows, columns=["val_input", "model", "file", "cv_macro_f1", "val_accuracy", "val_macro_f1"])
    comp.to_csv("reports/input_variants_val_comparison.csv", index=False)
    preds.to_csv("reports/input_variants_val_predictions.csv", index=False)

    print("\n=== VALIDATION: new model vs current model on the same input ===")
    print(comp.drop(columns="file").to_string(index=False))
