"""Headline-only and body-only versions of all three models, compared with the current models.

The current models (logistic regression, linear SVM, ANN) are trained on headline + body and are
kept as they are. This script adds two new versions of each model:
    headline  - trained on the title only
    body      - trained on the article body only
Same fixed split, same labels, same 5 CV folds. Each new version is tuned with 5-fold CV on the
TRAINING set, with the same grids as before:
    logreg / SVM : n-gram (1,3) or (2,4)  x  C in {0.1, 1, 10, 50}
                   (the original grid in src/tune_classical.py, plus C=50, the setting of the
                    current logistic regression, so that the current setting is in the grid)
    ANN          : the grid of src/tune_ann.py (vocabulary size x hidden layers x alpha x epochs)
The headline + body grid is also run, for reference only: the current models are NOT re-tuned.

On VALIDATION, every new model is compared with the current model of the same type, given the
SAME input (e.g. on headlines only, the headline model vs the current model fed headlines only).
The difference comes with a 95% paired bootstrap interval, because the validation set is small
(471 articles). The TEST SET IS NOT USED.

Usage (from the project root):
    python -m src.input_variants              # full run (the ANN grid takes the longest)
    python -m src.input_variants --skip-ann   # logistic regression and SVM only
    python -m src.input_variants --show       # print the saved results again (no training)

Outputs:
    reports/input_variants/cv_results.csv      every grid point: input, model, settings, CV mean/std
    reports/input_variants/best_settings.csv   chosen setting per model and input
    reports/input_variants/val_comparison.csv  new vs current model, same input, on validation
    reports/input_variants/val_predictions.csv every validation article and each model's prediction
    models/<model>_headline.joblib, models/<model>_body.joblib   (the new models)
"""
import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score

import src.ann  # noqa: F401  (applies the warning filters)
from src.ann import make_ann
from src.classical import make_pipeline
from src.data import LABELS, MAX_CHARS, load_cv_folds, load_split
from src.evaluation import MODEL_NAMES, MODELS
from src.tune_ann import run_fold

OUT_DIR = "reports/input_variants"
SEED = 42
N_BOOT = 2000

# What the model reads. "both" is what the current models use (identical to src.classical.make_text).
INPUTS = {
    "both": lambda df: (df["title"] + " " + df["text"]).str.slice(0, MAX_CHARS),
    "headline": lambda df: df["title"].str.slice(0, MAX_CHARS),
    "body": lambda df: df["text"].str.slice(0, MAX_CHARS),
}
NEW_INPUTS = ["headline", "body"]
CLASSICAL_GRID = [(ngram, C) for ngram in [(1, 3), (2, 4)] for C in [0.1, 1.0, 10.0, 50.0]]


def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


# ---------------------------------------------------------------- cross-validation (train only)
def classical_fold(inp, model, ngram, C, k, tr, va):
    warnings.filterwarnings("ignore")
    text = INPUTS[inp]
    pipe = make_pipeline(model, C, ngram).fit(text(tr), tr["label"])
    return {"input": inp, "model": model, "ngram": str(ngram), "C": C, "fold": k,
            "macro_f1": macro_f1(va["label"], pipe.predict(text(va)))}


def tune_classical(folds):
    jobs = [delayed(classical_fold)(inp, model, ngram, C, k, tr, va)
            for inp in INPUTS for model in ("logreg", "svm") for ngram, C in CLASSICAL_GRID
            for k, (tr, va) in enumerate(folds)]
    rows = Parallel(n_jobs=-1, verbose=1)(jobs)
    df = pd.DataFrame(rows)
    return (df.groupby(["input", "model", "ngram", "C"])["macro_f1"]
              .agg(cv_macro_f1="mean", cv_std="std").reset_index())


def ann_fold(inp, k, tr, va):
    return [dict(r, input=inp) for r in run_fold(k, tr, va, text_fn=INPUTS[inp])]


def tune_ann(folds):
    jobs = [delayed(ann_fold)(inp, k, tr, va) for inp in INPUTS for k, (tr, va) in enumerate(folds)]
    rows = [r for part in Parallel(n_jobs=-1)(jobs) for r in part]
    df = pd.DataFrame(rows)
    out = (df.groupby(["input", "max_features", "hidden", "alpha", "epochs"])["macro_f1"]
             .agg(cv_macro_f1="mean", cv_std="std").reset_index())
    out["model"] = "ann"
    return out


def best_per_group(cv):
    """Highest CV macro-F1 per (input, model); on a tie, the one with the smaller fold-to-fold std."""
    return (cv.sort_values(["cv_macro_f1", "cv_std"], ascending=[False, True])
              .groupby(["input", "model"], sort=False).head(1)
              .sort_values(["model", "input"]).reset_index(drop=True))


def build_new_model(row):
    if row["model"] == "ann":
        return make_ann(hidden=eval(row["hidden"]), alpha=float(row["alpha"]),
                        max_features=int(row["max_features"]), ngram=(2, 4), epochs=int(row["epochs"]))
    return make_pipeline(row["model"], float(row["C"]), eval(row["ngram"]))


def slim(pipe):
    """Drop what is only needed to continue training: the Adam optimiser state and the MLP's
    best-epoch weight copy (together 2-3x the size of the weights). Predictions do not change."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "_optimizer"):
        clf._optimizer = None
    for a in ("_best_coefs", "_best_intercepts"):
        if hasattr(clf, a):
            delattr(clf, a)
    return pipe


# ---------------------------------------------------------------- validation comparison
def fit_on(pipe, train, inp):
    warnings.filterwarnings("ignore")
    return pipe.fit(INPUTS[inp](train), train["label"])


def paired_bootstrap(y, p_new, p_cur, rng):
    """95% interval of macro-F1(new) - macro-F1(current) over resamples of the validation set."""
    y, p_new, p_cur = map(np.asarray, (y, p_new, p_cur))
    diffs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        diffs[b] = macro_f1(y[i], p_new[i]) - macro_f1(y[i], p_cur[i])
    return np.percentile(diffs, [2.5, 97.5])


def show():
    """Print the saved results: chosen settings and the new-vs-current table on validation."""
    pd.set_option("display.width", 160)
    best = pd.read_csv(f"{OUT_DIR}/best_settings.csv")
    best["setting"] = [f"hidden={r.hidden}, alpha={r.alpha:g}, features={int(r.max_features)}, "
                       f"epochs={int(r.epochs)}" if r.model == "ann" else f"ngram={r.ngram}, C={r.C:g}"
                       for r in best.itertuples()]
    best["model"] = best["model"].map(MODEL_NAMES)
    print("=== Best setting per model and input (5-fold CV on train) ===")
    print(best[["model", "input", "setting", "cv_macro_f1", "cv_std", "role"]].to_string(index=False))

    comp = pd.read_csv(f"{OUT_DIR}/val_comparison.csv")
    print("\n=== Validation macro-F1: NEW model vs CURRENT model, given the SAME input ===")
    print("(new = trained on that input only; current = trained on headline + body)\n")
    for r in comp.itertuples():
        if r.input == "both":
            print(f"{r.model:<20} {'headline + body':<16} current {r.current_macro_f1:.3f}")
        else:
            print(f"{r.model:<20} {r.input + ' only':<16} new {r.new_macro_f1:.3f}  vs  current "
                  f"{r.current_macro_f1:.3f}   diff {r.diff_macro_f1:+.3f}  "
                  f"(95% CI {r.diff_ci_low:+.3f} to {r.diff_ci_high:+.3f})")
    print("\nTest set not used.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ann", action="store_true", help="only logistic regression and SVM")
    ap.add_argument("--show", action="store_true", help="print the saved results, no training")
    args = ap.parse_args()
    if args.show:
        show()
        return
    families = ["logreg", "svm"] + ([] if args.skip_ann else ["ann"])
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # 1. Tune every new version with 5-fold CV on the training set.
    folds = list(load_cv_folds())
    print("Tuning logistic regression and SVM with 5-fold CV ...")
    cv = [tune_classical(folds)]
    if "ann" in families:
        print("Tuning the ANN with 5-fold CV (slowest part) ...")
        cv.append(tune_ann(folds))
    cv = pd.concat(cv, ignore_index=True)
    cols = ["input", "model", "ngram", "C", "max_features", "hidden", "alpha", "epochs",
            "cv_macro_f1", "cv_std"]
    cv = cv.reindex(columns=cols)
    cv[["cv_macro_f1", "cv_std"]] = cv[["cv_macro_f1", "cv_std"]].round(4)
    cv.sort_values(["model", "input", "cv_macro_f1"], ascending=[True, True, False]).to_csv(
        f"{OUT_DIR}/cv_results.csv", index=False)

    best = best_per_group(cv)
    best["role"] = np.where(best["input"] == "both", "reference only (current model kept)", "new model")
    best.to_csv(f"{OUT_DIR}/best_settings.csv", index=False)
    print(f"\n=== Best setting per model and input (CV macro-F1) ===\n{best.to_string(index=False)}")

    # 2. Train on the full training set: current models on headline + body, new models on their input.
    train, val = load_split("train"), load_split("val")          # NOT the test set
    jobs = [delayed(fit_on)(MODELS[m](), train, "both") for m in families]
    keys = [(m, "current") for m in families]
    for m in families:
        for inp in NEW_INPUTS:
            row = best[(best["model"] == m) & (best["input"] == inp)].iloc[0]
            jobs.append(delayed(fit_on)(build_new_model(row), train, inp))
            keys.append((m, inp))
    fitted = dict(zip(keys, Parallel(n_jobs=len(jobs))(jobs)))
    for m in families:
        for inp in NEW_INPUTS:
            joblib.dump(slim(fitted[(m, inp)]), f"models/{m}_{inp}.joblib")

    # 3. Validation: each new model vs the current model, given the same input.
    rng = np.random.default_rng(SEED)
    preds = val[["id", "label", "source"]].copy()
    rows = []
    for m in families:
        cur = fitted[(m, "current")]
        for inp in ["headline", "body", "both"]:
            x = INPUTS[inp](val)
            p_cur = cur.predict(x)
            preds[f"{m}_current_on_{inp}"] = p_cur
            row = {"model": MODEL_NAMES[m], "input": inp,
                   "current_macro_f1": macro_f1(val["label"], p_cur),
                   "current_accuracy": accuracy_score(val["label"], p_cur)}
            if inp in NEW_INPUTS:
                p_new = fitted[(m, inp)].predict(x)
                preds[f"{m}_{inp}_on_{inp}"] = p_new
                lo, hi = paired_bootstrap(val["label"], p_new, p_cur, rng)
                row.update(new_macro_f1=macro_f1(val["label"], p_new),
                           new_accuracy=accuracy_score(val["label"], p_new))
                row.update(diff_macro_f1=row["new_macro_f1"] - row["current_macro_f1"],
                           diff_ci_low=lo, diff_ci_high=hi)
            rows.append(row)
    comp = pd.DataFrame(rows).round(4)
    comp.to_csv(f"{OUT_DIR}/val_comparison.csv", index=False)
    preds.to_csv(f"{OUT_DIR}/val_predictions.csv", index=False)

    pd.set_option("display.width", 160)
    print(f"\n=== Validation: new model vs current model, same input (macro-F1) ===\n"
          f"{comp.to_string(index=False)}")
    print(f"\nSaved {OUT_DIR}/ and models/<model>_headline.joblib, models/<model>_body.joblib")


if __name__ == "__main__":
    main()
