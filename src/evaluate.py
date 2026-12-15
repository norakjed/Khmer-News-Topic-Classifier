"""Train the three final models on the training set and compare them.

By default the models are evaluated on the VALIDATION set. The test set is used once, at the
very end, with --test (the models are still trained on the training set only, so validation
and test numbers are directly comparable).

Usage (from the project root):
    python -m src.evaluate            # validation  -> reports/eval_val/
    python -m src.evaluate --test     # final test  -> reports/eval_test/   (run ONCE)

Outputs in reports/eval_<split>/:
    comparison.csv       accuracy, macro-F1, weighted-F1 per model (+ CV macro-F1 from tuning)
    per_class.csv        precision / recall / F1 / support per model and class
    per_source.csv       accuracy and macro-F1 per model and news website
    predictions.csv      every article with each model's prediction and confidence
    confusion_<model>.png
Trained pipelines are saved to models/<model>.joblib for the demo app.
"""
import argparse
import os

import joblib
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src.ann import BEST
from src.data import load_split
from src.evaluation import (MODEL_NAMES, MODELS, make_text, per_class, per_source,
                            plot_confusion, predict_with_confidence, scores, slim)


def fit(name, train):
    from src import ann  # noqa: F401  (warning filters inside worker processes)
    pipe = MODELS[name]()
    pipe.fit(make_text(train), train["label"])
    return name, pipe


def cv_table():
    """Best cross-validated macro-F1 of each model, from the tuning reports."""
    out = {}
    classical = pd.read_csv("reports/classical_cv_results.csv")
    for _, r in classical.iterrows():
        out["logreg" if r["model"] == "logreg" else "svm"] = r["cv_macro_f1"]
    if os.path.exists("reports/ann_cv_results.csv"):
        # The CV score of the setting that is actually used (BEST), not the best row of the grid.
        a = pd.read_csv("reports/ann_cv_results.csv")
        row = a[(a["max_features"] == BEST["max_features"]) & (a["hidden"] == str(BEST["hidden"]))
                & (a["alpha"] == BEST["alpha"]) & (a["epochs"] == BEST["epochs"])]
        out["ann"] = row["cv_macro_f1"].iloc[0] if len(row) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="evaluate on the test set (use once, at the end)")
    args = ap.parse_args()
    split = "test" if args.test else "val"
    out_dir = f"reports/eval_{split}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train = load_split("train")
    ev = load_split(split)
    print(f"Training on {len(train)} train rows, evaluating on {len(ev)} {split} rows")

    fitted = dict(Parallel(n_jobs=len(MODELS))(delayed(fit)(n, train) for n in MODELS))
    cv = cv_table()

    preds = ev[["id", "title", "label", "source"]].copy()
    comp, pc, ps = [], [], []
    for name, pipe in fitted.items():
        joblib.dump(slim(pipe), f"models/{name}.joblib")   # slim: ANN file 400 MB -> about 100 MB
        pred, conf, _ = predict_with_confidence(pipe, make_text(ev))
        preds[f"pred_{name}"] = pred
        preds[f"conf_{name}"] = conf.round(4)

        s = scores(ev["label"], pred)
        comp.append({"model": MODEL_NAMES[name], "cv_macro_f1": cv.get(name),
                     f"{split}_accuracy": round(s["accuracy"], 4),
                     f"{split}_macro_f1": round(s["macro_f1"], 4),
                     f"{split}_weighted_f1": round(f1_score(ev["label"], pred, average="weighted"), 4)})
        pc.append(per_class(ev["label"], pred).assign(model=MODEL_NAMES[name]))
        ps.append(per_source(preds.assign(pred=pred)).assign(model=MODEL_NAMES[name]))
        plot_confusion(ev["label"], pred, f"{MODEL_NAMES[name]} - {split} set",
                       f"{out_dir}/confusion_{name}.png")

    comp = pd.DataFrame(comp)
    pc = pd.concat(pc)[["model", "class", "precision", "recall", "f1", "support"]].round(4)
    ps = pd.concat(ps)[["model", "source", "rows", "classes_present", "accuracy", "macro_f1"]].round(4)
    comp.to_csv(f"{out_dir}/comparison.csv", index=False)
    pc.to_csv(f"{out_dir}/per_class.csv", index=False)
    ps.to_csv(f"{out_dir}/per_source.csv", index=False)
    preds.to_csv(f"{out_dir}/predictions.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 140)
    print(f"\n=== Model comparison ({split}) ===\n{comp.to_string(index=False)}")
    print(f"\n=== Per-class F1 ({split}) ===\n{pc.pivot(index='class', columns='model', values='f1').to_string()}")
    print(f"\n=== Per source ({split}) ===\n{ps.to_string(index=False)}")
    print(f"\nSaved results to {out_dir}/ and models to models/")


if __name__ == "__main__":
    main()
