"""Tune the ANN with 5-fold cross-validation on the TRAINING set only.

Grid: TF-IDF vocabulary size x hidden layers x L2 strength (alpha), and the number of epochs.
The epoch budget is tuned cheaply: each network is trained one epoch at a time (warm start)
and scored on the fold's validation part after 2, 4, 6, 10, 15 and 20 epochs.

Usage (from the project root):
    python -m src.tune_ann            # writes reports/ann_cv_results.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

import src.ann  # noqa: F401  (applies the warning filters)
from src.ann import SEED
from src.classical import make_text
from src.data import load_cv_folds

OUT = "reports/ann_cv_results.csv"
MAX_FEATURES = [20_000, 50_000]
HIDDEN = [(128,), (256,), (256, 128)]
ALPHA = [1e-4, 1e-2]
CHECKPOINTS = [2, 4, 6, 10, 15, 20]


def run_fold(k, tr, va, text_fn=make_text):
    """Score every grid point on one fold. `text_fn` builds the model input from a DataFrame."""
    warnings.filterwarnings("ignore")
    rows = []
    for mf in MAX_FEATURES:
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2,
                                max_features=mf, sublinear_tf=True)
        Xtr = tfidf.fit_transform(text_fn(tr))   # fitted on the fold's training part only
        Xva = tfidf.transform(text_fn(va))
        for hidden in HIDDEN:
            for alpha in ALPHA:
                mlp = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, batch_size=64,
                                    learning_rate_init=1e-3, max_iter=1, warm_start=True,
                                    random_state=SEED)
                for epoch in range(1, max(CHECKPOINTS) + 1):
                    mlp.fit(Xtr, tr["label"])
                    if epoch in CHECKPOINTS:
                        f1 = f1_score(va["label"], mlp.predict(Xva), average="macro")
                        rows.append({"fold": k, "max_features": mf, "hidden": str(hidden),
                                     "alpha": alpha, "epochs": epoch, "macro_f1": f1})
                print(f"fold {k} features={mf} hidden={hidden} alpha={alpha} done", flush=True)
    return rows


if __name__ == "__main__":
    folds = list(load_cv_folds())
    results = Parallel(n_jobs=len(folds))(delayed(run_fold)(k, tr, va) for k, (tr, va) in enumerate(folds))
    df = pd.DataFrame([r for rows in results for r in rows])
    table = (df.groupby(["max_features", "hidden", "alpha", "epochs"])["macro_f1"]
               .agg(cv_macro_f1="mean", cv_std="std").reset_index()
               .sort_values("cv_macro_f1", ascending=False))
    table["cv_macro_f1"] = table["cv_macro_f1"].round(4)
    table["cv_std"] = table["cv_std"].round(4)
    os.makedirs("reports", exist_ok=True)
    table.to_csv(OUT, index=False)
    print("\n=== Best 10 by cross-validated macro-F1 ===")
    print(table.head(10).to_string(index=False))
    print(f"\nSaved {OUT}")
