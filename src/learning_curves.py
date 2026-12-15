"""Learning curves for over/underfitting checks (train and validation sets only).

1. Training-set size curve: each model is trained on 10% ... 100% of the training rows
   (a stratified subsample by class and source, fixed seed) and scored on those same rows
   (training macro-F1) and on the validation set (validation macro-F1).
2. ANN epoch curve: the ANN is trained one epoch at a time; training loss, training macro-F1
   and validation macro-F1 are recorded after every epoch.

Usage (from the project root):
    python -m src.learning_curves
Outputs: reports/learning_curves.csv, reports/ann_epoch_curve.csv,
         reports/figures/fig_learning_curves.png, reports/figures/fig_ann_epochs.png
"""
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.ann import BEST, SEED, make_best_ann  # noqa: E402
from src.data import load_split  # noqa: E402
from src.evaluation import MODEL_NAMES, MODELS, make_text  # noqa: E402

FRACTIONS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
EPOCHS = 30


def subsample(train, frac):
    if frac >= 1.0:
        return train
    # Loop over the groups instead of groupby().apply(): from pandas 3 on, apply() no longer passes
    # the grouping columns (label, source) to the function, which dropped them from the result.
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=SEED)
             for _, g in train.groupby(["label", "source"])]
    return pd.concat(parts)


def run_size(model, frac, train, val):
    from src import ann  # noqa: F401
    part = subsample(train, frac)
    pipe = MODELS[model]()
    pipe.fit(make_text(part), part["label"])
    return {"model": MODEL_NAMES[model], "fraction": frac, "train_rows": len(part),
            "train_macro_f1": f1_score(part["label"], pipe.predict(make_text(part)), average="macro"),
            "val_macro_f1": f1_score(val["label"], pipe.predict(make_text(val)), average="macro")}


def ann_epoch_curve(train, val):
    from src import ann  # noqa: F401
    warnings.filterwarnings("ignore")
    pipe = make_best_ann()
    tfidf = pipe.named_steps["tfidf"]
    Xtr = tfidf.fit_transform(make_text(train))
    Xva = tfidf.transform(make_text(val))
    mlp = clone(pipe.named_steps["clf"]).set_params(max_iter=1, warm_start=True)
    rows = []
    for epoch in range(1, EPOCHS + 1):
        mlp.fit(Xtr, train["label"])
        rows.append({"epoch": epoch, "train_loss": mlp.loss_,
                     "train_macro_f1": f1_score(train["label"], mlp.predict(Xtr), average="macro"),
                     "val_macro_f1": f1_score(val["label"], mlp.predict(Xva), average="macro")})
    return pd.DataFrame(rows)


def main():
    train, val = load_split("train"), load_split("val")
    jobs = [delayed(run_size)(m, f, train, val) for m in MODELS for f in FRACTIONS]
    jobs.append(delayed(ann_epoch_curve)(train, val))
    results = Parallel(n_jobs=8)(jobs)
    curves = pd.DataFrame(results[:-1]).round(4)
    epochs = results[-1].round(4)

    os.makedirs("reports/figures", exist_ok=True)
    curves.to_csv("reports/learning_curves.csv", index=False)
    epochs.to_csv("reports/ann_epoch_curve.csv", index=False)
    print(curves.to_string(index=False))
    print("\nANN per epoch:\n" + epochs.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (name, part) in zip(axes, curves.groupby("model", sort=False)):
        ax.plot(part["train_rows"], part["train_macro_f1"], "o-", label="training")
        ax.plot(part["train_rows"], part["val_macro_f1"], "o-", label="validation")
        ax.set_title(name)
        ax.set_xlabel("Training articles")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0.4, 1.02)
    axes[0].legend(loc="lower right")
    fig.suptitle("Learning curves (training-set size)")
    fig.tight_layout()
    fig.savefig("reports/figures/fig_learning_curves.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(epochs["epoch"], epochs["train_macro_f1"], "o-", ms=3, label="training macro-F1")
    ax1.plot(epochs["epoch"], epochs["val_macro_f1"], "o-", ms=3, label="validation macro-F1")
    ax1.axvline(BEST["epochs"], color="grey", ls="--", lw=1, label=f"chosen: {BEST['epochs']} epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Macro-F1")
    ax2 = ax1.twinx()
    ax2.plot(epochs["epoch"], epochs["train_loss"], color="tab:red", alpha=0.6, label="training loss")
    ax2.set_ylabel("Cross-entropy loss")
    lines = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="center right", fontsize=8)
    ax1.set_title("ANN training per epoch")
    fig.tight_layout()
    fig.savefig("reports/figures/fig_ann_epochs.png", dpi=150)
    print("\nSaved reports/learning_curves.csv, reports/ann_epoch_curve.csv and two figures")


if __name__ == "__main__":
    main()
