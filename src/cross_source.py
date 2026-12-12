"""Cross-source experiment: train on one website, test on another, for all three models.

Does a topic learned from DAP News transfer to CEN (and the other way round)? If a model mostly
learned a website's style, its score drops a lot on the other website.

    train DAP News -> test CEN       (5 shared classes; CEN has no sports)
    train CEN      -> test DAP News  (DAP sports articles are dropped: CEN has no sports to learn)

Training rows come from the train split of the training website. Test rows are the other
website's train + validation rows. The test split is NOT touched.
As a reference, 'same source' trains on the website's train rows and tests on its own
validation rows (same classes as the cross-source test).

Usage (from the project root):
    python -m src.cross_source        # -> reports/cross_source.csv, reports/figures/fig_cross_source.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.data import load_split  # noqa: E402
from src.evaluation import MODEL_NAMES, MODELS, make_text, scores  # noqa: E402

OUT = "reports/cross_source.csv"
FIG = "reports/figures/fig_cross_source.png"
PAIRS = [("dap-news", "cen"), ("cen", "dap-news")]


def run(model, setting, train_source, test_source, tr, te):
    from src import ann  # noqa: F401  (warning filters inside worker processes)
    pipe = MODELS[model]()
    pipe.fit(make_text(tr), tr["label"])
    s = scores(te["label"], pipe.predict(make_text(te)))
    return {"model": MODEL_NAMES[model], "setting": setting, "train_source": train_source, "test_source": test_source,
            "train_rows": len(tr), "test_rows": len(te), "classes": s["classes_present"],
            "accuracy": round(s["accuracy"], 4), "macro_f1": round(s["macro_f1"], 4)}


def main():
    train, val = load_split("train"), load_split("val")
    both = pd.concat([train, val])
    jobs = []
    for src, dst in PAIRS:
        tr = train[train["source"] == src]
        shared = set(tr["label"]) & set(both.loc[both["source"] == dst, "label"])
        tr = tr[tr["label"].isin(shared)]
        te_cross = both[(both["source"] == dst) & both["label"].isin(shared)]
        te_same = val[(val["source"] == src) & val["label"].isin(shared)]
        for m in MODELS:
            jobs.append((m, "cross-source", src, dst, tr, te_cross))
            jobs.append((m, "same source (reference)", src, src, tr, te_same))

    rows = Parallel(n_jobs=min(len(jobs), 6))(delayed(run)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    os.makedirs("reports/figures", exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))

    # Grouped bar chart: same-source vs cross-source macro-F1 for each direction and model.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (src, dst) in zip(axes, PAIRS):
        part = df[df["train_source"] == src]
        models = list(MODEL_NAMES.values())
        same = [part[(part["model"] == m) & (part["setting"] != "cross-source")]["macro_f1"].iloc[0] for m in models]
        cross = [part[(part["model"] == m) & (part["setting"] == "cross-source")]["macro_f1"].iloc[0] for m in models]
        x = range(len(models))
        ax.bar([i - 0.2 for i in x], same, 0.4, label=f"test on {src} (same source)", color="#4C72B0")
        ax.bar([i + 0.2 for i in x], cross, 0.4, label=f"test on {dst} (other source)", color="#DD8452")
        for i in x:
            ax.text(i - 0.2, same[i] + 0.01, f"{same[i]:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.2, cross[i] + 0.01, f"{cross[i]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(list(x), models)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Train on {src}")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Macro-F1")
    fig.suptitle("Cross-source transfer of topic models")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"\nSaved {OUT} and {FIG}")


if __name__ == "__main__":
    main()
