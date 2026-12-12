"""Error analysis of the three models' predictions (run src/evaluate.py first).

Looks at: which topic pairs are confused, errors that all three models make, errors per
source, and whether misclassified articles contain more Latin-letter (English) text, are
shorter, or get lower confidence than correctly classified ones.

Usage (from the project root):
    python -m src.error_analysis           # uses reports/eval_val/predictions.csv
    python -m src.error_analysis --test    # uses reports/eval_test/predictions.csv
Outputs in the same folder: error_analysis.md, errors.csv (all misclassified articles).
"""
import argparse

import pandas as pd

from src.data import load_all
from src.evaluation import MODEL_NAMES, latin_share


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    split = "test" if ap.parse_args().test else "val"
    folder = f"reports/eval_{split}"
    p = pd.read_csv(f"{folder}/predictions.csv", encoding="utf-8-sig", keep_default_na=False)

    full = load_all().set_index("id")
    text = (full["title"] + " " + full["text"]).reindex(p["id"]).values
    p["latin_share"] = [round(latin_share(t), 4) for t in text]
    p["chars"] = [len(t) for t in text]

    models = list(MODEL_NAMES)
    for m in models:
        p[f"wrong_{m}"] = p[f"pred_{m}"] != p["label"]
    p["n_wrong"] = p[[f"wrong_{m}" for m in models]].sum(axis=1)

    out = [f"# Error analysis ({split} set, {len(p)} articles)", ""]

    # 1. Error counts and overlap between models.
    rows = [{"model": MODEL_NAMES[m], "errors": int(p[f"wrong_{m}"].sum()),
             "error_rate": f"{p[f'wrong_{m}'].mean():.1%}"} for m in models]
    out += ["## Errors per model", "", md_table(pd.DataFrame(rows)), "",
            f"- Articles misclassified by **all three** models: {int((p['n_wrong'] == 3).sum())}",
            f"- Misclassified by exactly one model: {int((p['n_wrong'] == 1).sum())}",
            f"- Correct for all three models: {int((p['n_wrong'] == 0).sum())}", ""]

    # 2. Most frequent confusions.
    out += ["## Most frequent confusions (true -> predicted)", ""]
    conf = []
    for m in models:
        w = p[p[f"wrong_{m}"]]
        for (t, pr), n in w.groupby(["label", f"pred_{m}"]).size().items():
            conf.append({"model": MODEL_NAMES[m], "true": t, "predicted": pr, "count": int(n)})
    conf = pd.DataFrame(conf)
    top = (conf.pivot_table(index=["true", "predicted"], columns="model", values="count", fill_value=0)
               .reindex(columns=[MODEL_NAMES[m] for m in models], fill_value=0))
    top["total"] = top.sum(axis=1)
    top = top.sort_values("total", ascending=False).head(8).reset_index()
    out += [md_table(top), ""]

    # 3. Errors by source.
    rows = []
    for src, g in p.groupby("source"):
        r = {"source": src, "articles": len(g)}
        for m in models:
            r[MODEL_NAMES[m]] = f"{g[f'wrong_{m}'].mean():.1%}"
        rows.append(r)
    out += ["## Error rate by source", "", md_table(pd.DataFrame(rows)), ""]

    # 4. Mixed Khmer-English text, length and confidence: errors vs correct.
    rows = []
    for m in models:
        for ok, g in p.groupby(f"wrong_{m}"):
            rows.append({"model": MODEL_NAMES[m], "group": "wrong" if ok else "correct", "articles": len(g),
                         "mean Latin-letter share": f"{g['latin_share'].mean():.1%}",
                         "share with >10% Latin": f"{(g['latin_share'] > 0.10).mean():.1%}",
                         "median length (chars)": int(g["chars"].median()),
                         "mean confidence": f"{g[f'conf_{m}'].mean():.2f}"})
    out += ["## Wrong vs correct: mixed Khmer-English text, length, confidence", "",
            "Latin-letter share = Latin letters / (Latin + Khmer letters). "
            "SVM confidence is a softmax of its margins (not calibrated).", "",
            md_table(pd.DataFrame(rows)), ""]

    # 5. Examples misclassified by all three models.
    hard = p[p["n_wrong"] == 3].sort_values("conf_ann", ascending=False)
    ex = hard[["id", "source", "label", "pred_logreg", "pred_svm", "pred_ann", "latin_share"]].head(15).copy()
    ex["title"] = hard["title"].head(15).str.slice(0, 80)
    out += ["## Articles that all three models get wrong (up to 15)", "",
            "Read these to judge whether the model or the website label is wrong "
            "(labels are website sections, see docs/class_guide.md).", "",
            md_table(ex), ""]

    errors = p[p["n_wrong"] > 0].drop(columns=[f"wrong_{m}" for m in models])
    errors.to_csv(f"{folder}/errors.csv", index=False, encoding="utf-8-sig")
    with open(f"{folder}/error_analysis.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    print(f"\nSaved {folder}/error_analysis.md and {folder}/errors.csv")


if __name__ == "__main__":
    main()
