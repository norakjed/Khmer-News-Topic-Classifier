"""Small ANN: TF-IDF character n-grams + a multi-layer perceptron (1-2 hidden layers).

Same input text and same fixed split as the classical models (src/classical.py).
The vectorizer is inside the pipeline, so it is fitted on the training rows only.

The network:
    input  = TF-IDF vector of character n-grams (sparse, up to `max_features` dimensions)
    hidden = 1 or 2 fully connected layers with ReLU
    output = 6 units with softmax, trained with cross-entropy (Adam optimiser)
L2 weight decay (`alpha`) and a small, CV-tuned number of epochs limit overfitting.
(sklearn's built-in early_stopping crashes with string labels in scikit-learn 1.6, so the epoch
budget is tuned with cross-validation instead.)

Usage (from the project root):
    python -m src.ann          # train the default ANN and print validation scores
"""
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.classical import make_text
from src.data import LABELS, load_cv_folds, load_split

SEED = 42

# The MLP hits its epoch budget on purpose; silence sklearn's "did not converge" warning.
warnings.filterwarnings("ignore", message=".*Maximum iterations.*")
# numpy 2.0 + macOS Accelerate prints spurious "overflow in matmul" warnings for sparse inputs.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

# Chosen with 5-fold CV on the training set (see src/tune_ann.py and reports/ann_cv_results.csv).
BEST = {"hidden": (256,), "alpha": 1e-4, "max_features": 50_000, "ngram": (2, 4), "epochs": 20}


def make_ann(hidden=(256,), alpha=1e-4, max_features=50_000, ngram=(2, 4), epochs=20, seed=SEED):
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=ngram, min_df=2,
                            max_features=max_features, sublinear_tf=True)
    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                        alpha=alpha, batch_size=64, learning_rate_init=1e-3, max_iter=epochs,
                        n_iter_no_change=epochs, random_state=seed)
    return Pipeline([("tfidf", tfidf), ("clf", mlp)])


def make_best_ann(seed=SEED):
    return make_ann(**BEST, seed=seed)


def cv_macro_f1(**params):
    """Mean and std of macro-F1 over the 5 CV folds of the training set."""
    scores = []
    for tr, va in load_cv_folds():
        pipe = make_ann(**params)
        pipe.fit(make_text(tr), tr["label"])
        scores.append(f1_score(va["label"], pipe.predict(make_text(va)), average="macro"))
    return float(np.mean(scores)), float(np.std(scores))


if __name__ == "__main__":
    train, val = load_split("train"), load_split("val")   # NOT the test set
    pipe = make_best_ann()
    pipe.fit(make_text(train), train["label"])
    mlp = pipe.named_steps["clf"]
    print(f"Trained {mlp.n_iter_} epochs, final training loss {mlp.loss_:.4f}")
    pred = pipe.predict(make_text(val))
    print("\n=== ANN on VALIDATION ===")
    print(classification_report(val["label"], pred, labels=LABELS, digits=3))
