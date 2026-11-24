"""W13 experiment: PCA (own, unsupervised) vs LDA (sklearn, supervised) as dimensionality
reduction before a classifier on HAR. Both are fit on the fit split only (frozen protocol:
GroupShuffleSplit, test_size=0.25, seed 2452879). LDA can give at most C-1 = 5 directions.

Run: python experiments/part2_post_midterm/w13_pca_vs_lda.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402
from src.from_scratch.pca import fit_pca, transform  # noqa: E402

SEED = 2452879
CSV_PATH = ROOT / "results" / "w13_pca_vs_lda.csv"
FIG_PATH = ROOT / "results" / "figures" / "w13_pca_vs_lda_2d.png"


def scores(Zf, yf, Zv, yv):
    out = {}
    for name, clf in [
        ("LinearSVC", LinearSVC(C=1.0, max_iter=5000, random_state=SEED)),
        ("kNN(k=5)", KNeighborsClassifier(n_neighbors=5)),
    ]:
        clf.fit(Zf, yf)
        out[name] = f1_score(yv, clf.predict(Zv), average="macro")
    return out


def run():
    X, y, g = load_train()
    X, y, g = X.to_numpy(), y.to_numpy(), g.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]

    mean, comps, _ = fit_pca(Xf, X.shape[1])
    lda = LinearDiscriminantAnalysis().fit(Xf, yf)
    print("LDA directions available:", lda.scalings_.shape[1] if lda.scalings_.ndim > 1 else 1,
          "-> used:", lda.transform(Xf[:1]).shape[1])

    rows = []
    rows.append(("none (561)", 561, scores(Xf, yf, Xv, yv)))
    for k in (2, 5, 50):
        c = comps[:k]
        rows.append((f"PCA k={k}", k, scores(transform(Xf, mean, c), yf, transform(Xv, mean, c), yv)))
    for k in (2, 5):
        lk = LinearDiscriminantAnalysis(n_components=k).fit(Xf, yf)
        rows.append((f"LDA k={k}", k, scores(lk.transform(Xf), yf, lk.transform(Xv), yv)))

    print(f"{'method':<12} {'dims':>5} {'LinearSVC F1':>13} {'kNN F1':>8}")
    for name, k, s in rows:
        print(f"{name:<12} {k:>5} {s['LinearSVC']:>13.4f} {s['kNN(k=5)']:>8.4f}")

    CSV_PATH.parent.mkdir(exist_ok=True)
    with open(CSV_PATH, "w") as f:
        f.write("method,dims,val_macro_f1_linearsvc,val_macro_f1_knn5\n")
        for name, k, s in rows:
            f.write(f"{name},{k},{s['LinearSVC']:.4f},{s['kNN(k=5)']:.4f}\n")

    Zp = transform(Xv, mean, comps[:2])
    Zl = LinearDiscriminantAnalysis(n_components=2).fit(Xf, yf).transform(Xv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, Z, title in [(axes[0], Zp, "PCA (2 components)"), (axes[1], Zl, "LDA (2 components)")]:
        for label in np.unique(yv):
            m = yv == label
            ax.scatter(Z[m, 0], Z[m, 1], s=4, label=label)
        ax.set_title(f"{title}, validation subjects")
    axes[1].legend(markerscale=4, fontsize=8)
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=120)
    print(f"saved {CSV_PATH} and {FIG_PATH}")


if __name__ == "__main__":
    run()
