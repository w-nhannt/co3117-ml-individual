"""W12 experiment: PCA on HAR - explained variance, reconstruction error, and a classifier
trained after PCA for several k. PCA is fit on the fit split only (frozen protocol:
GroupShuffleSplit, test_size=0.25, seed 2452879), then applied to validation.

Uses the own implementation in src/from_scratch/pca.py and checks it against sklearn.
--reference runs sklearn's PCA instead (for a preview before the own version exists).

Run: python experiments/part2_post_midterm/w12_pca_har.py [--reference]
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA as SkPCA
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402

SEED = 2452879
KS = [2, 5, 10, 20, 50, 100, 200]
CSV_PATH = ROOT / "results" / "w12_pca_har.csv"
FIG_PATH = ROOT / "results" / "figures" / "w12_pca_explained_variance.png"


def sklearn_pca(X, k):
    p = SkPCA(n_components=k, svd_solver="full").fit(X)
    return p.mean_, p.components_, p.explained_variance_


def run(reference):
    if reference:
        fit_pca = sklearn_pca

        def transform(X, mean, comps):
            return (X - mean) @ comps.T

        def inverse_transform(Z, mean, comps):
            return Z @ comps + mean
    else:
        from src.from_scratch.pca import fit_pca, inverse_transform, transform

    X, y, g = load_train()
    X, y, g = X.to_numpy(), y.to_numpy(), g.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]
    d = X.shape[1]

    mean, comps, ev = fit_pca(Xf, d)
    total_var = Xf.var(axis=0, ddof=1).sum()
    ratio = np.cumsum(ev) / total_var
    for target in (0.90, 0.95, 0.99):
        print(f"components for {target:.0%} variance: {int(np.searchsorted(ratio, target) + 1)}")

    if not reference:
        _, sk_comps, sk_ev = sklearn_pca(Xf, 10)
        print("max |explained variance - sklearn| (first 10):", np.abs(ev[:10] - sk_ev).max())
        print("max |cos| mismatch vs sklearn components (first 10):",
              np.abs(np.abs(np.sum(comps[:10] * sk_comps, axis=1)) - 1).max())

    rows = []
    t0 = time.time()
    base = LinearSVC(C=1.0, max_iter=5000, random_state=SEED).fit(Xf, yf)
    base_f1 = f1_score(yv, base.predict(Xv), average="macro")
    rows.append((d, 1.0, 0.0, base_f1, time.time() - t0))

    for k in KS:
        m, c, _ = mean, comps[:k], ev[:k]
        Zf, Zv = transform(Xf, m, c), transform(Xv, m, c)
        recon = np.mean((Xv - inverse_transform(Zv, m, c)) ** 2)
        t0 = time.time()
        clf = LinearSVC(C=1.0, max_iter=5000, random_state=SEED).fit(Zf, yf)
        f1 = f1_score(yv, clf.predict(Zv), average="macro")
        rows.append((k, ratio[k - 1], recon, f1, time.time() - t0))

    print(f"{'k':>5} {'cum var':>8} {'val recon MSE':>14} {'val Macro-F1':>13} {'fit s':>6}")
    for k, r, e, f1, dt in sorted(rows):
        print(f"{k:>5} {r:>8.4f} {e:>14.5f} {f1:>13.4f} {dt:>6.1f}")

    if not reference:
        CSV_PATH.parent.mkdir(exist_ok=True)
        with open(CSV_PATH, "w") as f:
            f.write("k,cumulative_explained_variance,val_reconstruction_mse,val_macro_f1,fit_seconds\n")
            for k, r, e, f1, dt in sorted(rows):
                f.write(f"{k},{r:.4f},{e:.5f},{f1:.4f},{dt:.1f}\n")

        FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(np.arange(1, d + 1), ratio)
        for t in (0.90, 0.95, 0.99):
            ax.axhline(t, ls="--", lw=0.8, color="gray")
        ax.set_xscale("log")
        ax.set_xlabel("number of components k")
        ax.set_ylabel("cumulative explained variance")
        ax.set_title("PCA on HAR (fit split, own implementation)")
        fig.tight_layout()
        fig.savefig(FIG_PATH, dpi=120)
        print(f"saved {CSV_PATH} and {FIG_PATH}")


if __name__ == "__main__":
    run(reference="--reference" in sys.argv)
