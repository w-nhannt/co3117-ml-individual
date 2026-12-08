"""W15 experiment: generative vs discriminative on HAR, as the training set grows.

Own GaussianNB (generative, src/from_scratch/naive_bayes.py) vs own softmax regression
(discriminative, src/from_scratch/logistic.py), trained on a growing number of fit subjects and
evaluated on the same validation subjects. Also checks own softmax against sklearn on the full fit set.
Frozen protocol: GroupShuffleSplit, test_size=0.25, seed 2452879.

--reference uses sklearn's LogisticRegression instead of the own softmax (preview before the own
version exists).

Run: python experiments/part2_post_midterm/w15_generative_vs_discriminative.py [--reference]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402
from src.from_scratch.naive_bayes import GaussianNB  # noqa: E402

SEED = 2452879
N_SUBJECTS = [1, 2, 4, 8, 16]
CSV_PATH = ROOT / "results" / "w15_generative_vs_discriminative.csv"
FIG_PATH = ROOT / "results" / "figures" / "w15_generative_vs_discriminative.png"


def make_discriminative(reference):
    if reference:
        return lambda: LogisticRegression(max_iter=2000)
    from src.from_scratch.logistic import SoftmaxRegression
    return lambda: SoftmaxRegression(lr=0.5, reg=1e-4, max_iter=1000, seed=SEED)


def run(reference):
    X, y, g = load_train()
    X, y, g = X.to_numpy(), y.to_numpy(), g.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xv, yv = X[val_idx], y[val_idx]

    classes = np.unique(y)
    to_int = {c: i for i, c in enumerate(classes)}
    y_int = np.array([to_int[c] for c in y])
    yv_int = y_int[val_idx]

    disc = make_discriminative(reference)
    fit_subjects = np.random.default_rng(SEED).permutation(np.unique(g[fit_idx]))
    disc_name = "sklearn LogisticRegression" if reference else "own SoftmaxRegression"

    rows = []
    for n in [k for k in N_SUBJECTS if k <= len(fit_subjects)] + [len(fit_subjects)]:
        idx = fit_idx[np.isin(g[fit_idx], fit_subjects[:n])]
        nb = GaussianNB(var_smoothing=1e-3).fit(X[idx], y_int[idx])
        lr = disc().fit(X[idx], y_int[idx])
        f_nb = f1_score(yv_int, nb.predict(Xv), average="macro")
        f_lr = f1_score(yv_int, lr.predict(Xv), average="macro")
        rows.append((n, len(idx), f_nb, f_lr))
    rows = sorted(set(rows))

    print(f"{'fit subjects':>12} {'frames':>7} {'GaussianNB F1':>14} {disc_name + ' F1':>32}")
    for n, m, a, b in rows:
        print(f"{n:>12} {m:>7} {a:>14.4f} {b:>32.4f}")

    if not reference:
        full = fit_idx
        own = disc().fit(X[full], y_int[full])
        sk = LogisticRegression(max_iter=2000).fit(X[full], y_int[full])
        p_own, p_sk = own.predict(Xv), sk.predict(Xv)
        print(f"full fit set: own softmax F1 {f1_score(yv_int, p_own, average='macro'):.4f}, "
              f"sklearn LogisticRegression F1 {f1_score(yv_int, p_sk, average='macro'):.4f}, "
              f"prediction agreement {np.mean(p_own == p_sk):.4f}")

        CSV_PATH.parent.mkdir(exist_ok=True)
        with open(CSV_PATH, "w") as f:
            f.write("fit_subjects,fit_frames,val_macro_f1_gaussian_nb,val_macro_f1_own_softmax\n")
            for n, m, a, b in rows:
                f.write(f"{n},{m},{a:.4f},{b:.4f}\n")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r[1] for r in rows], [r[2] for r in rows], marker="o", label="GaussianNB (generative)")
        ax.plot([r[1] for r in rows], [r[3] for r in rows], marker="o", label="softmax regression (discriminative)")
        ax.set_xscale("log")
        ax.set_xlabel("training frames (whole subjects added)")
        ax.set_ylabel("validation Macro-F1")
        ax.set_title("Generative vs discriminative on HAR")
        ax.legend()
        fig.tight_layout()
        FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_PATH, dpi=120)
        print(f"saved {CSV_PATH} and {FIG_PATH}")


if __name__ == "__main__":
    run(reference="--reference" in sys.argv)
