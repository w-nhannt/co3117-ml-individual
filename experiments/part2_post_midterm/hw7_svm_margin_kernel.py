"""HW7 Activity 5: support-vector counts and a C x gamma grid for RBF SVM on HAR (sklearn, tooling only).
Frozen protocol: GroupShuffleSplit, test_size=0.25, seed 2452879.

5.A: linear and RBF SVC with C=1.0 on the fit split: support-vector count and |SV|/N_train.
5.B: RBF SVC for C in {0.1, 10} and gamma in {0.01, 1.0}, Macro-F1 on 5-fold GroupKFold over the fit
subjects and on the frozen validation split, against a logistic regression baseline on the same folds.

Run: python experiments/part2_post_midterm/hw7_svm_margin_kernel.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402

SEED = 2452879
SV_CSV_PATH = ROOT / "results" / "hw7_support_vectors.csv"
GRID_CSV_PATH = ROOT / "results" / "hw7_svm_grid.csv"


def run():
    X, y, g = load_train()
    X, y, g = X.to_numpy(), y.to_numpy(), g.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xf, yf, gf, Xv, yv = X[fit_idx], y[fit_idx], g[fit_idx], X[val_idx], y[val_idx]
    n = len(yf)

    # 5.A: support vectors at C=1.0
    sv_rows = []
    print(f"N_train = {n}")
    print(f"{'model':<26} {'|SV|':>6} {'|SV|/N':>8} {'val F1':>8}")
    for name, clf in [("Linear SVC, C=1", SVC(kernel="linear", C=1.0)),
                      ("RBF SVC, C=1, gamma=scale", SVC(kernel="rbf", C=1.0, gamma="scale"))]:
        clf.fit(Xf, yf)
        k = int(clf.n_support_.sum())
        va = f1_score(yv, clf.predict(Xv), average="macro")
        sv_rows.append((name, k, k / n, va, clf.n_support_.tolist(), list(clf.classes_)))
        print(f"{name:<26} {k:>6} {k / n:>8.1%} {va:>8.4f}   per class {dict(zip(clf.classes_, clf.n_support_))}")

    # 5.B: C x gamma grid on subject folds, plus logistic regression baseline
    configs = [(f"RBF C={c}, gamma={gm}", lambda c=c, gm=gm: SVC(kernel="rbf", C=c, gamma=gm), c, gm)
               for c in (0.1, 10.0) for gm in (0.01, 1.0)]
    configs.append(("Logistic regression", lambda: LogisticRegression(max_iter=2000), "", ""))
    folds = list(GroupKFold(n_splits=5).split(Xf, yf, gf))

    grid_rows = []
    print(f"\n{'model':<26} {'fold mean':>9} {'fold std':>9} {'val F1':>8} {'|SV|/N':>8}   folds")
    for name, make, c, gm in configs:
        scores = [f1_score(yf[b], make().fit(Xf[a], yf[a]).predict(Xf[b]), average="macro") for a, b in folds]
        clf = make().fit(Xf, yf)
        va = f1_score(yv, clf.predict(Xv), average="macro")
        sv = clf.n_support_.sum() / n if hasattr(clf, "n_support_") else float("nan")
        s = np.array(scores)
        grid_rows.append((name, c, gm, s, va, sv))
        print(f"{name:<26} {s.mean():>9.4f} {s.std(ddof=1):>9.4f} {va:>8.4f} {sv:>8.1%}   {np.round(s, 4).tolist()}")

    SV_CSV_PATH.parent.mkdir(exist_ok=True)
    with open(SV_CSV_PATH, "w") as f:
        f.write("model,C,n_train,n_support_vectors,sv_fraction,val_macro_f1,sv_per_class\n")
        for name, k, frac, va, per, cls in sv_rows:
            per_class = ";".join(f"{c}:{p}" for c, p in zip(cls, per))
            f.write(f"{name.replace(',', '')},1.0,{n},{k},{frac:.4f},{va:.4f},{per_class}\n")
    with open(GRID_CSV_PATH, "w") as f:
        f.write("model,C,gamma,fold_mean_macro_f1,fold_std_macro_f1,val_macro_f1,sv_fraction,fold_scores\n")
        for name, c, gm, s, va, sv in grid_rows:
            f.write(f"{name.replace(',', '')},{c},{gm},{s.mean():.4f},{s.std(ddof=1):.4f},{va:.4f},{sv:.4f},"
                    f"{';'.join(f'{x:.4f}' for x in s)}\n")
    print(f"\nsaved {SV_CSV_PATH.name} and {GRID_CSV_PATH.name}")


if __name__ == "__main__":
    run()
