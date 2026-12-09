"""HW9 Activity 5: random forest vs AdaBoost with the same base tree depth on HAR (sklearn, tooling only).
Frozen protocol: GroupShuffleSplit, test_size=0.25, seed 2452879.

5.A: train/validation Macro-F1 for both ensembles at M in {10, 50, 100, 200}, max_depth=3.
5.B: fold-to-fold spread with 5-fold GroupKFold over the fit subjects (M=100), and the top-10
feature importances of each ensemble at M=200.

Run: python experiments/part2_post_midterm/hw9_rf_vs_adaboost.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402

SEED = 2452879
DEPTH = 3
M_VALUES = [10, 50, 100, 200]
CV_M = 100
CSV_PATH = ROOT / "results" / "hw9_rf_vs_adaboost.csv"
CV_CSV_PATH = ROOT / "results" / "hw9_rf_vs_adaboost_folds.csv"
IMP_CSV_PATH = ROOT / "results" / "hw9_feature_importance.csv"
FIG_PATH = ROOT / "results" / "figures" / "hw9_rf_vs_adaboost.png"


def make(name, m):
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=m, max_depth=DEPTH, random_state=SEED, n_jobs=-1)
    return AdaBoostClassifier(DecisionTreeClassifier(max_depth=DEPTH), n_estimators=m, random_state=SEED)


def run():
    X, y, g = load_train()
    names = list(X.columns)
    X, y, g = X.to_numpy(), y.to_numpy(), g.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xf, yf, gf, Xv, yv = X[fit_idx], y[fit_idx], g[fit_idx], X[val_idx], y[val_idx]
    models = ["Random forest", "AdaBoost"]

    # 5.A: learning trajectories on the frozen split
    rows, fitted = [], {}
    print(f"{'model':<14} {'M':>4} {'train F1':>9} {'val F1':>8}")
    for name in models:
        for m in M_VALUES:
            clf = make(name, m).fit(Xf, yf)
            tr = f1_score(yf, clf.predict(Xf), average="macro")
            va = f1_score(yv, clf.predict(Xv), average="macro")
            rows.append((name, m, tr, va))
            fitted[name] = clf
            print(f"{name:<14} {m:>4} {tr:>9.4f} {va:>8.4f}")

    # 5.B: spread across subject folds inside the fit set
    cv_rows = []
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(Xf, yf, gf)):
        for name in models:
            clf = make(name, CV_M).fit(Xf[a], yf[a])
            cv_rows.append((name, k, f1_score(yf[b], clf.predict(Xf[b]), average="macro")))
    print(f"\n5-fold GroupKFold on fit subjects, M={CV_M}, max_depth={DEPTH}")
    for name in models:
        s = np.array([r[2] for r in cv_rows if r[0] == name])
        print(f"{name:<14} folds {np.round(s, 4).tolist()} mean {s.mean():.4f} std {s.std(ddof=1):.4f}")

    # 5.B: feature importances of the M=200 models
    imp_rows = []
    for name in models:
        imp = fitted[name].feature_importances_
        top = np.argsort(imp)[::-1][:10]
        print(f"\nTop 10 features, {name} (M={M_VALUES[-1]})")
        for r, j in enumerate(top, 1):
            imp_rows.append((name, r, names[j], imp[j]))
            print(f"{r:>3} {names[j]:<40} {imp[j]:.4f}")

    CSV_PATH.parent.mkdir(exist_ok=True)
    with open(CSV_PATH, "w") as f:
        f.write("model,n_estimators,max_depth,train_macro_f1,val_macro_f1\n")
        for name, m, tr, va in rows:
            f.write(f"{name},{m},{DEPTH},{tr:.4f},{va:.4f}\n")
    with open(CV_CSV_PATH, "w") as f:
        f.write("model,fold,n_estimators,max_depth,macro_f1\n")
        for name, k, s in cv_rows:
            f.write(f"{name},{k},{CV_M},{DEPTH},{s:.4f}\n")
    with open(IMP_CSV_PATH, "w") as f:
        f.write("model,rank,feature,importance\n")
        for name, r, feat, v in imp_rows:
            f.write(f"{name},{r},{feat},{v:.4f}\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, color in zip(models, ["tab:green", "tab:blue"]):
        pts = [r for r in rows if r[0] == name]
        ax.plot(M_VALUES, [r[2] for r in pts], marker="o", ls="--", color=color, label=f"{name} train")
        ax.plot(M_VALUES, [r[3] for r in pts], marker="o", color=color, label=f"{name} validation")
    ax.set_xscale("log")
    ax.set_xticks(M_VALUES, [str(m) for m in M_VALUES])
    ax.set_xlabel("number of estimators M")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Random forest vs AdaBoost, max_depth={DEPTH}")
    ax.legend()
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=120)
    print(f"\nsaved {CSV_PATH.name}, {CV_CSV_PATH.name}, {IMP_CSV_PATH.name} and {FIG_PATH.name}")


if __name__ == "__main__":
    run()
