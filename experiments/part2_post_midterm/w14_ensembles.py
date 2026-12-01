"""W14 experiment: bagging vs boosting on HAR (sklearn, tooling only).
Frozen protocol: GroupShuffleSplit, test_size=0.25, seed 2452879.

Compares a single decision tree, bagging, random forest and AdaBoost, and tracks AdaBoost's
train/validation Macro-F1 as the number of estimators grows.

Run: python experiments/part2_post_midterm/w14_ensembles.py
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402

SEED = 2452879
CSV_PATH = ROOT / "results" / "w14_ensembles.csv"
FIG_PATH = ROOT / "results" / "figures" / "w14_adaboost_estimators.png"


def run():
    X, y, g = load_train()
    X, y, g = X.to_numpy(), y.to_numpy(), g.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]

    models = {
        "Decision tree (full depth)": DecisionTreeClassifier(random_state=SEED),
        "Decision stump (depth 1)": DecisionTreeClassifier(max_depth=1, random_state=SEED),
        "Bagging, 100 full trees": BaggingClassifier(
            DecisionTreeClassifier(), n_estimators=100, random_state=SEED, n_jobs=-1),
        "Random forest, 100 trees": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "AdaBoost, 200 stumps": AdaBoostClassifier(
            DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=SEED),
        "AdaBoost, 200 depth-3 trees": AdaBoostClassifier(
            DecisionTreeClassifier(max_depth=3), n_estimators=200, random_state=SEED),
    }

    rows = []
    print(f"{'model':<30} {'train F1':>9} {'val F1':>8} {'fit s':>7}")
    for name, m in models.items():
        t0 = time.time()
        m.fit(Xf, yf)
        dt = time.time() - t0
        tr = f1_score(yf, m.predict(Xf), average="macro")
        va = f1_score(yv, m.predict(Xv), average="macro")
        rows.append((name, tr, va, dt))
        print(f"{name:<30} {tr:>9.4f} {va:>8.4f} {dt:>7.1f}")

    CSV_PATH.parent.mkdir(exist_ok=True)
    with open(CSV_PATH, "w") as f:
        f.write("model,train_macro_f1,val_macro_f1,fit_seconds\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.4f},{r[2]:.4f},{r[3]:.1f}\n")

    ada = models["AdaBoost, 200 depth-3 trees"]
    steps, tr_curve, va_curve = [], [], []
    for i, (ptr, pva) in enumerate(zip(ada.staged_predict(Xf), ada.staged_predict(Xv)), start=1):
        if i in (1, 5, 10, 25, 50, 100, 150, 200):
            steps.append(i)
            tr_curve.append(f1_score(yf, ptr, average="macro"))
            va_curve.append(f1_score(yv, pva, average="macro"))
    print("AdaBoost (depth-3) by number of estimators:")
    for s, a, b in zip(steps, tr_curve, va_curve):
        print(f"  {s:>4}  train {a:.4f}  val {b:.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps, tr_curve, marker="o", label="train")
    ax.plot(steps, va_curve, marker="o", label="validation")
    ax.set_xscale("log")
    ax.set_xlabel("number of estimators")
    ax.set_ylabel("Macro-F1")
    ax.set_title("AdaBoost (depth-3 trees) on HAR")
    ax.legend()
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=120)
    print(f"saved {CSV_PATH} and {FIG_PATH}")


if __name__ == "__main__":
    run()
