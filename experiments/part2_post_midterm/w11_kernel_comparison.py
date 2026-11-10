"""W11 experiment: linear vs RBF kernel SVM on HAR, next to other model families
(sklearn, tooling only). Frozen protocol: GroupShuffleSplit, test_size=0.25, seed 2452879.

Run: python experiments/part2_post_midterm/w11_kernel_comparison.py
"""
import sys
import time
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402

SEED = 2452879
CSV_PATH = ROOT / "results" / "w11_kernel_comparison.csv"


def run():
    X, y, subjects = load_train()
    X, y, g = X.to_numpy(), y.to_numpy(), subjects.to_numpy()
    fit_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(X, y, g))
    Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]

    models = {
        "LinearSVC C=1": LinearSVC(C=1.0, max_iter=5000, random_state=SEED),
        "SVC rbf gamma=0.0001": SVC(kernel="rbf", C=1.0, gamma=1e-4),
        "SVC rbf gamma=scale": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "SVC rbf gamma=0.1": SVC(kernel="rbf", C=1.0, gamma=0.1),
        "SVC rbf gamma=1": SVC(kernel="rbf", C=1.0, gamma=1.0),
        "LogisticRegression": LogisticRegression(max_iter=5000),
        "MLP (100 hidden)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=SEED),
    }

    rows = []
    print(f"{'model':<24} {'train F1':>9} {'val F1':>8} {'n_SV':>6} {'fit s':>7}")
    for name, m in models.items():
        t0 = time.time()
        m.fit(Xf, yf)
        dt = time.time() - t0
        tr = f1_score(yf, m.predict(Xf), average="macro")
        va = f1_score(yv, m.predict(Xv), average="macro")
        nsv = len(m.support_) if hasattr(m, "support_") else ""
        rows.append((name, tr, va, nsv, dt))
        print(f"{name:<24} {tr:>9.4f} {va:>8.4f} {str(nsv):>6} {dt:>7.1f}")

    CSV_PATH.parent.mkdir(exist_ok=True)
    with open(CSV_PATH, "w") as f:
        f.write("model,train_macro_f1,val_macro_f1,n_support_vectors,fit_seconds\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.4f},{r[2]:.4f},{r[3]},{r[4]:.1f}\n")


if __name__ == "__main__":
    run()
