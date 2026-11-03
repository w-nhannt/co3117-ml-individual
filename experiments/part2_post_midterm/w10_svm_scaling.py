"""W10 experiment: does feature scaling change a linear SVM on HAR? (sklearn, tooling only)

Scaler is fit on the fit split only (inside a Pipeline), so validation stays untouched.
Split and seed follow the frozen protocol (GroupShuffleSplit, seed 2452879).

Run: python experiments/part2_post_midterm/w10_svm_scaling.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402

SEED = 2452879


def run():
    X, y, subjects = load_train()
    X_arr, y_arr, subj_arr = X.to_numpy(), y.to_numpy(), subjects.to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    fit_idx, val_idx = next(splitter.split(X_arr, y_arr, groups=subj_arr))

    models = {
        "LinearSVC, no scaling": LinearSVC(C=1.0, max_iter=5000, random_state=SEED),
        "LinearSVC, StandardScaler": make_pipeline(
            StandardScaler(), LinearSVC(C=1.0, max_iter=5000, random_state=SEED)
        ),
    }

    print(f"{'model':<30} {'Macro-F1':>10} {'accuracy':>10}")
    for name, model in models.items():
        model.fit(X_arr[fit_idx], y_arr[fit_idx])
        pred = model.predict(X_arr[val_idx])
        f1 = f1_score(y_arr[val_idx], pred, average="macro")
        acc = np.mean(pred == y_arr[val_idx])
        print(f"{name:<30} {f1:>10.4f} {acc:>10.4f}")


if __name__ == "__main__":
    run()
