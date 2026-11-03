"""W10 demo: effect of the soft-margin parameter C on a linear SVM (sklearn, tooling only).

For each C, prints the number of support vectors, the geometric margin 1/||w||, and
training accuracy. Edit the data, the C grid, or the kernel to explore.

Run: python experiments/part2_post_midterm/w10_svm_c_demo.py
"""
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

SEED = 2452879

X, y = make_blobs(n_samples=120, centers=2, cluster_std=2.0, random_state=SEED)
y = np.where(y == 0, -1, 1)

print(f"{'C':>8} {'n_SV':>6} {'margin 1/||w||':>16} {'train acc':>10}")
for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
    clf = SVC(kernel="linear", C=C).fit(X, y)
    w = clf.coef_.ravel()
    margin = 1.0 / np.linalg.norm(w)
    acc = clf.score(X, y)
    print(f"{C:>8} {len(clf.support_):>6} {margin:>16.4f} {acc:>10.4f}")
