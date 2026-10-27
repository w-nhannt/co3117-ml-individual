"""W09 experiment: does using the HMM's sequence structure (Viterbi decoding) improve
HAR activity recognition over an independent, per-frame classifier that ignores order?

Design (documented here since it's a non-trivial adaptation, not a standard textbook setup):
- Emission model: own GaussianNB (src/from_scratch/naive_bayes.py) fit on the training
  split, frozen protocol (GroupShuffleSplit, seed 2452879).
- Our hmm.py interface takes discrete `obs` (ints indexing columns of B, shape (N, M)).
  HAR features are continuous, so we reuse the discrete interface without modifying it:
  for each validation subject's sequence of length T, we precompute B as an (N, T) matrix
  of per-frame pseudo-likelihoods and set obs = arange(T), i.e. "symbol t" always selects
  column t of a per-subject B. This is a standard hybrid HMM/classifier trick (Bourlard &
  Morgan): B[k, t] ~ P(k | x_t) / P(k), the classifier's posterior scaled by the class
  prior to approximate an emission likelihood, each column renormalized to sum to 1.
- Transition matrix A and initial distribution pi are estimated from the TRAINING
  subjects' own label sequences only (empirical transition counts, Laplace-smoothed),
  never from validation subjects - avoids leaking validation sequence structure.
- Compares: (a) independent = argmax of the classifier's own posterior per frame
  (ignores A entirely), (b) HMM = own viterbi(pi, A, B, obs) per validation subject.

Run: python experiments/part2_post_midterm/w09_hmm_sequence_vs_independent.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import load_train  # noqa: E402
from src.from_scratch.hmm import viterbi  # noqa: E402
from src.from_scratch.naive_bayes import GaussianNB  # noqa: E402

SEED = 2452879
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "w09_hmm_vs_independent.csv"


def estimate_transition_and_initial(y_seq_by_subject, n_states, state_to_idx):
    """Empirical A (row-normalized, Laplace-smoothed) and pi from label sequences."""
    counts = np.ones((n_states, n_states))  # Laplace smoothing, alpha=1
    initial_counts = np.ones(n_states)

    for y_seq in y_seq_by_subject:
        idx_seq = [state_to_idx[label] for label in y_seq]
        initial_counts[idx_seq[0]] += 1
        for a, b in zip(idx_seq[:-1], idx_seq[1:]):
            counts[a, b] += 1

    A = counts / counts.sum(axis=1, keepdims=True)
    pi = initial_counts / initial_counts.sum()
    return pi, A


def frame_emission_matrix(clf, X_seq, state_to_idx, n_states):
    """(N, T) pseudo-likelihood matrix: classifier posterior / class prior, per frame."""
    log_posterior = clf.predict_log_proba(X_seq)  # (T, n_classes), classes = clf.classes_
    posterior = np.exp(log_posterior)
    prior = clf.class_prior_  # same order as clf.classes_

    # Reorder columns from clf.classes_ order to our canonical state_to_idx order.
    reorder = [np.where(clf.classes_ == label)[0][0] for label in state_to_idx]
    posterior = posterior[:, reorder]
    prior = prior[reorder]

    scaled = posterior / prior  # ~ P(x_t | state) up to a constant
    B = (scaled / scaled.sum(axis=0, keepdims=True)).T  # (N, T), columns sum to 1
    return B


def run():
    X, y, subjects = load_train()
    X_arr, y_arr, subj_arr = X.to_numpy(), y.to_numpy(), subjects.to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    fit_idx, val_idx = next(splitter.split(X_arr, y_arr, groups=subj_arr))
    assert set(subj_arr[fit_idx]) & set(subj_arr[val_idx]) == set()

    X_fit, y_fit = X_arr[fit_idx], y_arr[fit_idx]
    clf = GaussianNB().fit(X_fit, y_fit)

    states = sorted(np.unique(y_arr))
    state_to_idx = {s: i for i, s in enumerate(states)}
    n_states = len(states)

    fit_subjects = np.unique(subj_arr[fit_idx])
    y_seq_by_subject = [y_arr[fit_idx][subj_arr[fit_idx] == s] for s in fit_subjects]
    pi, A = estimate_transition_and_initial(y_seq_by_subject, n_states, state_to_idx)

    val_subjects = np.unique(subj_arr[val_idx])
    rows = []
    all_true, all_indep, all_hmm = [], [], []

    for s in val_subjects:
        mask = subj_arr[val_idx] == s
        X_seq = X_arr[val_idx][mask]
        y_seq = y_arr[val_idx][mask]
        T = len(y_seq)

        B = frame_emission_matrix(clf, X_seq, state_to_idx, n_states)
        obs = np.arange(T)

        indep_pred_idx = np.argmax(B, axis=0)
        path, _ = viterbi(pi, A, B, obs)

        y_true_idx = np.array([state_to_idx[label] for label in y_seq])
        acc_indep = accuracy_score(y_true_idx, indep_pred_idx)
        acc_hmm = accuracy_score(y_true_idx, path)

        rows.append({"subject": int(s), "n_frames": T, "acc_independent": acc_indep, "acc_hmm": acc_hmm})
        all_true.extend(y_true_idx)
        all_indep.extend(indep_pred_idx)
        all_hmm.extend(path)

    f1_indep = f1_score(all_true, all_indep, average="macro")
    f1_hmm = f1_score(all_true, all_hmm, average="macro")
    acc_indep_pooled = accuracy_score(all_true, all_indep)
    acc_hmm_pooled = accuracy_score(all_true, all_hmm)

    RESULTS_DIR.mkdir(exist_ok=True)
    import csv

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "n_frames", "acc_independent", "acc_hmm"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Validation subjects: {len(val_subjects)}, pooled frames: {len(all_true)}")
    print(f"Independent (per-frame argmax): acc={acc_indep_pooled:.4f}  Macro-F1={f1_indep:.4f}")
    print(f"HMM (Viterbi decoding):         acc={acc_hmm_pooled:.4f}  Macro-F1={f1_hmm:.4f}")
    print(f"Per-subject breakdown saved to {CSV_PATH}")


if __name__ == "__main__":
    run()
