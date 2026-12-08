# PROGRESS

One row per Course Week. Post and Drill are relative links; First evidence and Revision commit are
commit hashes (at least 7 characters). `python tools/check.py` verifies every row up to the current week.

| Period | Topic | Post | Drill | First evidence | Revision commit | Tag | Status |
|---|---|---|---|---|---|---|---|
| W01-W04 | PRE-RELEASE catch-up (Foundations, Decision Tree) | [catch-up](docs/pre-release/PRE_RELEASE_CATCHUP.md) | [release baseline](exercises/release-baseline-w01-w02.pdf) | 5dd4266 | 325b9bb | release-baseline | PRE-RELEASE |
| W05 | Perceptron, Delta Rule & Neural Networks (ANN) + onboarding | [post](docs/weekly/w05-perceptron-delta.md) | [drill](exercises/w05-first-attempt.pdf) | ef80e85 | bd65b8f | w05 | DONE |
| W06 | Bayesian learning / Naive Bayes | [post](docs/weekly/w06-naive-bayes.md) | [drill](exercises/w06-first-attempt.pdf) | 6c9ac95 | c98e8b3 | w06 | DONE |
| W07 | Genetic Algorithms & Bayesian Networks (TAN), Part I closeout | [post](docs/weekly/w07-genetic-algorithm.md) | [drill](exercises/w07-first-attempt.pdf) | f40df6c | c98e8b3 | w07, part1-final | DONE |
| W08 | MIDTERM (16 Oct) | [reflection](exam/midterm-reflection.md) |  | n/a | n/a | w08-midterm | MIDTERM |
| W09 | HMM / sequence modelling | [post](docs/weekly/w09-hmm.md) | [drill](exercises/w09-first-attempt.pdf) | b6933a7 | b84e68c | w09 | DONE |
| W10 | SVM: maximum and soft margin | [post](docs/weekly/w10-svm.md) | [drill](exercises/w10-first-attempt.pdf) | 5e7a81d | b68cdf8 | w10 | DONE |
| W11 | Kernel SVM, cross-model comparison | [post](docs/weekly/w11-kernel-svm.md) | [drill](exercises/w11-first-attempt.pdf) | 059b7d5 | c54be4f | w11 | DONE |
| W12 | PCA, curse of dimensionality | [post](docs/weekly/w12-pca.md) | [drill](exercises/w12-first-attempt.pdf) | 7eec1a6 | 390792a | w12 | DONE |
| W13 | LDA, feature engineering | [post](docs/weekly/w13-lda.md) | [drill](exercises/w13-first-attempt.pdf) | d9a0c6e | f5a53fe | w13 | DONE |
| W14 | Bagging, boosting, AdaBoost | [post](docs/weekly/w14-ensembles.md) | [drill](exercises/w14-first-attempt.pdf) | c6c1907 | 662dc6e | w14 | DONE |
| W15 | Generative vs discriminative, Logistic/MaxEnt, CRF, synthesis | [post](docs/weekly/w15-generative-discriminative.md) | [drill](exercises/w15-first-attempt.pdf) | cb23712 | 702c3e2 | w15, part2-final | DONE |

Status values: PRE-RELEASE (W01-W04), ACTIVE (current week), DONE (tag pushed), MIDTERM (W08).
W08: link the compact entry and the timed rehearsal if you have them (for example `docs/weekly/w08-midterm.md`,
`exercises/w08-rehearsal.pdf`); the two-state commit rule does not apply.

Example of a completed row:

`| W05 | Perceptron, Delta Rule & ANN | [post](docs/weekly/w05-perceptron-ann.md) | [drill](exercises/w05-first-attempt.pdf) | 3f9c2ab | 8d41e07 | w05 | DONE |`
