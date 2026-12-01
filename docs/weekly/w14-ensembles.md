# W14 - Bagging, Boosting and AdaBoost

> DRAFT - rewrite in your own words before this counts as submission evidence (Section 12.3).

<!-- Question I am trying to answer: does combining many trees fix the overfitting of a single decision
tree on HAR, and do bagging and boosting fix it in the same way? Initial hypothesis: both help, and
AdaBoost with stumps, the textbook setup, will be the strongest. -->

## A. Concept capsule

Bagging trains each base model independently on a bootstrap sample and averages or majority-votes
their predictions; averaging many high-variance models mainly reduces variance. Random forest adds a
random subset of features at each split, which makes the trees less correlated. Boosting trains models
sequentially: AdaBoost (adaptive boosting) gives each model a weight
$\alpha_t = \tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}$, raises the weights of the samples it got
wrong, $w_i \leftarrow w_i\,e^{-\alpha_t y_i h_t(x_i)}$, renormalizes, and predicts with the weighted
vote $\mathrm{sign}\big(\sum_t \alpha_t h_t(x)\big)$. It mainly reduces bias by combining weak learners.

## B. One derivation or worked example

From the drill: 5 points, weights $1/5$, the first stump misses one. $\varepsilon_1 = 0.2$,
$\alpha_1 = \tfrac12\ln 4 \approx 0.693$, so $e^{\alpha_1}=2$ and $e^{-\alpha_1}=0.5$. Unnormalized:
missed point $0.4$, each correct point $0.1$, total $0.8$. After normalizing: missed point $0.5$,
correct points $0.125$ each. The missed point now carries half the weight, so the next stump cannot
ignore it.

## C. Code-to-theory trace

Ensembles are Depth B+C here, run with sklearn in `w14_ensembles.py`:

- `BaggingClassifier(DecisionTreeClassifier(), n_estimators=100)`: bootstrap samples, equal-weight vote.
- `RandomForestClassifier(n_estimators=100)`: bagging plus random feature subsets per split.
- `AdaBoostClassifier(..., n_estimators=200)`: sequential reweighting; `staged_predict` returns the
  weighted vote after each added model, which gives the learning curve in D.

For 6 classes sklearn uses the multiclass version (SAMME), where a base learner only has to beat
random guessing among 6 classes, error below 5/6, instead of error below 1/2.

## D. One controlled experiment

`w14_ensembles.py`, frozen HAR split, 2,060 validation frames, Macro-F1:

| Model | Train | Validation |
|---|---:|---:|
| Single full-depth tree | 1.000 | 0.837 |
| Single stump (depth 1) | 0.231 | 0.224 |
| Bagging, 100 trees | 1.000 | 0.880 |
| Random forest, 100 trees | 1.000 | 0.951 |
| AdaBoost, 200 stumps | 0.323 | 0.285 |
| AdaBoost, 200 depth-3 trees | 1.000 | 0.951 |

AdaBoost with depth-3 trees, by number of estimators (validation): 1 → 0.688, 10 → 0.839, 50 → 0.938,
100 → 0.950, 200 → 0.951 (`results/figures/w14_adaboost_estimators.png`).

## E. Failure / misconception

My hypothesis failed on its main point: AdaBoost with stumps reached only 0.285, the worst ensemble.
A stump makes one split, so it can only separate the 6 activities into two groups; even 200 reweighted
stumps stay near the level of a single stump. With depth-3 trees as base learners AdaBoost reached
0.951. "Weak learner" means weak relative to the task, and for 6 classes a stump is too weak.
Separately, plain bagging only went from 0.837 to 0.880; random forest's feature randomness added
another 7 points, so decorrelating the trees mattered more than averaging alone.

## F. Written-exam capsule

AdaBoost stands for adaptive boosting. It trains weak learners one after another, increasing the
weights of misclassified samples so the next learner focuses on them, and gives each learner a vote
weight $\alpha_t = \tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}$ that grows as its error falls. The
final prediction is the sign of the weighted sum of votes. Bagging trains models independently on
bootstrap samples and combines them with an equal-weight vote. Bagging mainly reduces variance,
boosting mainly reduces bias.

## G. Reflection

I can now trace one AdaBoost round by hand and explain why the misclassified points end up with half
the weight. Still uncertain: whether AdaBoost's plateau after about 100 estimators would turn into
overfitting with noisier labels.

## H. Inquiry trail

After drill commit `c6c1907`, AI wrote the ensemble script (tooling) and drafted this post. Numbers
checked against the script output. Rows: `AI_USE.md`, W14.
