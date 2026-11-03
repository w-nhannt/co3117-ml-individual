# W10 - Support Vector Machines

## A. Concept capsule

A soft-margin SVM balances maximizing the margin against minimizing margin violations. C controls this trade-off: small C tolerates more violations for a wider margin, while large C penalizes violations more heavily. Hinge loss becomes zero for points correctly classified beyond the margin, unlike logistic loss, which continues penalizing them. In the dual formulation, alpha = 0 means a point is not a support vector, 0 < alpha < C means it lies on the margin, and alpha = C indicates a point on or inside the margin, or misclassified.

## B. One derivation or worked example

Consider two points: x = 1 with a positive label and x = -1 with a negative label.

The constraints are:

w + b >= 1

w - b >= 1

Adding them gives w >= 1. Minimizing the objective gives w = 1 and b = 0. The decision boundary is x = 0, with a geometric margin of 1 and a full width of 2. Both points are support vectors.

## C. Code-to-theory trace

The ML-From-Scratch implementation converts SVM optimization into a quadratic programming problem using cvxopt.

Source: [ML-From-Scratch Support Vector Machine](https://github.com/eriklindernoren/ML-From-Scratch/blob/master/mlfromscratch/supervised_learning/support_vector_machine.py)

| Mathematical step | Code (lines) | Explanation |
|---|---|---|
| Kernel calculation | `self.kernel(X[i], X[j])` (56-59) | Builds the kernel matrix by calculating pairwise sample similarity. |
| Optimization objective | `P`, `q` (62-63) | Constructs the quadratic objective for the Lagrange multipliers. |
| Constraints | `A`, `b`, `G`, `h` (64-76) | Enforces equality and bounds each multiplier between 0 and C. |
| Support vector selection | `idx = lagr_mult > 1e-7` (86) | Selects samples with non-zero multipliers for prediction. |

The intercept calculation (lines 95-98) uses the first support vector. This is exact only if that point lies on the margin, whereas most selected support vectors in the experiment are at the upper bound.

## D. One controlled experiment

**C-sweep: `w10_svm_c_demo.py`**

Using sklearn `SVC(kernel="linear")` on 120 overlapping toy points (seed 2452879):

| C | Support vectors | At C bound | Margin | Train accuracy |
|---|---:|---:|---:|---:|
| 0.01 | 76 | 73 | 2.48 | 0.775 |
| 0.1 | 60 | 58 | 1.57 | 0.800 |
| 1 | 56 | 53 | 1.43 | 0.783 |
| 10 | 56 | 53 | 1.43 | 0.783 |
| 100 | 56 | 53 | 1.43 | 0.783 |

Increasing C from 0.01 to 1 narrows the margin and reduces support vectors. Above 1, the solution remains unchanged.

**Scaling on HAR: `w10_svm_scaling.py`**

Using a frozen split of 2,060 validation frames and `LinearSVC(C=1)`:

- No scaling: Macro-F1 0.9812.
- StandardScaler: Macro-F1 0.9757.
- My perceptron: Macro-F1 0.9633.

HAR features are already within [-1, 1], with standard deviations between 0.04 and 0.75. Standardization may amplify low-variance features unnecessarily. The SVM outperformed my perceptron on this split, but one experiment cannot establish a general advantage.

## E. Failure / misconception

I initially thought the plateau above C = 1 meant all constraints were satisfied. However, 53 of 56 support vectors are at the C bound, and approximately 54 points still violate the margin. The dataset is not separable.

A better explanation is that as C increases, regularization becomes less influential relative to total hinge loss. The solution approaches the boundary minimizing hinge loss, so further increases in C may produce almost no change.

## F. Written-exam capsule

An SVM finds a decision boundary that maximizes the margin between classes. Support vectors are the closest points that determine this boundary. Soft margin allows violations, while C controls their penalty. Small C favors wider margins but risks underfitting; large C prioritizes reducing violations and may risk overfitting. Hinge loss ignores points correctly classified beyond the margin.

## G. Reflection

I can now interpret C as the upper bound on each Lagrange multiplier. I also learned that increasing C does not necessarily change the decision boundary. I still want to investigate whether the same plateau occurs on HAR.

## H. Inquiry trail

After drill commit `5e7a81d`, AI wrote both experiment scripts, counted support vectors at the C bound when my initial explanation failed, and drafted this post. Results were checked against the ML-From-Scratch source and reruns. Evidence: `AI_USE.md`, W10.