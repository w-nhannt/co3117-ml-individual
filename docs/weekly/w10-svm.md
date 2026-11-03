# W10 - Support Vector Machines

> DRAFT - rewrite in your own words before this counts as submission evidence
> (Section 12.3). Every number comes from the committed scripts.

<!-- Question I am trying to answer: how does C trade margin width against violations, and does a
linear SVM beat my own perceptron on HAR? Initial hypothesis: a larger C keeps shrinking the margin,
and the SVM wins because it picks the widest separating boundary instead of any separating one. -->

## A. Concept capsule

The soft-margin SVM solves $\min \tfrac12\|w\|^2 + C\sum_i \xi_i$ subject to $y_i(w^\top x_i+b) \ge
1-\xi_i$ and $\xi_i \ge 0$, equivalent to regularized hinge loss. Logistic loss is never exactly zero,
so every point pulls on $w$; hinge loss is zero beyond the margin, so only support vectors shape the
boundary. In the dual, $\alpha_i=0$ means not a support vector, $0<\alpha_i<C$ means on the margin,
and $\alpha_i=C$ means inside the margin or misclassified.

## B. One derivation or worked example

From the drill: $x_1=1, y_1=+1$ and $x_2=-1, y_2=-1$. The constraints are $w+b \ge 1$ and $w-b \ge 1$.
Adding them gives $w \ge 1$, so minimizing $\tfrac12 w^2$ gives $w=1$, and then $b=0$. The boundary is
$x=0$, the geometric margin is $1/|w| = 1$, and the full width is 2. Both points are support vectors.

## C. Code-to-theory trace

ML-From-Scratch (`mlfromscratch/supervised_learning/support_vector_machine.py`) solves the dual with
cvxopt, not gradient descent on hinge loss:

- Dual objective: lines 62-63 ($P=(yy^\top)\odot K$, $q=-\mathbf{1}$); $\sum_i \alpha_i y_i = 0$: lines 64-65.
- Box constraint $0 \le \alpha_i \le C$: lines 71-76, the only place C appears.
- Support vectors: line 86 ($\alpha_i > 10^{-7}$). Prediction: lines 106-110.

The intercept (lines 95-98) uses the first support vector, which is only exact if it lies on the
margin, yet D shows most support vectors sit at $\alpha=C$.

## D. One controlled experiment

**C-sweep** (`w10_svm_c_demo.py`, sklearn linear SVC, 120 overlapping toy points, seed 2452879):

| C | Support vectors | At bound ($\alpha=C$) | Margin $1/\|w\|$ | Train acc |
|---|---|---|---|---|
| 0.01 | 76 | 73 | 2.48 | 0.775 |
| 0.1 | 60 | 58 | 1.57 | 0.800 |
| 1 | 56 | 53 | 1.43 | 0.783 |
| 10 | 56 | 53 | 1.43 | 0.783 |
| 100 | 56 | 53 | 1.43 | 0.783 |

Raising C to 1 narrows the margin and drops support vectors; above C=1 nothing moves.

**Scaling on HAR** (`w10_svm_scaling.py`, frozen split, 2060 validation frames, LinearSVC C=1):
no scaling Macro-F1 0.9812, StandardScaler 0.9757; my perceptron scored 0.9633 on the same split.
HAR features are already in $[-1,1]$ (std 0.04 to 0.75), so standardizing mostly inflates
low-variance features. One split and a 0.0055 gap prove nothing either way.

## E. Failure / misconception

My first explanation for the flat region above C=1 was that every constraint was already satisfied, so
a bigger penalty had nothing left to change. The numbers contradict this: 53 of 56 support vectors are
at $\alpha=C$ and about 54 points still violate the margin. The data is not separable. The better
explanation is that as C grows, $\tfrac12\|w\|^2$ becomes negligible next to $C\sum\xi_i$, so the
solution converges to the boundary with the smallest total hinge loss, which is fixed.

## F. Written-exam capsule

An SVM picks the separating hyperplane with the largest margin. The closest points are the support
vectors; removing any other point leaves the solution unchanged. Soft margin adds slack so some points
may violate the margin, and C sets the price of each violation. Small C gives a wide margin and risks
underfitting; large C gives a narrow margin and risks overfitting. Unlike logistic regression, hinge
loss ignores points already beyond the margin.

## G. Reflection

I can now read C off the dual as the upper bound on each $\alpha_i$. I had not expected a regime where
raising C does nothing. Still uncertain: whether the plateau appears on HAR too.

## H. Inquiry trail

After drill commit `5e7a81d`, AI wrote both experiment scripts (tooling), counted at-bound support
vectors when my first explanation failed, and drafted this post. Verified against the ML-From-Scratch
source and reruns. Rows: `AI_USE.md`, W10.
