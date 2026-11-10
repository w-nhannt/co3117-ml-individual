# W11 - Kernel SVM and Cross-Model Comparison

> DRAFT - rewrite in your own words before this counts as submission evidence (Section 12.3).

<!-- Question I am trying to answer: does a nonlinear (RBF) kernel beat a linear SVM on HAR, and how
does gamma control the boundary? Initial hypothesis: RBF wins, since human activities are unlikely to be
linearly separable. -->

## A. Concept capsule

A kernel computes an inner product in a feature space without building that space:
$K(x,x') = \phi(x)^\top\phi(x')$. The SVM dual and its prediction only use inner products between
points, so replacing $x_i^\top x_j$ with $K(x_i,x_j)$ gives a nonlinear boundary in input space at
the cost of a linear one in feature space. The RBF kernel $K(x,x') = \exp(-\gamma\|x-x'\|^2)$
corresponds to an infinite-dimensional $\phi$, so the trick is the only way to use it. $\gamma$ sets
how far each training point's influence reaches.

## B. One derivation or worked example

For $K(x,z) = (x^\top z)^2$ in 2D:
$(x_1z_1 + x_2z_2)^2 = x_1^2z_1^2 + 2x_1x_2z_1z_2 + x_2^2z_2^2 = \phi(x)^\top\phi(z)$ with
$\phi(x) = (x_1^2, \sqrt2 x_1x_2, x_2^2)$. Check with $x=(1,2)$, $z=(3,1)$: $x^\top z = 5$, so
$K = 25$; $\phi(x)=(1, 2\sqrt2, 4)$, $\phi(z)=(9, 3\sqrt2, 1)$, inner product $9+12+4 = 25$.

## C. Code-to-theory trace

ML-From-Scratch's [`support_vector_machine.py`](https://github.com/eriklindernoren/ML-From-Scratch/blob/master/mlfromscratch/supervised_learning/support_vector_machine.py)
uses RBF by default (line 30). The kernel enters in two places only:

- Training: lines 56-59 fill the $n \times n$ kernel matrix, which becomes $P$ (line 62).
- Prediction: lines 106-108 sum $\alpha_i y_i K(x_i, x)$ over support vectors, never computing $\phi$.

The $n \times n$ matrix explains why kernel SVMs scale badly: HAR's 5,000+ fit rows already mean
about 28 million kernel entries.

## D. One controlled experiment

`w11_kernel_comparison.py`, frozen HAR split (2,060 validation frames), C=1, Macro-F1:

| Model | Train | Validation | Support vectors |
|---|---:|---:|---:|
| LinearSVC | 0.9946 | 0.9812 | - |
| RBF, $\gamma=10^{-4}$ | 0.7220 | 0.7233 | 4880 |
| RBF, $\gamma$=scale | 0.9761 | 0.9752 | 1890 |
| RBF, $\gamma=0.1$ | 0.9997 | 0.9562 | 3109 |
| RBF, $\gamma=1$ | 1.0000 | 0.0832 | 5292 |
| Logistic regression | 0.9926 | 0.9775 | - |
| MLP (100 hidden) | 1.0000 | 0.9769 | - |
| My perceptron (W05) | - | 0.9633 | - |

$\gamma$ moves the RBF SVM through the whole bias-variance range: tiny $\gamma$ underfits (both scores
about 0.72), $\gamma=1$ memorizes the training set (train 1.0, validation 0.08) with almost every
point a support vector. The linear SVM is the best model here.

## E. Failure / misconception

My hypothesis was wrong: RBF did not beat the linear kernel at any $\gamma$ tried. With 561
engineered features, the HAR classes appear close to linearly separable already, so the extra
flexibility of RBF only adds variance. "Nonlinear problem" in input terms does not mean the given
feature representation needs a nonlinear boundary.

## F. Written-exam capsule

The kernel trick replaces every inner product in the SVM dual with a kernel $K(x,x')$, which equals an
inner product in some feature space, so the SVM learns a nonlinear boundary without computing that
space. A linear kernel gives a hyperplane; an RBF kernel gives a flexible boundary whose smoothness is
set by $\gamma$. Large $\gamma$ overfits, small $\gamma$ underfits. Compared with an MLP, a kernel SVM
solves a convex problem with a global optimum, but its kernel matrix grows with the square of the
training set size.

## G. Reflection

I can now explain $\gamma$ as a bias-variance knob and connect it to the number of support vectors.
Still uncertain: whether tuning C together with $\gamma$ would let RBF catch up with the linear SVM.

## H. Inquiry trail

After drill commit `059b7d5`, AI wrote the comparison script (tooling) and drafted this post. Numbers
were checked against the script output; line references against the ML-From-Scratch source. Rows:
`AI_USE.md`, W11.
