# W11 - Kernel SVM and Cross-Model Comparison


<!-- Question: Does a nonlinear RBF kernel outperform a linear SVM on HAR, and how does gamma affect the decision boundary? Initial hypothesis: RBF should perform better because human activities are unlikely to be linearly separable. -->

## A. Concept capsule

A kernel computes the inner product between two data points in a feature space without explicitly constructing that space. K(x, x') = phi(x)^T phi(x'). The SVM dual and prediction only require inner products, so replacing x_i^T x_j with K(x_i, x_j) allows a nonlinear decision boundary in the input space. The RBF kernel corresponds to an infinite-dimensional feature space. Gamma controls how far each training point influences the boundary.

## B. One derivation or worked example

For K(x, z) = (x^T z)^2 in 2D, expanding gives x1^2*z1^2 + 2*x1*x2*z1*z2 + x2^2*z2^2. This equals phi(x)^T phi(z), where phi(x) = (x1^2, sqrt(2)*x1*x2, x2^2).

For x = (1, 2) and z = (3, 1), x^T z = 5, so K = 25. Using the feature mapping, phi(x) = (1, 2*sqrt(2), 4) and phi(z) = (9, 3*sqrt(2), 1). Their inner product is 9 + 12 + 4 = 25.

## C. Code-to-theory trace

ML-From-Scratch's [support_vector_machine.py](https://github.com/eriklindernoren/ML-From-Scratch/blob/master/mlfromscratch/supervised_learning/support_vector_machine.py) uses RBF by default (line 30). During training, lines 56-59 construct the n x n kernel matrix, which becomes P at line 62. During prediction, lines 106-108 calculate the weighted sum of alpha_i * y_i * K(x_i, x) over support vectors without explicitly computing phi.

This explains the computational cost of kernel SVMs. HAR has over 5,000 training rows, requiring approximately 28 million kernel entries.

## D. One controlled experiment

w11_kernel_comparison.py, frozen HAR split (2,060 validation frames), C=1, Macro-F1:

| Model | Train | Validation | Support vectors |
|---|---:|---:|---:|
| LinearSVC | 0.9946 | 0.9812 | - |
| RBF, gamma = 10^-4 | 0.7220 | 0.7233 | 4880 |
| RBF, gamma = scale | 0.9761 | 0.9752 | 1890 |
| RBF, gamma = 0.1 | 0.9997 | 0.9562 | 3109 |
| RBF, gamma = 1 | 1.0000 | 0.0832 | 5292 |
| Logistic regression | 0.9926 | 0.9775 | - |
| MLP (100 hidden units) | 1.0000 | 0.9769 | - |
| My perceptron (W05) | - | 0.9633 | - |

A very small gamma causes underfitting, while gamma = 1 causes severe overfitting, with perfect training performance but only 0.0832 validation performance. The linear SVM achieves the best validation score.

## E. Failure / misconception

My initial hypothesis was incorrect. RBF did not outperform the linear kernel at any tested gamma value. With 561 engineered features, HAR appears sufficiently well separated by a linear decision boundary, so the additional flexibility of RBF introduces variance without improving generalization.

## F. Written-exam capsule

The kernel trick replaces inner products in the SVM dual with a kernel function, allowing nonlinear decision boundaries without explicitly constructing the feature space. A linear kernel produces a hyperplane, while an RBF kernel produces a flexible boundary controlled by gamma. Large gamma can cause overfitting, while small gamma can cause underfitting. Kernel SVM uses convex optimization with a global optimum, but its kernel matrix grows quadratically with the number of training samples.

## G. Reflection

I can now explain gamma as a bias-variance parameter and connect it to the decision boundary and number of support vectors. I am still uncertain whether tuning C and gamma together could allow RBF to outperform the linear SVM.

## H. Inquiry trail

After drill commit 059b7d5, AI generated the comparison script as a tooling task and drafted this write-up. Results were checked against the script output and source code references against ML-From-Scratch.

Rows: AI_USE.md, W11.