# W12 - PCA and the Curse of Dimensionality

<!-- Question I am trying to answer: how many of HAR's 561 features does a classifier actually need, and does retaining most of the variance also retain most of the classification accuracy? My initial hypothesis was that the features are highly redundant, so a few dozen components would be enough. -->

## A. Concept capsule

The curse of dimensionality describes how data becomes increasingly sparse as the number of features grows. Distances between points become less informative, and covering the feature space requires exponentially more data.

PCA reduces dimensionality by centering data and projecting it onto the eigenvectors of its covariance matrix, ordered by decreasing eigenvalue. Its two equivalent objectives are maximizing projected variance and minimizing reconstruction error. Each eigenvalue represents the variance captured by a component. The explained variance ratio for the first k components is their total variance divided by the total variance across all components.

## B. One derivation or worked example

Consider the points (1,1), (2,2), and (3,3). Their mean is (2,2), giving centered points (-1,-1), (0,0), and (1,1).

The sample covariance matrix is:

Sigma = (1 / (n-1)) X_centered^T X_centered = [[1,1],[1,1]]

Its eigenvalues are 2 and 0. The first principal component is (1/sqrt(2), 1/sqrt(2)) and explains 100% of the variance because all three points lie on one line.

Projections onto different principal components are uncorrelated because the eigenvectors diagonalize the covariance matrix: V^T Sigma V = Lambda, which is diagonal.

## C. Code-to-theory trace

In `src/from_scratch/pca.py`:

- Centering: `X - mean` in `fit_pca` (line 8). Both `transform` and `inverse_transform` reuse the same mean.
- Covariance: line 10 uses the sample covariance denominator, 1/(n-1).
- Eigendecomposition: line 12 uses `np.linalg.eigh`, with lines 14-16 sorting eigenvalues in decreasing order. `eigh` fits because the covariance matrix is symmetric.
- Projection and reconstruction: lines 26 and 30 implement Z = (X - mean) V_k and X_hat = Z V_k^T + mean.

Compared with sklearn's PCA, the first 10 explained variances differ by at most 2e-14, and component directions match up to sign. Both contract tests pass.

## D. One controlled experiment

In `w12_pca_har.py`, PCA is fitted only on the frozen fit split and applied to 2,060 validation frames. LinearSVC (C=1) is trained using the first k components.

| k | Cumulative variance | Validation reconstruction MSE | Validation Macro-F1 |
|---:|---:|---:|---:|
| 2 | 0.672 | 0.0303 | 0.506 |
| 5 | 0.753 | 0.0244 | 0.820 |
| 10 | 0.808 | 0.0197 | 0.908 |
| 50 | 0.933 | 0.0077 | 0.950 |
| 100 | 0.974 | 0.0032 | 0.966 |
| 200 | 0.996 | 0.0006 | 0.980 |
| 561 (no PCA) | 1.000 | 0 | 0.981 |

90%, 95%, and 99% variance require 33, 65, and 153 components respectively. Using 200 components, about one-third of the features, achieves 0.980 Macro-F1 versus 0.981 without PCA. Results are shown in `results/figures/w12_pca_explained_variance.png`.

## E. Failure / misconception

I initially assumed that retaining most of the variance would also retain most of the classification performance. However, two components retain around 67% of the variance but achieve only 0.506 Macro-F1. Increasing from 50 to 200 components improves Macro-F1 from 0.950 to 0.980.

PCA is unsupervised, so it selects directions with the most variation without considering class labels. A low-variance component can still contain useful information for distinguishing activities.

## F. Written-exam capsule

The curse of dimensionality means that increasing the number of features makes data sparser, distances less meaningful, and more samples necessary. PCA centers data and projects it onto the top covariance eigenvectors, maximizing projected variance while minimizing reconstruction error. Eigenvalues measure variance per component, and their ratios help select k. The projected components are uncorrelated because the eigenvectors diagonalize the covariance matrix. However, PCA ignores class labels, so high variance does not guarantee good classification.

## G. Reflection

I can now connect the PCA implementation to its mathematical objectives. The experiment showed that retaining 95% variance is not necessarily a safe rule for classification. Next, I will study LDA, which uses class labels to find projection directions.

## H. Inquiry trail

The PCA implementation (`f98ec61`) was written before AI assistance but committed before the drill (`7eec1a6`) because of the deadline. AI was used to write the experiment script, run it on my implementation, and draft this post. Usage is recorded in `AI_USE.md`, under W12.