# W12 - PCA and the Curse of Dimensionality

> DRAFT - rewrite in your own words before this counts as submission evidence (Section 12.3).

<!-- Question I am trying to answer: how many of HAR's 561 features does a classifier actually need,
and does keeping most of the variance mean keeping most of the accuracy? Initial hypothesis: the
features are highly redundant, so a few dozen components should be enough. -->

## A. Concept capsule

In high dimensions data becomes sparse, distances between points become similar, and the amount of data
needed to cover the space grows exponentially: the curse of dimensionality. PCA reduces dimension by
projecting centered data onto the eigenvectors of its covariance matrix $\Sigma$, sorted by eigenvalue.
Two equivalent views: the first $k$ components maximize the variance of the projected data, and they
minimize the reconstruction error $\|X - \hat X\|^2$. Each eigenvalue is the variance along its
component; the explained variance ratio of $k$ components is $\sum_{i\le k}\lambda_i / \sum_i \lambda_i$.

## B. One derivation or worked example

From the drill: points $(1,1), (2,2), (3,3)$, mean $(2,2)$, centered $(-1,-1), (0,0), (1,1)$.
$\Sigma = \frac{1}{n-1}X_c^\top X_c = \begin{pmatrix}1&1\\1&1\end{pmatrix}$, eigenvalues 2 and 0,
PC1 $=(1/\sqrt2, 1/\sqrt2)$, explaining 100% of the variance: the data is a line, so 1D loses nothing.

Projections onto different components are uncorrelated because their covariance is
$V^\top\Sigma V = \Lambda$, a diagonal matrix, since the eigenvectors diagonalize $\Sigma$.

## C. Code-to-theory trace

`src/from_scratch/pca.py`:

- Centering: `X - mean` in `fit_pca` (line 8); `transform` and `inverse_transform` reuse the same mean.
- Covariance with $\frac{1}{n-1}$: line 10.
- Eigendecomposition and ordering by decreasing variance: `np.linalg.eigh` (line 12), `argsort` reversed
  (lines 14-16). `eigh` fits because $\Sigma$ is symmetric.
- Projection $Z = (X-\mu)V_k$ and reconstruction $\hat X = ZV_k^\top + \mu$: lines 26 and 30.

Against sklearn's PCA the first 10 explained variances differ by at most $2\times10^{-14}$ and the
component directions match up to sign. Contract tests: 2/2 pass.

## D. One controlled experiment

`w12_pca_har.py`: PCA fit on the frozen fit split only, applied to 2,060 validation frames, LinearSVC
(C=1) trained on the first $k$ components.

| k | Cumulative variance | Validation reconstruction MSE | Validation Macro-F1 |
|---:|---:|---:|---:|
| 2 | 0.672 | 0.0303 | 0.506 |
| 5 | 0.753 | 0.0244 | 0.820 |
| 10 | 0.808 | 0.0197 | 0.908 |
| 50 | 0.933 | 0.0077 | 0.950 |
| 100 | 0.974 | 0.0032 | 0.966 |
| 200 | 0.996 | 0.0006 | 0.980 |
| 561 (no PCA) | 1.000 | 0 | 0.981 |

90% of the variance needs 33 components, 95% needs 65, 99% needs 153
(`results/figures/w12_pca_explained_variance.png`). 200 components, about a third of the features,
nearly match the full model.

## E. Failure / misconception

I assumed variance and usefulness go together. Two components keep 67% of the variance but give only
0.51 Macro-F1, and going from 93% to 99.6% variance (k = 50 to 200) still adds 3 points of Macro-F1.
PCA is unsupervised: it ranks directions by spread, not by how well they separate activities, so small
components can still carry class information.

## F. Written-exam capsule

The curse of dimensionality means that as features grow, data becomes sparse, distances lose meaning
and more data is needed. PCA centers the data and projects it onto the top eigenvectors of the
covariance matrix, which both maximizes the projected variance and minimizes reconstruction error. The
eigenvalues give the variance per component, so the explained variance ratio guides the choice of $k$.
The projected coordinates are uncorrelated because the eigenvectors diagonalize the covariance matrix.
Because PCA ignores labels, the highest-variance directions are not guaranteed to be the most
discriminative.

## G. Reflection

I can now connect each line of my PCA to the math, and I saw directly that "95% variance" is not a
safe rule for choosing $k$ when the goal is classification. Next: LDA, which uses the labels.

## H. Inquiry trail

The PCA implementation (`f98ec61`) was written before AI help, but committed before the drill
(`7eec1a6`) because of the deadline. AI then wrote the experiment script (tooling), ran it on my code,
and drafted this post. Rows: `AI_USE.md`, W12.
