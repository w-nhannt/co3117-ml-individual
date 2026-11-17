# W12 Drill Corrections

Self-check of my first attempt, committed as `7eec1a6`. The original submission remains unchanged.

## A. Curse of dimensionality - correct

## B. Two goals of PCA - correct

## C. Meaning of variance - correct

## D. Decorrelation - reasoning incomplete

I originally explained that the projections are uncorrelated because the eigenvectors are orthogonal. However, orthogonality alone does not guarantee that projections are uncorrelated. The key is the covariance matrix of the projected data:

Cov(Z) = V^T Sigma V = Lambda

Since the columns of V are eigenvectors of Sigma, this transformation produces a diagonal matrix. Its off-diagonal entries are zero, meaning that different principal components are uncorrelated.

My explanation about why the data needs to be centered was correct.

## Mini-derivation - correct

The mean is (2, 2), and the centered data points are (-1,-1), (0,0), and (1,1).

The covariance matrix is [[1,1],[1,1]], with eigenvalues 2 and 0. The first principal component is (1/sqrt(2), 1/sqrt(2)) and explains 100% of the variance. Therefore, the original 2D data can be reduced to 1D without losing any variance.