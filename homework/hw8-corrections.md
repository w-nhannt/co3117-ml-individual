# HW8 Corrections

I reviewed my submission from commit 0d7c2fb after tagging it hw8. Activities 3 and 4 and the numbers in Activity 5 needed no changes.

## 1D. Unfinished answer

I left my last sentence unfinished. Variance tells us how spread out the examples are after projection. PCA picks the direction with the largest variance because that direction preserves the most spread. It also gives the smallest average squared reconstruction error, as I showed in 2D. How useful that direction is depends on what causes the spread. Noise or differences in feature scale can produce large variance too.

## 2B and 2D. Missing Σ

I left out the covariance matrix Σ in the objective term of the Lagrangian. The corrected expression is

L(u₁, λ₁) = u₁ᵀΣu₁ − λ₁(u₁ᵀu₁ − 1).

I already used the correct expression when taking the gradient in 2C, so the result Σu₁ = λ₁u₁ was correct. In 2D, the average squared reconstruction error should be tr(Σ) − u₁ᵀΣu₁.

## 5B. Sum of the eigenvalues

I originally thought the eigenvalues should sum to about 561. That would make sense if each of the 561 features had unit variance. The HAR features were min-max scaled to [−1, 1], so their variances can still differ. With an average variance of about 0.10 per feature, a total of 56.732 makes sense. This connects to my answer in 3D. Features with larger variance contribute more to the total variance that PCA tries to preserve.
