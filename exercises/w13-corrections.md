# W13 Drill Corrections

Self-check of my first attempt, committed as d9a0c6e. The original submission remains unchanged.

## A. PCA vs LDA objective

My answer was incomplete because I did not include LDA's Fisher criterion. The correct objective is J(w) = (wᵀ S_B w) / (wᵀ S_W w). This means LDA maximizes between-class scatter relative to within-class scatter, separating class means while keeping samples within each class close together. My explanation of PCA was correct.

## B. Supervised vs unsupervised

My answer was correct. PCA does not use class labels, while LDA uses them to find discriminative directions.

## C. Maximum LDA dimension

My answer was correct. LDA can produce at most C - 1 directions because the between-class scatter matrix has rank at most C - 1. For HAR with 6 activities, the maximum is 5 directions.

## D. When reduction can hurt

My answer was correct. Dimensionality reduction can remove low-variance features that contain useful class information or cause previously separable classes to overlap after projection.

## Mini-derivation

My calculations were correct. The class means are μ₁ = 2 and μ₂ = 6, and the overall mean is μ = 4. The within-class scatter is S_W = 4, while the between-class scatter is S_B = 24. Therefore, the Fisher ratio is J = 24 / 4 = 6.