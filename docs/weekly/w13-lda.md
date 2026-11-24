# W13 - LDA and Supervised Dimensionality Reduction

> DRAFT - rewrite in your own words before this counts as submission evidence (Section 12.3).

<!-- Question I am trying to answer: if PCA needed about 200 components to keep HAR's accuracy, can a
supervised method do it with far fewer? Initial hypothesis: LDA with its maximum of 5 directions will be
close to, but below, the full 561-feature model. -->

## A. Concept capsule

PCA is unsupervised: it keeps the directions of largest total variance and ignores labels. LDA is
supervised: it looks for directions $w$ that maximize Fisher's criterion
$J(w) = \dfrac{w^\top S_B w}{w^\top S_W w}$, pushing class means apart (between-class scatter $S_B$)
while keeping each class tight (within-class scatter $S_W$). The solutions are the top eigenvectors of
$S_W^{-1}S_B$. Because $S_B$ is built from $C$ class means that sum to the overall mean, its rank is
at most $C-1$, so LDA gives at most $C-1$ useful directions: 5 for HAR's 6 activities.

## B. One derivation or worked example

From the drill, 1D: class 1 $\{1,2,3\}$, class 2 $\{5,6,7\}$. Means $\mu_1=2$, $\mu_2=6$, overall
$\mu=4$. $S_W = (1+0+1) + (1+0+1) = 4$. $S_B = 3(2-4)^2 + 3(6-4)^2 = 24$. Fisher ratio $J = 24/4 = 6$:
the class means are far apart compared with the spread inside each class.

## C. Code-to-theory trace

LDA is Depth C here, so I used sklearn's `LinearDiscriminantAnalysis`, next to my own PCA
(`src/from_scratch/pca.py`, `fit_pca` and `transform`). In `w13_pca_vs_lda.py`:

- Both reducers are fit on the fit split only, then applied to validation, so no label or scatter
  information leaks from validation subjects.
- `LinearDiscriminantAnalysis(n_components=k)` with $k \le 5$; asking for more than $C-1$ is refused,
  which is the rank limit from A.
- The same two classifiers (LinearSVC, 5-nearest-neighbours) run on every representation.

## D. One controlled experiment

`w13_pca_vs_lda.py`, frozen HAR split, 2,060 validation frames, Macro-F1:

| Reduction | Dims | LinearSVC | kNN (k=5) |
|---|---:|---:|---:|
| none | 561 | 0.9812 | 0.9114 |
| PCA | 2 | 0.5062 | 0.5754 |
| PCA | 5 | 0.8201 | 0.7473 |
| PCA | 50 | 0.9498 | 0.9026 |
| LDA | 2 | 0.6367 | 0.6833 |
| LDA | 5 | 0.9899 | 0.9907 |

With 5 dimensions LDA beats PCA by 17 points and even beats the full 561 features. In the 2D scatter
(`results/figures/w13_pca_vs_lda_2d.png`), PCA only splits static from moving activities, with LAYING
mixed into SITTING and STANDING. LDA isolates LAYING cleanly, but SITTING/STANDING and the three
walking classes still overlap in 2D; the remaining 3 directions are what separate them.

## E. Failure / misconception

My hypothesis was too pessimistic: 5 LDA directions did not just approach the full model, they beat
it, and kNN jumped from 0.91 to 0.99. In 561 dimensions, distances are dominated by directions that do
not separate activities, which hurts kNN most. LDA throws those away. A caveat: LDA used the labels of
the fit split to choose the directions, so this is one split, not proof that it always wins.

## F. Written-exam capsule

PCA finds directions of maximum total variance without labels; LDA uses labels to find directions that
maximize between-class scatter relative to within-class scatter, Fisher's ratio
$w^\top S_B w / w^\top S_W w$. LDA can produce at most $C-1$ directions because the between-class
scatter matrix has rank at most $C-1$. Reduction can hurt when it drops low-variance directions that
carry class information, or when projecting makes separable classes overlap.

## G. Reflection

I can now explain why "keep 95% of the variance" and "keep the class information" are different goals.
Still uncertain: whether LDA's advantage holds across other subject splits.

## H. Inquiry trail

After drill commit `d9a0c6e`, AI wrote the comparison script (tooling) and drafted this post. Numbers
checked against the script output. Rows: `AI_USE.md`, W13.
