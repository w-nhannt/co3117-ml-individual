# W13 - LDA and Supervised Dimensionality Reduction

## A. Concept capsule

PCA is an unsupervised method that keeps directions with the highest total variance, without considering class labels. In contrast, LDA is supervised and uses class labels to find directions that separate classes as much as possible while keeping samples within each class close together. It does this by maximizing Fisher's criterion, which is the ratio of between-class scatter to within-class scatter. LDA has at most C - 1 useful directions because the between-class scatter matrix has a maximum rank of C - 1. For HAR, which has 6 activities, this means a maximum of 5 directions.

## B. One derivation or worked example

Consider two classes in 1D: Class 1 contains {1, 2, 3} and Class 2 contains {5, 6, 7}. Their means are 2 and 6, while the overall mean is 4. The within-class scatter is 4, calculated from the squared distances of each sample from its class mean. The between-class scatter is 24, based on the distances between the class means and the overall mean. Therefore, the Fisher ratio is 24 / 4 = 6, showing that the classes are well separated relative to their within-class variation.

## C. Code-to-theory trace

I used sklearn's LinearDiscriminantAnalysis alongside my own PCA implementation in src/from_scratch/pca.py, using fit_pca and transform. In w13_pca_vs_lda.py, both reducers were fitted only on the training split and then applied to the validation split to avoid data leakage. LDA was limited to 5 components, consistent with the maximum of C - 1 directions for 6 classes. I also used the same two classifiers, LinearSVC and 5-nearest-neighbours, across all representations to make the comparison consistent.

## D. One controlled experiment

I compared PCA and LDA using the frozen HAR split with 2,060 validation frames and Macro-F1 as the evaluation metric.

| Reduction | Dimensions | LinearSVC | kNN (k=5) |
|---|---:|---:|---:|
| None | 561 | 0.9812 | 0.9114 |
| PCA | 2 | 0.5062 | 0.5754 |
| PCA | 5 | 0.8201 | 0.7473 |
| PCA | 50 | 0.9498 | 0.9026 |
| LDA | 2 | 0.6367 | 0.6833 |
| LDA | 5 | 0.9899 | 0.9907 |

With only 5 dimensions, LDA achieved better results than both PCA and the full 561-feature representation. It outperformed PCA by around 17 percentage points and also improved kNN from 0.91 to 0.99. The 2D scatter plot in results/figures/w13_pca_vs_lda_2d.png shows that PCA mainly separates static and moving activities, while LAYING remains mixed with SITTING and STANDING. LDA separates LAYING more clearly, although SITTING still overlaps with STANDING, and the three walking activities overlap with each other.

## E. Failure / misconception

My initial hypothesis was too pessimistic because I expected LDA to approach, but not outperform, the full model. However, the results showed that 5 LDA dimensions achieved better Macro-F1 than all 561 original features. One possible explanation is that many dimensions in the original feature space contain information that does not help distinguish activities, which can negatively affect distance-based classifiers such as kNN. LDA focuses on class separation and removes less useful directions. However, this result comes from one train-validation split, so it does not prove that LDA will always outperform the full model.

## F. Written-exam capsule

PCA is unsupervised and maximizes total variance without using class labels, while LDA is supervised and maximizes between-class scatter relative to within-class scatter using Fisher's criterion. LDA can produce at most C - 1 discriminant directions because the between-class scatter matrix has rank at most C - 1. Dimensionality reduction can hurt classification if it removes low-variance features that contain useful class information or causes previously separable classes to overlap after projection.

## G. Reflection

I now understand that preserving 95% of the total variance is not necessarily the same as preserving the information needed for classification. PCA focuses on overall variation, while LDA focuses on class separation. One question I still have is whether LDA's advantage would remain consistent across different subject splits.

## H. Inquiry trail

After the drill commit d9a0c6e, AI helped create the comparison script and draft this post. I checked the reported numbers against the script output. The AI use is documented in AI_USE.md under W13.