# HW10 Corrections

I reviewed my submission from commit 35a58ff after tagging it hw10. My answers for Activities 1, 2, and 4 were correct.

## 3C. Summation index

I used j for the outer sum in the expanded loss. That sum goes over the N training examples, so the index should be i. The two inner sums use j to go over the K classes.

L(W) = sum over i from 1 to N of [−sum over j from 1 to K of y_ij(w_jᵀx_i) + log(sum over j from 1 to K of exp(w_jᵀx_i))].

My gradient in 3D was already correct. For class k, it’s the sum over all training examples of (p_k(x_i) − y_ik) times x_i.

## 5B. Why the winning family won

My first answer compared LDA and PCA, but I left out why LDA fit the shape of the HAR data. The classes seem close to linearly separable. Using all 561 features, LinearSVC scored 0.981 Macro-F1 and logistic regression scored 0.978. The RBF SVM scored 0.975, and it overfit badly at gamma = 1, dropping to 0.083.

Most of the information needed to distinguish the classes seems to fit into a few directions. With six classes, LDA can find up to five directions that separate the class means while keeping points from the same class close together. Using those five directions, kNN scored 0.991 and LinearSVC scored 0.990. PCA chooses directions based on overall variance without using the class labels, and it took about 200 components to reach 0.980.

The other models also help explain the result. Many HAR features are correlated, so Naive Bayes can count similar evidence more than once. Its score stayed around 0.84. A decision tree splits on one feature at a time, so it needs several splits to approximate a diagonal boundary. A single tree reached 0.858 at depth 8. Combining trees improved the score to 0.951, which was still below the linear models.

LDA worked well because five directions were enough to capture most of the class separation, and a simple classifier could use those directions to make accurate predictions.
