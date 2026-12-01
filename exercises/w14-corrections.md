# W14 Drill Corrections

Self-check of my first attempt, committed as c6c1907. The original submission remains unchanged.

## A. What AdaBoost means

My answer was correct. AdaBoost stands for Adaptive Boosting and combines weak learners sequentially, giving more attention to samples that previous learners misclassified.

## B. Boosting vs bagging training

My answer was correct. Bagging trains models independently on bootstrap samples, while boosting trains them sequentially. Bagging mainly reduces variance, whereas boosting mainly reduces bias.

## C. Sample-weight update

My answer was correct. Misclassified samples receive higher weights, while correctly classified samples receive lower weights. The normalization step ensures that all sample weights sum to 1.

## D. Final prediction

My answer was correct. AdaBoost combines base learners through a weighted vote based on their accuracy, while bagging generally uses majority voting or averaging.

## Mini-derivation

My calculations were correct and independently verified. The weighted error is 0.2, giving alpha = 0.5 ln(4) ≈ 0.693. Before normalization, the misclassified point has weight 0.4 and each correctly classified point has weight 0.1, giving a total of 0.8. After normalization, their weights become 0.5 and 0.125 respectively. The misclassified point therefore holds half of the total weight.

## One addition from the experiment

I initially described decision stumps as the usual AdaBoost weak learners, which is common in binary classification. However, my HAR experiment showed that stumps were too weak for this six-class task, achieving only 0.285 Macro-F1, while depth-3 trees reached 0.951. This helped me understand that a weak learner must still be capable of learning useful patterns for the given task. The script is w14_ensembles.py and the results are in results/w14_ensembles.csv.