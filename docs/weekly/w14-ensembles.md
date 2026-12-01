# W14 - Bagging, Boosting and AdaBoost

## A. Concept capsule

Bagging trains multiple models independently on different bootstrap samples and combines their predictions through averaging or majority voting. It mainly reduces variance. Random Forest improves this by selecting random subsets of features at each split, making the trees less correlated. In contrast, boosting trains models sequentially, with each new model focusing more on previous mistakes. AdaBoost does this by increasing the weights of misclassified samples and assigning each learner a weight based on its error. The final prediction is a weighted vote of all learners. Boosting mainly reduces bias by combining weak learners.

## B. One derivation or worked example

Consider 5 training points with equal initial weights of 0.2, where the first stump misclassifies one point. Its weighted error is 0.2, giving a learner weight of 0.5 ln(4), approximately 0.693. The update multiplies the misclassified point's weight by 2 and each correctly classified point's weight by 0.5. Their unnormalized weights become 0.4 and 0.1 respectively, with a total of 0.8. After normalization, the misclassified point has weight 0.5, while each correct point has weight 0.125. This gives the next learner more incentive to focus on the previous mistake.

## C. Code-to-theory trace

I used sklearn to compare ensemble methods in w14_ensembles.py. BaggingClassifier used 100 decision trees trained on bootstrap samples, while RandomForestClassifier added random feature selection at each split. AdaBoostClassifier used 200 estimators and trained them sequentially. I also used staged_predict to track validation performance as more learners were added. Since HAR has 6 classes, sklearn used the multiclass SAMME algorithm, where a learner must perform better than random guessing, meaning its error must be below 5/6.

## D. One controlled experiment

I compared the models on the frozen HAR split with 2,060 validation frames, using Macro-F1.

| Model | Train | Validation |
|---|---:|---:|
| Single full-depth tree | 1.000 | 0.837 |
| Single stump (depth 1) | 0.231 | 0.224 |
| Bagging, 100 trees | 1.000 | 0.880 |
| Random Forest, 100 trees | 1.000 | 0.951 |
| AdaBoost, 200 stumps | 0.323 | 0.285 |
| AdaBoost, 200 depth-3 trees | 1.000 | 0.951 |

With depth-3 trees, AdaBoost's validation Macro-F1 improved from 0.688 with 1 estimator to 0.839 with 10, 0.938 with 50, 0.950 with 100, and 0.951 with 200. The learning curve is saved in results/figures/w14_adaboost_estimators.png.

## E. Failure / misconception

My initial hypothesis was wrong because AdaBoost with stumps performed poorly, reaching only 0.285 Macro-F1. A stump makes only one split, which is too simple for distinguishing six activities, even after repeated reweighting. Using depth-3 trees improved its performance to 0.951. I also found that bagging alone improved the single tree from 0.837 to 0.880, while Random Forest reached 0.951. This suggests that reducing correlations between trees through random feature selection made a bigger difference than averaging alone in this experiment.

## F. Written-exam capsule

AdaBoost stands for Adaptive Boosting. It trains weak learners sequentially, increasing the weights of misclassified samples so later learners focus on previous mistakes. Each learner receives a vote weight based on its error, with more accurate learners receiving greater influence. The final prediction uses a weighted majority vote. Bagging instead trains models independently on bootstrap samples and combines their predictions. Bagging mainly reduces variance, while boosting mainly reduces bias.

## G. Reflection

I can now explain how AdaBoost updates sample weights and why misclassified samples receive more attention in the next round. One question I still have is whether AdaBoost would start overfitting after around 100 estimators if the training labels contained more noise.

## H. Inquiry trail

After drill commit c6c1907, AI helped create the ensemble script and draft this post. I checked the reported results against the script output. AI use is documented in AI_USE.md under W14.