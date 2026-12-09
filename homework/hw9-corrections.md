# HW9 Corrections

I reviewed my submission from commit c022bc5 after tagging it hw9. Activities 1 through 4 needed no changes.

## Activity 5. Missing experiment

In 5A, I only described the plot I planned to make. In 5B, I left the overfitting check, the fold comparison, and the feature importance analysis unfinished. After tagging, I ran both ensembles with the same base tree depth using experiments/part2_post_midterm/hw9_rf_vs_adaboost.py and wrote up the results in MODEL_LOG.md.

## 5A. Learning trajectories

I used a maximum tree depth of 3 for both models and kept the same train/validation split throughout. For 10, 50, 100, and 200 trees, random forest's training Macro-F1 was 0.864, 0.897, 0.909, and 0.903, respectively. Its validation scores were 0.834, 0.897, 0.906, and 0.906. AdaBoost's training scores were 0.912, 0.996, 1.000, and 1.000, and its validation scores were 0.839, 0.936, 0.958, and 0.961.

The plot is in results/figures/hw9_rf_vs_adaboost.png.

## 5B. Analysis

AdaBoost reached a training score of 1.000 at 100 trees, and its validation score still improved slightly from 0.958 to 0.961 at 200 trees. That fits the margin explanation. Once the training examples are classified correctly, boosting can still improve how confidently it classifies them. Random forest leveled off around 0.906 on validation, with training scores close to that value. That suggests the shallow trees were limiting what the model could learn.

I expected random forest to be more consistent across folds. In five-fold GroupKFold on the training subjects with 100 trees, random forest scored 0.859 ± 0.044 and AdaBoost scored 0.900 ± 0.020. AdaBoost had both the higher mean and the smaller spread.

The top feature in each model was either tGravityAcc-min()-X or tGravityAcc-max()-X. AdaBoost gave its top feature an importance of 0.091 and also ranked frequency and jerk features highly. Random forest spread its importance across more of the correlated gravity features.
