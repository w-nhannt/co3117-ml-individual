# W15 - Generative vs Discriminative, Softmax Regression and CRF

## A. Concept capsule

A generative classifier learns P(X, Y), usually through P(X | Y) and P(Y), then uses Bayes’ rule to predict a class. Softmax regression learns P(Y | X) directly. An SVM is also discriminative because it learns a decision boundary, although it does not usually estimate probabilities.

Softmax regression turns linear scores into probabilities and minimizes cross-entropy. It also has a maximum-entropy interpretation. At the unregularized optimum, the model’s expected feature values match those observed in the training data. A linear-chain CRF applies the same conditional modelling idea to sequences. It uses one normalizer across all possible label sequences, and its features can use context from anywhere in the observed input.

## B. One derivation or worked example

In the drill, the logits were (2, 1, 0), and the first class was correct. Softmax gave probabilities of about (0.665, 0.245, 0.090), so the loss was −ln(0.665), or about 0.408.

I got the gradient by subtracting 1 from the first probability. The result was (−0.335, 0.245, 0.090), which sums to zero. A gradient descent step raises the first logit and lowers the other two.

## C. Code-to-theory trace

In src/from_scratch/logistic.py, softmax subtracts the largest logit in each row before taking exponentials. This keeps the calculation stable even when logits are around 1,000. The loss uses log-sum-exp on the shifted logits, avoiding the log of a probability that may have rounded to zero.

The code computes the same gradient as in the drill, averages it across examples, and adds reg × W to the weight gradient. Training runs gradient descent for a fixed number of steps. All four contract tests passed, including numerical gradient checks with and without regularization.

## D. One controlled experiment

I compared my Gaussian Naive Bayes and softmax implementations in w15_generative_vs_discriminative.py. I trained both on whole HAR subjects and evaluated every run on the same 2,060 validation frames. The scores below are Macro-F1.

| Training subjects | Training frames | Gaussian NB | Softmax |
|---:|---:|---:|---:|
| 1 | 308 | 0.709 | 0.867 |
| 2 | 680 | 0.808 | 0.835 |
| 4 | 1,465 | 0.833 | 0.908 |
| 8 | 2,862 | 0.845 | 0.965 |
| 15 | 5,292 | 0.841 | 0.965 |

On the full training set, scikit-learn’s logistic regression reached 0.978 Macro-F1 and agreed with my implementation on 97.5% of validation frames.

## E. Failure / misconception

Based on Ng and Jordan’s comparison, I expected Naive Bayes to win with very few subjects and softmax to pull ahead once it had more data. Naive Bayes levelled off near 0.84, as I expected, but softmax scored higher at every size I tested. One possible reason is that many of HAR’s 561 features are correlated, so Naive Bayes may count similar evidence more than once.

For sequence labelling, a CRF could use those features directly to predict activities, while an HMM would need an emission model for the observations. I did not implement a CRF, so this was an argument about model choice.

## F. Written-exam capsule

Generative classifiers model how the features and labels are produced. Discriminative classifiers focus on predicting the label from the features, avoiding the need to model the input distribution. Generative models can help when data is scarce and their assumptions fit, or when the task involves missing features or unlabelled examples. An HMM is generative, a linear-chain CRF is discriminative, and both can use Viterbi to decode a label sequence.

## G. Reflection

I can now derive the softmax gradient by hand and explain how it maps to the code. My implementation ran for 1,000 steps. I’m still curious how much of the roughly 1.2 percentage point Macro-F1 gap to scikit-learn would close if I trained to convergence.

## H. Inquiry trail

I completed the drill in cb23712 and wrote the softmax implementation in 428fc1a. I used AI to write the experiment script and revise this post. I recorded that use in the W15 entry of AI_USE.md.