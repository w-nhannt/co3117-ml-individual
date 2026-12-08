# W15 - Generative vs Discriminative, Softmax Regression and CRF

> DRAFT - rewrite in your own words before this counts as submission evidence (Section 12.3).

<!-- Question I am trying to answer: on HAR, does a discriminative model beat a generative one at
every training-set size, or only once there is enough data? Initial hypothesis: following Ng and Jordan,
Naive Bayes should win with very few subjects and softmax regression should win with many. -->

## A. Concept capsule

A generative model learns $P(X, Y)$, usually as $P(X\mid Y)P(Y)$, and classifies with Bayes' rule
(Naive Bayes, HMM). A discriminative model learns $P(Y\mid X)$ directly (logistic/softmax regression,
SVM, CRF). Softmax regression sets $P(y=k\mid x) = e^{z_k}/\sum_j e^{z_j}$ with $z = W^\top x + b$ and
minimizes cross-entropy; it is also the maximum-entropy model whose expected features match the data.
Its gradient is $(P - Y_{\text{onehot}})$, so the update only moves weights in proportion to how wrong
the predicted probabilities are. A linear-chain CRF is the sequence version of the same idea: it models
$P(y_{1:T}\mid x_{1:T})$ with one global normalizer $Z(x)$, so its features can look at any part of the
input, which an HMM's per-state emissions cannot.

## B. One derivation or worked example

From the drill: logits $z=(2,1,0)$, true class 1. $P = (e^2, e, 1)/(e^2+e+1) \approx (0.665, 0.245,
0.090)$. Loss $= \ln(e^2+e+1) - 2 \approx 0.408$. Gradient $\partial L/\partial z = P - (1,0,0)
\approx (-0.335, 0.245, 0.090)$, which sums to 0: raising the true class's logit takes probability
from the others.

## C. Code-to-theory trace

`src/from_scratch/logistic.py`:

- `softmax` subtracts each row's maximum before `exp`, so logits around 1000 do not overflow.
- `softmax_loss_grad` computes the loss from the shifted logits as $\ln\sum_j e^{z_j} - z_y$, never
  taking the log of a tiny probability; the gradient is `dZ = P`, then `dZ[rows, y] -= 1`, averaged, plus
  `reg * W`.
- `SoftmaxRegression.fit` runs plain gradient descent for `max_iter` steps.

Contract tests: 4/4 pass, including the numerical gradient check with and without regularization.

## D. One controlled experiment

`w15_generative_vs_discriminative.py`: own GaussianNB (generative) vs own softmax regression
(discriminative), trained on 1 to 15 whole subjects, evaluated on the same 2,060 validation frames.

| Fit subjects | Frames | GaussianNB | Softmax |
|---:|---:|---:|---:|
| 1 | 308 | 0.709 | 0.867 |
| 2 | 680 | 0.808 | 0.835 |
| 4 | 1,465 | 0.833 | 0.908 |
| 8 | 2,862 | 0.845 | 0.965 |
| 15 | 5,292 | 0.841 | 0.965 |

Naive Bayes stops improving after about 4 subjects at roughly 0.84, while softmax keeps climbing to
0.965. On the full set, sklearn's LogisticRegression reaches 0.978 and agrees with my model on 97.5% of
frames; my version uses a fixed 1,000 gradient steps instead of a converged solver.

## E. Failure / misconception

My hypothesis was half wrong. Naive Bayes did plateau early, as Ng and Jordan predict, but it never
won, not even with one subject. Its independence assumption is badly violated by HAR's 561 correlated
features, so its asymptote (0.84) is too low for the faster convergence to matter. For sequences the
same logic favours a CRF over an HMM: an HMM would need $P(x_t\mid y_t)$ over 561 correlated features,
while a CRF only needs features of $x$ that help predict $y$. I did not implement a CRF; this is a
suitability argument, not a measured result.

## F. Written-exam capsule

Generative models learn $P(X,Y)$ and classify via Bayes' rule; discriminative models learn $P(Y\mid X)$
directly. Following Vapnik, solving the classification problem directly avoids modelling $P(X)$, which
is harder and not needed, so discriminative models usually win with enough data. Generative models help
when data is scarce and their assumptions roughly hold, with missing features, or with unlabeled data.
HMM is generative, CRF is its discriminative counterpart, and both decode with Viterbi.

## G. Reflection

I can now derive the softmax gradient by hand and connect it to the code. Still uncertain: how much a
properly converged optimizer would close the 0.012 gap to sklearn.

## H. Inquiry trail

After drill commit `cb23712` and my own `logistic.py` (`428fc1a`), AI wrote the experiment script
(tooling) and drafted this post. Rows: `AI_USE.md`, W15.
