# W15 Drill Corrections

I went back through my first attempt from commit cb23712. The only section I needed to revise was C.

## A. Generative vs discriminative

My answer was correct. A generative model learns how the features and labels are distributed together. A discriminative model learns to predict the label from the features.

## B. Joint vs conditional

My answer was correct. P(X, Y) describes how often the features and label occur together. P(Y | X) describes how likely each label is given the observed features.

## C. Why discriminative is often preferred

The question asked for two reasons, and I only gave one. My first point was that a discriminative model predicts Y directly from X, so it avoids errors that can come from making the wrong assumptions about how each class generates its features.

The reason I missed is that modelling the full feature distribution can be harder than learning the decision boundary. A discriminative model can focus its capacity on the patterns that help it tell the classes apart.

I also wrote P(X | X) where I meant P(X | Y). My example of when a generative model might work better was correct.

## D. CRF vs HMM

My answer was correct. An HMM models the observations and hidden states jointly. A CRF models the probability of a label sequence given the observed input sequence.

## Mini-derivation

For logits (2, 1, 0), I got softmax probabilities of about (0.665, 0.245, 0.090). Since the first class was correct, the loss was ln(e² + e + 1) − 2 ≈ 0.408. I subtracted 1 from the first probability to get the gradient (−0.335, 0.245, 0.090). Its entries sum to zero, as expected.