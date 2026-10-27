# W09: Hidden Markov Models

## A. Concept

A Hidden Markov Model (HMM) models sequential data using an initial distribution, a transition matrix, and an emission matrix. The transition matrix represents the probability of moving between hidden states, while the emission matrix represents the probability of observing an output given a state.

The Forward algorithm sums over all possible state sequences to calculate the observation sequence likelihood and filtered state distributions. The Viterbi algorithm finds the most probable hidden state sequence using dynamic programming, replacing summation with maximization.

## B. Worked example

Given the initial distribution π = (0.6, 0.4), transition matrix A = [[0.7, 0.3], [0.4, 0.6]], emission matrix B = [[0.9, 0.1], [0.2, 0.8]], and observation sequence (a, b), the initial Forward values are α₁ = (0.54, 0.08).

The next values are α₂(1) = 0.1 x [(0.54 x 0.7) + (0.08 x 0.4)] = 0.041 and α₂(2) = 0.8 x [(0.54 x 0.3) + (0.08 x 0.6)] = 0.168. Therefore, the observation sequence likelihood is P(a, b) = 0.041 + 0.168 = 0.209.

## C. Code and theory

In src/from_scratch/hmm.py, forward() computes the observation sequence log-likelihood and normalized filtered state distributions. viterbi() finds the most probable hidden state sequence using backpointers.

I compared my implementation with numpy-ml's MultinomialHMM. Both use dynamic programming and implement Forward and Viterbi in log-space. However, my implementation passes the model parameters directly to standalone functions and uses vectorized NumPy operations, while numpy-ml stores the parameters as object attributes and uses nested loops with a custom logsumexp function.

My implementation preserves zero probabilities as negative infinity in log-space, while numpy-ml adds a small epsilon before taking logarithms. As a result, impossible transitions and emissions remain impossible in my implementation but receive very small probabilities in numpy-ml.

Numpy-ml also implements fit() using the Baum-Welch algorithm to estimate model parameters. My implementation focuses on inference with given parameters and does not include parameter learning.

## D. Experiment

I tested whether Viterbi decoding improves HAR activity recognition compared with an independent per-frame classifier. I trained GaussianNB on the training split, estimated the transition matrix and initial distribution from training subjects' label sequences using Laplace smoothing, and evaluated both methods on six held-out validation subjects, with 2060 frames in total.

Script: experiments/part2_post_midterm/w09_hmm_sequence_vs_independent.py

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Independent per-frame argmax | 0.7791 | 0.7719 |
| HMM with Viterbi decoding | 0.7767 | 0.7696 |

HMM decoding performed slightly worse, with Macro-F1 decreasing by 0.0023. The per-subject results in results/w09_hmm_vs_independent.csv show that HMM improved performance on three subjects and reduced it on the other three. This suggests that sequence modelling did not consistently improve recognition in this experiment.

## E. Mistakes and misconceptions

The implementation passed all eight contract tests on the first attempt, including a correctness check against enumeration and a long-sequence underflow test. The main surprise was that sequence modelling did not improve the overall result as expected.

One possible explanation is that the emission values are derived from classifier posteriors adjusted by class priors rather than from a true likelihood model. This approximation may reduce the benefit of the transition structure. The result could also indicate that the learned transitions provide only a weak signal for this particular validation split.

## F. Written exam summary

An HMM models sequential data using an initial distribution, state transitions, and emission probabilities. The Forward algorithm sums over all possible state paths to calculate the sequence likelihood and filtered state distributions. The Viterbi algorithm uses maximization instead of summation to find the most probable hidden state sequence. Both use dynamic programming to avoid enumerating every possible path.

## G. Reflection

I learned that modelling dependencies between consecutive observations does not necessarily improve prediction. Although activities in HAR data have temporal structure, the benefit depends on how accurately the emission and transition probabilities represent the data. I still need to investigate whether the negative result comes mainly from the approximate emission model or from weak transition information in this subject split.

## H. AI inquiry

See AI_USE.md under W09 for the full disclosure record.

## Status

DONE