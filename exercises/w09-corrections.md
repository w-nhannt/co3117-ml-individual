# W09 drill corrections

Self-check of `exercises/w09-first-attempt.pdf` (4 questions: HMM components/factorization,
Forward recursion, Viterbi vs Forward, filtering/decoding vs i.i.d., plus a numerical
Forward derivation) after the first-attempt commit.

## What was checked

- **A (components/factorization):** correctly lists $s_t$, $o_t$, $\pi$, $A$, $B$ and
  states the joint factorization; $\pi_i = P(s_1{=}i)$, $A_{ij} = P(s_{t+1}{=}j\mid s_t{=}i)$,
  $B_{ik} = P(o_t{=}k\mid s_t{=}i)$ all correctly defined.
- **B (Forward recursion):** $\alpha_1(j) = \pi_j B_{j,o_1}$,
  $\alpha_{t+1}(j) = B_{j,o_{t+1}} \sum_i \alpha_t(i) A_{ij}$, total likelihood
  $P(o_{1:T}) = \sum_j \alpha_T(j)$ - all correct.
- **C (Viterbi vs Forward):** correctly identifies Forward sums over paths (total
  likelihood), Viterbi maximizes (single most probable path); correctly explains Forward
  can't directly give the best path because it aggregates across paths instead of tracking
  the best one.
- **D (filtering/decoding vs i.i.d.):** correctly distinguishes filtering (Forward,
  $P(s_t\mid o_{1:t})$) from decoding (Viterbi, most probable state sequence); correctly
  identifies that dropping $A$ reduces the model to an independent per-frame classifier,
  with a concrete HAR example (sensor-noise misclassification corrected by temporal
  consistency).
- **Numerical (Forward by hand):** $\pi=(0.6,0.4)$, $A=\begin{pmatrix}0.7&0.3\\0.4&0.6\end{pmatrix}$,
  $B=\begin{pmatrix}0.9&0.1\\0.2&0.8\end{pmatrix}$, obs $(a,b)$. Recomputed independently:
  $\alpha_1=(0.54,0.08)$, $\alpha_2=(0.041,0.168)$, $P(a,b)=0.209$ - matches.

## Result

All four questions and the numerical derivation correct - no conceptual or computational
errors found.

## Verification source

CO3117 course material on HMMs (Forward/Viterbi); recomputed the Forward derivation
independently rather than just checking the arithmetic as written; also verified against
8/8 passing contract tests (`tests/contract/test_hmm.py`) on the from-scratch implementation
built from the same recursions.
