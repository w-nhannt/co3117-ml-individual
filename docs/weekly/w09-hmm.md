# W09 - Hidden Markov Models

> DRAFT - rewrite in your own words before this counts as submission evidence
> (Section 12.3). Grounded in real results from this week's work.

<!-- Question I am trying to answer: does explicitly modelling the sequence of HAR
activities (via an HMM's transition structure) actually improve recognition over treating
each frame independently? Initial hypothesis: yes, since consecutive frames are rarely a
random mix of activities - e.g. SITTING almost never directly follows WALKING_UPSTAIRS. -->

## A. Concept capsule

A discrete HMM is defined by an initial distribution $\pi$, a transition matrix $A$
($A_{ij} = P(s_{t+1}=j \mid s_t=i)$), and an emission matrix $B$
($B_{ik} = P(o_t=k \mid s_t=i)$). The joint factorizes as
$P(o_{1:T}, s_{1:T}) = \pi_{s_1} B_{s_1,o_1} \prod_{t=2}^{T} A_{s_{t-1},s_t} B_{s_t,o_t}$.
The Forward algorithm sums over all state paths to get the filtered distribution
$P(s_t \mid o_{1:t})$ and the total likelihood $P(o_{1:T})$; Viterbi instead maximizes over
paths to find the single most probable state sequence (decoding), using the same
dynamic-programming structure but `max` in place of `sum`.

## B. One derivation or worked example

From the drill: $\pi=(0.6,0.4)$, $A=\begin{pmatrix}0.7&0.3\\0.4&0.6\end{pmatrix}$,
$B=\begin{pmatrix}0.9&0.1\\0.2&0.8\end{pmatrix}$, observation sequence $(a,b)$.
$\alpha_1=(0.54, 0.08)$. $\alpha_2(1)=0.1[(0.54)(0.7)+(0.08)(0.4)]=0.041$,
$\alpha_2(2)=0.8[(0.54)(0.3)+(0.08)(0.6)]=0.168$. $P(a,b)=0.041+0.168=0.209$.

## C. Code-to-theory trace

- Forward recursion in log-space with the logsumexp max-trick (avoids underflow for long
  sequences): `src/from_scratch/hmm.py`, `forward`.
- Returned `alpha` is normalized per time step to the *filtered* posterior
  $P(s_t\mid o_{1:t})$, separate from the raw joint used internally for `loglik`.
- Viterbi recursion (`max` instead of `sum`) and backpointer-based path reconstruction:
  `viterbi`, the `back` array and the backward loop.
- numpy-ml's HMM implementation has not been dissected yet; its code location will be
  added here once read.

## D. One controlled experiment

Question: does Viterbi decoding (using the HMM's transition structure) actually beat an
independent per-frame classifier on real HAR sequences? Emission model: own `GaussianNB`
fit on the training split; $A$/$\pi$ estimated from training subjects' own label sequences
only (Laplace-smoothed); evaluated on 6 held-out validation subjects, 2060 frames pooled.
Script: `experiments/part2_post_midterm/w09_hmm_sequence_vs_independent.py`.

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Independent (per-frame argmax) | 0.7791 | 0.7719 |
| HMM (Viterbi decoding) | 0.7767 | 0.7696 |

Result: pooled, HMM decoding was slightly *worse* (-0.002 Macro-F1), not better as
hypothesized. Per-subject breakdown (`results/w09_hmm_vs_independent.csv`) shows HMM helped
on 3/6 subjects and hurt on 3/6 - not a uniform effect.

## E. Failure / misconception

No implementation bug - `forward`/`viterbi` passed 8/8 contract tests on the first attempt,
including an enumeration-based correctness check and a long-sequence underflow test. The
surprise was conceptual: I expected sequence-awareness to clearly help, but the gain is
inconsistent and slightly negative pooled. One likely reason: the emission matrix isn't a
true likelihood - it's the classifier's posterior rescaled by the class prior (a common
hybrid HMM/classifier approximation), so Viterbi is decoding on an approximate, not exact,
emission model, which may offset whatever smoothing the transition structure provides.

## F. Written-exam capsule

An HMM factorizes a sequence's joint probability into an initial distribution, state
transitions, and per-state emissions. Forward sums over all paths via dynamic programming to
get the filtered state distribution and total sequence likelihood; Viterbi replaces the sum
with a max to find the single most probable state path (decoding) instead. Both reuse the
same recursive structure, differing only in that aggregation operator.

## G. Reflection

Before this week I could write the Forward/Viterbi recursions on paper but hadn't connected
them to a case where sequence modelling might *not* help in practice. Still uncertain: how
much of the negative result traces to the posterior/prior emission approximation versus a
genuinely weak transition signal in this particular subject split.

## H. Inquiry trail

See `AI_USE.md`, W09, for the full disclosure record.

## Status

DRAFT - rewrite each section in your own words.
