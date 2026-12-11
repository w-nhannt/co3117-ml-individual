# MODEL_LOG.md - per-model record

One section per model family. Fill in as each week's work is committed.

## Template

```
## <Model name> (Syllabus Ch. <n>, Depth <A/B/C>)

- **Objective / factorization / decision rule:**
- **Assumptions, inductive bias, expected failure modes:**
- **Data representation & preprocessing:**
- **Own pre-reference commit:** <hash>
- **Reference code/notebook consulted:** <exact file/URL>
- **Hyperparameters & selection procedure:**
- **Metrics:** Macro-F1 = , Accuracy = , runtime =
- **Diagnostic plot/table:** results/figures/<file>
- **Focused experiment:**
- **Error/limitation analysis & use-case fit:**
- **Exam-ready paragraph (no code):**
```

---

(Entries below will be appended weekly, oldest first.)

## Perceptron (Syllabus Ch. 3, Depth A)

- **Objective / decision rule:** Binary linear classifier. $z = \mathbf{w}\cdot\mathbf{x}+b$,
  $\hat y=\mathrm{sign}(z)$. Error-driven update on misclassification only:
  $\mathbf{w}\leftarrow\mathbf{w}+\eta y_i\mathbf{x}_i$, $b\leftarrow b+\eta y_i$.
  Multi-class (6 HAR activities) handled via one-vs-rest: one binary Perceptron per
  class, prediction = `argmax` over the classifiers' continuous net-input scores (not
  their signs), to resolve ties and all-negative cases.
- **Assumptions, inductive bias, expected failure modes:** Assumes the two classes are
  linearly separable; convergence (Perceptron Convergence Theorem) is only guaranteed in
  that case. On non-separable data it oscillates indefinitely instead of converging.
- **Data representation & preprocessing:** Frozen HAR 561-feature vectors (already
  normalized per UCI's own preprocessing), subject-aware fit/validation split
  (`GroupShuffleSplit`, 75/25, seed 2452879) carved out of the training population only
  - the sealed test set was not touched for this benchmark.
- **Own pre-reference commit:** `4eaf678`
- **Reference code/notebook consulted:** ML-From-Scratch,
  `mlfromscratch/deep_learning/perceptron.py` (pasted into this session, not fetched
  from the repo directly) - discovered it implements full-batch gradient descent with a
  configurable Sigmoid activation + SquareLoss by default, i.e. a Delta-rule learner,
  not the discrete Perceptron rule despite the class name.
- **Hyperparameters & selection procedure:** `learning_rate=0.1`, `n_epochs` capped at
  200 (own model); `sklearn.linear_model.Perceptron(max_iter=200)` with matching seed.
  No hyperparameter search yet - default/matched settings only.
- **Metrics (validation split, n=2060):**

  | Model | Macro-F1 | Accuracy |
  |---|---|---|
  | Own `OneVsRestPerceptron` | 0.9633 | 0.9636 |
  | `sklearn.linear_model.Perceptron` | 0.9734 | 0.9738 |

  Script: `experiments/part1_pre_midterm/w05_perceptron_har_benchmark.py`; data:
  `results/w05_perceptron_har_benchmark.csv`.
- **Diagnostic plot/table:** `results/figures/w05_perceptron_har_confusion.png`
  (own model's confusion matrix); `results/figures/w05_perceptron_convergence.png`,
  `results/w05_perceptron_convergence.csv` (convergence experiment, toy data - see below).
- **Focused experiment:** Number of flipped (noisy) labels vs. convergence, on a
  synthetic linearly-separable 2-blob set (120 samples, seed 2452879). Clean set (0
  flips): converged in 2 epochs, 100% train accuracy. Any noise (1+ flips): never
  converged within the 200-epoch cap, train accuracy stayed high (83-99%) but
  non-monotonic in the noise level, matching the "oscillates forever on non-separable
  data" prediction. Script: `experiments/part1_pre_midterm/w05_perceptron_convergence.py`.
- **Error/limitation analysis & use-case fit:** 75/2060 validation samples misclassified
  (3.6% error) by the own model. The single largest confusion pair is
  **SITTING predicted as STANDING** (34 of 75 errors, ~45%) - confirms the expected
  limitation: both are static postures with overlapping accelerometer/gyroscope
  signatures, so a single linear hyperplane per one-vs-rest class struggles to separate
  them, while the more dynamic activities (WALKING variants) are separated cleanly.
  Fit for use case: strong as a linear baseline (>96% Macro-F1) but not expected to be
  the final model precisely because of this static-posture ambiguity - later chapters
  (SVM with kernels, MLP) should be checked for whether nonlinearity closes this gap.
- **Exam-ready paragraph (no code):** The Perceptron learns a linear decision boundary
  by nudging its weights only when it misclassifies a training example, moving the
  boundary toward that example's correct side. It provably converges in finite steps if
  and only if the two classes are linearly separable; on non-separable data it
  oscillates forever instead of settling. Extending it to multiple classes requires an
  explicit strategy such as one-vs-rest, since the base algorithm is inherently binary.
  On the HAR use case this linear model already reaches over 96% Macro-F1, but its
  errors concentrate on distinguishing SITTING from STANDING - two postures a straight
  decision boundary per class struggles to tell apart.

## Decision Tree split routine (Syllabus Ch. 2, release catch-up, Depth B)

- **Objective / decision rule:** One impurity/split routine, not a full tree: `entropy(y)`
  (Shannon entropy in bits), `gini(y)`, `information_gain(y, mask)` (entropy of `y` minus
  the sample-weighted entropy of the two `mask` partitions), and `best_threshold(x, y)`
  (best `x <= t` split on one continuous feature by information gain, `t` a midpoint
  between consecutive distinct values).
- **Assumptions, inductive bias, expected failure modes:** Greedy, single-feature
  threshold search; `information_gain` must skip an empty partition's entropy term
  (undefined otherwise) rather than crash.
- **Data representation & preprocessing:** Works on raw label arrays / one continuous
  feature column; no HAR-specific preprocessing needed for the routine itself.
- **Own pre-reference commit:** written and verified against `tests/contract/test_tree_split.py`
  before any reference code was consulted.
- **Hyperparameters & selection procedure:** n/a (deterministic routine, no hyperparameters).
- **Metrics:** Contract tests pass (`entropy`/`gini` on known distributions, perfect vs.
  useless split `information_gain`, `best_threshold` matched against brute force within
  1e-9).
- **Error/limitation analysis & use-case fit:** Direct building block for the Decision
  Tree catch-up work (release-baseline); same entropy/IG numbers already verified by
  hand in `docs/pre-release/PRE_RELEASE_CATCHUP.md`'s Play Tennis worked example.
- **Exam-ready paragraph (no code):** Entropy and Gini both measure node impurity;
  Information Gain is the parent's impurity minus the sample-weighted impurity of the
  children after a split, and greedy tree induction picks the split that maximizes it.
  For continuous attributes, only midpoints between consecutive distinct sorted values
  need to be checked, since the information gain can only change at those points.

## MLP (Syllabus Ch. 3, Depth A)

- **Objective / decision rule:** `L`-layer feedforward network, `Z_l = A_{l-1}W_l + b_l`,
  hidden activation **tanh**, output layer softmax, loss = mean cross-entropy.
  Backpropagation via the standard softmax+cross-entropy simplification
  $\partial L/\partial Z_L = (P-Y)/n$, then layer-by-layer chain rule with the tanh
  derivative $1-A_l^2$.
- **Assumptions, inductive bias, expected failure modes:** Differentiable activation
  required for exact gradients; dead/zero-gradient regions still possible far from the
  origin (vanishing gradient for saturated tanh units).
- **Data representation & preprocessing:** Not yet run on HAR; validated so far only on
  the contract tests' synthetic data (numerical gradient check).
- **Own pre-reference commit:** written and gradient-checked against
  `tests/contract/test_mlp.py` before any reference code was consulted.
- **Hyperparameters & selection procedure:** Weight init N(0, 0.1^2), bias init 0
  (seeded via `np.random.default_rng`); hidden sizes not yet chosen for HAR.
- **Metrics:** Contract test `test_backward_matches_numerical_gradient` passes with
  relative error < 1e-5 for both a 1-hidden-layer and a 2-hidden-layer architecture.
- **Error/limitation analysis & use-case fit:** First implementation used ReLU with
  He-scaled init ($\sqrt{2/n_{in}}$); this **failed** the 2-hidden-layer gradient check
  (relative error 0.19 on `b2`). Root cause: zero-initialized biases + ReLU meant that
  when an entire sample's hidden-1 output was exactly zero (all 6 neurons dead for that
  sample), layer 2's pre-activation for that sample landed exactly on the ReLU kink
  (`Z2 = 0@W2 + b2 = 0`) for every output neuron, so numerical and analytic gradients
  disagreed right at the non-differentiable point. Switching the hidden activation to
  tanh (smooth everywhere, no kink) fixed it without touching the chain-rule logic -
  recorded here as the week's failure/misconception since it's a general ReLU +
  zero-bias-init gradient-check trap, not specific to this network.
- **Exam-ready paragraph (no code):** An MLP is a stack of linear layers separated by a
  nonlinearity, ending in softmax for multi-class output. Backpropagation computes the
  output-layer error signal as `P - Y` (a clean consequence of pairing softmax with
  cross-entropy), then propagates it backward through each layer via the chain rule,
  multiplying by the local activation's derivative at each hidden layer. ReLU's
  non-differentiable kink at exactly zero can make numerical gradient checks unreliable
  in degenerate cases (e.g. an entire layer dead for one sample under zero-bias init);
  a smooth activation like tanh avoids that failure mode entirely.

W05 complete: Perceptron, tree-split routine, and MLP all implemented, dissected, and
passing their contract tests; HAR benchmark done for the Perceptron.

## Naive Bayes (Syllabus Ch. 4, Depth A)

- **Objective / decision rule:** Generative classifier. Models $P(X,Y)=P(Y)\prod_i P(X_i|Y)$
  under the naive conditional-independence assumption, predicts
  $\arg\max_c P(Y{=}c)\prod_i P(X_i|Y{=}c)$. `GaussianNB`: per-class feature means/variances
  parameterize a Gaussian per feature; `var_smoothing` adds
  `var_smoothing * max(overall feature variance)` to every per-class variance. Also
  implemented `MultinomialNB` (count features, Laplace/Lidstone smoothing) though not
  needed for HAR's continuous features.
- **Assumptions, inductive bias, expected failure modes:** Assumes features are
  conditionally independent given the class - badly violated when features are
  correlated (common for sensor data where multiple derived features come from the
  same underlying signal), which inflates/double-counts evidence and hurts classes
  whose distributions overlap most.
- **Data representation & preprocessing:** Frozen HAR 561-feature vectors, same
  subject-aware fit/validation split as previous weeks (`GroupShuffleSplit`, seed
  2452879).
- **Own pre-reference commit:** `284e573` - written and verified against
  `tests/contract/test_naive_bayes.py` before any reference code was consulted; matches
  sklearn's `GaussianNB`/`MultinomialNB` to tight tolerances (atol 1e-4 to 1e-6).
- **Reference code/notebook consulted:** None yet beyond the contract test interface
  itself (no external reference repo dissected this week).
- **Hyperparameters & selection procedure:** `var_smoothing` swept over
  `{1e-9, 1e-6, 1e-3, 1e-1, 1.0}` on the validation split (see focused experiment);
  `1e-3` performs best among those tested.
- **Metrics (validation split, n=2060):**

  | Model | Macro-F1 | Accuracy | Runtime |
  |---|---|---|---|
  | Own `GaussianNB` (var_smoothing=1e-9) | 0.7679 | 0.7752 | 0.16s |
  | `sklearn.naive_bayes.GaussianNB` | 0.7679 | 0.7752 | 0.14s |

  Prediction agreement between own and sklearn: 100%. Script:
  `experiments/part1_pre_midterm/w06_naive_bayes_benchmark.py`.
- **Diagnostic plot/table:** `results/figures/w06_naive_bayes_confusion.png`.
- **Focused experiment:** `var_smoothing` sweep on the same split: Macro-F1 rises from
  0.768 (default `1e-9`) to a peak of 0.841 at `var_smoothing=1e-3`, then falls back to
  0.808 at `var_smoothing=1.0` as the variance floor starts to swamp the per-feature
  signal. The course-provided default is close to the worst setting tested on this data.
- **Error/limitation analysis & use-case fit:** 463/2060 validation samples
  misclassified (22.5% error, vs. 3.6% for the Perceptron). Dominant confusion:
  STANDING predicted as SITTING (169/463 errors, ~37%) - the same pair that gave the
  Perceptron its largest confusion, but far worse here, consistent with NB's stronger
  independence assumption being more exposed by correlated features. Not competitive as
  a final model on HAR at default settings, though smoothing tuning closes some of the
  gap; kept as a generative baseline for the Part I model-family comparison.
- **Exam-ready paragraph (no code):** Naive Bayes is a generative model: it learns how
  each class generates its features ($P(X|Y)$) and how common each class is ($P(Y)$),
  then uses Bayes' rule to invert this into $P(Y|X)$ for classification. Its defining
  simplification is to assume all features are conditionally independent given the
  class, which makes training and inference cheap but can hurt accuracy badly when that
  assumption is far from true, as on HAR's correlated sensor-derived features. Smoothing
  is essential because a single unseen feature value or near-zero variance estimate can
  otherwise zero out an entire class's posterior.

## Genetic Algorithm - feature selection (Syllabus Ch. 5, Depth B)

- **Objective / decision rule:** Population-based search over a 561-bit binary
  chromosome (one bit per HAR feature). Fitness = validation Macro-F1 of a GaussianNB
  trained on the selected features, minus `penalty * (n_selected / n_total)`. Tournament
  selection (size 3), uniform crossover (rate 0.8), bit-flip mutation (rate
  `1/n_features`), elitism, early stop after `patience` generations without
  improvement.
- **Assumptions, inductive bias, expected failure modes:** No gradient/differentiability
  required, trading that for a much larger number of fitness evaluations needed to
  search a $2^{561}$ space; can get stuck in local optima without enough mutation/
  diversity (classic premature convergence, covered in the W07 drill).
- **Data representation & preprocessing:** Same frozen HAR 561-feature set and
  subject-aware fit/validation split as previous weeks (seed 2452879 for the split).
- **Own pre-reference commit:** written independently (no external GA reference
  dissected this week); one bug found and fixed during testing (see weekly post
  section E - `_mutate` read the unresolved `self.mutation_rate` instead of
  `self.mutation_rate_`).
- **Hyperparameters & selection procedure:** `population_size=50`, `n_generations=100`,
  `patience=20`, `penalty=0.05`, `crossover_rate=0.8`, `tournament_size=3` - not tuned,
  chosen to match the design written in HW5 Activity 1/2.
- **Metrics:** best fitness (Macro-F1 - penalty) per seed, 3 independent seeds:

  | Seed | Best fitness | Features selected | Stopping reason |
  |---|---|---|---|
  | 2452879 | 0.9063 | 204 | max_generations |
  | 1 | 0.9217 | 185 | max_generations |
  | 2 | 0.9024 | 212 | max_generations |

  Script: `experiments/part1_pre_midterm/w07_ga_feature_selection.py`.
- **Diagnostic plot/table:** `results/figures/w07_ga_convergence.png`.
- **Focused experiment:** see weekly post section D - best-fitness spread across seeds
  is 0.0194, and all three seeds ran the full 100-generation budget without triggering
  the 20-generation patience stop, meaning none had actually converged within budget.
- **Error/limitation analysis & use-case fit:** A GA-selected ~185-212-feature subset
  reaches Macro-F1 ~0.90-0.92 with a GaussianNB evaluator, well above plain GaussianNB
  on all 561 features (0.768) - feature selection substantially helps NB here, likely by
  removing some of the most redundant/correlated features driving its independence-
  assumption failure. Limitation: never fully converged in 100 generations, so the
  reported fitness is a lower bound; a longer budget or a less noisy fitness estimate
  (e.g. cross-validated) would likely find better subsets.
- **Exam-ready paragraph (no code):** A Genetic Algorithm searches a large discrete
  space (here, which of 561 features to use) via selection, crossover, and mutation
  instead of gradients, trading differentiability for many fitness evaluations. Running
  multiple independent seeds is essential because a single run's result conflates the
  true quality of a configuration with the luck of that particular random search
  trajectory - on this task, three seeds varied by about 0.02 in final fitness and none
  had converged within the generation budget, so a single run would have been
  misleadingly precise-looking evidence.

## Bayesian Network / TAN - theory (Syllabus Ch. 6, Part I portion, Depth C/theory)

- **Objective / probabilistic factorization:** A Bayesian Network factorizes a joint
  distribution as $P(X_1,...,X_n) = \prod_i P(X_i \mid \text{parents}(X_i))$ over a DAG.
  d-separation reads conditional independence off the graph structure: chains and forks
  are blocked (independent) when the middle/common-cause node is observed; colliders are
  the opposite, blocked by default and made active ("explained away") by conditioning on
  the collider or a descendant.
- **Assumptions, inductive bias, expected failure modes:** Correctness depends entirely
  on the assumed graph structure matching reality; an incorrectly specified DAG encodes
  wrong (in)dependence assumptions regardless of how well parameters are estimated.
- **Worked example (from HW4 Activity 3, DAG A->C, B->C, C->D, B->E):** A,B independent
  with no evidence (collider at C, blocked); A,B dependent given C (collider opened);
  A,D d-separated given C (chain blocked by conditioning on mediator C); C,E blocked
  given B (fork blocked by conditioning on common cause B). All four verified correct
  against standard d-separation rules.
- **Error/limitation analysis & use-case fit:** This is theory/application-depth (C) for
  Part I, not a from-scratch implementation; HMM and the fuller sequential/graphical
  model treatment belongs to Part II (W09) per the assignment's Part I/II split.
- **Exam-ready paragraph (no code):** A Bayesian Network encodes conditional
  independence assumptions as a DAG; d-separation is a purely graphical procedure for
  reading off which variables are independent given which evidence, without needing to
  touch the actual probability tables. The key intuition is that chains and forks
  "transmit" dependence until you condition on the node in the middle, while colliders
  do the opposite - they block dependence until you condition on them (or a descendant),
  at which point previously independent causes become dependent given their shared
  effect.

W06+W07 complete: Naive Bayes, Genetic Algorithm, and Bayesian Network/TAN theory all
done with real HAR evidence; Part I model families (Perceptron, MLP, tree-split,
Naive Bayes, GA) now all have from-scratch implementations and benchmarks.

## Random forest vs AdaBoost with equal base depth (Syllabus Ch. 9, HW9 Activity 5, Depth C)

I ran RandomForestClassifier and AdaBoostClassifier with the same maximum tree depth of 3 and tested 10, 50, 100, and 200 trees. I kept the GroupShuffleSplit fixed at a test size of 0.25 and seed 2452879, which gave 2,060 validation frames. The script is experiments/part2_post_midterm/hw9_rf_vs_adaboost.py, and the plot is results/figures/hw9_rf_vs_adaboost.png.

At 10, 50, 100, and 200 trees, random forest's training Macro-F1 was 0.864, 0.897, 0.909, and 0.903, respectively. Its validation scores were 0.834, 0.897, 0.906, and 0.906. AdaBoost's training scores were 0.912, 0.996, 1.000, and 1.000, and its validation scores were 0.839, 0.936, 0.958, and 0.961.

AdaBoost reached 1.000 training Macro-F1 at 100 trees, and its validation score still rose from 0.958 to 0.961 at 200 trees. This is consistent with the margin explanation. Later rounds can improve the margins on training examples even after the model classifies them correctly. Random forest leveled off around 0.906, with training and validation scores close together. That pattern suggests the forest was underfitting with depth-3 trees. Averaging more trees can reduce variance, but it did little to improve the fit here.

I also ran five-fold GroupKFold on the 15 training subjects with 100 trees. Random forest averaged 0.859 ± 0.044, with fold scores from 0.801 to 0.895. AdaBoost averaged 0.900 ± 0.020, with scores from 0.870 to 0.920. Random forest had the wider range across held-out subjects.

At 200 trees, random forest's top five features were tGravityAcc-max()-X, tGravityAcc-min()-X, angle(X,gravityMean), tGravityAcc-energy()-X, and tGravityAcc-mean()-X. AdaBoost's were tGravityAcc-min()-X, tGravityAcc-energy()-Y, fBodyAcc-mean()-X, tBodyAcc-correlation()-X,Y, and fBodyAccJerk-bandsEnergy()-1,8. Both models ranked an X-axis gravity feature first, which makes sense because gravity helps distinguish lying down from upright activities. Random forest spread importance across several related gravity features. AdaBoost gave its top feature an importance of 0.091, more than twice that of its next feature, and also ranked frequency and jerk features among its top five. Those features can help distinguish the walking activities.

My W14 AdaBoost run scored 0.951 with 200 depth-3 trees on the same split. This run scored 0.961 with the same recorded settings. I haven't identified what caused the difference.

With the same shallow base trees, boosting can improve the fit by focusing successive trees on examples the ensemble finds difficult. Bagging mainly improves stability by averaging trees. On HAR, AdaBoost kept improving on validation after reaching a perfect training score, while random forest leveled off near 0.91.

## SVM margin and kernel diagnostic (Syllabus Ch. 7, HW7 Activity 5, Depth C)

I trained scikit-learn SVC models on 5,292 frames from 15 subjects and evaluated them on 2,060 frames from six held-out subjects. I used the same `GroupShuffleSplit` throughout, with a test size of 0.25 and seed 2452879. The script is `experiments/part2_post_midterm/hw7_svm_margin_kernel.py`.

At C = 1.0, the linear SVM used 698 support vectors (13.2% of the training frames) and reached 0.968 validation Macro-F1. The RBF SVM with gamma = scale used 1,890 (35.7%) and scored 0.975. Both were below the 70% threshold I used as a rough flag for label noise, class overlap, or poor scaling. SITTING and STANDING had the most support vectors in both models. The linear SVM used 176 and 172 for those classes, respectively, and the RBF SVM used 551 and 516. This matches the confusion between the two activities in my earlier runs.

For the 2×2 grid, I used the same five subject-grouped folds for every model. C = 10 and gamma = 0.01 gave the best cross-validation result in the grid at 0.924 ± 0.026 Macro-F1. It scored 0.973 on the fixed split and used 20.6% of the training frames as support vectors. At the same gamma, lowering C to 0.1 increased the support-vector share to 63.3% and lowered the cross-validation score to 0.876 ± 0.040. That suggests the stronger regularization led to underfitting. At gamma = 1.0, both C values used every training frame as a support vector, and their mean fold scores dropped to 0.053 and 0.064. With gamma that high, each training point has a very narrow range of influence, so the model struggled to generalize to new subjects.

Logistic regression scored 0.911 ± 0.037 across folds, between the two RBF settings with gamma = 0.01. It scored 0.978 on the fixed split, slightly ahead of the best RBF model there.

For the models that performed well, the gap between the highest and lowest fold scores was about 0.06 to 0.09. RBF SVM and logistic regression did worst on the same folds, which suggests that some groups of held-out subjects were harder to classify. All of these models scored higher on the fixed split than their fold averages. The fixed validation group may have been easier, and the models also had more training subjects in the fixed-split runs than in each cross-validation fold.
