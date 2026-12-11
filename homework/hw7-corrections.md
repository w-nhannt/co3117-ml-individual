# HW7 Corrections

I reviewed my submission from commit 5004d00 after tagging it hw7. Activities 2, 3, and 4 needed no changes.

## 1A. Wrong symbol for the step length

I wrote x on the left side when solving for λ. Since x⊥ = x − λw lies on the hyperplane, substituting it into wᵀx⊥ + b = 0 gives

λ = (wᵀx + b) / ‖w‖².

The distance I originally wrote was correct. The length of the step from x to x⊥ is |λ|‖w‖, which simplifies to |wᵀx + b| / ‖w‖.

## 5A. Wording

I wrote “6 held-out objects.” The validation split had six held-out subjects.

## 5B. Wrong gamma value

I wrote γ = 10, but I only tested γ = 0.01 and γ = 1.0. At γ = 1.0, both C = 0.1 and C = 10 used every training frame as a support vector. Their Macro-F1 scores were around 0.05 to 0.09. For comparison, always predicting the same class gives a Macro-F1 of about 0.048 when all six classes are balanced.
