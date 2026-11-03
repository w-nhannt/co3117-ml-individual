# W10 Drill Corrections

This self-check reviews my first attempt, committed as `5e7a81d`. The original submission remains unchanged.

## A. SVM vs Logistic Regression Objectives: Incomplete

My first attempt explained the differences between hinge loss and logistic loss but did not include their mathematical objectives.

The SVM minimizes:

minimize 1/2 * ||w||^2 + C * sum(max(0, 1 - y_i * (w^T * x_i + b)))

Logistic regression minimizes:

minimize (lambda/2) * ||w||^2 + sum(log(1 + exp(-y_i * (w^T * x_i + b))))

Hinge loss becomes exactly zero when a point is correctly classified beyond the margin. Logistic loss never reaches zero, so every training point continues to contribute to the objective.

## B. Why Maximum Margin: Correct

My explanation of the geometric margin and its relationship to generalization was correct.

The margin of a point is its signed distance from the decision boundary, calculated as y_i * (w^T * x_i + b) / ||w||. Maximizing the minimum margin helps the model find a more robust separating boundary.

## C. Support Vectors: Correct, with a Precision Point

I wrote that removing a non-support vector usually does not change the decision boundary. This should be stated more precisely: removing a non-support vector does not change the optimal solution because its Lagrange multiplier is zero. Removing a support vector may change the boundary.

## D. Soft Margin and C: Incomplete

My first attempt included the objective but omitted the constraints that connect slack variables to margin violations.

The complete optimization problem is:

Minimize 1/2 * ||w||^2 + C * sum(xi_i)

Subject to:

y_i * (w^T * x_i + b) >= 1 - xi_i

xi_i >= 0

Without these constraints, slack variables would not represent margin violations, and the optimization could trivially set them all to zero.

My explanation of the trade-off was correct: small C allows more violations in exchange for a wider margin, while large C penalizes violations more heavily.

## E. Mini-Derivation: Correct

For two points, one at position 1 with a positive label and another at position -1 with a negative label, the constraints are:

w + b >= 1

w - b >= 1

Adding the constraints gives w >= 1. Minimizing the objective produces w = 1 and b = 0. Therefore, the decision boundary is at zero, the geometric margin is 1, and the full margin width is 2. The derivation was independently recomputed and verified.

## Verification Sources

- ML-From-Scratch, `support_vector_machine.py`, lines 71-76: the dual constraint bounds each Lagrange multiplier between zero and C, corresponding to the slack constraints in the primal formulation.