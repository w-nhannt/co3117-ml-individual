# W11 Drill Corrections

Self-check of my first attempt, committed as 059b7d5. The original submission remains unchanged.

## A. Kernel trick - correct

## B. Linear vs RBF kernel - correct

## C. Kernel SVM vs MLP - correct

## D. SVM vs perceptron - correct

## Mini-derivation - incomplete

The question required showing that (x^T z)^2 = phi(x)^T phi(z) in general before checking with numerical values. My first attempt only included the numerical verification.

The general derivation is:

(x^T z)^2 = (x1*z1 + x2*z2)^2

= x1^2*z1^2 + 2*x1*x2*z1*z2 + x2^2*z2^2

= (x1^2)*(z1^2) + (sqrt(2)*x1*x2)*(sqrt(2)*z1*z2) + (x2^2)*(z2^2)

Using phi(x) = (x1^2, sqrt(2)*x1*x2, x2^2) and phi(z) = (z1^2, sqrt(2)*z1*z2, z2^2), this is exactly phi(x)^T phi(z).

The numerical verification was correct. For x = (1, 2) and z = (3, 1), both methods give K(x, z) = 25.