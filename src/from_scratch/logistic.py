import numpy as np


def softmax(Z):
    Z = np.asarray(Z, dtype=float)
    shifted = Z - Z.max(axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / exp_shifted.sum(axis=1, keepdims=True)


def softmax_loss_grad(W, b, X, y, reg=0.0):
    y = np.asarray(y)
    n = X.shape[0]
    rows = np.arange(n)

    logits = X @ W + b
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    normalizers = exp_shifted.sum(axis=1, keepdims=True)

    # Compute cross-entropy from logits so tiny probabilities remain safe.
    cross_entropy = np.log(normalizers[:, 0]) - shifted[rows, y]
    loss = cross_entropy.mean() + (reg / 2) * np.sum(W ** 2)

    dZ = exp_shifted / normalizers
    dZ[rows, y] -= 1
    dZ /= n

    dW = X.T @ dZ + reg * W
    db = dZ.sum(axis=0)
    return loss, dW, db


class SoftmaxRegression:
    def __init__(self, lr=0.1, reg=0.0, max_iter=500, seed=0):
        self.lr, self.reg, self.max_iter, self.seed = lr, reg, max_iter, seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_classes = int(y.max()) + 1
        rng = np.random.default_rng(self.seed)

        self.W = rng.normal(scale=0.01, size=(X.shape[1], n_classes))
        self.b = np.zeros(n_classes)

        for _ in range(self.max_iter):
            _, dW, db = softmax_loss_grad(self.W, self.b, X, y, self.reg)
            self.W -= self.lr * dW
            self.b -= self.lr * db

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)