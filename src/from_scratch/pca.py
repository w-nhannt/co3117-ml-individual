
import numpy as np


def fit_pca(X, k):
    mean = np.mean(X, axis=0)

    X_centered = X - mean

    cov = (X_centered.T @ X_centered) / (X.shape[0] - 1)

    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    indices = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[indices]
    eigenvectors = eigenvectors[:, indices]

    components = eigenvectors[:, :k].T

    explained_variance = eigenvalues[:k]

    return mean, components, explained_variance


def transform(X, mean, components):
    return (X - mean) @ components.T


def inverse_transform(Z, mean, components):
    return Z @ components + mean
