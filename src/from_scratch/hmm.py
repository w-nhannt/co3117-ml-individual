
import numpy as np


def forward(pi, A, B, obs):
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs, dtype=int)

    T = len(obs)
    N = len(pi)

    log_pi = np.log(pi, where=pi > 0, out=np.full_like(pi, -np.inf))
    log_A = np.log(A, where=A > 0, out=np.full_like(A, -np.inf))
    log_B = np.log(B, where=B > 0, out=np.full_like(B, -np.inf))

    log_alpha = np.full((T, N), -np.inf)
    log_alpha[0] = log_pi + log_B[:, obs[0]]

    for t in range(1, T):
        scores = log_alpha[t - 1][:, None] + log_A
        max_scores = np.max(scores, axis=0)
        log_sum = np.full(N, -np.inf)
        valid = np.isfinite(max_scores)

        log_sum[valid] = (
            max_scores[valid]
            + np.log(np.sum(
                np.exp(scores[:, valid] - max_scores[valid]),
                axis=0
            ))
        )

        log_alpha[t] = log_sum + log_B[:, obs[t]]

    final = log_alpha[-1]
    max_final = np.max(final)

    if np.isneginf(max_final):
        loglik = -np.inf
        alpha = np.zeros((T, N))
    else:
        loglik = max_final + np.log(np.sum(np.exp(final - max_final)))

        row_max = np.max(log_alpha, axis=1, keepdims=True)
        valid_rows = np.isfinite(row_max[:, 0])
        alpha = np.zeros((T, N))
        alpha[valid_rows] = np.exp(
            log_alpha[valid_rows] - row_max[valid_rows]
        )
        row_sums = alpha.sum(axis=1, keepdims=True)
        np.divide(alpha, row_sums, out=alpha, where=row_sums > 0)

    return alpha, float(loglik)


def viterbi(pi, A, B, obs):
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs, dtype=int)

    T = len(obs)
    N = len(pi)

    log_pi = np.log(pi, where=pi > 0, out=np.full_like(pi, -np.inf))
    log_A = np.log(A, where=A > 0, out=np.full_like(A, -np.inf))
    log_B = np.log(B, where=B > 0, out=np.full_like(B, -np.inf))

    dp = np.full((T, N), -np.inf)
    back = np.zeros((T, N), dtype=int)

    dp[0] = log_pi + log_B[:, obs[0]]

    for t in range(1, T):
        scores = dp[t - 1][:, None] + log_A
        back[t] = np.argmax(scores, axis=0)
        dp[t] = np.max(scores, axis=0) + log_B[:, obs[t]]

    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(dp[-1])

    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]

    logprob = float(np.max(dp[-1]))

    return path, logprob
