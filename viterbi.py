"""
    obs_seq : integer symbol indices, e.g. cold=0, mild=1, warm=2
    P       : (N, N) transition matrix, rows sum to 1
    E       : (N, M) emission matrix,   rows sum to 1
    PI      : (N,)   initial distribution
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# R8  Viterbi decoding (log-space, so long sequences never underflow)
# ----------------------------------------------------------------------------
def viterbi(obs_seq, P, E, PI):
    """Most likely hidden-state path for obs_seq.

    Returns (path, log_prob): path is an int array of length T,
    log_prob is log P(best path, observations).
    """
    obs = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs), P.shape[0]

    with np.errstate(divide="ignore"):          # log(0) = -inf is fine here
        logP, logE, logPI = np.log(P), np.log(E), np.log(PI)

    delta = np.zeros((T, N))                    # best log-prob ending in state j at time t
    psi = np.zeros((T, N), dtype=int)           # best previous state

    delta[0] = logPI + logE[:, obs[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + logP   # scores[i, j] = come from i, go to j
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(N)] + logE[:, obs[t]]

    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):              # backtrack
        path[t] = psi[t + 1, path[t + 1]]

    return path, float(delta[-1].max())