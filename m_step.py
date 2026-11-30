"""
m_step.py  --  Baum-Welch "M-step" (R4): re-estimate P, E and PI from gamma and xi.

Inputs (these come from Helal's e_step):
    obs   : (T,)         observation symbols as integers, e.g. cold=0, mild=1, warm=2
    gamma : (T, N)       gamma[t, i]    = P(state at day t is i | all observations)
    xi    : (T-1, N, N)  xi[t, i, j]    = P(state i on day t AND state j on day t+1 | all observations)
    M     : number of observation symbols (3 for cold / mild / warm)

Output: the new (P, E, PI). Each row of P and E sums to 1, and PI sums to 1.
"""
import numpy as np


def m_step(obs, gamma, xi, M):
    obs = np.asarray(obs, dtype=int).ravel()
    N = gamma.shape[1]

    # New initial distribution: how likely each state is on the very first day.
    PI = gamma[0].copy()

    # New transition matrix:
    #   P[i, j] = (expected number of i -> j moves) / (expected number of times we leave i)
    # "Leaving i" is counted over days 0 .. T-2, because day T-1 has no next day.
    expected_moves = xi.sum(axis=0)                      # (N, N)  sum of xi over time
    expected_departures = gamma[:-1].sum(axis=0)         # (N,)    sum of gamma over days 0..T-2
    P = expected_moves / expected_departures[:, None]

    # New emission matrix:
    #   E[i, k] = (expected number of days in state i that showed symbol k) / (expected days in state i)
    E = np.zeros((N, M))
    for k in range(M):
        E[:, k] = gamma[obs == k].sum(axis=0)            # add up gamma only on days where symbol k appeared
    E = E / gamma.sum(axis=0)[:, None]

    return P, E, PI
