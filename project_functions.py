import pandas as pd
import numpy as np
from m_step import m_step

def get_P(df: pd.DataFrame):
    """Returns the one step transition matrix from a given dataframe"""
    
    states = df["state"].value_counts().index.to_list()

    # moves the column up by one row, so each row gets tomorrow's state next to today's
    df["next"] = df["state"].shift(-1)

    # builds a table of how many times each (today, tomorrow) pair occurred.
    counts = pd.crosstab(df["state"], df["next"]).reindex(index = states, columns = states, fill_value = 0)
    # example result 
    # today \ tomorrow	sunny	cloudy	rainy	snowy
    # sunny	            800	    300	    150	    0
    # cloudy	        250	    700	    400	    5

    # Normalizing the table values by dividing each value by the sum of its row
    P = counts.div(counts.sum(axis = 1), axis = 0)

    return P


# ------------------------------------------------------------------------------------------------------------
# Baum-Welch (learning P, E, PI from the observations only)
# obs_seq is the observation sequence as indices (cold = 0, mild = 1, warm = 2)

def forward_pass(obs_seq, P, E, PI):
    """Returns the scaled forward probabilities alpha_hat (T x N), the scaling factors s and log P(obs_seq)"""

    obs_seq = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs_seq), P.shape[0]

    alpha_hat = np.zeros((T, N))
    s = np.zeros(T)

    # start in each state and emit the first observation
    alpha_t = PI * E[:, obs_seq[0]]
    s[0] = alpha_t.sum()
    alpha_hat[0] = alpha_t / s[0]

    for t in range(1, T):
        # come from any state yesterday, then emit today's observation
        alpha_t = (alpha_hat[t - 1] @ P) * E[:, obs_seq[t]]

        # normalizing each row so the values don't underflow to 0
        s[t] = alpha_t.sum()
        alpha_hat[t] = alpha_t / s[t]

    # log P(obs_seq) is the sum of the log scaling factors
    return alpha_hat, s, np.log(s).sum()


def backward_pass(obs_seq, P, E, s):
    """Returns the scaled backward probabilities beta_hat (T x N), scaled with the same factors s as forward_pass"""

    obs_seq = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs_seq), P.shape[0]

    beta_hat = np.zeros((T, N))
    # nothing comes after the last day
    beta_hat[-1] = 1 / s[-1]

    # going backwards: move to each state tomorrow and emit tomorrow's observation
    for t in range(T - 2, -1, -1):
        beta_hat[t] = P @ (E[:, obs_seq[t + 1]] * beta_hat[t + 1]) / s[t]

    return beta_hat


def e_step(obs_seq, P, E, PI):
    """Returns gamma[t, i] = P(state i on day t | obs_seq), xi[t, i, j] = P(state i on day t, state j on day t+1 | obs_seq)
    and log P(obs_seq)"""

    obs_seq = np.asarray(obs_seq, dtype=int).ravel()

    alpha_hat, s, log_likelihood = forward_pass(obs_seq, P, E, PI)
    beta_hat = backward_pass(obs_seq, P, E, s)

    # beta_hat carries one extra factor 1 / s[t], which is multiplied back here
    gamma = alpha_hat * beta_hat * s[:, None]

    # xi for all days at once: alpha_hat[t, i] * P[i, j] * E[j, obs[t+1]] * beta_hat[t+1, j]
    tomorrow = E[:, obs_seq[1:]].T * beta_hat[1:]
    xi = alpha_hat[:-1, :, None] * P * tomorrow[:, None, :]

    return gamma, xi, log_likelihood


def baum_welch(obs_seq, P, E, PI, max_iter=500, tol=1e-6):
    """Returns the learned P, E, PI and the log-likelihood of every iteration"""

    M = E.shape[1]
    log_likelihoods = []

    for _ in range(max_iter):
        gamma, xi, log_likelihood = e_step(obs_seq, P, E, PI)
        log_likelihoods.append(log_likelihood)

        # stopping criterion: the log-likelihood improved by less than tol
        if len(log_likelihoods) > 1 and log_likelihoods[-1] - log_likelihoods[-2] < tol:
            break

        # re-estimating the parameters from the expected counts
        P, E, PI = m_step(obs_seq, gamma, xi, M)

    return P, E, PI, log_likelihoods
