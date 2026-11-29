import pandas as pd
import numpy as np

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

def forward_pass(obs_seq, P, E, PI):
    obs_seq = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs_seq), P.shape[0]

    alpha_hat = np.zeros((T, N), dtype=float)
    s = np.zeros(T, dtype=float)

    alpha_t = PI * E[:, obs_seq[0]]
    s[0] = np.sum(alpha_t)
    alpha_hat[0] = alpha_t / (s[0] + 1e-300)

    for t in range(1, T):
        alpha_t = (np.dot(alpha_hat[t - 1], P)) * E[:, obs_seq[t]]
        s[t] = np.sum(alpha_t)
        alpha_hat[t] = alpha_t / (s[t] + 1e-300)

    log_likelihood = float(np.sum(np.log(s + 1e-300)))
    return alpha_hat, s, log_likelihood

import numpy as np


def backward_pass(obs_seq, P, E, s):
    obs_seq = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs_seq), P.shape[0]

    beta_hat = np.zeros((T, N), dtype=float)
    beta_hat[T - 1] = 1.0 / (s[T - 1] + 1e-300)

    for t in range(T - 2, -1, -1):
        emit_next = E[:, obs_seq[t + 1]] * beta_hat[t + 1]
        beta_hat[t] = np.dot(P, emit_next) / (s[t] + 1e-300)

    return beta_hat