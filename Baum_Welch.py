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


# ------------------------------------------------------------------------------------------------------------
# Baum-Welch (learning P, E, PI from the observations only)
# obs_seq is the observation sequence as indices (cold = 0, mild = 1, warm = 2)

def _prepare_hmm_params(obs_seq, P, E, PI):
    obs = np.asarray(obs_seq, dtype=int).ravel()
    P_arr = np.asarray(P, dtype=float)
    E_arr = np.asarray(E, dtype=float)
    PI_arr = np.asarray(PI, dtype=float).ravel()
    return obs, P_arr, E_arr, PI_arr

def forward_pass(obs_seq, P, E, PI):
    """Returns the scaled forward probabilities alpha_hat (T x N), the scaling factors s and log P(obs_seq)"""
    obs_seq, P, E, PI = _prepare_hmm_params(obs_seq, P, E, PI)
    obs_seq = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs_seq), P.shape[0]

    alpha_hat = np.zeros((T, N), dtype=float)
    s = np.zeros(T, dtype=float)

    # start in each state and emit the first observation
    alpha_t = PI * E[:, obs_seq[0]]
    s[0] = np.sum(alpha_t)
    alpha_hat[0] = alpha_t / (s[0] + 1e-300)

    for t in range(1, T):
        # come from any state yesterday, then emit today's observation
        alpha_t = (np.dot(alpha_hat[t - 1], P)) * E[:, obs_seq[t]]

        # normalizing each row so the values don't underflow to 0
        s[t] = np.sum(alpha_t)
        alpha_hat[t] = alpha_t / (s[t] + 1e-300)

    log_likelihood = float(np.sum(np.log(s + 1e-300)))
    return alpha_hat, s, log_likelihood



def backward_pass(obs_seq, P, E, s):
    """Returns the scaled backward probabilities beta_hat (T x N), scaled with the same factors s as forward_pass"""
    obs_seq, P, E, _ = _prepare_hmm_params(obs_seq, P, E, np.ones(P.shape[0]))
    obs_seq = np.asarray(obs_seq, dtype=int).ravel()
    T, N = len(obs_seq), P.shape[0]

    beta_hat = np.zeros((T, N), dtype=float)
    beta_hat[T - 1] = 1.0 / (s[T - 1] + 1e-300)

    # going backwards: move to each state tomorrow and emit tomorrow's observation
    for t in range(T - 2, -1, -1):
        emit_next = E[:, obs_seq[t + 1]] * beta_hat[t + 1]
        beta_hat[t] = np.dot(P, emit_next) / (s[t] + 1e-300)
    return beta_hat


def e_step(obs_seq, P, E, PI):
    """Returns gamma[t, i] = P(state i on day t | obs_seq), xi[t, i, j] = P(state i on day t, state j on day t+1 | obs_seq)
    and log P(obs_seq)"""
    obs_seq, P, E, PI = _prepare_hmm_params(obs_seq, P, E, PI)
    obs_seq = np.asarray(obs_seq, dtype=int).ravel()

    alpha_hat, s, log_likelihood = forward_pass(obs_seq, P, E, PI)
    beta_hat = backward_pass(obs_seq, P, E, s)

    # beta_hat carries one extra factor 1 / s[t], which is multiplied back here
    gamma = alpha_hat * beta_hat * s[:, None]

    # xi for all days at once: alpha_hat[t, i] * P[i, j] * E[j, obs[t+1]] * beta_hat[t+1, j]
    tomorrow = E[:, obs_seq[1:]].T * beta_hat[1:]
    xi = alpha_hat[:-1, :, None] * P * tomorrow[:, None, :]

    return gamma, xi, log_likelihood

def m_step(obs, gamma, xi, M):
    obs = np.asarray(obs, dtype=int).ravel()
    gamma = np.asarray(gamma, dtype=float)
    xi = np.asarray(xi, dtype=float)
    N = gamma.shape[1]

    # New initial distribution: how likely each state is on the very first day.
    PI = np.clip(gamma[0], 0.0, None)
    pi_sum = PI.sum()
    if pi_sum == 0:
        PI = np.ones(N) / N
    else: PI = PI / pi_sum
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


def baum_welch(obs_seq, P, E, PI, max_iter=500, tol=1e-6):
    """Returns the learned P, E, PI and the log-likelihood of every iteration"""
    obs_seq, P, E, PI = _prepare_hmm_params(obs_seq, P, E, PI)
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
        _, P, E, PI = _prepare_hmm_params(obs_seq, P, E, PI)

    return P, E, PI, log_likelihoods
