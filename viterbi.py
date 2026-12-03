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


# ----------------------------------------------------------------------------
# R6  Interpreting the learned hidden states
# ----------------------------------------------------------------------------
def stationary_distribution(P):
    """Solve pi = pi P with sum(pi) = 1 (long-run share of each hidden state)."""
    N = P.shape[0]
    A = np.vstack([P.T - np.eye(N), np.ones(N)])
    b = np.append(np.zeros(N), 1.0)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def interpret_states(P, E, PI, symbol_names, state_names=None):
    """One row per hidden state: what it emits, how long it lasts, how common it is."""
    N = P.shape[0]
    state_names = state_names or [f"State {i}" for i in range(N)]
    stat = stationary_distribution(P)
    rows = []
    for i in range(N):
        order = np.argsort(E[i])[::-1]
        row = {"state": state_names[i],
               "most_likely_symbol": symbol_names[order[0]],
               "initial_prob": round(float(PI[i]), 3)}
        for k, name in enumerate(symbol_names):
            row[f"P({name})"] = round(float(E[i, k]), 3)
        row["stay_prob"] = round(float(P[i, i]), 3)
        row["expected_stay_days"] = round(1.0 / (1.0 - P[i, i]), 1) if P[i, i] < 1 else np.inf
        row["long_run_share"] = round(float(stat[i]), 3)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Evaluation with the true labels (allowed ONLY after training - see the brief's note)
# ----------------------------------------------------------------------------
def score_against_labels(path, true_labels):
    """Compare a decoded path with true labels (strings or ints).

    Hidden-state numbers are arbitrary, so the best one-to-one matching is found first.
    Returns (confusion_matrix_df, accuracy, mapping) where mapping[state] = label.
    """
    from scipy.optimize import linear_sum_assignment

    true_labels = np.asarray(true_labels)
    labels = sorted(set(true_labels))
    states = sorted(set(path))
    conf = pd.crosstab(pd.Series(path, name="hidden state"),
                       pd.Series(true_labels, name="true label")
                       ).reindex(index=states, columns=labels, fill_value=0)
    rows, cols = linear_sum_assignment(-conf.to_numpy())
    mapping = {states[r]: labels[c] for r, c in zip(rows, cols)}
    accuracy = conf.to_numpy()[rows, cols].sum() / len(path)
    return conf, float(accuracy), mapping
