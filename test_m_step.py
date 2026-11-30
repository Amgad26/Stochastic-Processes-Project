
import numpy as np
from m_step import m_step
from project_functions import forward_pass, backward_pass


# ---------------------------------------------------------------------------
# Test 1: hand-checkable. If we KNEW the states, gamma and xi are just 0/1,
# and the update must reduce to plain counting.
# ---------------------------------------------------------------------------
states = np.array([0, 0, 1, 1, 1, 0, 1, 1])        # pretend these are the true hidden states
obs    = np.array([0, 1, 2, 2, 1, 0, 2, 2])        # symbols seen on each day
N, M, T = 2, 3, len(obs)

gamma = np.zeros((T, N))
gamma[np.arange(T), states] = 1.0
xi = np.zeros((T - 1, N, N))
for t in range(T - 1):
    xi[t, states[t], states[t + 1]] = 1.0

P, E, PI = m_step(obs, gamma, xi, M)

# counting by hand: transitions 0->0 once, 0->1 twice (days 1->2 and 5->6), 1->1 three times, 1->0 once
expected_P = np.array([[1 / 3, 2 / 3],
                       [1 / 4, 3 / 4]])
# state 0 days: symbols 0,1,0  -> [2/3, 1/3, 0];   state 1 days: symbols 2,2,1,2,2 -> [0, 1/5, 4/5]
expected_E = np.array([[2 / 3, 1 / 3, 0.0],
                       [0.0,   1 / 5, 4 / 5]])
assert np.allclose(P, expected_P), P
assert np.allclose(E, expected_E), E
assert np.allclose(PI, [1.0, 0.0]), PI
print("OK  test 1: with known states the update equals plain counting")


# ---------------------------------------------------------------------------
# Reference e-step, written here ONLY so we can test m_step on its own.
# (Helal writes the real one. It uses Khamis's scaled functions.)
#   gamma[t]   = alpha_hat[t] * beta_hat[t] * s[t]
#   xi[t,i,j]  = alpha_hat[t,i] * P[i,j] * E[j,obs[t+1]] * beta_hat[t+1,j]     (no extra division)
# ---------------------------------------------------------------------------
def reference_e_step(obs, P, E, PI):
    a, s, ll = forward_pass(obs, P, E, PI)
    b = backward_pass(obs, P, E, s)
    gamma = a * b * s[:, None]
    T, N = len(obs), P.shape[0]
    xi = np.zeros((T - 1, N, N))
    for t in range(T - 1):
        xi[t] = a[t][:, None] * P * (E[:, obs[t + 1]] * b[t + 1])[None, :]
    return gamma, xi, ll


# ---------------------------------------------------------------------------
# Test 2: sample data from a known HMM, then run several EM rounds.
#   - every row of the new P and E must sum to 1, PI must sum to 1
#   - the log-likelihood must never go down (the core promise of Baum-Welch)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(3)
N, M, T = 3, 3, 2000
P_true = np.array([[0.90, 0.10, 0.00], [0.10, 0.80, 0.10], [0.00, 0.10, 0.90]])
E_true = np.array([[0.90, 0.08, 0.02], [0.10, 0.80, 0.10], [0.02, 0.08, 0.90]])
z = [0]
for _ in range(T - 1):
    z.append(rng.choice(N, p=P_true[z[-1]]))
obs = np.array([rng.choice(M, p=E_true[s]) for s in z])

P = rng.dirichlet(np.ones(N) * 5, size=N)
E = rng.dirichlet(np.ones(M) * 2, size=N)
PI = np.ones(N) / N

history = []
for it in range(40):
    gamma, xi, ll = reference_e_step(obs, P, E, PI)
    history.append(ll)
    P, E, PI = m_step(obs, gamma, xi, M)
    assert np.allclose(P.sum(axis=1), 1) and np.allclose(E.sum(axis=1), 1) and np.isclose(PI.sum(), 1)

assert all(b >= a - 1e-9 for a, b in zip(history, history[1:])), "log-likelihood went DOWN"
print(f"OK  test 2: rows sum to 1 and log-likelihood never decreases "
      f"({history[0]:.1f} -> {history[-1]:.1f} over {len(history)} rounds)")
