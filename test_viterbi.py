import itertools
import numpy as np
from viterbi import viterbi, interpret_states, stationary_distribution


def brute_force(obs, P, E, PI):
    """Try every hidden path and keep the best one (only possible for tiny T)."""
    N, T = P.shape[0], len(obs)
    best_p, best_path = -1.0, None
    for path in itertools.product(range(N), repeat=T):
        p = PI[path[0]] * E[path[0], obs[0]]
        for t in range(1, T):
            p *= P[path[t - 1], path[t]] * E[path[t], obs[t]]
        if p > best_p:
            best_p, best_path = p, path
    return np.array(best_path), np.log(best_p)


# 1) random models: Viterbi must equal brute force
rng = np.random.default_rng(1)
for trial in range(200):
    N, M, T = rng.integers(2, 5), rng.integers(2, 5), rng.integers(2, 8)
    P = rng.dirichlet(np.ones(N), size=N)
    E = rng.dirichlet(np.ones(M), size=N)
    PI = rng.dirichlet(np.ones(N))
    obs = rng.integers(0, M, size=T)
    path, lp = viterbi(obs, P, E, PI)
    bf_path, bf_lp = brute_force(obs, P, E, PI)
    assert np.isclose(lp, bf_lp), (trial, lp, bf_lp)
    # compare probabilities rather than paths, because ties can be broken differently
print("OK  200 random models match brute force")

# 2) the ice-cream example from the brief (states: 0 = Hot, 1 = Cold; symbols 1, 2, 3 ice creams)
P = np.array([[0.6, 0.4],
              [0.5, 0.5]])
E = np.array([[0.2, 0.4, 0.4],      # Hot : P(1), P(2), P(3)
              [0.5, 0.4, 0.1]])     # Cold
PI = np.array([0.8, 0.2])
obs = np.array([3, 1, 3]) - 1       # symbols are 0-based indices
path, lp = viterbi(obs, P, E, PI)
print("ice cream 3,1,3 ->", ["Hot" if s == 0 else "Cold" for s in path], " prob =", round(np.exp(lp), 6))
assert list(path) == [0, 1, 0] and np.isclose(np.exp(lp), 0.0128)
print("OK  ice-cream example (hand-checked: Hot, Cold, Hot with prob 0.0128)")

# 3) very long sequence must not underflow
T = 20000
obs = rng.integers(0, 3, size=T)
P3 = rng.dirichlet(np.ones(3), size=3)
E3 = rng.dirichlet(np.ones(3), size=3)
path, lp = viterbi(obs, P3, E3, np.ones(3) / 3)
assert np.isfinite(lp) and len(path) == T
print("OK  20000-step sequence, log-prob finite:", round(lp, 1))

# 4) helpers
assert np.isclose(stationary_distribution(P).sum(), 1.0)
print(interpret_states(P, E, PI, ["1", "2", "3"], ["Hot", "Cold"]).to_string(index=False))
