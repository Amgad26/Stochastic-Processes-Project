import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Baum_Welch import baum_welch

try:
    from hmmlearn.hmm import CategoricalHMM
    HAS_HMMLEARN = True
except ImportError:
    HAS_HMMLEARN = False

# R7: run Baum-Welch from several starting points and compare the results
# R4: compare our implementation against hmmlearn (comparison only)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)

N, M = 3, 3
LABELS = {"cold": 0, "mild": 1, "warm": 2}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data", "berlin_temp_data.csv")


def load_obs(path=DATA_PATH):
    # temp_class is already discretized into cold / mild / warm
    df = pd.read_csv(path)
    return df["temp_class"].str.strip().str.lower().map(LABELS).to_numpy(dtype=int)


def random_init(N, M, seed):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(N), size=N)
    E = rng.dirichlet(np.ones(M), size=N)
    PI = rng.dirichlet(np.ones(N))
    return P, E, PI


def structured_init(N, M):
    # state i leans towards symbol i (cold -> warm), and states tend to stay put
    P = np.full((N, N), 0.4 / (N - 1))
    np.fill_diagonal(P, 0.6)
    centers = np.linspace(0, M - 1, N)
    E = np.exp(-(np.arange(M)[None, :] - centers[:, None]) ** 2)
    E = E / E.sum(axis=1, keepdims=True)
    PI = np.ones(N) / N
    return P, E, PI


def sort_states(P, E, PI):
    # hidden states have no fixed order, so sort them by their mean emission symbol
    # before comparing two runs
    order = np.argsort(E @ np.arange(E.shape[1]))
    return P[np.ix_(order, order)], E[order], PI[order]


def run_ours(obs, init, max_iter=500, tol=1e-6):
    P, E, PI = init
    P_f, E_f, PI_f, ll = baum_welch(obs, P, E, PI, max_iter=max_iter, tol=tol)
    P_f, E_f, PI_f = sort_states(P_f, E_f, PI_f)
    return P_f, E_f, PI_f, ll


def run_hmmlearn(obs, init, max_iter=500, tol=1e-6):
    P, E, PI = init
    model = CategoricalHMM(n_components=len(PI), n_iter=max_iter, tol=tol,
                           init_params="", params="ste")
    # same starting point as our run, otherwise the comparison is not fair
    model.startprob_ = PI.copy()
    model.transmat_ = P.copy()
    model.emissionprob_ = E.copy()

    X = np.asarray(obs, dtype=int).reshape(-1, 1)
    model.fit(X)
    P_h, E_h, PI_h = sort_states(model.transmat_, model.emissionprob_, model.startprob_)
    n_iter = len(model.monitor_.history)
    return P_h, E_h, PI_h, model.score(X), n_iter


def compare(obs, inits, max_iter=500, tol=1e-6):
    if not HAS_HMMLEARN:
        print("hmmlearn is not installed (pip install hmmlearn), "
              "so only our implementation is run")

    ours, theirs = {}, {}
    rows = []

    for name, init in inits.items():
        ours[name] = run_ours(obs, init, max_iter, tol)
        ll_o = ours[name][3]
        row = {"init": name, "LL ours": ll_o[-1], "iters ours": len(ll_o)}

        if HAS_HMMLEARN:
            theirs[name] = run_hmmlearn(obs, init, max_iter, tol)
            P_o, E_o, PI_o, _ = ours[name]
            P_h, E_h, PI_h, ll_h, it_h = theirs[name]
            row.update({
                "LL hmmlearn": ll_h,
                "iters hmmlearn": it_h,
                "max |dP|": np.abs(P_o - P_h).max(),
                "max |dE|": np.abs(E_o - E_h).max(),
                "max |dPI|": np.abs(PI_o - PI_h).max(),
            })
        rows.append(row)

    return ours, theirs, pd.DataFrame(rows).set_index("init")


def plot_runs(ours):
    plt.figure(figsize=(8, 4))
    for name, (_, _, _, ll) in ours.items():
        plt.plot(range(1, len(ll) + 1), ll, label=name)
    plt.xlabel("iteration")
    plt.ylabel("log-likelihood")
    plt.title("Baum-Welch from different initializations")
    plt.legend()
    plt.tight_layout()
    # plt.savefig(os.path.join(BASE_DIR, "Other/ll_curves.png"), dpi=150)
    plt.show()


def final_params(ours, name):
    P, E, PI, _ = ours[name]
    print(f"--- {name} ---")
    print("P =\n", np.round(P, 4))
    print("E =\n", np.round(E, 4))
    print("PI =", np.round(PI, 4))


if __name__ == "__main__":
    obs = load_obs()
    print("length:", len(obs), "| symbols:", np.unique(obs, return_counts=True))

    inits = {"structured": structured_init(N, M)}
    for seed in range(1, 6):
        inits[f"seed{seed}"] = random_init(N, M, seed)

    ours, theirs, table = compare(obs, inits)
    print(table.round(6))
    final_params(ours, "structured")
    plot_runs(ours)
