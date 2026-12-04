import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
STATES = ["Sunny", "Snowy", "Rainy", "Cloudy"]
DATA_PATH = os.path.join("Data", "moscow_weather_data.csv")
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Verified MLE transition matrix for Moscow (2016-2025, 3,653 days)
P_VERIFIED = np.array([
    [0.646143, 0.073072, 0.213126, 0.067659],  # Sunny
    [0.129371, 0.686480, 0.039627, 0.144522],  # Snowy
    [0.362135, 0.049555, 0.465057, 0.123253],  # Rainy
    [0.238185, 0.232514, 0.136106, 0.393195],  # Cloudy
], dtype=float)


# ==============================================================================
# 1. DATA LOADING & TRANSITION MATRIX (R1, R2)
# ==============================================================================
def build_transition_matrix(df: pd.DataFrame, states: list[str]) -> np.ndarray:
    """Builds row-normalized transition matrix P without mutating df."""
    curr_s = df["state"].iloc[:-1].values
    next_s = df["state"].iloc[1:].values
    ct = pd.crosstab(
        pd.Series(curr_s, name="Current"),
        pd.Series(next_s, name="Next"),
    ).reindex(index=states, columns=states, fill_value=0)
    P_df = ct.div(ct.sum(axis=1), axis=0)
    return P_df.to_numpy(dtype=float)


def load_data_and_P():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        assert "state" in df.columns, "Missing 'state' column in dataset!"
        assert df["state"].isna().sum() == 0, "NaN values found in 'state' column!"
        P = build_transition_matrix(df, STATES)
        emp_freq = df["state"].value_counts(normalize=True).reindex(STATES).to_numpy()
        n_days = len(df)
        print(f"[INFO] Loaded {DATA_PATH} ({n_days} days, {n_days - 1} transitions).")
    else:
        print(f"[WARN] {DATA_PATH} not found. Using verified Moscow P matrix.")
        P = P_VERIFIED.copy()
        emp_freq = None
        n_days = 3653
    return P, emp_freq, n_days


# ==============================================================================
# 2. CORE MARKOV CHAIN CALCULATIONS (R3, R4, R5)
# ==============================================================================
def solve_steady_state(P: np.ndarray) -> np.ndarray:
    """Solves pi = pi * P subject to sum(pi) = 1."""
    n = P.shape[0]
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return pi


def absorption_analysis(P: np.ndarray, states: list[str], absorbing_state: str):
    """Dynamic canonical form reordering and absorption analysis (R5)."""
    abs_idx = states.index(absorbing_state)
    trans_indices = [i for i in range(len(states)) if i != abs_idx]
    trans_states = [states[i] for i in trans_indices]
    order = trans_indices + [abs_idx]

    # Build canonical matrix with absorbing state row = [0, ..., 0, 1]
    P_canon = P[np.ix_(order, order)].copy()
    P_canon[-1, :] = 0.0
    P_canon[-1, -1] = 1.0

    k = len(trans_indices)
    Q = P_canon[:k, :k]
    R = P_canon[:k, k:]

    # Spectral radius & invertibility checks
    eigvals_Q = np.linalg.eigvals(Q)
    spec_radius = np.max(np.abs(eigvals_Q))
    assert spec_radius < 1.0, f"Spectral radius of Q must be < 1, got {spec_radius}"
    I_minus_Q = np.eye(k) - Q
    assert np.linalg.cond(I_minus_Q) < 1e12, "I - Q is singular or ill-conditioned!"

    N = np.linalg.inv(I_minus_Q)
    B = N @ R
    t = N @ np.ones(k)
    return trans_states, P_canon, Q, R, N, B, t


def monte_carlo_first_passage(P: np.ndarray, start_idx: int, target_idx: int,
                              n_runs: int = 50_000, seed: int = 42) -> float:
    """Validates expected absorption time t via Monte Carlo simulation."""
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(P, axis=1)
    total_steps = 0
    for _ in range(n_runs):
        state = start_idx
        steps = 0
        while state != target_idx:
            u = rng.random()
            state = int(np.searchsorted(cdf[state], u))
            steps += 1
        total_steps += steps
    return total_steps / n_runs


# ==============================================================================
# 3. VALIDATION & UNIT TESTS SUITE (RAMADAN'S TASK)
# ==============================================================================
def run_all_tests(P, pi_0, pi, P_canon, Q, N, B, t, mc_t):
    print("\n" + "=" * 60)
    print("RUNNING VALIDATION & UNIT TESTS")
    print("=" * 60)

    # Test 1: Stochastic matrix properties (Row-sum validation)
    assert P.ndim == 2 and P.shape[0] == P.shape[1], "P must be square"
    assert np.all((P >= 0) & (P <= 1)), "Entries of P must be in [0, 1]"
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6), "Every row of P must sum to 1"
    print("[PASS] 1. P is square, entries in [0, 1], all row sums == 1.0")

    # Test 2: Tiny hand-made sequence test for build_transition_matrix
    toy_df = pd.DataFrame({"state": ["Sunny", "Rainy", "Sunny", "Sunny"]})
    toy_P = build_transition_matrix(toy_df, ["Sunny", "Rainy"])
    expected_toy_P = np.array([[0.5, 0.5], [1.0, 0.0]])
    assert np.allclose(toy_P, expected_toy_P), "build_transition_matrix failed toy test!"
    print("[PASS] 2. Transition matrix builder verified on hand-made sequence")

    # Test 3: Chapman-Kolmogorov identity (P^2 * P == P^3)
    P2 = np.linalg.matrix_power(P, 2)
    P3 = np.linalg.matrix_power(P, 3)
    assert np.allclose(P2 @ P, P3, atol=1e-10), "Chapman-Kolmogorov failed!"
    print("[PASS] 3. Chapman-Kolmogorov identity (P^2 * P == P^3) holds")

    # Test 4: n-step distributions sum to 1
    for n in [1, 2, 3, 10, 100]:
        dist = pi_0 @ np.linalg.matrix_power(P, n)
        assert np.isclose(dist.sum(), 1.0, atol=1e-6), f"pi_0 * P^{n} does not sum to 1"
    print("[PASS] 4. All n-step state distributions sum to 1.0")

    # Test 5: Steady-state properties & left eigenvector agreement
    assert np.all(pi >= 0) and np.isclose(pi.sum(), 1.0, atol=1e-8), "Invalid steady state pi"
    assert np.allclose(pi @ P, pi, atol=1e-8), "pi * P != pi"
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx_1 = np.argmin(np.abs(eigvals - 1.0))
    pi_eig = np.real(eigvecs[:, idx_1])
    pi_eig = pi_eig / pi_eig.sum()
    assert np.allclose(pi, pi_eig, atol=1e-6), "pi does not match left eigenvector"
    print("[PASS] 5. Steady state pi satisfies pi*P = pi and matches left eigenvector")

    # Test 6: Every row of P^100 equals pi (Ergodicity / Convergence check)
    P100 = np.linalg.matrix_power(P, 100)
    assert np.allclose(P100, np.tile(pi, (len(STATES), 1)), atol=1e-6), "Rows of P^100 != pi"
    print("[PASS] 6. Every row of P^100 converges to steady state pi")

    # Test 7: Canonical form & Absorption checks
    assert np.allclose(P_canon[-1, :], [0, 0, 0, 1]), "Absorbing row is not [0, 0, 0, 1]"
    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-8), "Absorption probabilities B do not sum to 1"
    assert np.allclose(N.sum(axis=1), t, atol=1e-8), "t does not match row sums of N"
    print("[PASS] 7. Canonical form, B row sums == 1, and t == row sums of N")

    # Test 8: Monte Carlo cross-validation (within 2.5% tolerance)
    rel_err = np.abs(t - mc_t) / t
    assert np.all(rel_err < 0.025), f"Monte Carlo mismatch: {rel_err}"
    print(f"[PASS] 8. Analytical t matches Monte Carlo simulation (max rel err: {rel_err.max():.2%})")
    print("=" * 60 + "\n")


# ==============================================================================
# 4. FIGURE GENERATION (5 REPORT-READY FIGURES)
# ==============================================================================
def plot_transition_diagram(P: np.ndarray, states: list[str], save_path: str):
    """Figure 1: State-Transition Diagram with edge weights (Required by R2)."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")

    positions = {
        0: (-0.85,  0.75),  # Sunny
        1: ( 0.85,  0.75),  # Snowy
        2: ( 0.85, -0.75),  # Rainy
        3: (-0.85, -0.75),  # Cloudy
    }
    colors = ["#F4B942", "#7FB3D5", "#4A90E2", "#95A5A6"]
    radius = 0.24

    # Draw nodes
    for i, name in enumerate(states):
        x, y = positions[i]
        circle = Circle((x, y), radius, facecolor=colors[i], edgecolor="#2C3E50", lw=2.2, zorder=4)
        ax.add_patch(circle)
        ax.text(x, y, name, ha="center", va="center", fontsize=12, fontweight="bold", color="#1A1A1A", zorder=5)

    # Draw self-loops & directed edges
    for i in range(len(states)):
        x1, y1 = positions[i]
        for j in range(len(states)):
            prob = P[i, j]
            if i == j:
                # Self-loop positioned outward
                dx = -0.32 if x1 < 0 else 0.32
                dy =  0.32 if y1 > 0 else -0.32
                loop = FancyArrowPatch(
                    (x1 + dx * 0.45, y1 + (0.22 if y1 > 0 else -0.22)),
                    (x1 + (0.22 if x1 > 0 else -0.22), y1 + dy * 0.45),
                    connectionstyle="arc3,rad=1.6" if (x1 * y1 > 0) else "arc3,rad=-1.6",
                    arrowstyle="-|>,head_length=6,head_width=4",
                    color="#34495E", lw=1.6, zorder=2
                )
                ax.add_patch(loop)
                ax.text(x1 + dx * 1.15, y1 + dy * 1.15, f"{prob:.3f}",
                        ha="center", va="center", fontsize=9.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#BDC3C7", alpha=0.9))
            else:
                x2, y2 = positions[j]
                vec = np.array([x2 - x1, y2 - y1])
                dist = np.linalg.norm(vec)
                u = vec / dist
                start = np.array([x1, y1]) + u * radius
                end = np.array([x2, y2]) - u * radius

                rad = 0.18
                arrow = FancyArrowPatch(
                    tuple(start), tuple(end),
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>,head_length=6,head_width=3.5",
                    color="#2C3E50", lw=0.8 + 2.5 * prob, alpha=0.85, zorder=2
                )
                ax.add_patch(arrow)

                # Label offset perpendicular to edge
                mid = (start + end) / 2
                perp = np.array([-u[1], u[0]])
                label_pos = mid + perp * (0.16 if dist < 1.9 else 0.22)
                ax.text(label_pos[0], label_pos[1], f"{prob:.3f}",
                        ha="center", va="center", fontsize=8.5, color="#1A1A1A",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)

    ax.set_title("State-Transition Diagram — Moscow Weather Markov Chain", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_heatmap(P: np.ndarray, states: list[str], save_path: str):
    """Figure 2: Annotated Heatmap of Transition Matrix P."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(P, cmap="Blues", vmin=0, vmax=0.75)
    ax.set_xticks(range(len(states)))
    ax.set_yticks(range(len(states)))
    ax.set_xticklabels(states, fontsize=11)
    ax.set_yticklabels(states, fontsize=11)
    ax.set_xlabel("Next Day State (t + 1)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Current Day State (t)", fontsize=11, fontweight="bold")
    ax.set_title("Transition Probability Matrix P (Moscow, 2016–2025)", fontsize=12, fontweight="bold", pad=12)

    for i in range(len(states)):
        for j in range(len(states)):
            val = P[i, j]
            color = "white" if val > 0.4 else "black"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=color, fontsize=10.5, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Probability")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_convergence(P: np.ndarray, pi_0: np.ndarray, pi: np.ndarray, states: list[str], save_path: str):
    """Figure 3: Convergence of pi_0 * P^n to steady state pi."""
    steps = np.arange(0, 21)
    dists = np.array([pi_0 @ np.linalg.matrix_power(P, n) for n in steps])
    colors = ["#E69F00", "#56B4E9", "#0072B2", "#7F8C8D"]

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, name in enumerate(states):
        ax.plot(steps, dists[:, i], marker="o", markersize=4, lw=2, color=colors[i], label=f"{name} ($\\pi_{{{name}}}={pi[i]:.4f}$)")
        ax.axhline(pi[i], color=colors[i], linestyle="--", alpha=0.5, lw=1.2)

    ax.set_title("Convergence of State Distribution $\\pi_0 P^n$ to Steady State $\\pi$", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Number of Steps (Days, $n$)", fontsize=11)
    ax.set_ylabel("State Probability", fontsize=11)
    ax.set_xticks(range(0, 21, 2))
    ax.set_ylim(0, 0.48)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_steady_state(pi: np.ndarray, emp_freq, states: list[str], save_path: str):
    """Figure 4: Steady-State Distribution vs Empirical Frequencies."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(states))
    width = 0.35

    if emp_freq is not None:
        b1 = ax.bar(x - width / 2, pi, width, label="Steady State ($\\pi$)", color="#2E86C1")
        b2 = ax.bar(x + width / 2, emp_freq, width, label="Empirical Frequency (10 yrs)", color="#85C1E9")
        bars = [b1, b2]
    else:
        b1 = ax.bar(x, pi, width=0.5, label="Steady State ($\\pi$)", color="#2E86C1")
        bars = [b1]

    for group in bars:
        for bar in group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2%}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=11)
    ax.set_ylabel("Proportion of Days", fontsize=11)
    ax.set_ylim(0, 0.48)
    ax.set_title("Long-Run Steady-State Proportions ($\\pi$)", fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_absorption(trans_states: list[str], t: np.ndarray, mc_t: np.ndarray, save_path: str):
    """Figure 5: Expected Days Until First Rainy Day (Analytical vs Monte Carlo)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(trans_states))
    width = 0.35

    b1 = ax.bar(x - width / 2, t, width, label="Analytical ($t = N \\cdot \\mathbf{1}$)", color="#1F618D")
    b2 = ax.bar(x + width / 2, mc_t, width, label="Monte Carlo (50,000 runs)", color="#5DADE2")

    for group in [b1, b2]:
        for bar in group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f} d", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(trans_states, fontsize=11)
    ax.set_ylabel("Expected Number of Days", fontsize=11)
    ax.set_ylim(0, max(t.max(), mc_t.max()) + 1.5)
    ax.set_title("Expected Days Until First Rainy Day (Absorbing State = Rainy)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    P, emp_freq, n_days = load_data_and_P()

    print("\n--- R2: Transition Matrix P ---")
    print(pd.DataFrame(P, index=STATES, columns=STATES).round(6))

    # R3: n-step behavior (Uniform initial distribution: maximum entropy / uninformative prior)
    pi_0 = np.full(len(STATES), 1.0 / len(STATES))
    print("\n--- R3: n-Step State Distributions (pi_0 * P^n) ---")
    for n in [2, 3, 100]:
        Pn = np.linalg.matrix_power(P, n)
        dist = pi_0 @ Pn
        print(f"n = {n:3d}: " + ", ".join(f"{s}: {v:.4f}" for s, v in zip(STATES, dist)))

    print("\n--- R3: Selected n-Step Transition Probabilities (P^2 & P^3) ---")
    P2 = np.linalg.matrix_power(P, 2)
    P3 = np.linalg.matrix_power(P, 3)
    print(f"P^2(Sunny -> Rainy) = {P2[0, 2]:.4f} | P^2(Sunny -> Sunny) = {P2[0, 0]:.4f}")
    print(f"P^3(Snowy -> Rainy) = {P3[1, 2]:.4f} | P^3(Rainy -> Sunny) = {P3[2, 0]:.4f}")

    # R4: Steady state
    pi = solve_steady_state(P)
    recurrence = 1.0 / pi
    print("\n--- R4: Steady-State Distribution (pi) & Mean Recurrence Time (1/pi) ---")
    for s, p_val, rec in zip(STATES, pi, recurrence):
        print(f"{s:7s}: pi = {p_val:.4f} ({p_val*100:5.2f}%) | Mean recurrence = {rec:.2f} days")

    # R5: Absorption analysis (Rainy absorbing)
    trans_states, P_canon, Q, R, N, B, t = absorption_analysis(P, STATES, "Rainy")
    rainy_idx = STATES.index("Rainy")
    mc_t = np.array([
        monte_carlo_first_passage(P, STATES.index(s), rainy_idx, n_runs=50_000)
        for s in trans_states
    ])

    print("\n--- R5: Absorption Analysis (Target = Rainy) ---")
    print("Fundamental Matrix N = (I - Q)^-1:")
    print(pd.DataFrame(N, index=trans_states, columns=trans_states).round(4))
    print("\nExpected Days Until First Rainy Day (t = N * 1):")
    for s, t_val, mc_val in zip(trans_states, t, mc_t):
        print(f"From {s:7s}: Analytical = {t_val:.4f} days | Monte Carlo = {mc_val:.4f} days | B = 1.0000")

    # Run all validations
    run_all_tests(P, pi_0, pi, P_canon, Q, N, B, t, mc_t)

    # Generate all 5 figures
    plot_transition_diagram(P, STATES, os.path.join(FIG_DIR, "fig1_transition_diagram.png"))
    plot_heatmap(P, STATES, os.path.join(FIG_DIR, "fig2_transition_heatmap.png"))
    plot_convergence(P, pi_0, pi, STATES, os.path.join(FIG_DIR, "fig3_convergence.png"))
    plot_steady_state(pi, emp_freq, STATES, os.path.join(FIG_DIR, "fig4_steady_state.png"))
    plot_absorption(trans_states, t, mc_t, os.path.join(FIG_DIR, "fig5_absorption_analysis.png"))
    print(f"[DONE] All 5 figures saved successfully in './{FIG_DIR}/'.")


if __name__ == "__main__":
    main()