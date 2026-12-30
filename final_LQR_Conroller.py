"""
Energy-aware discrete-time LQR for the 12-state linear quadrotor model.

State:
    x = [x, y, z, vx, vy, vz, phi, theta, psi, w1, w2, w3]
Input:
    u = [delta_u_p, tau1, tau2, tau3]

delta_u_p is the collective-thrust deviation from hover (mg), not total thrust.

Objective:
    J = sum_k (x_k - x_ref)' Q (x_k - x_ref) + u_k' R u_k

The normalized control-effort metric reported here is an energy proxy.
"""

import argparse
import os
import numpy as np
import pandas as pd
import scipy.linalg as sla
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

G = 9.81
M_TRUE = 0.65
J_TRUE = np.array([0.030, 0.025, 0.045])

STATE_NAMES = [
    "x", "y", "z", "vx", "vy", "vz",
    "phi", "theta", "psi", "w1", "w2", "w3"
]
INPUT_NAMES = [
    "delta_u_p_N", "tau1_Nm", "tau2_Nm", "tau3_Nm"
]


# ============================================================
# 2. CONTINUOUS-TIME LINEAR QUADROTOR MODEL
# ============================================================

def make_matrices(mass=M_TRUE, inertias=J_TRUE):
    """Return continuous-time A (12x12) and B (12x4)."""
    A = np.zeros((12, 12))
    B = np.zeros((12, 4))

    # Position derivatives
    A[0, 3] = 1.0
    A[1, 4] = 1.0
    A[2, 5] = 1.0

    # Small-angle translational dynamics
    A[3, 7] = G
    A[4, 6] = -G

    # Euler-angle derivatives
    A[6, 9] = 1.0
    A[7, 10] = 1.0
    A[8, 11] = 1.0

    # Incremental thrust and body torques
    B[5, 0] = 1.0 / mass
    B[9, 1] = 1.0 / inertias[0]
    B[10, 2] = 1.0 / inertias[1]
    B[11, 3] = 1.0 / inertias[2]

    return A, B


# ============================================================
# 3. EXACT ZERO-ORDER-HOLD DISCRETIZATION
# ============================================================

def discretize(A, B, dt):
    """Exact ZOH discretization using an augmented matrix exponential."""
    n, m = B.shape
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n] = A
    augmented[:n, n:] = B

    exp_augmented = sla.expm(augmented * dt)
    Ad = exp_augmented[:n, :n]
    Bd = exp_augmented[:n, n:]
    return Ad, Bd


# ============================================================
# 4. ENERGY-AWARE Q AND R WEIGHTS
# ============================================================

def energy_weights(rho=10.0):
    """
    Bryson-style scaling.

    Q_ii = 1 / (maximum acceptable state error)^2
    R_ii = rho / (maximum nominal control)^2

    Larger rho penalizes control effort more strongly. This usually reduces
    control activity but increases tracking/settling time.

    The limits below are design assumptions and should be replaced by
    verified physical limits for the actual UAV.
    """
    if rho <= 0:
        raise ValueError("rho must be positive.")

    x_max = np.array([
        0.5, 0.5, 0.5,       # position error [m]
        1.0, 1.0, 1.0,       # velocity error [m/s]
        0.20, 0.20, 0.30,    # attitude error [rad]
        1.0, 1.0, 1.0        # body rates [rad/s]
    ])

    u_max = np.array([
        3.0,     # incremental thrust [N]
        0.05,    # roll torque [Nm]
        0.05,    # pitch torque [Nm]
        0.05     # yaw torque [Nm]
    ])

    Q = np.diag(1.0 / x_max**2)
    R = rho * np.diag(1.0 / u_max**2)
    return Q, R, u_max


# ============================================================
# 5. CONTROLLABILITY AND LQR DESIGN
# ============================================================

def check_controllability(Ad, Bd):
    n = Ad.shape[0]
    ctrb = np.hstack([
        np.linalg.matrix_power(Ad, i) @ Bd for i in range(n)
    ])
    rank = np.linalg.matrix_rank(ctrb)
    print(f"Controllability rank: {rank}/{n}")

    if rank < n:
        raise RuntimeError(
            "The discrete-time system is not fully controllable. "
            "Check the model and sampling time."
        )
    return rank


def design_lqr(Ad, Bd, Q, R):
    """Solve the discrete algebraic Riccati equation and return K, P, poles."""
    P = sla.solve_discrete_are(Ad, Bd, Q, R)

    # u[k] = -K (x[k] - x_ref)
    K = np.linalg.solve(
        R + Bd.T @ P @ Bd,
        Bd.T @ P @ Ad
    )

    closed_loop = Ad - Bd @ K
    poles = np.linalg.eigvals(closed_loop)
    spectral_radius = np.max(np.abs(poles))

    print(f"Maximum closed-loop pole magnitude: {spectral_radius:.8f}")

    if spectral_radius >= 1.0:
        raise RuntimeError(
            "The unconstrained discrete-time closed loop is not asymptotically stable."
        )

    return K, P, poles


# ============================================================
# 6. REFERENCE AND INITIAL CONDITION
# ============================================================

def make_reference():
    """
    Reference from the supplied design:
    hover at (1, 1, 1.5) m with yaw = 0.3 rad.
    All velocities, roll/pitch, and body rates are zero.

    Since delta_u_p is thrust deviation from hover, u_ref = 0.
    """
    x_ref = np.zeros(12)
    x_ref[[0, 1, 2, 8]] = [1.0, 1.0, 1.5, 0.3]
    u_ref = np.zeros(4)
    return x_ref, u_ref


def make_initial_state():
    """Start from rest at the origin, matching the supplied reference code."""
    return np.zeros(12)


# ============================================================
# 7. CLOSED-LOOP SIMULATION
# ============================================================

def simulate(
    Ad, Bd, K, x0, x_ref, u_ref, dt, duration, u_max,
    saturation_factor=2.0
):
    """
    Simulate the true plant using direct full-state feedback.

    The controller is designed using the unconstrained LQR model. Saturation
    is then applied to the commanded input. Therefore, the closed-loop pole
    test is for the unconstrained system; saturation must also be checked
    from the simulation.
    """
    N = int(round(duration / dt))

    X = np.zeros((N + 1, 12))
    U = np.zeros((N, 4))
    X[0] = np.asarray(x0, dtype=float)

    saturation_count = 0

    for k in range(N):
        # Direct state feedback; no state estimator or Kalman Filter.
        x_feedback = X[k]

        # Reference tracking feedback
        u_command = u_ref - K @ (x_feedback - x_ref)

        # Assumed actuator limits (2 x nominal limits, as in supplied code)
        u_limit = saturation_factor * u_max
        u_applied = np.clip(u_command, -u_limit, u_limit)

        if not np.allclose(u_command, u_applied, atol=1e-12):
            saturation_count += 1

        # True plant propagation
        X[k + 1] = Ad @ X[k] + Bd @ u_applied
        U[k] = u_applied

    t = np.arange(N + 1) * dt

    return t, X, U, saturation_count


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

def evaluate(t, X, U, x_ref, dt, u_max, settling_tolerance=0.05):
    """
    settling_time_s is based on 3D position error staying within tolerance
    for the remainder of the simulation. If it never settles, NaN is returned.
    """
    error = X - x_ref
    position_error = np.linalg.norm(error[:, :3], axis=1)

    within = position_error <= settling_tolerance
    settling_time = np.nan

    # First sample after which all remaining samples stay inside tolerance
    for i in range(len(t)):
        if np.all(within[i:]): 
            settling_time = float(t[i])
            break

    normalized_u = U / u_max

    # Normalized squared control effort: a proxy, not joules
    control_energy_norm = np.sum(normalized_u**2) * dt

    # Dimensional squared-input integrals
    thrust_effort = np.sum(U[:, 0]**2) * dt
    torque_effort = np.sum(U[:, 1:]**2) * dt

    # Position integral squared error
    position_ise = np.sum(error[:-1, :3]**2) * dt

    return {
        "settling_time_s": settling_time,
        "control_energy_norm": control_energy_norm,
        "thrust_effort_N2_s": thrust_effort,
        "torque_effort_Nm2_s": torque_effort,
        "peak_thrust_deviation_N": np.max(np.abs(U[:, 0])),
        "position_ISE_m2_s": position_ise,
        "final_position_error_m": position_error[-1],
        "final_attitude_error_rad": np.linalg.norm(error[-1, 6:9])
    }


# ============================================================
# 9. SAVE TABLES AND PLOTS
# ============================================================

def save_outputs(out_dir, t, X, U, K, Q, R, metrics, sweep):
    os.makedirs(out_dir, exist_ok=True)

    pd.DataFrame(
        np.column_stack([t, X]),
        columns=["time_s"] + STATE_NAMES
    ).to_csv(os.path.join(out_dir, "lqr_states.csv"), index=False)

    pd.DataFrame(
        np.column_stack([t[:-1], U]),
        columns=["time_s"] + INPUT_NAMES
    ).to_csv(os.path.join(out_dir, "lqr_control_inputs.csv"), index=False)

    pd.DataFrame(
        K, index=INPUT_NAMES, columns=STATE_NAMES
    ).to_csv(os.path.join(out_dir, "K_gain.csv"))

    pd.DataFrame(Q, index=STATE_NAMES, columns=STATE_NAMES).to_csv(
        os.path.join(out_dir, "Q_matrix.csv")
    )
    pd.DataFrame(R, index=INPUT_NAMES, columns=INPUT_NAMES).to_csv(
        os.path.join(out_dir, "R_matrix.csv")
    )

    pd.DataFrame([metrics]).to_csv(
        os.path.join(out_dir, "lqr_metrics.csv"), index=False
    )
    sweep.to_csv(os.path.join(out_dir, "rho_sweep.csv"), index=False)


def make_plots(out_dir, t, X, U, x_ref, u_max, sweep):
    # Position response
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for j, name in enumerate(["x", "y", "z"]):
        ax[j].plot(t, X[:, j], label="LQR response")
        ax[j].axhline(x_ref[j], linestyle="--", label="Reference")
        ax[j].set_ylabel(f"{name} [m]")
        ax[j].grid(alpha=0.3)
        ax[j].legend()
    ax[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "position_tracking.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))

    for j, name in enumerate(["x", "y", "z"]):
        ax.plot(t, X[:, j], label=f"{name} - LQR response")
        ax.axhline(x_ref[j], linestyle="--", alpha=0.5)
    
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position [m]")  
    ax.set_title("Position Tracking")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "combine_position_tracking.png"), dpi=150)
    plt.close(fig)  

    # Attitude response
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for j, name in enumerate(["phi", "theta", "psi"]):
        idx = 6 + j
        ax[j].plot(t, X[:, idx], label="LQR response")
        ax[j].axhline(x_ref[idx], linestyle="--", label="Reference")
        ax[j].set_ylabel(f"{name} [rad]")
        ax[j].grid(alpha=0.3)
        ax[j].legend()
    ax[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attitude_tracking.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))

    for j, name in enumerate(["phi", "theta", "psi"]):
        idx = 6 + j
        ax.plot(t, X[:, idx], label=f"{name} - LQR response")
        ax.axhline(x_ref[idx], linestyle="--", alpha=0.5)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Attitude [rad]")
    ax.set_title("Attitude Tracking")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "combine_attitude_tracking.png"), dpi=150)
    plt.close(fig)

    # Control inputs
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for j, name in enumerate(INPUT_NAMES):
        ax[j].plot(t[:-1], U[:, j] / u_max[j], label=name)
        ax[j].axhline(0.0, color="gray", linewidth=0.7)
        ax[j].set_ylabel("u / u_max")
        ax[j].grid(alpha=0.3)
        ax[j].legend()
    ax[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "control_inputs_normalized.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for j, name in enumerate(INPUT_NAMES):
        ax.plot(t[:-1], U[:, j] / u_max[j], label=name)
        ax.axhline(0.0, color="gray", linewidth=0.7)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("u / u_max")
    ax.set_title("control_inputs_normalized")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "combine_control_inputs_normalized.png"), dpi=150)
    plt.close(fig)    

    # Energy / settling-time trade-off
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.semilogx(
        sweep["rho"], sweep["control_energy_norm"],
        "o-", label="Normalized control effort"
    )
    ax1.set_xlabel("rho (control penalty multiplier)")
    ax1.set_ylabel("Normalized control-effort integral")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.semilogx(
        sweep["rho"], sweep["settling_time_s"],
        "s--", label="Settling time"
    )
    ax2.set_ylabel("Settling time [s]")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "energy_speed_tradeoff.png"), dpi=150)
    plt.close(fig)


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Energy-aware discrete-time LQR for a linear quadrotor"
    )
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--T", type=float, default=10.0)
    parser.add_argument("--rho", type=float, default=10.0)
    parser.add_argument("--out", type=str, default="lqr_results")
    parser.add_argument("--saturation_factor", type=float, default=2.0)
    args = parser.parse_args()

    if args.dt <= 0 or args.T <= 0:
        raise ValueError("dt and T must be positive.")

    os.makedirs(args.out, exist_ok=True)

    # Model and exact discretization
    A, B = make_matrices()
    Ad, Bd = discretize(A, B, args.dt)

    print("\nQUADROTOR ENERGY-AWARE LQR")
    print("--------------------------")
    print(f"dt = {args.dt} s | duration = {args.T} s")
    print(f"mass = {M_TRUE} kg | inertias = {J_TRUE}")

    check_controllability(Ad, Bd)

    # Desired reference and initial condition from supplied code
    x_ref, u_ref = make_reference()
    x0 = make_initial_state()

    # Design selected rho
    Q, R, u_max = energy_weights(args.rho)
    K, P, poles = design_lqr(Ad, Bd, Q, R)

    print(f"\nrho = {args.rho}")
    print(f"Maximum closed-loop pole magnitude = {np.max(np.abs(poles)):.8f}")
    print("Reference state:", x_ref)

    # Main closed-loop run
    t, X, U, saturation_count = simulate(
        Ad, Bd, K, x0, x_ref, u_ref,
        args.dt, args.T, u_max,
        saturation_factor=args.saturation_factor
    )

    metrics = evaluate(t, X, U, x_ref, args.dt, u_max)
    metrics["saturation_samples"] = saturation_count
    metrics["rho"] = args.rho
    metrics["max_closed_loop_pole"] = np.max(np.abs(poles))

    print("\nMAIN RUN METRICS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    # rho sweep: isolate the effect of control penalty
    sweep_rows = []
    rho_values = [0.1, 1.0, 10.0, 100.0, 1000.0]

    for rho in rho_values:
        Qs, Rs, umax_s = energy_weights(rho)
        Ks, _, ps = design_lqr(Ad, Bd, Qs, Rs)

        ts, Xs, Us, sat_s = simulate(
            Ad, Bd, Ks, x0, x_ref, u_ref,
            args.dt, args.T, umax_s,
            saturation_factor=args.saturation_factor
        )

        row = evaluate(ts, Xs, Us, x_ref, args.dt, umax_s)
        row["rho"] = rho
        row["max_closed_loop_pole"] = np.max(np.abs(ps))
        row["saturation_samples"] = sat_s
        sweep_rows.append(row)

    sweep = pd.DataFrame(sweep_rows)
    print("\nRHO / ENERGY / PERFORMANCE TRADE-OFF")
    print(sweep.round(5).to_string(index=False))

    # Save outputs
    save_outputs(
        args.out, t, X, U, K, Q, R, metrics, sweep
    )
    make_plots(args.out, t, X, U, x_ref, u_max, sweep)

    print(f"\nAll results saved in: {args.out}")


if __name__ == "__main__":
    main()
