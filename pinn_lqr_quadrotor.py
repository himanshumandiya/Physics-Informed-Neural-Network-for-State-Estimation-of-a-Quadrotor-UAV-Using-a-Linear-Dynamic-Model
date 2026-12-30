"""
Integrated PINN parameter estimation + energy-aware discrete-time LQR
for the 12-state linearized quadrotor model.

PINN:
  Inputs  = normalized time + Fourier features + initial measured pose
            + four control inputs
  Outputs = six pose variables [x,y,z,phi,theta,psi]
  Velocities/rates are obtained by differentiating pose with respect to time.
  Trainable physical parameters = [mass, Jx, Jy, Jz].

LQR:
  The PINN-estimated parameters construct A_hat, B_hat.
  Exact ZOH discretization and discrete-time LQR produce K_hat.
  In simulation, the controller is tested on a plant using the known
  simulation parameters (M_PLANT, J_PLANT), while feedback uses the
  simulated full state. This is an ideal full-state-feedback simulation,
  not a real-hardware state estimator.

"""

import argparse
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


# ============================================================
# 1. CONSTANTS AND STATE DEFINITIONS
# ============================================================

G = 9.81

# Simulation plant parameters. Used only to create a known benchmark plant.
# The LQR controller itself is designed with PINN-estimated parameters.
M_PLANT = 0.65
J_PLANT = np.array([0.030, 0.025, 0.045], dtype=float)
TRUE_THETA = np.r_[M_PLANT, J_PLANT]

STATE_NAMES = [
    "x", "y", "z", "vx", "vy", "vz",
    "phi", "theta", "psi", "w1", "w2", "w3"
]
INPUT_NAMES = ["delta_u_p_N", "tau1_Nm", "tau2_Nm", "tau3_Nm"]
POSE_IDX = np.array([0, 1, 2, 6, 7, 8])
RATE_IDX = np.array([3, 4, 5, 9, 10, 11])
POSE_NAMES = ["x", "y", "z", "phi", "theta", "psi"]
MEAS_COLS = [
    "x_meas", "y_meas", "z_meas",
    "phi_meas", "theta_meas", "psi_meas"
]
INPUT_COLS = ["delta_u_p", "tau1", "tau2", "tau3"]
MEAS_STD = np.array([0.04, 0.04, 0.04, 0.012, 0.012, 0.012])


# ============================================================
# 2. LINEAR QUADROTOR MODEL
# ============================================================

def make_matrices(mass, inertias):
    """Continuous-time 12-state linearized model."""
    if mass <= 0 or np.any(np.asarray(inertias) <= 0):
        raise ValueError("Mass and all moments of inertia must be positive.")

    A = np.zeros((12, 12), dtype=float)
    B = np.zeros((12, 4), dtype=float)

    # Position derivatives
    A[0, 3] = 1.0
    A[1, 4] = 1.0
    A[2, 5] = 1.0

    # Small-angle translational dynamics
    A[3, 7] = G
    A[4, 6] = -G

    # Euler-angle derivatives (small-angle approximation)
    A[6, 9] = 1.0
    A[7, 10] = 1.0
    A[8, 11] = 1.0

    # Incremental thrust and body torques
    B[5, 0] = 1.0 / mass
    B[9, 1] = 1.0 / inertias[0]
    B[10, 2] = 1.0 / inertias[1]
    B[11, 3] = 1.0 / inertias[2]

    return A, B


def discretize_zoh(A, B, dt):
    """Exact zero-order-hold discretization."""
    n, m = B.shape
    aug = np.zeros((n + m, n + m), dtype=float)
    aug[:n, :n] = A
    aug[:n, n:] = B
    exp_aug = sla.expm(aug * dt)
    return exp_aug[:n, :n], exp_aug[:n, n:]


# ============================================================
# 3. DATA LOADING
# ============================================================

def load_dataset(csv_path):
    """Load the complete CSV as one continuous dataset for a single PINN fit.

    The mission column is metadata only. It is not grouped, filtered, or used
    to create separate training runs. If a split column exists, all its rows
    are included as requested by the user.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["t"] + STATE_NAMES + INPUT_COLS + MEAS_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required CSV columns: " + ", ".join(missing))

    # Keep the original mission values only for labeling output samples.
    mission_values = (
        df["mission"].to_numpy() if "mission" in df.columns
        else np.full(len(df), np.nan)
    )

    # Preserve source row order. A single trajectory must have strictly
    # increasing time; do not silently stitch/reset separate time sequences.
    t = df["t"].to_numpy(dtype=float)
    if len(t) < 10:
        raise ValueError("The complete dataset must contain at least 10 samples.")
    if not np.all(np.isfinite(t)):
        raise ValueError("The time column contains non-finite values.")
    if np.any(np.diff(t) <= 0):
        raise ValueError(
            "The full dataset is being treated as one continuous mission, but "
            "the time column is not strictly increasing in file order. Check "
            "whether time resets or repeats; do not split by mission labels."
        )

    return {
        "mission_values": mission_values,
        "t": t,
        "S": df[STATE_NAMES].to_numpy(dtype=float),
        "U": df[INPUT_COLS].to_numpy(dtype=float),
        "Y": df[MEAS_COLS].to_numpy(dtype=float),
    }


# ============================================================
# 4. PINN PARAMETER ESTIMATION
# ============================================================

def train_pinn_on_dataset(data, args, seed):
    """Fit one PINN once using every row in the complete dataset."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t_np = data["t"]
    U_np = data["U"]
    Y_np = data["Y"]
    n = len(t_np)
    duration = max(float(t_np[-1] - t_np[0]), 1e-6)
    t0 = float(t_np[0])

    # Measurement samples used by the PINN data term.
    meas_idx = np.arange(0, n, args.meas_every, dtype=int)
    if meas_idx[-1] != n - 1:
        meas_idx = np.r_[meas_idx, n - 1]

    y_mean = Y_np[meas_idx].mean(axis=0)
    y_std = np.maximum(Y_np[meas_idx].std(axis=0), 1e-2)
    u_mean = U_np.mean(axis=0)
    u_std = U_np.std(axis=0) + 1e-6

    def tensor(x):
        return torch.as_tensor(
            np.asarray(x), dtype=torch.float32, device=device
        )

    t_all = tensor(t_np[:, None])
    u_raw = tensor(U_np)
    u_norm = tensor((U_np - u_mean) / u_std)
    t_meas = tensor(t_np[meas_idx, None])
    y_meas = tensor(Y_np[meas_idx])
    y_mean_t = tensor(y_mean)
    y_std_t = tensor(y_std)
    y0_norm = tensor(((Y_np[0] - y_mean) / y_std)[None, :])

    if args.fourier > 0:
        frequencies = torch.logspace(
            np.log10(args.fmin), np.log10(args.fmax), args.fourier,
            device=device
        )[None, :]
    else:
        frequencies = None

    class TrajectoryPINN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            input_dim = 1 + 2 * args.fourier + 6 + 4
            dimensions = (
                [input_dim] + [args.hidden] * args.layers + [6]
            )
            self.layers = torch.nn.ModuleList([
                torch.nn.Linear(dimensions[i], dimensions[i + 1])
                for i in range(len(dimensions) - 1)
            ])
            for layer in self.layers:
                torch.nn.init.xavier_normal_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

        def forward(self, t, normalized_u):
            tau = (t - t0) / duration
            features = [tau]

            if frequencies is not None:
                angle = 2.0 * np.pi * (t - t0) * frequencies
                features.extend([torch.sin(angle), torch.cos(angle)])

            features.extend([
                y0_norm.expand(t.shape[0], 6),
                normalized_u
            ])
            h = torch.cat(features, dim=1)

            for layer in self.layers[:-1]:
                h = torch.tanh(layer(h))

            normalized_pose = self.layers[-1](h)
            return y_mean_t + y_std_t * normalized_pose

    net = TrajectoryPINN().to(device)

    # Positive parameterization prevents nonphysical negative estimates.
    initial_guess = TRUE_THETA * np.array([1.20, 1.25, 0.80, 1.15])
    theta_log = torch.nn.Parameter(torch.log(tensor(initial_guess)))

    optimizer = torch.optim.Adam([
        {"params": net.parameters(), "lr": args.lr},
        {"params": [theta_log], "lr": args.lr_theta},
    ])

    batches_per_epoch = int(np.ceil(n / args.batch))
    total_steps = max(1, args.epochs * batches_per_epoch)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=args.lr_final ** (1.0 / total_steps)
    )

    meas_std_t = tensor(MEAS_STD)

    def time_derivative(value, time_tensor, create_graph=True):
        return torch.autograd.grad(
            value.sum(), time_tensor,
            create_graph=create_graph,
            retain_graph=True
        )[0]

    def physics_loss(batch_indices):
        tb = t_all[batch_indices].detach().clone().requires_grad_(True)
        ub = u_raw[batch_indices]
        un = u_norm[batch_indices]

        pose = net(tb, un)
        second_derivatives = []
        for j in range(6):
            first = time_derivative(pose[:, j:j+1], tb, True)
            second = time_derivative(first, tb, True)
            second_derivatives.append(second)

        pose_ddot = torch.cat(second_derivatives, dim=1)
        mass, jx, jy, jz = torch.exp(theta_log)

        # [xddot, yddot, zddot, phiddot, thetaddot, psiddot]
        physics_rhs = torch.cat([
            G * pose[:, 4:5],       # x_ddot = g * theta
            -G * pose[:, 3:4],      # y_ddot = -g * phi
            ub[:, 0:1] / mass,
            ub[:, 1:2] / jx,
            ub[:, 2:3] / jy,
            ub[:, 3:4] / jz,
        ], dim=1)

        # Residual scaling keeps translational and rotational residuals balanced.
        residual_scale = tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])[None, :]
        return (((pose_ddot - physics_rhs) / residual_scale) ** 2).mean()

    history = []
    start_time = time.time()

    for epoch in range(args.epochs):
        permutation = torch.randperm(n, device=device)
        data_loss_value = np.nan
        physics_loss_value = np.nan

        for start in range(0, n, args.batch):
            batch = permutation[start:start + args.batch]

            # Minibatch measurement loss (not the full dataset on every update).
            batch_np = batch.detach().cpu().numpy()
            in_batch = np.isin(meas_idx, batch_np)
            if np.any(in_batch):
                selected_meas_idx = np.where(in_batch)[0]
                selected_time_idx = meas_idx[selected_meas_idx]
                pred_meas = net(
                    t_all[selected_time_idx],
                    u_norm[selected_time_idx]
                )
                target_meas = tensor(Y_np[selected_time_idx])
                data_loss = (
                    (pred_meas - target_meas) / meas_std_t
                ).square().mean()
            else:
                # Keep a small data term in batches without measurement indices.
                random_meas = np.random.choice(meas_idx, size=min(8, len(meas_idx)),
                                               replace=False)
                pred_meas = net(t_all[random_meas], u_norm[random_meas])
                target_meas = tensor(Y_np[random_meas])
                data_loss = (
                    (pred_meas - target_meas) / meas_std_t
                ).square().mean()

            p_loss = physics_loss(batch)
            total_loss = data_loss + args.gamma * p_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(net.parameters()) + [theta_log], max_norm=10.0
            )
            optimizer.step()
            scheduler.step()

            data_loss_value = float(data_loss.detach().cpu())
            physics_loss_value = float(p_loss.detach().cpu())

        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            parameters = torch.exp(theta_log).detach().cpu().numpy()
            history.append([
                epoch + 1, data_loss_value, physics_loss_value, *parameters
            ])
            print(
                f"  Epoch {epoch+1:4d}/{args.epochs} | "
                f"data={data_loss_value:.6g} | physics={physics_loss_value:.6g} | "
                f"m,Jx,Jy,Jz={np.round(parameters, 6)}"
            )

    training_seconds = time.time() - start_time

    # Obtain pose and its first time derivative for the 12-state estimate.
    start_time = time.time()
    t_eval = t_all.detach().clone().requires_grad_(True)
    pose_est = net(t_eval, u_norm)

    first_derivatives = []
    for j in range(6):
        first_derivatives.append(
            time_derivative(pose_est[:, j:j+1], t_eval, create_graph=False)
        )
    rate_est = torch.cat(first_derivatives, dim=1)

    state_estimate = np.zeros((n, 12), dtype=float)
    pose_np = pose_est.detach().cpu().numpy()
    rate_np = rate_est.detach().cpu().numpy()
    state_estimate[:, POSE_IDX] = pose_np
    state_estimate[:, RATE_IDX] = rate_np

    inference_seconds = time.time() - start_time
    estimated_parameters = torch.exp(theta_log).detach().cpu().numpy()

    return (
        state_estimate,
        estimated_parameters,
        np.asarray(history, dtype=float),
        training_seconds,
        inference_seconds,
    )


# ============================================================
# 5. ENERGY-AWARE LQR DESIGN
# ============================================================

def energy_weights(rho):
    """Bryson-style state and input scaling."""
    if rho <= 0:
        raise ValueError("rho must be positive.")

    max_state_error = np.array([
        0.5, 0.5, 0.5,       # position [m]
        1.0, 1.0, 1.0,       # velocity [m/s]
        0.20, 0.20, 0.30,    # attitude [rad]
        1.0, 1.0, 1.0        # angular rates [rad/s]
    ])
    max_control = np.array([3.0, 0.05, 0.05, 0.05])

    Q = np.diag(1.0 / max_state_error**2)
    R = rho * np.diag(1.0 / max_control**2)
    return Q, R, max_control


def check_controllability(Ad, Bd):
    n = Ad.shape[0]
    controllability = np.hstack([
        np.linalg.matrix_power(Ad, i) @ Bd for i in range(n)
    ])
    rank = np.linalg.matrix_rank(controllability)
    if rank < n:
        raise RuntimeError(
            f"Discrete model is not fully controllable: rank {rank}/{n}."
        )
    return rank


def design_discrete_lqr(Ad, Bd, Q, R):
    P = sla.solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    poles = np.linalg.eigvals(Ad - Bd @ K)
    spectral_radius = float(np.max(np.abs(poles)))
    if spectral_radius >= 1.0:
        raise RuntimeError(
            "Estimated-model closed loop is not asymptotically stable "
            f"(spectral radius={spectral_radius:.6f})."
        )
    return K, P, poles


def make_reference():
    x_ref = np.zeros(12)
    x_ref[[0, 1, 2, 8]] = [1.0, 1.0, 1.5, 0.3]
    # delta_u_p is collective-thrust deviation from hover.
    u_ref = np.zeros(4)
    return x_ref, u_ref


def simulate_lqr(
    Ad_controller, Bd_controller, Ad_plant, Bd_plant,
    K, x0, x_ref, u_ref, dt, duration, u_max, saturation_factor=2.0
):
    """
    Simulate the plant using its own dynamics and a controller designed
    from the PINN-estimated model.

    Full state X[k] is fed back here to isolate parameter-estimation effects.
    """
    number_steps = int(round(duration / dt))
    X = np.zeros((number_steps + 1, 12), dtype=float)
    U = np.zeros((number_steps, 4), dtype=float)
    X[0] = np.asarray(x0, dtype=float)

    saturation_count = 0
    limit = saturation_factor * u_max

    for k in range(number_steps):
        error = X[k] - x_ref
        command = u_ref - K @ error
        applied = np.clip(command, -limit, limit)

        if not np.allclose(command, applied, atol=1e-12):
            saturation_count += 1

        X[k + 1] = Ad_plant @ X[k] + Bd_plant @ applied
        U[k] = applied

    t = np.arange(number_steps + 1) * dt
    return t, X, U, saturation_count


def evaluate_lqr(t, X, U, x_ref, dt, u_max):
    error = X - x_ref
    position_error = np.linalg.norm(error[:, :3], axis=1)
    tolerance = 0.05

    settling_time = np.nan
    within = position_error <= tolerance
    for i in range(len(t)):
        if np.all(within[i:]):
            settling_time = float(t[i])
            break

    normalized_control = U / u_max
    # Normalized squared-input integral: a control-effort proxy, not joules.
    control_effort = float(np.sum(normalized_control**2) * dt)

    return {
        "position_RMSE_m": float(np.sqrt(np.mean(error[:, :3]**2))),
        "attitude_RMSE_rad": float(np.sqrt(np.mean(error[:, 6:9]**2))),
        "settling_time_s": settling_time,
        "control_energy_norm": control_effort,
        "thrust_effort_N2_s": float(np.sum(U[:, 0]**2) * dt),
        "torque_effort_Nm2_s": float(np.sum(U[:, 1:]**2) * dt),
        "peak_thrust_deviation_N": float(np.max(np.abs(U[:, 0]))),
        "final_position_error_m": float(position_error[-1]),
        "final_attitude_error_rad": float(np.linalg.norm(error[-1, 6:9])),
    }


# ============================================================
# 6. OUTPUTS AND PLOTS
# ============================================================

def save_lqr_run(out_dir, prefix, t, X, U, K, Q, R, metrics, sweep):
    """CSV files are written once after all missions are processed."""
    return None


def save_lqr_plots(out_dir, prefix, t, X, U, x_ref, u_max, sweep):
    # Position
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for j, name in enumerate(["x", "y", "z"]):
        axes[j].plot(t, X[:, j], label="PINN-LQR response")
        axes[j].axhline(x_ref[j], linestyle="--", label="Reference")
        axes[j].set_ylabel(f"{name} [m]")
        axes[j].grid(alpha=0.3)
        axes[j].legend()
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{prefix}_position_tracking.png"), dpi=150)
    plt.close(fig)

    # Attitude
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for j, name in enumerate(["phi", "theta", "psi"]):
        idx = 6 + j
        axes[j].plot(t, X[:, idx], label="PINN-LQR response")
        axes[j].axhline(x_ref[idx], linestyle="--", label="Reference")
        axes[j].set_ylabel(f"{name} [rad]")
        axes[j].grid(alpha=0.3)
        axes[j].legend()
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{prefix}_attitude_tracking.png"), dpi=150)
    plt.close(fig)

    # Normalized controls
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for j, name in enumerate(INPUT_NAMES):
        axes[j].plot(t[:-1], U[:, j] / u_max[j], label=name)
        axes[j].axhline(0.0, color="gray", linewidth=0.7)
        axes[j].set_ylabel("u / u_max")
        axes[j].grid(alpha=0.3)
        axes[j].legend()
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{prefix}_control_inputs_normalized.png"), dpi=150)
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
    fig.savefig(os.path.join(out_dir, f"{prefix}_energy_speed_tradeoff.png"), dpi=150)
    plt.close(fig)


def save_pinn_outputs(out_dir, dataset_label, data, state_est, params, history):
    """Save the single training plot for the complete dataset."""
    if history.size:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].semilogy(history[:, 0], history[:, 1], label="Data loss")
        axes[0].semilogy(history[:, 0], history[:, 2], label="Physics loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_title(f"PINN training losses - {dataset_label}")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        for j, name in enumerate(["mass", "Jx", "Jy", "Jz"]):
            axes[1].plot(history[:, 0], history[:, 3 + j], label=name)
        axes[1].set_xlabel("Epoch")
        axes[1].set_title(f"Learned parameters - {dataset_label}")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            os.path.join(out_dir, "pinn_training_all_data.png"),
            dpi=150
        )
        plt.close(fig)


# ============================================================
# 7. MAIN: PINN ESTIMATION -> LQR DESIGN -> SIMULATION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Single-dataset PINN parameter estimation and energy-aware LQR"
    )
    parser.add_argument(
        "--csv", type=str,
        default="quadrotor_linear_dataset/quadrotor_all_missions.csv"
    )
    parser.add_argument("--out", type=str, default="pinn_lqr_results")

    # PINN settings
    parser.add_argument("--meas_every", type=int, default=5)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--lr_theta", type=float, default=0.001)
    parser.add_argument("--lr_final", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--fourier", type=int, default=12)
    parser.add_argument("--fmin", type=float, default=0.05)
    parser.add_argument("--fmax", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--cpu", action="store_true")

    # LQR settings
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--T", type=float, default=10.0)
    parser.add_argument("--rho", type=float, default=10.0)
    parser.add_argument("--saturation_factor", type=float, default=2.0)
    parser.add_argument(
        "--rho_values", type=float, nargs="+",
        default=[0.1, 1.0, 10.0, 100.0, 1000.0]
    )

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Remove obsolete outputs from earlier per-mission implementations.
    old_patterns = [
        os.path.join(args.out, "mission_*_*.csv"),
        os.path.join(args.out, "mission_*_*.png"),
        os.path.join(args.out, "pinn_estimated_parameters_all_missions.csv"),
        os.path.join(args.out, "pinn_lqr_metrics_all_missions.csv"),
        os.path.join(args.out, "pinn_parameter_mean.csv"),
        os.path.join(args.out, "pinn_lqr_metrics_mean.csv"),
    ]
    for pattern in old_patterns:
        for old_file in glob.glob(pattern):
            try:
                os.remove(old_file)
            except OSError as exc:
                warnings.warn(f"Could not remove old output {old_file}: {exc}")

    if args.dt <= 0 or args.T <= 0:
        raise ValueError("dt and T must be positive.")
    if args.meas_every < 1 or args.batch < 1:
        raise ValueError("meas_every and batch must be positive.")

    # ONE load, ONE training run: mission labels are not used for grouping.
    data = load_dataset(args.csv)
    n_samples = len(data["t"])
    unique_labels = pd.unique(data["mission_values"])
    unique_labels = [v for v in unique_labels if pd.notna(v)]

    print("\nSINGLE-DATASET PINN PARAMETER ESTIMATION + ENERGY-AWARE LQR")
    print("-----------------------------------------------------------")
    print(f"Device: {'CPU' if args.cpu or not torch.cuda.is_available() else 'CUDA'}")
    print(f"CSV: {os.path.abspath(args.csv)}")
    print(f"Total samples used in ONE training run: {n_samples}")
    print(f"Mission labels found (metadata only): {unique_labels[:20]}")
    if len(unique_labels) > 20:
        print(f"... and {len(unique_labels) - 20} additional label values")
    print("No mission grouping, no per-mission training, and no split filtering.")
    print(f"LQR dt={args.dt:.5f} s | duration={args.T:.2f} s | rho={args.rho:g}")
    print(
        "Simulation plant parameters (benchmark only): "
        f"m={M_PLANT:.5f}, J={J_PLANT}"
    )

    pinn_start = time.time()
    state_est, estimated_params, history, train_seconds, infer_seconds = (
        train_pinn_on_dataset(data, args, args.seed)
    )
    pinn_total = time.time() - pinn_start

    mass_hat = float(estimated_params[0])
    inertia_hat = np.asarray(estimated_params[1:], dtype=float)
    print("\nPINN-ESTIMATED PARAMETERS (ONE GLOBAL FIT)")
    print(f"Mass: {mass_hat:.8f} kg")
    print(f"Jx:   {inertia_hat[0]:.8f} kg m^2")
    print(f"Jy:   {inertia_hat[1]:.8f} kg m^2")
    print(f"Jz:   {inertia_hat[2]:.8f} kg m^2")

    save_pinn_outputs(
        args.out, "All dataset rows", data, state_est, estimated_params, history
    )

    # PINN state estimates retain each source row's numeric mission label.
    state_frame = pd.DataFrame(state_est, columns=STATE_NAMES)
    state_frame.insert(0, "time_s", data["t"])
    state_frame.insert(0, "mission", data["mission_values"])
    state_frame.to_csv(os.path.join(args.out, "pinn_state_estimates.csv"), index=False)

    history_frame = pd.DataFrame(
        history,
        columns=["epoch", "data_loss", "physics_loss", "mass", "Jx", "Jy", "Jz"]
    )
    history_frame.to_csv(
        os.path.join(args.out, "pinn_training_history.csv"), index=False
    )

    # The estimated parameters enter the controller design here.
    A_hat, B_hat = make_matrices(mass_hat, inertia_hat)
    Ad_hat, Bd_hat = discretize_zoh(A_hat, B_hat, args.dt)
    controllability_rank = check_controllability(Ad_hat, Bd_hat)
    Q, R, u_max = energy_weights(args.rho)
    K_hat, P_hat, poles_hat = design_discrete_lqr(Ad_hat, Bd_hat, Q, R)
    rho_spectral_radius = float(np.max(np.abs(poles_hat)))

    # Benchmark plant and full-state simulation.
    A_plant, B_plant = make_matrices(M_PLANT, J_PLANT)
    Ad_plant, Bd_plant = discretize_zoh(A_plant, B_plant, args.dt)
    x_ref, u_ref = make_reference()
    x0 = np.zeros(12)
    t, X, U, saturation_count = simulate_lqr(
        Ad_hat, Bd_hat, Ad_plant, Bd_plant,
        K_hat, x0, x_ref, u_ref,
        args.dt, args.T, u_max,
        saturation_factor=args.saturation_factor
    )

    metrics = evaluate_lqr(t, X, U, x_ref, args.dt, u_max)
    metrics.update({
        "dataset_scope": "all_rows_single_fit",
        "samples_used_for_PINN": n_samples,
        "rho": args.rho,
        "controllability_rank": controllability_rank,
        "estimated_model_spectral_radius": rho_spectral_radius,
        "saturation_samples": saturation_count,
        "mass_estimated_kg": mass_hat,
        "Jx_estimated_kgm2": inertia_hat[0],
        "Jy_estimated_kgm2": inertia_hat[1],
        "Jz_estimated_kgm2": inertia_hat[2],
    })

    # LQR trajectories are a single controller simulation, not mission groups.
    pd.DataFrame(X, columns=STATE_NAMES).assign(time_s=t).to_csv(
        os.path.join(args.out, "lqr_states.csv"), index=False
    )
    pd.DataFrame(U, columns=INPUT_NAMES).assign(time_s=t[:-1]).to_csv(
        os.path.join(args.out, "lqr_control_inputs.csv"), index=False
    )
    pd.DataFrame(K_hat, columns=STATE_NAMES).assign(input=INPUT_NAMES).to_csv(
        os.path.join(args.out, "K_gain.csv"), index=False
    )
    pd.DataFrame(Q, columns=STATE_NAMES).assign(state=STATE_NAMES).to_csv(
        os.path.join(args.out, "Q_matrix.csv"), index=False
    )
    pd.DataFrame(R, columns=INPUT_NAMES).assign(input=INPUT_NAMES).to_csv(
        os.path.join(args.out, "R_matrix.csv"), index=False
    )

    # One rho sweep using the same globally estimated parameter set.
    sweep_rows = []
    for rho_value in args.rho_values:
        Qs, Rs, u_max_s = energy_weights(float(rho_value))
        Ks, _, poles_s = design_discrete_lqr(Ad_hat, Bd_hat, Qs, Rs)
        ts, Xs, Us, sat_s = simulate_lqr(
            Ad_hat, Bd_hat, Ad_plant, Bd_plant,
            Ks, x0, x_ref, u_ref,
            args.dt, args.T, u_max_s,
            saturation_factor=args.saturation_factor
        )
        row = evaluate_lqr(ts, Xs, Us, x_ref, args.dt, u_max_s)
        row.update({
            "dataset_scope": "all_rows_single_fit",
            "rho": float(rho_value),
            "saturation_samples": sat_s,
            "spectral_radius": float(np.max(np.abs(poles_s))),
        })
        sweep_rows.append(row)
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(os.path.join(args.out, "rho_sweep.csv"), index=False)

    save_lqr_plots(
        args.out, "all_dataset", t, X, U, x_ref, u_max, sweep_df
    )

    parameter_result = pd.DataFrame([{
        "dataset_scope": "all_rows_single_fit",
        "samples_used": n_samples,
        "mass_kg": mass_hat,
        "Jx_kgm2": inertia_hat[0],
        "Jy_kgm2": inertia_hat[1],
        "Jz_kgm2": inertia_hat[2],
        "PINN_training_seconds": train_seconds,
        "PINN_inference_seconds": infer_seconds,
        "PINN_total_seconds": pinn_total,
    }])
    parameter_result.to_csv(
        os.path.join(args.out, "pinn_estimated_parameters.csv"), index=False
    )
    pd.DataFrame([metrics]).to_csv(
        os.path.join(args.out, "lqr_metrics.csv"), index=False
    )
    pd.DataFrame([{
        "dataset_scope": "all_rows_single_fit",
        "samples_used": n_samples,
        "PINN_training_seconds": train_seconds,
        "PINN_inference_seconds": infer_seconds,
        "PINN_total_seconds": pinn_total,
    }]).to_csv(os.path.join(args.out, "runtime_summary.csv"), index=False)

    print("\nPINN-LQR PERFORMANCE")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print("\nCompleted: the PINN was trained exactly once on the complete CSV.")
    print(f"All outputs saved in: {os.path.abspath(args.out)}")
    print("The original numeric mission column is retained in pinn_state_estimates.csv only as a row label.")
    print("Reminder: simulated LQR uses a known benchmark plant and ideal full-state feedback.")
    print("control_energy_norm is a squared-control-effort proxy, not battery energy in joules.")


if __name__ == "__main__":
    main()
