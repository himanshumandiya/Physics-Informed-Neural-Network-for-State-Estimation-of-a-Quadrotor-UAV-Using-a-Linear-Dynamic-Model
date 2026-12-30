import argparse
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G, M_TRUE = 9.81, 0.65
J_TRUE = np.array([0.03, 0.025, 0.045])
TRUE_THETA = np.r_[M_TRUE, J_TRUE]
POSE = [0, 1, 2, 6, 7, 8]
VEL = [3, 4, 5, 9, 10, 11]
STATES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "w1", "w2", "w3"]
POSE_NAMES = ["x", "y", "z", "phi", "theta", "psi"]
VEL_NAMES = ["vx", "vy", "vz", "w1", "w2", "w3"]
UNITS = ["m", "m", "m", "rad", "rad", "rad"]
MEAS = ["x_meas", "y_meas", "z_meas", "phi_meas", "theta_meas", "psi_meas"]
INPUTS = ["delta_u_p", "tau1", "tau2", "tau3"]
MEAS_STD = np.array([0.04, 0.04, 0.04, 0.012, 0.012, 0.012])


def make_matrices(mass=M_TRUE, inertias=J_TRUE):
    A, B = np.zeros((12, 12)), np.zeros((12, 4))
    A[0, 3] = A[1, 4] = A[2, 5] = 1
    A[3, 7], A[4, 6] = G, -G
    A[6, 9] = A[7, 10] = A[8, 11] = 1
    B[5, 0] = 1 / mass
    B[9, 1], B[10, 2], B[11, 3] = 1 / inertias
    return A, B


def load_missions(path, n_test):
    df = pd.read_csv(path)
    required = ["mission", "split", "t"] + STATES + INPUTS + MEAS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    missions = []
    for mid, g in df[df.split.astype(str).str.lower() == "train"].groupby("mission", sort=True):
        g = g.sort_values("t").reset_index(drop=True)
        missions.append({"mission_id": int(mid), "t": g.t.to_numpy(float),
                         "S": g[STATES].to_numpy(float),
                         "U": g[INPUTS].to_numpy(float),
                         "Y": g[MEAS].to_numpy(float)})
    if not missions:
        raise ValueError("No test missions found. Check the CSV 'split' column.")
    return missions[:n_test]


def metrics(t, truth, estimate):
    e = np.asarray(truth) - np.asarray(estimate)
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
            "MSE": np.mean(e**2), "ISE": np.sum(e**2),
            "IAE": np.sum(np.abs(e)), "ITAE": np.sum(t * np.abs(e))}


def run_kf(d, dt, meas_every):
    n = len(d["t"])
    A, B = make_matrices()
    F, Bd = np.eye(12) + dt * A, dt * B
    H = np.zeros((6, 12)); H[np.arange(6), POSE] = 1
    R = np.diag(MEAS_STD**2)
    Q = np.diag([1e-7]*3 + [2e-3]*3 + [1e-7]*3 + [5e-3]*3)
    state = np.zeros(12); state[POSE] = d["Y"][0]
    P = np.diag([0.05**2]*3 + [0.5**2]*3 + [0.02**2]*3 + [0.3**2]*3)
    out = np.zeros((n, 12)); out[0] = state
    for k in range(1, n):
        state = F @ state + Bd @ d["U"][k-1]
        P = F @ P @ F.T + Q
        if k % meas_every == 0:
            innovation = d["Y"][k] - H @ state
            cov = H @ P @ H.T + R
            K = np.linalg.solve(cov, H @ P).T
            state += K @ innovation
            I_KH = np.eye(12) - K @ H
            P = I_KH @ P @ I_KH.T + K @ R @ K.T
        out[k] = state
    return out


def train_pinn(d, args, seed=42):
    import torch
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_np, U_np, Y_np = d["t"], d["U"], d["Y"]
    n, T = len(t_np), max(float(d["t"][-1]), 1e-6)
    idx = np.arange(0, n, args.meas_every)
    ym, ys = Y_np[idx].mean(0), np.maximum(Y_np[idx].std(0), 1e-2)
    um, us = U_np.mean(0), U_np.std(0) + 1e-6
    def ten(x): return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    t_all, u_raw = ten(t_np[:, None]), ten(U_np)
    u_norm = ten((U_np - um) / us)
    t_meas, y_meas = ten(t_np[idx, None]), ten(Y_np[idx])
    ym_t, ys_t = ten(ym), ten(ys)
    y0 = ten(((Y_np[idx[0]] - ym) / ys)[None, :])
    freqs = (torch.logspace(np.log10(0.05), np.log10(args.fmax), args.fourier,
                            device=device)[None, :] if args.fourier else None)

    class PINN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            n_in = 1 + 2 * args.fourier + 6 + 4
            dims = [n_in] + [args.hidden] * args.layers + [6]
            self.layers = torch.nn.ModuleList([torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
            for layer in self.layers:
                torch.nn.init.xavier_normal_(layer.weight); torch.nn.init.zeros_(layer.bias)
        def forward(self, t, un):
            f = [t / T]
            if freqs is not None:
                angle = 2 * np.pi * t * freqs
                f += [torch.sin(angle), torch.cos(angle)]
            f += [y0.expand(t.shape[0], 6), un]
            h = torch.cat(f, dim=1)
            for layer in self.layers[:-1]: h = torch.tanh(layer(h))
            return ym_t + ys_t * self.layers[-1](h)

    net = PINN().to(device)
    init = TRUE_THETA * np.array([1.20, 1.25, 0.80, 1.15])
    theta_log = torch.nn.Parameter(torch.log(ten(init)))
    optimizer = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr},
                                  {"params": [theta_log], "lr": args.lr_theta}])
    steps = max(1, args.epochs * int(np.ceil(n / args.batch)))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, args.lr_final ** (1 / steps))

    def deriv(v, t):
        return torch.autograd.grad(v.sum(), t, create_graph=True, retain_graph=True)[0]

    def physics_loss(batch):
        t = t_all[batch].detach().clone().requires_grad_(True)
        u, un = u_raw[batch], u_norm[batch]
        y = net(t, un)
        second = [deriv(deriv(y[:, j:j+1], t), t) for j in range(6)]
        ydd = torch.cat(second, dim=1)
        m, jx, jy, jz = torch.exp(theta_log)
        model = torch.cat([G*y[:, 4:5], -G*y[:, 3:4], u[:, 0:1]/m,
                           u[:, 1:2]/jx, u[:, 2:3]/jy, u[:, 3:4]/jz], dim=1)
        scale = ten([1, 1, 1, 0.5, 0.5, 0.5])[None, :]
        return (((ydd - model) / scale)**2).mean()

    history, start = [], time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        for start_i in range(0, n, args.batch):
            batch = perm[start_i:start_i + args.batch]
            lp = physics_loss(batch)
            pred = net(t_meas, u_norm[idx])
            ld = (((pred - y_meas) / ten(MEAS_STD))**2).mean()
            loss = ld + args.gamma * lp
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + [theta_log], 10)
            optimizer.step(); scheduler.step()
        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            pars = torch.exp(theta_log).detach().cpu().numpy()
            history.append([epoch+1, ld.item(), lp.item(), *pars])
            print(f"Epoch {epoch+1:4d} | data={ld.item():.5f} | physics={lp.item():.5f} | params={np.round(pars, 5)}")
    train_seconds = time.time() - start

    start = time.time()
    t_eval = t_all.detach().clone().requires_grad_(True)
    y = net(t_eval, u_norm)
    velocity = torch.cat([deriv(y[:, j:j+1], t_eval) for j in range(6)], dim=1)
    estimates = np.zeros((n, 12))
    estimates[:, POSE] = y.detach().cpu().numpy()
    estimates[:, VEL] = velocity.detach().cpu().numpy()
    infer_seconds = time.time() - start
    pars = torch.exp(theta_log).detach().cpu().numpy()
    return estimates, np.asarray(history), pars, train_seconds, infer_seconds


def main():
    p = argparse.ArgumentParser(description="Compare PINN and Kalman Filter for a linear quadrotor model")
    p.add_argument("--csv", default="quadrotor_linear_dataset/quadrotor_all_missions.csv")
    p.add_argument("--out", default="linear_results")
    p.add_argument("--n_test", type=int, default=13); p.add_argument("--meas_every", type=int, default=5)
    p.add_argument("--layers", type=int, default=4); p.add_argument("--hidden", type=int, default=80)
    p.add_argument("--epochs", type=int, default=300); p.add_argument("--batch", type=int, default=250)
    p.add_argument("--lr", type=float, default=0.003); p.add_argument("--lr_theta", type=float, default=0.001)
    p.add_argument("--lr_final", type=float, default=0.05); p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--fourier", type=int, default=12); p.add_argument("--fmax", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--no_pinn", action="store_true")
    args = p.parse_args(); os.makedirs(args.out, exist_ok=True)
    missions = load_missions(args.csv, args.n_test)
    dt = float(np.median(np.diff(missions[0]["t"])))
    print(f"Test missions: {len(missions)} | dt={dt:.6g}s | samples={len(missions[0]['t'])}")
    rows, saved, learned, histories, kf_times, train_times, infer_times = [], [], [], [], [], [], []

    for i, d in enumerate(missions):
        start = time.time(); kf = run_kf(d, dt, args.meas_every); kf_times.append(time.time()-start)
        pinn = hist = None
        if not args.no_pinn:
            print(f"\nTraining PINN for mission {d['mission_id']}")
            pinn, hist, pars, tr, inf = train_pinn(d, args, args.seed+i)
            learned.append(pars); histories.append(hist); train_times.append(tr); infer_times.append(inf)
        saved.append((d, kf, pinn))
        for j, name in enumerate(POSE_NAMES):
            candidates = [("KF", kf[:, POSE[j]]), ("Measurement", d["Y"][:, j])]
            if pinn is not None: candidates.append(("PINN", pinn[:, POSE[j]]))
            for method, pred in candidates:
                rows.append({"mission": d["mission_id"], "variable": name, "method": method,
                             **metrics(d["t"], d["S"][:, POSE[j]], pred)})
        for j, name in enumerate(VEL_NAMES):
            for method, pred in [("KF", kf)] + ([] if pinn is None else [("PINN", pinn)]):
                rows.append({"mission": d["mission_id"], "variable": name + " (unmeasured)", "method": method,
                             **metrics(d["t"], d["S"][:, VEL[j]], pred[:, VEL[j]])})

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out, "metrics_all_missions.csv"), index=False)
    order = POSE_NAMES + [x + " (unmeasured)" for x in VEL_NAMES]
    summary = results.groupby(["variable", "method"])[["MAE", "RMSE", "MSE", "ISE", "IAE", "ITAE"]].mean()
    summary = summary.reindex(order, level=0)
    summary.to_csv(os.path.join(args.out, "metrics_mean_over_test_missions.csv"))
    print("\nMean results:"); print(summary.loc[POSE_NAMES].to_string())
    if learned:
        learned_df = pd.DataFrame(learned, columns=["m", "Jx", "Jy", "Jz"])
        learned_df.to_csv(os.path.join(args.out, "learned_parameters.csv"), index=False)
        print("\nTrue parameters:", TRUE_THETA)
        print("Mean learned parameters:", learned_df.mean().to_numpy())
    pd.DataFrame({"method": ["KF", "PINN training", "PINN inference"],
                  "mean_seconds": [np.mean(kf_times), np.mean(train_times) if train_times else np.nan,
                                   np.mean(infer_times) if infer_times else np.nan]}).to_csv(
        os.path.join(args.out, "runtime_summary.csv"), index=False)

    # Plot ground truth and estimates only; noisy-measurement curves are omitted.
    d, kf, pinn = saved[0]
    for j, name in enumerate(POSE_NAMES):
        idx = POSE[j]; fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        ax[0].plot(d["t"], d["S"][:, idx], label="Ground truth", linewidth=2)
        ax[0].plot(d["t"], kf[:, idx], label="KF")
        if pinn is not None: ax[0].plot(d["t"], pinn[:, idx], label="PINN")
        ax[0].set_ylabel(f"{name} [{UNITS[j] if j < len(UNITS) else 'rad'}]")
        ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(d["t"], d["S"][:, idx] - kf[:, idx], label="KF error")
        if pinn is not None: ax[1].plot(d["t"], d["S"][:, idx] - pinn[:, idx], label="PINN error")
        ax[1].set_xlabel("Time [s]"); ax[1].set_ylabel("Estimation error")
        ax[1].legend(); ax[1].grid(alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"comparison_{name}.png"), dpi=140); plt.close(fig)
    if histories:
        h = histories[0]; fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].semilogy(h[:, 0], h[:, 1], label="Data loss")
        ax[0].semilogy(h[:, 0], h[:, 2], label="Physics loss")
        ax[0].set_xlabel("Epoch"); ax[0].set_title("PINN losses"); ax[0].legend(); ax[0].grid(alpha=0.3)
        for j, name in enumerate(["m", "Jx", "Jy", "Jz"]): ax[1].plot(h[:, 0], h[:, 3+j] / TRUE_THETA[j], label=name)
        ax[1].axhline(1, linestyle=":"); ax[1].set_xlabel("Epoch"); ax[1].set_title("Learned / true parameters")
        ax[1].legend(); ax[1].grid(alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(args.out, "pinn_training.png"), dpi=140); plt.close(fig)
    print("\nFinished. Results saved in:", args.out)

if __name__ == "__main__":
    main()


