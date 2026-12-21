"""
Self-loop open-loop prediction comparison (Fig. 5 & Fig. 6 of Nicodemus et al., 2022):
compares the paper's pretrained Schunk PINN against our trained drm_2link PINN.

Run from pinn_mpc_project/ in deeplearn_course:
    python diagnostics/compare_self_loop.py
"""

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import PINNConfig
from models import ManipulatorPINN
from test_cases import build_dynamics


def run_drm_self_loop(model, dynamics, x0: np.ndarray, U: np.ndarray, tau: float, dtype: torch.dtype, device: str):
    """Run exact RK45 plant simulation and autoregressive PINN self-loop prediction."""
    H = len(U)
    drm = dynamics.drm

    # 1. Exact plant via RK45 using DRM forward dynamics
    def plant_rhs(t, x, u_vec):
        q_t = torch.tensor(x[:2], dtype=dtype, device=device).unsqueeze(0)
        dq_t = torch.tensor(x[2:], dtype=dtype, device=device).unsqueeze(0)
        u_t = torch.tensor(u_vec, dtype=dtype, device=device).unsqueeze(0)
        with torch.no_grad():
            ddq = drm.compute_forward_dynamics(
                q_t, dq_t, u_t, include_gravity=dynamics.include_gravity, use_damping=dynamics.use_damping
            )[0].cpu().numpy()
        return np.array([x[2], x[3], ddq[0], ddq[1]], dtype=np.float64)

    X_ref = [x0.copy()]
    x_i = x0.copy()
    t0 = time.perf_counter()
    for i in range(H):
        sol = solve_ivp(plant_rhs, [0.0, tau], x_i, args=(U[i],), method="RK45")
        x_i = sol.y[:, -1].copy()
        X_ref.append(x_i)
    rk45_ms = 1000.0 * (time.perf_counter() - t0) / H
    X_ref = np.array(X_ref)

    # 2. PINN self-loop: x_{k+1} = model([tau, x_k, u_k])
    model.eval()
    t_t = torch.tensor([[tau]], dtype=dtype, device=device)
    x_t = torch.tensor(x0[None, :], dtype=dtype, device=device)
    with torch.no_grad():
        # Warm-up
        _ = model(torch.cat([t_t, x_t, torch.tensor(U[0:1], dtype=dtype, device=device)], dim=1))
        X_pinn = [x0.copy()]
        t0 = time.perf_counter()
        for i in range(H):
            u_t = torch.tensor(U[i : i + 1], dtype=dtype, device=device)
            x_t = model(torch.cat([t_t, x_t, u_t], dim=1))
            X_pinn.append(x_t[0].cpu().numpy().copy())
        pinn_ms = 1000.0 * (time.perf_counter() - t0) / H
    X_pinn = np.array(X_pinn)

    return X_ref, X_pinn, pinn_ms, rk45_ms


def angle_metrics(T, X_ref, X_pinn):
    """Compute angle MAE/RMSE over full horizon [0, 4s] and early horizon [0, 2s]."""
    err = np.abs(X_ref[:, :2] - X_pinn[:, :2])
    mask_2s = T <= 2.0 + 1e-9
    return {
        "mae_full": float(np.mean(err)),
        "rmse_full": float(np.sqrt(np.mean(err ** 2))),
        "max_full": float(np.max(err)),
        "mae_2s": float(np.mean(err[mask_2s])),
        "rmse_2s": float(np.sqrt(np.mean(err[mask_2s] ** 2))),
        "q1_mae": float(np.mean(err[:, 0])),
        "q2_mae": float(np.mean(err[:, 1])),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare self-loop rollout (Fig. 6) vs paper.")
    parser.add_argument("--run-dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "drm_2link"))
    parser.add_argument("--u-amp", type=float, default=0.5, help="Sinusoidal input amplitude (paper uses 0.5).")
    parser.add_argument("--tau", type=float, default=0.2, help="Sampling period tau (paper uses 0.2s).")
    parser.add_argument("--horizon", type=int, default=20, help="Self-loop steps H (paper uses 20 -> 4.0s).")
    args = parser.parse_args()

    with open(os.path.join(args.run_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    cfg_dict.pop("torch_dtype", None)
    cfg = PINNConfig(**cfg_dict)
    cfg.device = "cpu"  # Fair CPU inference comparison against TF paper model

    dynamics = build_dynamics(cfg)
    lb, ub = cfg.default_bounds()
    model = ManipulatorPINN(
        lb=lb, ub=ub, n_dof=cfg.n_dof, n_layers=cfg.n_layers, n_neurons=cfg.n_neurons, dtype=cfg.torch_dtype
    ).to(device=cfg.device)
    ckpt = torch.load(os.path.join(args.run_dir, "final.pt"), map_location=cfg.device)
    model.load_state_dict(ckpt["state_dict"])

    H, tau = args.horizon, args.tau
    T_drm = np.arange(0.0, H * tau + tau, tau)
    U1 = args.u_amp * np.sin(np.linspace(0.0, 2.0 * np.pi, H))
    U_drm = np.column_stack([U1, -U1])
    x0 = np.zeros(4, dtype=np.float64)

    X_ref_drm, X_pinn_drm, drm_pinn_ms, drm_rk45_ms = run_drm_self_loop(
        model, dynamics, x0, U_drm, tau, cfg.torch_dtype, cfg.device
    )
    m_drm = angle_metrics(T_drm, X_ref_drm, X_pinn_drm)

    # Load paper Fig. 6 rollout exported from resources/weights
    paper_npz = np.load(os.path.join(args.run_dir, "paper_fig6_rollout.npz"))
    T_pap = paper_npz["T"]
    U_pap = paper_npz["U"]
    X_ref_pap = paper_npz["X_ref"]
    X_pinn_pap = paper_npz["X_pinn"]
    pap_pinn_ms = float(paper_npz["pinn_ms"])
    pap_rk45_ms = float(paper_npz["rk45_ms"])
    m_pap = angle_metrics(T_pap, X_ref_pap, X_pinn_pap)

    print("=== Self-Loop Prediction Comparison (H=20, tau=0.2s, x0=0) ===")
    print(f"Paper (Schunk pretrained): MAE(0-2s)={m_pap['mae_2s']:.4f} rad | MAE(0-4s)={m_pap['mae_full']:.4f} rad | "
          f"RMSE(0-4s)={m_pap['rmse_full']:.4f} | PINN={pap_pinn_ms:.2f} ms vs RK45={pap_rk45_ms:.2f} ms")
    print(f"Yours (drm_2link final.pt): MAE(0-2s)={m_drm['mae_2s']:.4f} rad | MAE(0-4s)={m_drm['mae_full']:.4f} rad | "
          f"RMSE(0-4s)={m_drm['rmse_full']:.4f} | PINN={drm_pinn_ms:.2f} ms vs RK45={drm_rk45_ms:.2f} ms")

    # 3x2 Fig. 5 & Fig. 6 style side-by-side plot
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 9.5), sharex=True)
    cols = [
        ("Paper Pretrained (Schunk 2-DoF, Fig. 6)", T_pap, U_pap, X_ref_pap, X_pinn_pap, m_pap, "Input (A)", (r"\alpha", r"\beta")),
        (f"Your Trained Model (drm_2link, final.pt)", T_drm, U_drm, X_ref_drm, X_pinn_drm, m_drm, "Torque (Nm)", (r"q_1", r"q_2")),
    ]

    for c_idx, (title, T, U, X_ref, X_pinn, met, u_ylabel, (n1, n2)) in enumerate(cols):
        # Row 0: ZOH input sequence (Fig. 5 style)
        ax = axes[0, c_idx]
        U_step = np.vstack([U, U[-1:]])
        ax.step(T, U_step[:, 0], where="post", lw=2.0, label=r"$u_1$")
        ax.step(T, U_step[:, 1], where="post", lw=2.0, label=r"$u_2$")
        ax.set_ylabel(u_ylabel)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8.5, loc="upper right")
        ax.grid(True, alpha=0.3)

        # Row 1: Self-loop joint angles (Fig. 6 style)
        ax = axes[1, c_idx]
        ax.plot(T, X_ref[:, 0], "-", lw=2.2, color="tab:blue", label=rf"${n1}^{{\mathrm{{ref}}}}$")
        ax.plot(T, X_pinn[:, 0], "--", lw=2.0, color="tab:orange", label=rf"$\hat{{{n1}}}$")
        ax.plot(T, X_ref[:, 1], "-", lw=2.2, color="tab:green", label=rf"${n2}^{{\mathrm{{ref}}}}$")
        ax.plot(T, X_pinn[:, 1], "--", lw=2.0, color="tab:red", label=rf"$\hat{{{n2}}}$")
        ax.axvline(2.0, color="gray", linestyle=":", lw=1.1, alpha=0.7)
        ax.set_ylabel("Angle (rad)")
        ax.set_title(f"Self-Loop Angles  |  MAE(0-2s)={met['mae_2s']:.3f}, MAE(0-4s)={met['mae_full']:.3f} rad", fontsize=9.5)
        ax.legend(fontsize=8.5, ncol=2)
        ax.grid(True, alpha=0.3)

        # Row 2: Absolute angle error (log scale)
        ax = axes[2, c_idx]
        e1 = np.maximum(np.abs(X_ref[:, 0] - X_pinn[:, 0]), 1e-6)
        e2 = np.maximum(np.abs(X_ref[:, 1] - X_pinn[:, 1]), 1e-6)
        ax.semilogy(T, e1, lw=1.8, color="tab:blue", label=rf"$|{n1}^{{\mathrm{{ref}}}} - \hat{{{n1}}}|$ (MAE={met['q1_mae']:.3f})")
        ax.semilogy(T, e2, lw=1.8, color="tab:red", label=rf"$|{n2}^{{\mathrm{{ref}}}} - \hat{{{n2}}}|$ (MAE={met['q2_mae']:.3f})")
        ax.axvline(2.0, color="gray", linestyle=":", lw=1.1, alpha=0.7)
        ax.set_xlabel("Time t (s)")
        ax.set_ylabel("Absolute Error (rad, log)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Open-Loop Self-Loop Prediction Comparison (Fig. 5 & Fig. 6 Setup: H = 20, tau = 0.2 s)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = os.path.join(args.run_dir, "self_loop_fig6_comparison.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved comparison figure to {out_png}")


if __name__ == "__main__":
    main()
