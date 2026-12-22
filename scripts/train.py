"""Clean CLI entry point for training a 2-DoF PINN surrogate."""

import argparse
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs import PINNConfig
from test_cases import build_dynamics
from models import ManipulatorPINN
from training import train_pinn


def parse_args():
    defaults = PINNConfig()
    parser = argparse.ArgumentParser(description="Train a 2-DoF PINN surrogate.")
    parser.add_argument(
        "--dynamics",
        choices=["schunk_analytical", "drm_2link"],
        default=defaults.dynamics_name,
        help="Test-case dynamics backend in test_cases/.",
    )
    parser.add_argument("--optimizer", choices=["adam", "lbfgs", "adam_lbfgs"], default=defaults.optimizer)
    parser.add_argument("--adam-epochs", type=int, default=defaults.adam_epochs)
    parser.add_argument(
        "--adam-first-round-only",
        action="store_true",
        default=defaults.adam_first_round_only,
        help="Run Adam only on round 1; subsequent resampled rounds use L-BFGS only.",
    )
    parser.add_argument("--lbfgs-steps", type=int, default=defaults.lbfgs_steps)
    parser.add_argument("--lbfgs-tol", type=float, default=defaults.lbfgs_tol)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--n-train", type=int, default=defaults.n_train, help="Outer resampling rounds (matches N_train).")
    parser.add_argument("--n-data", type=int, default=defaults.n_data)
    parser.add_argument("--n-phys", type=int, default=defaults.n_phys)
    parser.add_argument("--w-data", type=float, default=defaults.w_data)
    parser.add_argument("--w-phys", type=float, default=defaults.w_phys)
    parser.add_argument("--log-freq", type=int, default=defaults.log_freq)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=defaults.device)
    parser.add_argument("--dtype", choices=["float32", "float64"], default=defaults.dtype)
    parser.add_argument("--run-name", type=str, default=None, help="Subfolder name under outputs/.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    cfg = PINNConfig(
        dynamics_name=args.dynamics,
        optimizer=args.optimizer,
        adam_epochs=args.adam_epochs,
        adam_first_round_only=args.adam_first_round_only,
        lbfgs_steps=args.lbfgs_steps,
        lbfgs_tol=args.lbfgs_tol,
        lr=args.lr,
        n_train=args.n_train,
        n_data=args.n_data,
        n_phys=args.n_phys,
        w_data=args.w_data,
        w_phys=args.w_phys,
        log_freq=args.log_freq,
        seed=args.seed,
        device=device,
        dtype=args.dtype,
    )

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # 1. Build dynamics backend and input bounds
    dynamics = build_dynamics(cfg)
    lb, ub = cfg.default_bounds()

    # 2. Build MLP model
    model = ManipulatorPINN(
        lb=lb,
        ub=ub,
        n_dof=cfg.n_dof,
        n_layers=cfg.n_layers,
        n_neurons=cfg.n_neurons,
        dtype=cfg.torch_dtype,
    ).to(device=cfg.device)

    # 3. Run explicit training loop (resampling fresh LHS batches each round)
    run_name = args.run_name or cfg.dynamics_name
    run_dir = os.path.join(cfg.output_dir, run_name)
    print(
        f"Training dynamics={cfg.dynamics_name} | dtype={cfg.torch_dtype} | device={cfg.device} | "
        f"N_train={cfg.n_train}, N_data={cfg.n_data}, N_phys={cfg.n_phys} | "
        f"w_data={cfg.w_data}, w_phys={cfg.w_phys}"
    )
    res = train_pinn(model, dynamics, lb, ub, cfg, run_dir)
    last_idx = -1
    print(
        f"Done in {res['elapsed_s']:.2f}s | "
        f"final L_total={res['history']['L_total'][last_idx]:.4e}, "
        f"L_data={res['history']['L_data'][last_idx]:.4e}, "
        f"L_phys={res['history']['L_phys'][last_idx]:.4e}"
    )
    print(f"Saved checkpoints and history to {run_dir}")


if __name__ == "__main__":
    main()
