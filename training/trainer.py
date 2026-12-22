"""Explicit training loop saving history and checkpoints for future diagnostics."""

import json
import os
import time
from typing import Dict

import numpy as np
import torch

from configs.config import PINNConfig
from data import generate_collocation_points, generate_data_points
from .losses import compute_total_loss


def _save_checkpoint(model: torch.nn.Module, path: str) -> None:
    torch.save({"state_dict": model.state_dict()}, path)


def train_pinn(
    model: torch.nn.Module,
    dynamics,
    lb: np.ndarray,
    ub: np.ndarray,
    cfg: PINNConfig,
    run_dir: str,
) -> Dict:
    """Train model for cfg.n_train resampling rounds (matching N_train in src/train_pinn.py)."""
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    history = {"step": [], "round": [], "phase": [], "L_total": [], "L_data": [], "L_phys": []}
    adam_rounds = 1 if cfg.adam_first_round_only else cfg.n_train
    total_steps = (
        (adam_rounds * cfg.adam_epochs if cfg.optimizer in ("adam", "adam_lbfgs") else 0)
        + (cfg.n_train * cfg.lbfgs_steps if cfg.optimizer in ("lbfgs", "adam_lbfgs") else 0)
    )
    mid_step = max(1, total_steps // 2)
    mid_saved = False

    if cfg.save_checkpoints:
        _save_checkpoint(model, os.path.join(run_dir, "init.pt"))

    t_start = time.perf_counter()
    global_step = 0

    for round_idx in range(1, cfg.n_train + 1):
        # Resample fresh LHS initial-condition and collocation batches each round
        seed_offset = 2 * (round_idx - 1)
        X_data_np, Y_data_np = generate_data_points(
            cfg.n_data, lb, ub, n_dof=cfg.n_dof, seed=cfg.seed + seed_offset
        )
        X_phys_np = generate_collocation_points(
            cfg.n_phys, lb, ub, seed=cfg.seed + seed_offset + 1
        )
        X_data = torch.tensor(X_data_np, dtype=cfg.torch_dtype, device=cfg.device)
        Y_data = torch.tensor(Y_data_np, dtype=cfg.torch_dtype, device=cfg.device)
        X_phys = torch.tensor(X_phys_np, dtype=cfg.torch_dtype, device=cfg.device)
        print(f"--- Round {round_idx}/{cfg.n_train}: resampled N_data={cfg.n_data}, N_phys={cfg.n_phys} ---")

        # Phase 1: Adam (optionally restricted to round 1 only)
        run_adam = (
            cfg.optimizer in ("adam", "adam_lbfgs")
            and cfg.adam_epochs > 0
            and (not cfg.adam_first_round_only or round_idx == 1)
        )
        if run_adam:
            opt_adam = torch.optim.Adam(model.parameters(), lr=cfg.lr)
            for epoch in range(1, cfg.adam_epochs + 1):
                global_step += 1
                opt_adam.zero_grad()
                L_total, L_data, L_phys = compute_total_loss(
                    model, dynamics, X_data, Y_data, X_phys, cfg.w_data, cfg.w_phys
                )
                L_total.backward()
                opt_adam.step()

                if epoch == 1 or epoch % cfg.log_freq == 0 or epoch == cfg.adam_epochs:
                    history["step"].append(global_step)
                    history["round"].append(round_idx)
                    history["phase"].append("adam")
                    history["L_total"].append(float(L_total.item()))
                    history["L_data"].append(float(L_data.item()))
                    history["L_phys"].append(float(L_phys.item()))
                    print(
                        f"[r{round_idx} adam  {global_step:4d}/{total_steps}] "
                        f"L_total={L_total.item():.4e} | L_data={L_data.item():.4e} | L_phys={L_phys.item():.4e}"
                    )

                if cfg.save_checkpoints and not mid_saved and global_step >= mid_step:
                    _save_checkpoint(model, os.path.join(run_dir, "mid.pt"))
                    mid_saved = True

        # Phase 2: L-BFGS (native multi-iter call with fresh-Hessian restarts on line-search stalls)
        if cfg.optimizer in ("lbfgs", "adam_lbfgs") and cfg.lbfgs_steps > 0:
            tol_grad = 1e-12 if cfg.torch_dtype == torch.float64 else 1e-7
            step_offset = global_step
            lbfgs_evals = [0]
            last_logged_eval = [0]
            last_losses = {}
            remaining_iters = cfg.lbfgs_steps
            max_restarts = 10
            prev_restart_loss = float("inf")

            for restart_idx in range(max_restarts + 1):
                if remaining_iters <= 0:
                    break
                opt_lbfgs = torch.optim.LBFGS(
                    model.parameters(),
                    lr=cfg.lbfgs_lr,
                    max_iter=remaining_iters,
                    max_eval=int(remaining_iters * 1.25),
                    tolerance_grad=tol_grad,
                    tolerance_change=cfg.lbfgs_tol,
                    history_size=50,
                    line_search_fn="strong_wolfe",
                )
                evals_before = lbfgs_evals[0]

                def closure():
                    nonlocal mid_saved
                    lbfgs_evals[0] += 1
                    eval_k = lbfgs_evals[0]
                    opt_lbfgs.zero_grad()
                    L_total, L_data, L_phys = compute_total_loss(
                        model, dynamics, X_data, Y_data, X_phys, cfg.w_data, cfg.w_phys
                    )
                    L_total.backward()
                    last_losses["total"] = float(L_total.item())
                    last_losses["data"] = float(L_data.item())
                    last_losses["phys"] = float(L_phys.item())

                    curr_step = step_offset + eval_k
                    if eval_k == 1 or eval_k % cfg.log_freq == 0:
                        last_logged_eval[0] = eval_k
                        history["step"].append(curr_step)
                        history["round"].append(round_idx)
                        history["phase"].append("lbfgs")
                        history["L_total"].append(last_losses["total"])
                        history["L_data"].append(last_losses["data"])
                        history["L_phys"].append(last_losses["phys"])
                        print(
                            f"[r{round_idx} lbfgs eval {eval_k:6d} (step {curr_step}/{total_steps})] "
                            f"L_total={last_losses['total']:.4e} | "
                            f"L_data={last_losses['data']:.4e} | "
                            f"L_phys={last_losses['phys']:.4e}"
                        )

                    if cfg.save_checkpoints and not mid_saved and curr_step >= mid_step:
                        _save_checkpoint(model, os.path.join(run_dir, "mid.pt"))
                        mid_saved = True
                    return L_total

                opt_lbfgs.step(closure)
                evals_used = lbfgs_evals[0] - evals_before
                remaining_iters -= evals_used
                curr_loss = last_losses.get("total", float("inf"))

                # Stop if we finished the budget or a fresh Hessian restart made no progress
                if remaining_iters <= 0 or curr_loss >= prev_restart_loss - max(cfg.lbfgs_tol, 1e-12):
                    break
                prev_restart_loss = curr_loss
                print(f"[r{round_idx} lbfgs] Restarting fresh Hessian ({restart_idx + 1}/{max_restarts}) at eval {lbfgs_evals[0]}, L={curr_loss:.4e}")

            global_step = step_offset + lbfgs_evals[0]
            if lbfgs_evals[0] != last_logged_eval[0] and last_losses:
                history["step"].append(global_step)
                history["round"].append(round_idx)
                history["phase"].append("lbfgs")
                history["L_total"].append(last_losses["total"])
                history["L_data"].append(last_losses["data"])
                history["L_phys"].append(last_losses["phys"])
                print(
                    f"[r{round_idx} lbfgs end  {lbfgs_evals[0]:6d} (step {global_step}/{total_steps})] "
                    f"L_total={last_losses['total']:.4e} | "
                    f"L_data={last_losses['data']:.4e} | "
                    f"L_phys={last_losses['phys']:.4e}"
                )

    elapsed = time.perf_counter() - t_start
    if cfg.save_checkpoints:
        _save_checkpoint(model, os.path.join(run_dir, "final.pt"))

    result = {"elapsed_s": elapsed, "history": history}
    with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
