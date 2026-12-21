"""Explicit, stateless loss functions matching PINNs-based-MPC (L = w_data*L_data + w_phys*L_phys)."""

from typing import Tuple

import torch
import torch.nn as nn


def compute_data_loss(
    model: nn.Module,
    X_data: torch.Tensor,
    Y_data: torch.Tensor,
) -> torch.Tensor:
    """MSE on the labeled t=0 initial-condition batch (X_data, Y_data)."""
    y_pred = model(X_data)
    return torch.mean((Y_data - y_pred) ** 2)


def compute_physics_residual(
    model: nn.Module,
    dynamics,
    X_phys: torch.Tensor,
) -> torch.Tensor:
    """Compute [dq/dt - v, dynamic_residual(q, dq/dt, d2q/dt2, u)] on unlabeled X_phys."""
    q, v, dq_dt, d2q_dt, u = model.forward_with_time_derivatives(X_phys)
    kin_res = dq_dt - v
    dyn_res = dynamics.dynamic_residual(q, dq_dt, d2q_dt, u)
    return torch.cat([kin_res, dyn_res], dim=1)


def compute_physics_loss(
    model: nn.Module,
    dynamics,
    X_phys: torch.Tensor,
) -> torch.Tensor:
    """MSE of the ODE/EOM residual f_pred against zero on X_phys."""
    f_pred = compute_physics_residual(model, dynamics, X_phys)
    return torch.mean(f_pred ** 2)


def compute_total_loss(
    model: nn.Module,
    dynamics,
    X_data: torch.Tensor,
    Y_data: torch.Tensor,
    X_phys: torch.Tensor,
    w_data: float = 1.0,
    w_phys: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (L_total, L_data, L_phys) with both datasets explicitly passed in."""
    L_data = compute_data_loss(model, X_data, Y_data)
    L_phys = compute_physics_loss(model, dynamics, X_phys)
    L_total = w_data * L_data + w_phys * L_phys
    return L_total, L_data, L_phys
