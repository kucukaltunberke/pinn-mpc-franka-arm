"""Normalized Tanh MLP matching PINNs-based-MPC/src/model/nn.py (no hidden state)."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class ManipulatorPINN(nn.Module):
    """Maps [t, x0, u] -> y_pred = [q, dq_dt] with explicit autograd time derivatives."""

    def __init__(
        self,
        lb: np.ndarray,
        ub: np.ndarray,
        n_dof: int = 2,
        n_layers: int = 4,
        n_neurons: int = 64,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        self.n_dof = n_dof
        self.input_dim = len(lb)
        self.output_dim = 2 * n_dof

        self.register_buffer("lb", torch.tensor(lb, dtype=dtype))
        self.register_buffer("ub", torch.tensor(ub, dtype=dtype))

        layers = []
        in_features = self.input_dim
        for _ in range(n_layers):
            linear = nn.Linear(in_features, n_neurons)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend([linear, nn.Tanh()])
            in_features = n_neurons

        output_layer = nn.Linear(in_features, self.output_dim)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)

        self.net = nn.Sequential(*layers).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize inputs to [-1, 1] and predict state [q, v]."""
        x_norm = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0
        return self.net(x_norm)

    def forward_with_time_derivatives(
        self, X_phys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward pass on collocation points and compute dq/dt, d2q/dt2 via autograd."""
        n_state = 2 * self.n_dof
        t = X_phys[:, 0:1].clone().detach().requires_grad_(True)
        x0 = X_phys[:, 1 : 1 + n_state]
        u = X_phys[:, 1 + n_state :]

        y_pred = self.forward(torch.cat([t, x0, u], dim=1))
        q = y_pred[:, : self.n_dof]
        v = y_pred[:, self.n_dof :]

        dq_dt = torch.cat(
            [torch.autograd.grad(q[:, i].sum(), t, create_graph=True)[0] for i in range(self.n_dof)],
            dim=1,
        )
        d2q_dt = torch.cat(
            [torch.autograd.grad(v[:, i].sum(), t, create_graph=True)[0] for i in range(self.n_dof)],
            dim=1,
        )
        return q, v, dq_dt, d2q_dt, u
