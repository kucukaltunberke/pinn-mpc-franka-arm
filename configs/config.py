"""Central configuration dataclass for the restructured 2-DoF PINN-MPC project."""

from dataclasses import asdict, dataclass
import os
from typing import Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))


@dataclass
class PINNConfig:
    """All hyperparameters and paths in one explicit place."""

    # Dynamics backend: "schunk_analytical" or "drm_2link"
    dynamics_name: str = "drm_2link"
    n_dof: int = 2

    # MLP architecture (matches src/model/nn.py in PINNs-based-MPC)
    n_layers: int = 4
    n_neurons: int = 64

    # Sampling sizes & outer resampling rounds (matches N_train=2, N_phys=20000 in src/train_pinn.py)
    n_train: int = 2
    n_data: int = 100
    n_phys: int = 20000

    # Paper loss weights: L = w_data * L_data + w_phys * L_phys (no L_0 / lambda_0)
    w_data: float = 1.0
    w_phys: float = 1.0

    # Optimizer settings: "adam", "lbfgs", or "adam_lbfgs"
    optimizer: str = "adam_lbfgs"
    adam_epochs: int = 2000
    adam_first_round_only: bool = False
    lbfgs_steps: int = 5000
    lr: float = 1e-3
    lbfgs_lr: float = 1.0
    lbfgs_tol: float = 0.0  # Early-stop L-BFGS when |dL| <= lbfgs_tol for 20 steps (0 disables)

    # Logging, reproducibility, precision, and outputs
    log_freq: int = 200
    seed: int = 42
    device: str = "cuda"
    dtype: str = "float64"  # "float64" (best L-BFGS convergence; fast on A100/CPU) or "float32" (fast on T4/3060)
    save_checkpoints: bool = True

    # Existing workspace resource paths
    schunk_data_path: str = os.path.join(
        WORKSPACE_ROOT, "paper code", "PINNs-based-MPC", "resources", "data.npz"
    )
    drm_repo_path: str = os.path.join(
        WORKSPACE_ROOT, "paper code", "PINNs-based-MPC", "drm_comparison", "differentiable-robot-model"
    )
    output_dir: str = os.path.join(PROJECT_ROOT, "outputs")

    @property
    def torch_dtype(self) -> torch.dtype:
        """Return torch.float32 or torch.float64 based on cfg.dtype."""
        return torch.float64 if self.dtype == "float64" else torch.float32

    def default_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lb, ub) input bounds matching the selected 2-DoF dynamics backend."""
        np_dtype = np.float32 if self.torch_dtype == torch.float32 else np.float64
        if self.dynamics_name == "schunk_analytical":
            npz = np.load(self.schunk_data_path)
            return npz["lb"].astype(np_dtype), npz["ub"].astype(np_dtype)
        # Bounds for 2link_robot.urdf: [t, q1, q2, dq1, dq2, u1, u2]
        lb = np.array([0.0, -np.pi, -np.pi, -2.5, -2.5, -2.0, -2.0], dtype=np_dtype)
        ub = np.array([0.25, np.pi, np.pi, 2.5, 2.5, 2.0, 2.0], dtype=np_dtype)
        return lb, ub

    def to_dict(self) -> dict:
        """Serialize config to a JSON-compatible dictionary."""
        data = asdict(self)
        data["torch_dtype"] = str(self.torch_dtype)
        return data
