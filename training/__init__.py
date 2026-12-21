from .losses import (
    compute_data_loss,
    compute_physics_loss,
    compute_physics_residual,
    compute_total_loss,
)
from .trainer import train_pinn

__all__ = [
    "compute_data_loss",
    "compute_physics_residual",
    "compute_physics_loss",
    "compute_total_loss",
    "train_pinn",
]
