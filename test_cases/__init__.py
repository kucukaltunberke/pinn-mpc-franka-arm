"""Factory exposing 2-DoF test-case dynamics backends through a uniform interface."""

import os

from configs.config import PINNConfig
from .drm_dynamics import DRMDynamics
from .schunk_analytical import SchunkAnalyticalDynamics


def build_dynamics(cfg: PINNConfig):
    """Instantiate the dynamics backend selected in cfg.dynamics_name."""
    if cfg.dynamics_name == "schunk_analytical":
        return SchunkAnalyticalDynamics()
    if cfg.dynamics_name == "drm_2link":
        urdf_path = os.path.join(cfg.drm_repo_path, "diff_robot_data", "2link_robot.urdf")
        return DRMDynamics(
            urdf_path=urdf_path,
            drm_repo_path=cfg.drm_repo_path,
            device=cfg.device,
            dtype=cfg.torch_dtype,
            include_gravity=True,
            use_damping=True,
        )
    raise ValueError(
        f"Unknown dynamics_name '{cfg.dynamics_name}'. "
        "Choose from 'schunk_analytical' or 'drm_2link'."
    )


__all__ = [
    "SchunkAnalyticalDynamics",
    "DRMDynamics",
    "build_dynamics",
]
