"""Wrapper around facebookresearch/differentiable-robot-model (URDF RNEA dynamics)."""

import sys

import torch


class DRMDynamics:
    """Autograd-compatible rigid-body inverse dynamics backed by a URDF file."""

    def __init__(
        self,
        urdf_path: str,
        drm_repo_path: str,
        device: str = "cpu",
        include_gravity: bool = True,
        use_damping: bool = True,
    ):
        # Add the cloned DRM repository to sys.path without changing the environment PYTHONPATH
        if drm_repo_path not in sys.path:
            sys.path.insert(0, drm_repo_path)

        from differentiable_robot_model.robot_model import DifferentiableRobotModel

        self.drm = DifferentiableRobotModel(urdf_path, device=device)
        self.n_dof = self.drm._n_dofs
        self.include_gravity = include_gravity
        self.use_damping = use_damping

    def inverse_dynamics(
        self,
        q: torch.Tensor,
        dq_dt: torch.Tensor,
        d2q_dt: torch.Tensor,
    ) -> torch.Tensor:
        """Compute joint torques via differentiable Recursive Newton-Euler Algorithm."""
        return self.drm.compute_inverse_dynamics(
            q,
            dq_dt,
            d2q_dt,
            include_gravity=self.include_gravity,
            use_damping=self.use_damping,
        )

    def dynamic_residual(
        self,
        q: torch.Tensor,
        dq_dt: torch.Tensor,
        d2q_dt: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """Compute tau_inv_dyn(q, dq_dt, d2q_dt) - u."""
        return self.inverse_dynamics(q, dq_dt, d2q_dt) - u
