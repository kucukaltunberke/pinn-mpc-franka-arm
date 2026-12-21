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
        dtype: torch.dtype = torch.float64,
        include_gravity: bool = True,
        use_damping: bool = True,
    ):
        # Add the cloned DRM repository to sys.path without changing the environment PYTHONPATH
        if drm_repo_path not in sys.path:
            sys.path.insert(0, drm_repo_path)

        from differentiable_robot_model.robot_model import DifferentiableRobotModel
        from differentiable_robot_model.urdf_utils import URDFRobotModel

        # Ensure DRM internal tensors match requested dtype (e.g. float64 for stable L-BFGS)
        torch.set_default_dtype(dtype)
        if not getattr(URDFRobotModel.get_body_parameters_from_urdf, "_dtype_patched", False):
            orig_fn = URDFRobotModel.get_body_parameters_from_urdf

            def _get_params_with_default_dtype(urdf_self, i, link):
                params = orig_fn(urdf_self, i, link)
                dt = torch.get_default_dtype()
                return {
                    k: (v.to(dt) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                    for k, v in params.items()
                }

            _get_params_with_default_dtype._dtype_patched = True
            URDFRobotModel.get_body_parameters_from_urdf = _get_params_with_default_dtype

        self.drm = DifferentiableRobotModel(urdf_path, device=device).to(dtype=dtype)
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
