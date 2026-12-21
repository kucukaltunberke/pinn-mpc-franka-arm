"""1-to-1 PyTorch port of PINNs-based-MPC/src/utils/system.py (Schunk PowerCube 2-DoF)."""

from scipy.constants import g
import torch


def M_tensor(beta: torch.Tensor, i_PR90: torch.Tensor) -> torch.Tensor:
    """Return mass matrices of the robot for multiple values of beta."""
    M_1 = torch.stack(
        [
            0.00005267 * i_PR90 ** 2 + 0.6215099724 * torch.cos(beta) + 0.9560375168565,
            0.00005267 * i_PR90 + 0.3107549862 * torch.cos(beta) + 0.6608899068565,
        ],
        dim=1,
    )
    M_2 = torch.stack(
        [
            0.00005267 * i_PR90 + 0.3107549862 * torch.cos(beta) + 0.6608899068565,
            0.00005267 * i_PR90 ** 2 + 0.6608899068565,
        ],
        dim=1,
    )
    return torch.stack([M_1, M_2], dim=2)


def k_tensor(dalpha_dt: torch.Tensor, beta: torch.Tensor, dbeta_dt: torch.Tensor) -> torch.Tensor:
    """Return Coriolis/centrifugal/gyroscopic force vectors k(q, dq)."""
    k1 = (
        0.040968 * dalpha_dt ** 2 * torch.sin(beta) * (0.18 * torch.cos(beta) + 0.5586)
        - 0.18 * torch.sin(beta) * (
            1.714 * (0.07205 * dalpha_dt + 0.07205 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 1.714 * (0.08262 * dalpha_dt + 0.08262 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 1.714 * (0.04321 * dalpha_dt + 0.04321 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 1.714 * (0.09238 * dalpha_dt + 0.09238 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.30852 * dalpha_dt ** 2 * torch.cos(beta)
            + 1.714 * (0.0574 * dalpha_dt + 0.0574 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 1.714 * (0.11679 * dalpha_dt + 0.11679 * dbeta_dt) * (dalpha_dt + dbeta_dt)
        )
        - 0.36 * torch.sin(beta) * (
            0.1138 * (0.06415 * dalpha_dt + 0.06415 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.1138 * (0.07205 * dalpha_dt + 0.07205 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.1138 * (0.08262 * dalpha_dt + 0.08262 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.1138 * (0.04321 * dalpha_dt + 0.04321 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.1138 * (0.09238 * dalpha_dt + 0.09238 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.020484 * dalpha_dt ** 2 * torch.cos(beta)
            + 0.1138 * (0.0574 * dalpha_dt + 0.0574 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.1138 * (0.11679 * dalpha_dt + 0.11679 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.1138 * (0.03 * dalpha_dt + 0.03 * dbeta_dt) * (dalpha_dt + dbeta_dt)
        )
        - 0.18 * torch.sin(beta) * (
            2.751 * (0.04321 * dalpha_dt + 0.04321 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.49518 * dalpha_dt ** 2 * torch.cos(beta)
        )
        - 0.18 * torch.sin(beta) * (
            1.531 * (0.08262 * dalpha_dt + 0.08262 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 1.531 * (0.04321 * dalpha_dt + 0.04321 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.27558 * dalpha_dt ** 2 * torch.cos(beta)
            + 1.531 * (0.11679 * dalpha_dt + 0.11679 * dbeta_dt) * (dalpha_dt + dbeta_dt)
        )
        - 0.18 * torch.sin(beta) * (
            0.934 * (0.08262 * dalpha_dt + 0.08262 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.934 * (0.04321 * dalpha_dt + 0.04321 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.934 * (0.09238 * dalpha_dt + 0.09238 * dbeta_dt) * (dalpha_dt + dbeta_dt)
            + 0.16812 * dalpha_dt ** 2 * torch.cos(beta)
            + 0.934 * (0.11679 * dalpha_dt + 0.11679 * dbeta_dt) * (dalpha_dt + dbeta_dt)
        )
        + 0.16812 * dalpha_dt ** 2 * torch.sin(beta) * (0.18 * torch.cos(beta) + 0.335)
        + 0.49518 * dalpha_dt ** 2 * torch.sin(beta) * (0.18 * torch.cos(beta) + 0.04321)
        + 0.30852 * dalpha_dt ** 2 * torch.sin(beta) * (0.18 * torch.cos(beta) + 0.46445)
        + 0.27558 * dalpha_dt ** 2 * torch.sin(beta) * (0.18 * torch.cos(beta) + 0.24262)
    )
    k2 = 0.3107549862 * dalpha_dt ** 2 * torch.sin(beta)
    return torch.stack([k1, k2], dim=1)


def q_tensor(
    alpha: torch.Tensor,
    dalpha_dt: torch.Tensor,
    beta: torch.Tensor,
    dbeta_dt: torch.Tensor,
) -> torch.Tensor:
    """Return applied/reaction force vectors q(q, dq) including gravity and Stribeck friction."""
    q1 = (
        0.33777 * g * torch.sin(alpha)
        - 3.924 * torch.tanh(5 * dalpha_dt)
        - 10.838 * torch.tanh(10 * dalpha_dt)
        - 2.236 * torch.tanh(20 * dalpha_dt)
        - 76.556 * dalpha_dt
        - 1.288368 * g * torch.cos(alpha + beta) * torch.sin(beta)
        + 0.2276 * g * torch.sin(alpha + beta) * (0.18 * torch.cos(beta) + 0.5586)
        + 0.934 * g * torch.sin(alpha + beta) * (0.18 * torch.cos(beta) + 0.335)
        + 2.751 * g * torch.sin(alpha + beta) * (0.18 * torch.cos(beta) + 0.04321)
        + 1.714 * g * torch.sin(alpha + beta) * (0.18 * torch.cos(beta) + 0.46445)
        + 1.531 * g * torch.sin(alpha + beta) * (0.18 * torch.cos(beta) + 0.24262)
    )
    q2 = (
        1.72641659 * g * torch.sin(alpha + beta)
        - 0.368 * torch.tanh(5 * dbeta_dt)
        - 0.368 * torch.tanh(10 * dbeta_dt)
        - 8.342 * torch.tanh(100 * dbeta_dt)
        - 0.492 * torch.sign(dbeta_dt)
        - 56.231 * dbeta_dt
    )
    return torch.stack([q1, q2], dim=1)


def B_tensor(i_PR90: torch.Tensor) -> torch.Tensor:
    """Return input matrices B of shape [B, 2, 2]."""
    zeros = torch.zeros_like(i_PR90)
    B_1 = torch.stack([i_PR90, zeros], dim=1)
    B_2 = torch.stack([zeros, i_PR90], dim=1)
    return torch.stack([B_1, B_2], dim=2)


class SchunkAnalyticalDynamics:
    """Wrapper matching ManipulatorInformedNN.f_model dynamic residual: M*ddq + k - q - B*u."""

    n_dof = 2

    def __init__(self, i_PR90: float = 161.0):
        self.i_PR90 = i_PR90

    def dynamic_residual(
        self,
        q: torch.Tensor,
        dq_dt: torch.Tensor,
        d2q_dt: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """Compute M(q)*d2q_dt + k(q, dq_dt) - q_react(q, dq_dt) - B*u."""
        i_PR90 = torch.full((q.shape[0],), self.i_PR90, dtype=q.dtype, device=q.device)
        M_t = M_tensor(q[:, 1], i_PR90)
        k_t = k_tensor(dq_dt[:, 0], q[:, 1], dq_dt[:, 1])
        q_t = q_tensor(q[:, 0], dq_dt[:, 0], q[:, 1], dq_dt[:, 1])
        B_t = B_tensor(i_PR90)
        return (
            torch.bmm(M_t, d2q_dt.unsqueeze(-1)).squeeze(-1)
            + k_t
            - q_t
            - torch.bmm(B_t, u.unsqueeze(-1)).squeeze(-1)
        )
