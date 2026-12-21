"""Sampling utilities matching PINNs-based-MPC/src/utils/data.py."""

from typing import Optional, Tuple

import numpy as np


def lhs_sample(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Pure-NumPy Latin Hypercube Sampler on [0, 1]^dim (avoids pyDOE dependency)."""
    cut = np.linspace(0.0, 1.0, n_samples + 1, dtype=np.float64)
    u = rng.random((n_samples, dim))
    samples = np.empty((n_samples, dim), dtype=np.float64)
    for d in range(dim):
        pts = cut[:-1] + u[:, d] * (cut[1:] - cut[:-1])
        rng.shuffle(pts)
        samples[:, d] = pts
    return samples


def generate_data_points(
    n_data: int,
    lb: np.ndarray,
    ub: np.ndarray,
    n_dof: int = 2,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample initial-condition points at t=0 with trivial label Y_data = x0."""
    rng = np.random.default_rng(seed)
    n_state = 2 * n_dof
    rest = lb[1:] + (ub[1:] - lb[1:]) * lhs_sample(n_data, len(ub) - 1, rng)
    X_data = np.hstack((np.zeros((n_data, 1), dtype=lb.dtype), rest.astype(lb.dtype)))
    Y_data = X_data[:, 1 : 1 + n_state].copy()
    return X_data, Y_data


def generate_collocation_points(
    n_phys: int,
    lb: np.ndarray,
    ub: np.ndarray,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Sample unlabeled collocation points X_phys across [lb, ub] (including t in [0, dt])."""
    rng = np.random.default_rng(seed)
    X_phys = lb + (ub - lb) * lhs_sample(n_phys, len(ub), rng)
    return X_phys.astype(lb.dtype)


def load_schunk_data(path: str):
    """Load reference data and bounds from resources/data.npz (matches src/utils/data.py:load_data)."""
    npzfile = np.load(path)
    lb = npzfile["lb"]
    ub = npzfile["ub"]
    X_star = npzfile["X"]
    Y_star = npzfile["Y"]
    X_test = npzfile["X_test"]
    Y_test = npzfile["Y_test"]
    input_dim = X_star.shape[1]
    output_dim = Y_star.shape[1]
    return lb, ub, input_dim, output_dim, X_test, Y_test, X_star, Y_star
