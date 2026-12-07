"""Finite-task Riccati design for repeated observations of a diagonal OU state.

The gradient screens candidates; selection uses the exact path objective on
that shortlist. No measurements or trial outcomes enter this module.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular


def posterior_path(scale: np.ndarray, noise: np.ndarray, initial: np.ndarray,
                   information: np.ndarray, frames: int):
    """Compute filtered covariances, allowing leading batch and gap axes."""
    P = initial
    identity = np.eye(scale.shape[0])
    for _ in range(frames):
        L = np.linalg.cholesky(scale * P + noise)
        Lt = L.swapaxes(-1, -2)
        factor = np.linalg.cholesky(identity + Lt @ information @ L)
        root_t = solve_triangular(factor, Lt, lower=True, check_finite=False)
        P = root_t.swapaxes(-1, -2) @ root_t
        yield P


class OUTraceObjective:
    """Mean filtered probe trace over a fixed task and equally weighted gap priors."""

    def __init__(self, decay: np.ndarray, innovation: np.ndarray, priors: np.ndarray,
                 weight: np.ndarray, frames: int):
        self.decay = decay
        self.scale = decay[:, None] * decay
        self.noise = innovation
        self.priors = priors
        self.weight = weight
        self.frames = frames

    def risks(self, information: np.ndarray) -> np.ndarray:
        """One exactly evaluated risk per information matrix in a batch."""
        risks = np.zeros(len(information))
        for P in posterior_path(self.scale, self.noise, self.priors, information[:, None], self.frames):
            risks += np.einsum("ij,kgji->kg", self.weight, P).mean(axis=1)
        return risks / self.frames

    def marginal_matrix(self, information: np.ndarray) -> np.ndarray:
        """Negative derivative of risk wrt one static information matrix.

        dP = (I-P J) dP_minus (I-P J)^T - P dJ P. Backpropagate through
        the prediction step before accumulating the information derivative.
        """
        path = list(posterior_path(self.scale, self.noise, self.priors, information, self.frames))
        I = np.eye(len(self.decay))
        derivative = np.zeros_like(self.priors)
        back = np.zeros_like(self.priors)
        for P in reversed(path):
            back += self.weight
            derivative += P @ back @ P
            B_A = (I - P @ information) * self.decay
            back = B_A.swapaxes(-1, -2) @ back @ B_A
        return derivative.mean(axis=0) / self.frames


def select_nested(objective: OUTraceObjective, whitened: np.ndarray, budget: int,
                  shortlist: int) -> tuple[np.ndarray, np.ndarray]:
    """Screen by task derivative, then score shortlisted candidates exactly."""
    C, d = whitened.shape
    order = np.empty(budget, dtype=np.int64)
    already = np.zeros(C, dtype=bool)
    J = np.zeros((d, d))
    history = np.empty(budget + 1)
    history[0] = objective.risks(J[None])[0]
    for step in range(budget):
        score = np.einsum("ij,ij->i", whitened @ objective.marginal_matrix(J), whitened)
        score[already] = -np.inf
        candidates = np.argsort(-score, kind="stable")[:min(shortlist, C - step)]
        rows = whitened[candidates]
        augmented = J + rows[:, :, None] * rows[:, None, :]
        exact = objective.risks(augmented)
        winner = int(np.argmin(exact))
        order[step] = candidates[winner]
        already[order[step]] = True
        J = augmented[winner]
        history[step + 1] = exact[winner]
    if not np.isfinite(history).all() or np.any(np.diff(history) > 1e-10):
        raise RuntimeError("Adding a positive observation changed Riccati risk non-monotonically")
    return order, history
