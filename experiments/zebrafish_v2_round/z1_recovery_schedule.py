"""Covariance-only direct-OU observation policies; no fluorescence inputs."""
from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dger

if __package__:
    from .z1_recovery_riccati import posterior_path
else:
    from z1_recovery_riccati import posterior_path

RISK_MEAN_WEIGHT = 0.5
SWITCH_WEIGHT = 0.005


class RecoveryDesign:
    def __init__(self, decay: np.ndarray, noise: np.ndarray, white: np.ndarray, weight: np.ndarray):
        self.scale = decay[:, None] * decay
        self.noise = noise
        self.white = white
        self.weight = weight
        self.root = np.linalg.cholesky(weight)

    def information(self, cells: np.ndarray) -> np.ndarray:
        rows = self.white[cells]
        return rows.swapaxes(-1, -2) @ rows

    def update(self, previous: np.ndarray, information: np.ndarray) -> np.ndarray:
        return next(posterior_path(self.scale, self.noise, previous, information, 1))

    def risk(self, covariance: np.ndarray) -> np.ndarray:
        return np.einsum("ij,...ji->...", self.weight, covariance)

    def greedy(self, previous: np.ndarray, budget: int) -> np.ndarray:
        """Exact rank-one trace gain on the predicted belief, greedy within one frame."""
        P = self.scale * previous + self.noise
        u = self.white
        projected = u @ P
        Z = np.asfortranarray(projected @ self.root)  # row i is u_i^T P W^(1/2)
        denominator = 1 + np.einsum("ij,ij->i", u, projected)
        selected = np.empty(budget, dtype=int)
        for t in range(budget):
            gains = np.einsum("ij,ij->i", Z, Z) / denominator
            gains[selected[:t]] = -np.inf
            j = int(np.argmax(gains))
            selected[t] = j
            if t + 1 < budget:
                v = P @ u[j]
                coupling = u @ v
                den = denominator[j]
                scaled = coupling / den
                # Greedy ranking is updated for every remaining row in O(Cd).
                Z = dger(-1.0, scaled, Z[j].copy(), a=Z, overwrite_a=1)
                denominator -= coupling * scaled
                P -= np.outer(v, v / den)
        return np.sort(selected)

    def rollout(self, initial: np.ndarray, frames: int, budget: int) -> np.ndarray:
        """Value-free replay of the covariance-feedback policy."""
        plan = np.empty((frames, budget), dtype=int)
        P = initial
        for t in range(frames):
            plan[t] = self.greedy(P, budget)
            P = self.update(P, self.information(plan[t]))
        return plan

    def task(self, initial: np.ndarray, plan: np.ndarray, weights: np.ndarray) -> np.ndarray:
        P = initial
        risk = np.zeros(P.shape[:-2])
        for J, w in zip(self.information(plan), weights, strict=True):
            P = self.update(P, J)
            risk += w * self.risk(P)
        return risk


def switched(prev: np.ndarray, next_: np.ndarray) -> int:
    return int(len(next_) - np.intersect1d(prev, next_, assume_unique=True).size)


def switch_rate(plan: np.ndarray) -> float:
    return sum(switched(before, after) for before, after in zip(plan[:-1], plan[1:], strict=True)) / plan[1:].size


def optimize(design: RecoveryDesign, priors: np.ndarray, initial: np.ndarray, menu: np.ndarray,
             weights: np.ndarray, mean_weight: float = 1.0, switch_weight: float = 0.0) -> np.ndarray:
    frames, budget = initial.shape
    full_menu = np.concatenate((initial[None], menu))
    masks, labels = np.unique(full_menu.reshape(-1, budget), axis=0, return_inverse=True)
    labels = labels.reshape(full_menu.shape[:2])
    plan, alternatives = labels[0].copy(), labels[1:]
    info = design.information(masks)

    # In a backward sweep the prefix still equals the original plan.
    prefix_cov = [priors]
    prefix_risk = [np.zeros(len(priors))]
    for j, w in zip(plan, weights, strict=True):
        P = design.update(prefix_cov[-1], info[j])
        prefix_cov.append(P)
        prefix_risk.append(prefix_risk[-1] + w * design.risk(P))
    for t in reversed(range(frames)):
        neighbors = plan[max(0, t - 1):min(frames, t + 2)]
        options = np.unique(np.concatenate((neighbors, alternatives[:, t])))
        P = design.update(prefix_cov[t], info[options, None])
        task = prefix_risk[t] + weights[t] * design.risk(P)
        for j in range(t + 1, frames):
            P = design.update(P, info[plan[j]])
            task += weights[j] * design.risk(P)
        score = mean_weight * task.mean(axis=1) + (1 - mean_weight) * task.max(axis=1)
        if switch_weight:
            for i, option in enumerate(options):
                change = (switched(masks[plan[t - 1]], masks[option]) if t > 0 else 0)
                change += switched(masks[option], masks[plan[t + 1]]) if t + 1 < frames else 0
                score[i] += switch_weight * change / (budget * (frames - 1))
        best, current = int(np.argmin(score)), int(np.searchsorted(options, plan[t]))
        if score[best] < score[current] - 1e-12:
            plan[t] = options[best]
    return masks[plan]
