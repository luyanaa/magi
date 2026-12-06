"""MAGI-D D9.2: O(d)-Equivariant Population 9D Covariance & Hierarchical Conformal Prior."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence
import numpy as np

CHI2_9_90 = 14.68365657


def _sym_spd(mat: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
    m = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(m)
    vals = np.maximum(vals, float(min_eig))
    out = (vecs * vals[None, :]) @ vecs.T
    return 0.5 * (out + out.T)


def block_diag_orth(R: np.ndarray, n_blocks: int = 3) -> np.ndarray:
    """Build block-diagonal orthogonal transport matrix I_{n_blocks} kron R."""
    R_arr = np.asarray(R, dtype=np.float64)
    return np.kron(np.eye(int(n_blocks), dtype=np.float64), R_arr)


class PopulationCovariancePrior:
    """Cross-animal O(d)-equivariant 9D forecast error covariance & conformal quantile prior."""

    def __init__(
        self,
        dim: int = 3,
        n_horizons: int = 3,
        min_eig: float = 1e-4,
        conformal_tau: float = 6.0,
        target_alpha: float = 0.10,
        gamma_grid: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    ):
        self.dim = int(dim)
        self.n_horizons = int(n_horizons)
        self.min_eig = float(min_eig)
        self.conformal_tau = float(conformal_tau)
        self.target_alpha = float(target_alpha)
        self.gamma_grid = tuple(float(g) for g in gamma_grid)

        D9 = self.dim * self.n_horizons
        self.cov_canon_: Optional[np.ndarray] = None
        self.conformal_q90_pop_: float = CHI2_9_90
        self.conformal_q90_by_gamma_: dict[float, float] = {g: CHI2_9_90 for g in self.gamma_grid}
        self.n_animals_: int = 0
        self.n_origins_total_: int = 0
        self._D9 = D9

    def fit_from_aligned_errors(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> "PopulationCovariancePrior":
        """Pool canonical-frame 9D errors and empirical covariances equal-weight per animal."""
        if not records:
            raise ValueError("PopulationCovariancePrior requires at least one training record")

        by_animal: dict[str, list[Mapping[str, Any]]] = {}
        for idx, rec in enumerate(records):
            aid = str(rec.get("animal_id", f"rec_{idx}"))
            by_animal.setdefault(aid, []).append(rec)
        self.n_animals_ = len(by_animal)

        D9 = self._D9
        cov_acc = np.zeros((D9, D9), dtype=np.float64)
        total_orig = 0
        animal_entries: list[tuple[np.ndarray, Optional[np.ndarray]]] = []

        for _, arecs in by_animal.items():
            errs_a = []
            covs_a = []
            has_covs = True
            for r in arecs:
                e = np.asarray(r["errors_canon"], dtype=np.float64).reshape(-1, D9)
                if e.shape[0] == 0:
                    continue
                errs_a.append(e)
                if "emp_covs_canon" in r and r["emp_covs_canon"] is not None:
                    ec = np.asarray(r["emp_covs_canon"], dtype=np.float64).reshape(-1, D9, D9)
                    covs_a.append(ec)
                else:
                    has_covs = False
            if not errs_a:
                continue
            E_cat = np.concatenate(errs_a, axis=0)
            total_orig += int(E_cat.shape[0])
            cov_a = _sym_spd((E_cat.T @ E_cat) / float(max(E_cat.shape[0], 1)), min_eig=self.min_eig)
            cov_acc += cov_a
            C_cat = np.concatenate(covs_a, axis=0) if (has_covs and covs_a) else None
            animal_entries.append((E_cat, C_cat, cov_a))

        if not animal_entries:
            self.cov_canon_ = np.eye(D9, dtype=np.float64)
            self.conformal_q90_pop_ = CHI2_9_90
            return self

        self.n_origins_total_ = total_orig
        n_ent = len(animal_entries)
        cov_pool = cov_acc / float(n_ent)
        self.cov_canon_ = _sym_spd(cov_pool, min_eig=self.min_eig)

        def _quantile_for_gamma(gamma: float) -> float:
            q_scores: list[float] = []
            for E_cat, C_cat, cov_a in animal_entries:
                if n_ent >= 2:
                    cov_ref = _sym_spd((cov_acc - cov_a) / float(n_ent - 1), min_eig=self.min_eig)
                else:
                    cov_ref = self.cov_canon_
                for i in range(E_cat.shape[0]):
                    if C_cat is not None:
                        cov_i = _sym_spd((1.0 - gamma) * C_cat[i] + gamma * cov_ref, min_eig=self.min_eig)
                    else:
                        cov_i = cov_ref
                    L = np.linalg.cholesky(cov_i)
                    w = np.linalg.solve(L, E_cat[i])
                    q_scores.append(float(np.sum(w * w)))
            n_q = len(q_scores)
            if n_q < 2:
                return CHI2_9_90
            q_lvl = min(1.0, float(np.ceil((n_q + 1) * (1.0 - self.target_alpha))) / float(n_q))
            q_emp = float(np.quantile(np.asarray(q_scores, dtype=np.float64), q_lvl))
            return float(np.clip(q_emp, 0.8 * CHI2_9_90, 50.0))

        self.conformal_q90_by_gamma_ = {g: _quantile_for_gamma(g) for g in self.gamma_grid}
        self.conformal_q90_pop_ = float(self.conformal_q90_by_gamma_.get(0.5, _quantile_for_gamma(0.5)))
        return self

    def transport_covariance(self, R_align: np.ndarray) -> np.ndarray:
        """Equivariant transport of canonical 9D covariance into target native PCA3 frame."""
        if self.cov_canon_ is None:
            raise RuntimeError("PopulationCovariancePrior must be fitted before transport_covariance")
        R_blk = block_diag_orth(R_align, n_blocks=self.n_horizons)
        return _sym_spd(R_blk @ self.cov_canon_ @ R_blk.T, min_eig=self.min_eig)

    def shrink_covariance(
        self,
        emp_cov_native: np.ndarray,
        R_align: np.ndarray,
        gamma: float,
    ) -> np.ndarray:
        """Linear empirical-Bayes covariance shrinkage toward transported population prior."""
        g = float(np.clip(gamma, 0.0, 1.0))
        pop_nat = self.transport_covariance(R_align)
        emp_spd = _sym_spd(emp_cov_native, min_eig=self.min_eig)
        return _sym_spd((1.0 - g) * emp_spd + g * pop_nat, min_eig=self.min_eig)

    @staticmethod
    def default_gamma(n_fit_steps: int, prior_ess: float = 20.0) -> float:
        nf = max(float(n_fit_steps), 1.0)
        return float(np.clip(float(prior_ess) / (float(prior_ess) + nf), 0.15, 0.85))

    def causal_scale_from_cal(
        self,
        errors_cal: np.ndarray,
        covs_cal_shrunk: np.ndarray,
        prior_weight: float = 4.0,
        max_scale: float = 2.5,
    ) -> float:
        """Empirical-Bayes scalar variance scale calibrated strictly on target's causal cal window."""
        E = np.asarray(errors_cal, dtype=np.float64).reshape(-1, self._D9)
        C = np.asarray(covs_cal_shrunk, dtype=np.float64).reshape(-1, self._D9, self._D9)
        n_cal = int(E.shape[0])
        if n_cal == 0:
            return 1.0
        d2s = np.empty(n_cal, dtype=np.float64)
        for i in range(n_cal):
            L = np.linalg.cholesky(_sym_spd(C[i], min_eig=self.min_eig))
            w = np.linalg.solve(L, E[i])
            d2s[i] = float(np.sum(w * w))
        ratio = float(np.mean(d2s)) / float(self._D9)
        pw = max(float(prior_weight), 0.0)
        sc = (float(n_cal) * ratio + pw * 1.0) / float(n_cal + pw)
        return float(np.clip(sc, 1.0, float(max_scale)))

    def _interp_q_pop(self, gamma: Optional[float]) -> float:
        if gamma is None or not self.conformal_q90_by_gamma_:
            return float(self.conformal_q90_pop_)
        g = float(np.clip(gamma, 0.0, 1.0))
        gs = np.asarray(sorted(self.conformal_q90_by_gamma_.keys()), dtype=np.float64)
        qs = np.asarray([self.conformal_q90_by_gamma_[float(k)] for k in gs], dtype=np.float64)
        return float(np.interp(g, gs, qs))

    def hierarchical_conformal_threshold(
        self,
        local_q90: Optional[float],
        n_cal_origins: int,
        gamma: Optional[float] = None,
    ) -> float:
        """Finite-sample hierarchical conformal quantile shrinkage toward population calibration."""
        q_pop = self._interp_q_pop(gamma)
        if local_q90 is None or int(n_cal_origins) < 2 or not np.isfinite(float(local_q90)):
            return q_pop
        w = float(n_cal_origins) / (float(n_cal_origins) + max(self.conformal_tau, 1e-6))
        q_mix = w * float(local_q90) + (1.0 - w) * q_pop
        return float(np.clip(q_mix, 0.8 * CHI2_9_90, 60.0))

    def score_9d_predictions(
        self,
        errors_native: np.ndarray,
        covs_native: np.ndarray,
        threshold: float,
    ) -> dict[str, float]:
        """Compute joint 9D coverage, Gaussian 9D NLL, log ellipsoid radius/dim, and mean Mahal^2."""
        E = np.asarray(errors_native, dtype=np.float64).reshape(-1, self._D9)
        C = np.asarray(covs_native, dtype=np.float64).reshape(-1, self._D9, self._D9)
        N = E.shape[0]
        if N == 0:
            return {"joint_9d_cov90": 0.0, "nll_9d": 0.0, "log_radius_per_dim": 0.0, "mean_mahal_sq": 0.0}

        thr = max(float(threshold), 1e-6)
        log_2pi_term = float(self._D9) * float(np.log(2.0 * np.pi))
        cov_hits = np.empty(N, dtype=np.float64)
        nlls = np.empty(N, dtype=np.float64)
        log_rads = np.empty(N, dtype=np.float64)
        d2s = np.empty(N, dtype=np.float64)

        for i in range(N):
            cov_i = _sym_spd(C[i], min_eig=self.min_eig)
            L = np.linalg.cholesky(cov_i)
            w = np.linalg.solve(L, E[i])
            d2 = float(np.sum(w * w))
            log_det = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L), 1e-12))))
            d2s[i] = d2
            cov_hits[i] = 1.0 if d2 <= thr else 0.0
            nlls[i] = 0.5 * (log_det + d2 + log_2pi_term)
            log_rads[i] = (log_det + float(self._D9) * float(np.log(thr))) / float(2 * self._D9)

        return {
            "joint_9d_cov90": float(np.mean(cov_hits)),
            "nll_9d": float(np.mean(nlls)),
            "log_radius_per_dim": float(np.mean(log_rads)),
            "mean_mahal_sq": float(np.mean(d2s)),
        }
