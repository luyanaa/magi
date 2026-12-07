"""MAGI v2 Phase 0 (B0): Physical-clock harmonization & continuous-time SDE priors.

Implements five donor-to-target temporal alignment strategies under a unified
``SharedMacroDynamicsPrior``-compatible contract (preserving O(d) equivariance
and leaving all frozen MAGI v1 modules untouched):

  * ``B0-A`` (``legacy_target_frames``): Historical D9 pooling at target frame step ``H_target``.
  * ``B0-B`` (``donor_physical_5s``): Per-donor 5.0 s physical macro step ``H_donor = round(5 * rate)``.
  * ``B0-C`` (``causal_resample_4hz``): Causal EMA anti-aliased resampling to 4.0 Hz (``H=20``, 5.0 s).
  * ``B0-D1`` (``ct_ou_1st``): Continuous-time 1st-order Hurwitz OU generator pooled in CT + Van Loan.
  * ``B0-D2`` (``ct_damped_2nd``): Continuous-time 2nd-order position-velocity generator + Van Loan.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Mapping, Optional, Sequence
import warnings
import numpy as np
import scipy.linalg

from .autonomous_realization import _safe_cholesky_cov
from .multi_animal import (
    SharedMacroDynamicsPrior,
    _pack_var2_coef,
    _unpack_var2_coef,
    _var2_normal_equations,
)
from .population_covariance import _sym_spd as _sym_psd
from .support_selector import guard_fast_var2

_DEFAULT_SEED = 20261207


def causal_resample_sequence(
    seq: np.ndarray,
    rate_src: float,
    rate_dst: float = 4.0,
) -> np.ndarray:
    """Strictly causal physical-time resampling via forward anti-alias EMA + ZOH.

    Evaluated at physical grid ``t_k = k / rate_dst <= (T - 1) / rate_src``.
    Every output row ``k`` depends exclusively on source indices
    ``j <= floor(t_k * rate_src)``, guaranteeing bit-exact zero future leakage.
    """
    arr = np.asarray(seq, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sequence (T, d), got shape {arr.shape}")
    T, d = arr.shape
    r_src = float(rate_src)
    r_dst = float(rate_dst)
    if r_src <= 0.0 or r_dst <= 0.0:
        raise ValueError("Sample rates must be positive")
    if T == 0:
        return np.zeros((0, d), dtype=np.float64)
    if abs(r_src - r_dst) <= 1e-6:
        return arr.copy()

    # Forward-only causal smoothing only when downsampling (bandwidth matches rate_dst)
    if r_dst < r_src:
        dt_src = 1.0 / r_src
        tau = 0.5 / r_dst
        alpha = 1.0 - float(np.exp(-dt_src / max(tau, 1e-6)))
        ema = np.empty_like(arr)
        ema[0] = arr[0]
        for i in range(1, T):
            ema[i] = (1.0 - alpha) * ema[i - 1] + alpha * arr[i]
    else:
        ema = arr

    t_max = float(T - 1) / r_src
    n_out = max(int(np.floor(t_max * r_dst)) + 1, 1)
    t_grid = np.arange(n_out, dtype=np.float64) / r_dst
    src_idx = np.clip(np.floor(t_grid * r_src + 1e-12).astype(np.int64), 0, T - 1)
    return ema[src_idx].copy()


def van_loan_discretize(
    F: np.ndarray,
    Sigma: np.ndarray,
    dt: float,
    c: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Van Loan discretization of dz = (F z + c) dt + L dW over interval dt.

    Returns ``(A_dt, b_dt, Q_dt)`` where:
      A_dt = exp(F * dt)
      b_dt = (int_0^dt exp(F s) ds) @ c
      Q_dt = int_0^dt exp(F s) Sigma exp(F^T s) ds  (symmetrized PSD)
    """
    F_arr = np.asarray(F, dtype=np.float64)
    S_arr = _sym_psd(np.asarray(Sigma, dtype=np.float64), min_eig=0.0)
    m = int(F_arr.shape[0])
    if F_arr.shape != (m, m) or S_arr.shape != (m, m):
        raise ValueError(f"Mismatched F {F_arr.shape} / Sigma {S_arr.shape}")
    dt_f = float(dt)
    if dt_f <= 0.0:
        raise ValueError(f"dt must be positive, got {dt_f}")

    block = np.zeros((2 * m, 2 * m), dtype=np.float64)
    block[:m, :m] = -F_arr
    block[:m, m:] = S_arr
    block[m:, m:] = F_arr.T
    E = scipy.linalg.expm(block * dt_f)
    A_dt = E[m:, m:].T.copy()
    Q_raw = A_dt @ E[:m, m:]
    Q_dt = _sym_psd(Q_raw, min_eig=0.0)

    if c is None:
        b_dt = np.zeros(m, dtype=np.float64)
    else:
        c_arr = np.asarray(c, dtype=np.float64).reshape(m)
        # Augmenting m x m identity directly handles singular or ill-conditioned F cleanly
        aug_mat = np.zeros((2 * m, 2 * m), dtype=np.float64)
        aug_mat[:m, :m] = F_arr * dt_f
        aug_mat[:m, m:] = np.eye(m, dtype=np.float64) * dt_f
        M_b = scipy.linalg.expm(aug_mat)[:m, m:]
        b_dt = M_b @ c_arr
    return A_dt, b_dt, Q_dt


def compute_semigroup_errors(
    discretize_fn: Callable[[float], tuple[np.ndarray, np.ndarray]],
    dt1: float,
    dt2: float,
) -> dict[str, float]:
    """Measure exact semigroup & covariance-cocycle errors across step split (dt1, dt2)."""
    A1, Q1 = discretize_fn(float(dt1))
    A2, Q2 = discretize_fn(float(dt2))
    A12, Q12 = discretize_fn(float(dt1) + float(dt2))
    trans_err = float(np.linalg.norm(A12 - (A2 @ A1), ord="fro"))
    cov_comp = A2 @ Q1 @ A2.T + Q2
    cov_err = float(np.linalg.norm(Q12 - cov_comp, ord="fro"))
    return {
        "transition_semigroup_err": trans_err,
        "cov_semigroup_err": cov_err,
        "dt1": float(dt1),
        "dt2": float(dt2),
    }


def extract_hurwitz_generator(
    A_dt: np.ndarray,
    b_dt: np.ndarray,
    Q_dt: np.ndarray,
    dt: float,
    min_decay: float = 1e-3,
    max_decay: float = 2.0,
    min_sigma_eig: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Project discrete (A_dt, b_dt, Q_dt) onto the real principal Hurwitz wedge.

    Ensures a real, continuous-time Hurwitz drift matrix ``F`` (all Re(eig) <= -min_decay),
    consistent intercept rate ``c``, and PSD diffusion rate ``Sigma``.
    """
    A_arr = np.asarray(A_dt, dtype=np.float64)
    b_arr = np.asarray(b_dt, dtype=np.float64)
    dt_f = float(dt)
    m = int(A_arr.shape[0])
    Q_arr = _sym_psd(np.asarray(Q_dt, dtype=np.float64), min_eig=min_sigma_eig)

    evals, evecs = np.linalg.eig(A_arr)
    lo_mod = float(np.exp(-float(max_decay) * dt_f))
    hi_mod = float(np.exp(-float(min_decay) * dt_f))
    lam_proj = np.empty(evals.shape, dtype=np.complex128)
    n_projected = 0

    for i, ev in enumerate(evals):
        if abs(ev.imag) <= 1e-10:
            val = float(ev.real)
            clamped = float(np.clip(val, lo_mod, hi_mod))
            if val < lo_mod or val > hi_mod:
                n_projected += 1
            lam_proj[i] = complex(clamped, 0.0)
        else:
            mag = float(abs(ev))
            ang = float(np.angle(ev))
            mag_c = float(np.clip(mag, lo_mod, hi_mod))
            # Avoid negative real branch cut while preserving complex conjugates cleanly
            max_ang = 0.90 * float(np.pi)
            ang_c = float(np.clip(ang, -max_ang, max_ang))
            if abs(mag_c - mag) > 1e-12 or abs(ang_c - ang) > 1e-12:
                n_projected += 1
            lam_proj[i] = complex(mag_c * np.cos(ang_c), mag_c * np.sin(ang_c))

    if np.linalg.cond(evecs) < 1e8:
        A_proj = np.real(evecs @ np.diag(lam_proj) @ np.linalg.inv(evecs))
    else:
        # Schur-safe radial damping fallback for near-defective matrices
        rho = max(float(np.max(np.abs(evals))), 1e-12)
        scale = min(1.0, hi_mod / rho)
        A_proj = A_arr * scale + np.eye(m, dtype=np.float64) * max(lo_mod * 1e-2, 0.0)
        n_projected += 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F_complex = scipy.linalg.logm(A_proj) / dt_f
    F = np.real(F_complex)
    # Guarantee Hurwitz drift even after tiny imaginary truncation
    f_evals = np.linalg.eigvals(F)
    max_re = float(np.max(np.real(f_evals)))
    if max_re > -0.5 * min_decay:
        F = F - np.eye(m, dtype=np.float64) * (max_re + float(min_decay))

    aug = np.zeros((2 * m, 2 * m), dtype=np.float64)
    aug[:m, :m] = F * dt_f
    aug[:m, m:] = np.eye(m, dtype=np.float64) * dt_f
    M_b = scipy.linalg.expm(aug)[:m, m:]
    c = np.linalg.solve(M_b, b_arr)

    A_ct = scipy.linalg.expm(F * dt_f)
    P_inf = scipy.linalg.solve_discrete_lyapunov(A_ct, Q_arr)
    P_inf = 0.5 * (P_inf + P_inf.T)
    Sigma_raw = -(F @ P_inf + P_inf @ F.T)
    Sigma = _sym_psd(Sigma_raw, min_eig=min_sigma_eig)
    diag = {
        "n_eigs_projected": float(n_projected),
        "logm_imag_norm": float(np.linalg.norm(np.imag(F_complex))),
        "max_re_F": float(np.max(np.real(np.linalg.eigvals(F)))),
    }
    return F, c, Sigma, diag


def _ensure_hurwitz_pool(F: np.ndarray, min_decay: float = 1e-3) -> np.ndarray:
    """Shift real spectrum left only if pooled CT drift matrix violates Hurwitz stability."""
    max_re = float(np.max(np.real(np.linalg.eigvals(F))))
    if max_re <= -float(min_decay):
        return F
    return F - np.eye(F.shape[0], dtype=np.float64) * (max_re + float(min_decay))


def _fit_donor_var2_params(
    z_seq: np.ndarray,
    H: int,
    max_spectral_radius: float = 0.985,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized donor VAR(2) at step H and return (A1, A2, b, Q_step)."""
    T, d = z_seq.shape
    p = 2 * d + 1
    G, C, n = _var2_normal_equations(z_seq, H)
    reg = np.eye(p, dtype=np.float64) * 1e-2
    reg[-1, -1] = 0.0
    if n <= 0:
        return np.zeros((d, d)), np.zeros((d, d)), np.zeros(d), np.eye(d) * 1e-2
    W = np.linalg.solve(G / float(n) + reg, C / float(n))
    A1, A2, b = _unpack_var2_coef(W, d, max_spectral_radius)
    idx = np.arange(H, T - H, dtype=np.int64)
    res = z_seq[idx + H] - (z_seq[idx] @ A1.T + z_seq[idx - H] @ A2.T + b[None, :])
    Q = (res.T @ res) / float(max(res.shape[0] - 1, 1))
    return A1, A2, b, _sym_psd(Q, min_eig=1e-6)


def _fit_donor_var1_params(
    z_seq: np.ndarray,
    H: int,
    max_spectral_radius: float = 0.985,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized 1st-order VAR(1) at step H and return (A, b, Q_step)."""
    T, d = z_seq.shape
    if T <= H + 2:
        return np.eye(d) * 0.85, np.zeros(d), np.eye(d) * 1e-2
    X = np.concatenate([z_seq[:-H], np.ones((T - H, 1), dtype=np.float64)], axis=1)
    Y = z_seq[H:]
    n = float(X.shape[0])
    G = (X.T @ X) / n
    C = (X.T @ Y) / n
    reg = np.eye(d + 1, dtype=np.float64) * 1e-2
    reg[-1, -1] = 0.0
    W = np.linalg.solve(G + reg, C)
    A = W[:d, :].T.copy()
    rho = max(float(np.max(np.abs(np.linalg.eigvals(A)))), 1e-12)
    if rho > max_spectral_radius:
        A *= float(max_spectral_radius) / rho
    b = W[-1, :].copy()
    res = Y - (z_seq[:-H] @ A.T + b[None, :])
    Q = (res.T @ res) / float(max(res.shape[0] - 1, 1))
    return A, b, _sym_psd(Q, min_eig=1e-6)


def _donor_slow_bridge(
    z_s: np.ndarray,
    z_o: np.ndarray,
    H: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate (mu_o, phi_o, sig_o, bridge_std) for one aligned trajectory at step H."""
    d = int(z_o.shape[1])
    mu_o = np.mean(z_o, axis=0)
    if z_o.shape[0] > H + 3:
        oc = z_o - mu_o[None, :]
        phi_o = np.clip(np.sum(oc[H:] * oc[:-H], axis=0) / (np.sum(oc[:-H] * oc[:-H], axis=0) + 1e-8), 1e-3, 0.995)
        err_o = oc[H:] - phi_o[None, :] * oc[:-H]
        cov_o = _sym_psd((err_o.T @ err_o) / float(max(err_o.shape[0] - 1, 1)), min_eig=1e-6)
    else:
        phi_o = np.full(d, 0.9, dtype=np.float64)
        cov_o = np.eye(d, dtype=np.float64) * 1e-3

    if H > 1 and z_s.shape[0] >= 2 * H:
        diffs = []
        for st in range(0, z_s.shape[0] - H, H):
            s0, s1 = z_s[st], z_s[st + H]
            for j in range(1, H):
                fr = float(j) / float(H)
                ch = s0 + fr * (s1 - s0)
                df = z_s[st + j] - ch
                diffs.append((df * df) / max(float(j) * (1.0 - fr), 1e-6))
        bridge = np.sqrt(np.maximum(np.mean(diffs, axis=0), 1e-8)) if diffs else np.full(d, 0.05)
    else:
        bridge = np.full(d, 0.05, dtype=np.float64)
    return mu_o, phi_o, cov_o, bridge


def _param_dispersion(param_vecs: Sequence[np.ndarray]) -> float:
    """Historical within-parameterization RMS of the donor-wise coordinate SDs."""
    if len(param_vecs) < 2:
        return 0.0
    mat = np.stack([np.asarray(v, dtype=np.float64).ravel() for v in param_vecs], axis=0)
    return float(np.sqrt(np.mean(np.var(mat, axis=0, ddof=1))))


class PhysicalClockMacroPrior(SharedMacroDynamicsPrior):
    """Cross-animal macro prior with selectable temporal-clock harmonization mode.

    Modes
    -----
    * ``B0-A`` / ``legacy_target_frames``: Historical D9 donor pooling at ``H_target``.
    * ``B0-B`` / ``donor_physical_5s``: Each donor fitted at own ``H_j = round(5 * rate_j)``.
    * ``B0-C`` / ``causal_resample_4hz``: Causal resample donors to 4.0 Hz (``H=20``, 5.0 s).
    * ``B0-D1`` / ``ct_ou_1st``: Pooled 1st-order CT-OU generator -> Van Loan at ``dt_target``.
    * ``B0-D2`` / ``ct_damped_2nd``: Pooled 2nd-order CT pos-vel generator -> Van Loan at ``dt_target``.
    """

    MODE_ALIASES = {
        "B0-A": "legacy_target_frames",
        "legacy_target_frames": "legacy_target_frames",
        "B0-B": "donor_physical_5s",
        "donor_physical_5s": "donor_physical_5s",
        "B0-C": "causal_resample_4hz",
        "causal_resample_4hz": "causal_resample_4hz",
        "B0-D1": "ct_ou_1st",
        "ct_ou_1st": "ct_ou_1st",
        "B0-D2": "ct_damped_2nd",
        "ct_damped_2nd": "ct_damped_2nd",
    }

    def __init__(
        self,
        clock_mode: str = "B0-B",
        max_spectral_radius: float = 0.985,
        physical_step_s: float = 5.0,
        resample_rate_hz: float = 4.0,
    ):
        super().__init__(max_spectral_radius=max_spectral_radius)
        if clock_mode not in self.MODE_ALIASES:
            raise ValueError(f"Unknown clock_mode {clock_mode!r}")
        self.clock_mode = clock_mode
        self.canonical_mode = self.MODE_ALIASES[clock_mode]
        self.physical_step_s = float(physical_step_s)
        self.resample_rate_hz = float(resample_rate_hz)
        self.diagnostics_: dict[str, Any] = {}
        self.ct_params_: Optional[dict[str, Any]] = None
        self._pooled_discrete_: Optional[dict[str, Any]] = None

    def fit_from_aligned_trajectories(
        self,
        aligned_records: Sequence[Mapping[str, Any]],
        step_frames: int,
        target_rate_hz: Optional[float] = None,
    ) -> "PhysicalClockMacroPrior":
        if not aligned_records:
            raise ValueError("PhysicalClockMacroPrior requires at least one aligned training record")
        H_t = int(step_frames)
        self.step_frames_ = H_t
        d = int(np.asarray(aligned_records[0]["z_x_fit"]).shape[1])
        self.dim_ = d
        r_t = float(target_rate_hz) if target_rate_hz is not None else float(H_t) / self.physical_step_s
        dt_t = float(H_t) / max(r_t, 1e-6)

        if self.canonical_mode == "legacy_target_frames":
            super().fit_from_aligned_trajectories(aligned_records, step_frames=H_t)
            donor_vecs = []
            for r in aligned_records:
                A1_d, A2_d, b_d, _ = _fit_donor_var2_params(np.asarray(r["z_x_fit"], dtype=np.float64), H_t, self.max_spectral_radius)
                donor_vecs.append(np.concatenate([A1_d.ravel(), A2_d.ravel(), b_d.ravel()]))
            assert self.raw_params_ is not None and self.fast_params_ is not None
            sr = guard_fast_var2(self.raw_params_[0], self.raw_params_[1])
            sf = guard_fast_var2(self.fast_params_[0], self.fast_params_[1])
            self.diagnostics_ = {
                "clock_mode": self.canonical_mode,
                "target_rate_hz": r_t,
                "dt_target_s": dt_t,
                "donor_param_dispersion": _param_dispersion(donor_vecs),
                "raw_rho": float(sr.radius_before),
                "raw_g12": float(sr.gain_before),
                "fast_rho": float(sf.radius_before),
                "fast_g12": float(sf.gain_before),
            }
            return self

        by_animal: dict[str, list[Mapping[str, Any]]] = {}
        for idx_r, rec in enumerate(aligned_records):
            aid = str(rec.get("animal_id", f"rec_{idx_r}"))
            by_animal.setdefault(aid, []).append(rec)
        self.n_animals_ = len(by_animal)

        if self.canonical_mode in ("donor_physical_5s", "causal_resample_4hz"):
            return self._fit_discrete_harmonized(by_animal, H_t=H_t, r_t=r_t, dt_t=dt_t, d=d)
        return self._fit_continuous_time(by_animal, H_t=H_t, r_t=r_t, dt_t=dt_t, d=d)

    def _fit_discrete_harmonized(
        self,
        by_animal: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        H_t: int,
        r_t: float,
        dt_t: float,
        d: int,
    ) -> "PhysicalClockMacroPrior":
        p = 2 * d + 1
        Gx_pool = np.zeros((p, p), dtype=np.float64)
        Cx_pool = np.zeros((p, d), dtype=np.float64)
        Gs_pool = np.zeros((p, p), dtype=np.float64)
        Cs_pool = np.zeros((p, d), dtype=np.float64)
        mu_o_list, phi_o_rate_list, sig_o_phys_list, bridge_phys_list = [], [], [], []
        donor_vecs = []
        prepared_seqs: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, int, float]] = []

        r_res = float(self.resample_rate_hz)
        H_res = max(4, int(round(self.physical_step_s * r_res)))

        for arecs in by_animal.values():
            w_rec = 1.0 / float(len(arecs))
            for r in arecs:
                r_j = float(r.get("rate_hz", r_t))
                zx = np.asarray(r["z_x_fit"], dtype=np.float64)
                zs = np.asarray(r["z_s_fit"], dtype=np.float64)
                zo = np.asarray(r["z_o_fit"], dtype=np.float64)
                if self.canonical_mode == "causal_resample_4hz":
                    zx_u = causal_resample_sequence(zx, r_j, r_res)
                    zs_u = causal_resample_sequence(zs, r_j, r_res)
                    zo_u = causal_resample_sequence(zo, r_j, r_res)
                    H_j, r_eff = H_res, r_res
                else:
                    zx_u, zs_u, zo_u = zx, zs, zo
                    H_j = int(r.get("H_step", max(4, int(round(self.physical_step_s * r_j)))))
                    r_eff = r_j
                dt_j = float(H_j) / max(r_eff, 1e-6)
                prepared_seqs.append((w_rec, zx_u, zs_u, zo_u, H_j, r_eff))

                Gx, Cx, nx = _var2_normal_equations(zx_u, H_j)
                Gs, Cs, ns = _var2_normal_equations(zs_u, H_j)
                if nx > 0:
                    Gx_pool += w_rec * (Gx / float(nx))
                    Cx_pool += w_rec * (Cx / float(nx))
                if ns > 0:
                    Gs_pool += w_rec * (Gs / float(ns))
                    Cs_pool += w_rec * (Cs / float(ns))

                A1_d, A2_d, b_d, _ = _fit_donor_var2_params(zx_u, H_j, self.max_spectral_radius)
                donor_vecs.append(np.concatenate([A1_d.ravel(), A2_d.ravel(), b_d.ravel()]))

                mu_j, phi_j, sig_o_j, br_j = _donor_slow_bridge(zs_u, zo_u, H_j)
                mu_o_list.append(w_rec * mu_j)
                # Convert discrete AR(1) rate and per-frame bridge std onto physical time units
                lam_o_j = -np.log(np.clip(phi_j, 1e-3, 0.995)) / max(dt_j, 1e-6)
                phi_o_rate_list.append(w_rec * lam_o_j)
                sig_o_phys_list.append(w_rec * (sig_o_j * (dt_t / max(dt_j, 1e-6))))
                bridge_phys_list.append(w_rec * (br_j * np.sqrt(r_eff)))

        reg = np.eye(p, dtype=np.float64) * 1e-2
        reg[-1, -1] = 0.0
        n_an = max(float(self.n_animals_), 1.0)
        W_raw = np.linalg.solve(Gx_pool + reg / n_an, Cx_pool)
        W_fast = np.linalg.solve(Gs_pool + reg / n_an, Cs_pool)
        A1_r, A2_r, b_r = _unpack_var2_coef(W_raw, d, self.max_spectral_radius)
        A1_f, A2_f, b_f = _unpack_var2_coef(W_fast, d, self.max_spectral_radius)
        self.raw_params_ = (A1_r, A2_r, b_r)
        self.fast_params_ = (A1_f, A2_f, b_f)
        self.W_raw_ = _pack_var2_coef(A1_r, A2_r, b_r)
        self.W_fast_ = _pack_var2_coef(A1_f, A2_f, b_f)

        self.alpha_blend_ = 0.5
        self.mu_o_ = np.sum(mu_o_list, axis=0) / n_an
        lam_o_pool = np.sum(phi_o_rate_list, axis=0) / n_an
        self.phi_o_base_ = np.clip(np.exp(-lam_o_pool * dt_t), 0.0, 0.995)
        sig_o_rate = _sym_psd(np.sum(sig_o_phys_list, axis=0) / (n_an * max(dt_t, 1e-6)), min_eig=0.0)
        self.Sig_o_ = _sym_psd(sig_o_rate * dt_t, min_eig=1e-6)

        sig_b_list = []
        for w_rec, zx_u, zs_u, zo_u, H_j, r_eff in prepared_seqs:
            dt_j = float(H_j) / max(r_eff, 1e-6)
            if zx_u.shape[0] > 2 * H_j + 4:
                idx = np.arange(H_j, zx_u.shape[0] - H_j, dtype=np.int64)
                xr = zx_u[idx] @ A1_r.T + zx_u[idx - H_j] @ A2_r.T + b_r[None, :]
                sf = zs_u[idx] @ A1_f.T + zs_u[idx - H_j] @ A2_f.T + b_f[None, :]
                phi_j_adj = np.clip(np.exp(-lam_o_pool * dt_j), 0.0, 0.995)
                op = self.mu_o_[None, :] + phi_j_adj[None, :] * (zo_u[idx] - self.mu_o_[None, :])
                xp = 0.5 * xr + 0.5 * (sf + op)
                res = zx_u[idx + H_j] - xp
                cov_j = (res.T @ res) / float(max(res.shape[0] - 1, 1))
                sig_b_list.append(w_rec * (cov_j / max(dt_j, 1e-6)))
        sig_b_rate = _sym_psd(np.sum(sig_b_list, axis=0) / n_an, min_eig=0.0) if sig_b_list else None
        self.Sig_blend_ = _sym_psd(sig_b_rate * dt_t, min_eig=1e-6) if sig_b_rate is not None else np.eye(d) * 1e-2
        bridge_phys_pool = np.sum(bridge_phys_list, axis=0) / n_an
        self.bridge_std_ = bridge_phys_pool / np.sqrt(max(r_t, 1e-6))
        self._pooled_discrete_ = {
            "lam_o_pool": lam_o_pool,
            "sig_o_rate": sig_o_rate,
            "sig_b_rate": sig_b_rate,
            "bridge_phys_pool": bridge_phys_pool,
        }

        sr = guard_fast_var2(A1_r, A2_r)
        sf = guard_fast_var2(A1_f, A2_f)
        self.diagnostics_ = {
            "clock_mode": self.canonical_mode,
            "target_rate_hz": r_t,
            "dt_target_s": dt_t,
            "donor_param_dispersion": _param_dispersion(donor_vecs),
            "raw_rho": float(sr.radius_before),
            "raw_g12": float(sr.gain_before),
            "fast_rho": float(sf.radius_before),
            "fast_g12": float(sf.gain_before),
        }
        return self

    def _fit_continuous_time(
        self,
        by_animal: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        H_t: int,
        r_t: float,
        dt_t: float,
        d: int,
    ) -> "PhysicalClockMacroPrior":
        order2 = self.canonical_mode == "ct_damped_2nd"
        m = 2 * d if order2 else d
        F_r_pool = np.zeros((m, m), dtype=np.float64)
        c_r_pool = np.zeros(m, dtype=np.float64)
        S_r_pool = np.zeros((m, m), dtype=np.float64)
        F_f_pool = np.zeros((m, m), dtype=np.float64)
        c_f_pool = np.zeros(m, dtype=np.float64)
        S_f_pool = np.zeros((m, m), dtype=np.float64)

        mu_o_list, lam_o_list, sig_o_rate_list, bridge_phys_list = [], [], [], []
        donor_vecs = []
        n_projected = 0

        for arecs in by_animal.values():
            w_rec = 1.0 / float(len(arecs))
            for r in arecs:
                r_j = float(r.get("rate_hz", r_t))
                H_j = int(r.get("H_step", max(4, int(round(self.physical_step_s * r_j)))))
                dt_j = float(H_j) / max(r_j, 1e-6)
                zx = np.asarray(r["z_x_fit"], dtype=np.float64)
                zs = np.asarray(r["z_s_fit"], dtype=np.float64)
                zo = np.asarray(r["z_o_fit"], dtype=np.float64)

                def _to_ct(z_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
                    if not order2:
                        A_d, b_d, Q_d = _fit_donor_var1_params(z_seq, H_j, self.max_spectral_radius)
                        F_d, c_d, Sig_d, diag_d = extract_hurwitz_generator(A_d, b_d, Q_d, dt_j)
                        return F_d, c_d, Sig_d, int(diag_d["n_eigs_projected"])
                    A1_d, A2_d, b_d, Q_d = _fit_donor_var2_params(z_seq, H_j, self.max_spectral_radius)
                    # Transform (z_k, z_{k-1}) -> physical position-velocity w_k = (z_k, (z_k - z_{k-1}) / dt_j)
                    M = np.zeros((2 * d, 2 * d), dtype=np.float64)
                    M[:d, :d] = A1_d
                    M[:d, d:] = A2_d
                    M[d:, :d] = np.eye(d, dtype=np.float64)
                    inv_dt = 1.0 / max(dt_j, 1e-6)
                    T_pv = np.zeros((2 * d, 2 * d), dtype=np.float64)
                    T_pv[:d, :d] = np.eye(d, dtype=np.float64)
                    T_pv[d:, :d] = np.eye(d, dtype=np.float64) * inv_dt
                    T_pv[d:, d:] = -np.eye(d, dtype=np.float64) * inv_dt
                    T_inv = np.zeros((2 * d, 2 * d), dtype=np.float64)
                    T_inv[:d, :d] = np.eye(d, dtype=np.float64)
                    T_inv[d:, :d] = np.eye(d, dtype=np.float64)
                    T_inv[d:, d:] = -np.eye(d, dtype=np.float64) * dt_j
                    M_pv = T_pv @ M @ T_inv
                    b_pv = T_pv @ np.concatenate([b_d, np.zeros(d, dtype=np.float64)])
                    Q_aug = np.zeros((2 * d, 2 * d), dtype=np.float64)
                    Q_aug[:d, :d] = Q_d
                    Q_pv = T_pv @ Q_aug @ T_pv.T + np.eye(2 * d, dtype=np.float64) * 1e-5
                    F_d, c_d, Sig_d, diag_d = extract_hurwitz_generator(M_pv, b_pv, Q_pv, dt_j)
                    return F_d, c_d, Sig_d, int(diag_d["n_eigs_projected"])

                Fr_j, cr_j, Sr_j, np_r = _to_ct(zx)
                Ff_j, cf_j, Sf_j, np_f = _to_ct(zs)
                n_projected += np_r + np_f
                F_r_pool += w_rec * Fr_j
                c_r_pool += w_rec * cr_j
                S_r_pool += w_rec * Sr_j
                F_f_pool += w_rec * Ff_j
                c_f_pool += w_rec * cf_j
                S_f_pool += w_rec * Sf_j
                donor_vecs.append(np.concatenate([Fr_j.ravel(), cr_j.ravel()]))

                mu_j, phi_j, sig_o_j, br_j = _donor_slow_bridge(zs, zo, H_j)
                mu_o_list.append(w_rec * mu_j)
                lam_o_j = -np.log(np.clip(phi_j, 1e-3, 0.995)) / max(dt_j, 1e-6)
                lam_o_list.append(w_rec * lam_o_j)
                Fo_j = -np.diag(lam_o_j)
                P_inf_o = scipy.linalg.solve_discrete_lyapunov(np.diag(phi_j), sig_o_j)
                Sig_o_rate_j = _sym_psd(-(Fo_j @ P_inf_o + P_inf_o @ Fo_j.T), min_eig=1e-6)
                sig_o_rate_list.append(w_rec * Sig_o_rate_j)
                bridge_phys_list.append(w_rec * (br_j * np.sqrt(r_j)))

        n_an = max(float(self.n_animals_), 1.0)
        F_r = _ensure_hurwitz_pool(F_r_pool / n_an)
        c_r = c_r_pool / n_an
        S_r = _sym_psd(S_r_pool / n_an, min_eig=1e-6)
        F_f = _ensure_hurwitz_pool(F_f_pool / n_an)
        c_f = c_f_pool / n_an
        S_f = _sym_psd(S_f_pool / n_an, min_eig=1e-6)

        M_r, br_m, Q_r_m = van_loan_discretize(F_r, S_r, dt_t, c=c_r)
        M_f, bf_m, Q_f_m = van_loan_discretize(F_f, S_f, dt_t, c=c_f)

        def _to_var2(M_mat: np.ndarray, b_vec: np.ndarray, Q_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            # Historical worm interface. In D2 the finite-difference velocity
            # substitution is not a stochastic marginalization.
            if not order2:
                return M_mat.copy(), np.zeros((d, d), dtype=np.float64), b_vec.copy(), Q_mat.copy()
            M11, M12 = M_mat[:d, :d], M_mat[:d, d:]
            inv_dt = 1.0 / max(dt_t, 1e-6)
            A1_e = M11 + inv_dt * M12
            A2_e = -inv_dt * M12
            A1_s, A2_s = _unpack_var2_coef(_pack_var2_coef(A1_e, A2_e, b_vec[:d]), d, self.max_spectral_radius)[:2]
            return A1_s, A2_s, b_vec[:d].copy(), _sym_psd(Q_mat[:d, :d], min_eig=1e-6)

        A1_r, A2_r, b_r, Q_r = _to_var2(M_r, br_m, Q_r_m)
        A1_f, A2_f, b_f, Q_f = _to_var2(M_f, bf_m, Q_f_m)

        self.raw_params_ = (A1_r, A2_r, b_r)
        self.fast_params_ = (A1_f, A2_f, b_f)
        self.W_raw_ = _pack_var2_coef(A1_r, A2_r, b_r)
        self.W_fast_ = _pack_var2_coef(A1_f, A2_f, b_f)

        self.alpha_blend_ = 0.5
        self.mu_o_ = np.sum(mu_o_list, axis=0) / n_an
        lam_o_pool = np.sum(lam_o_list, axis=0) / n_an
        Fo_pool = -np.diag(lam_o_pool)
        Sig_o_rate = _sym_psd(np.sum(sig_o_rate_list, axis=0) / n_an, min_eig=1e-6)
        Ao_t, _, Qo_t = van_loan_discretize(Fo_pool, Sig_o_rate, dt_t)
        self.phi_o_base_ = np.clip(np.diag(Ao_t), 0.0, 0.995)
        self.Sig_o_ = _sym_psd(Qo_t, min_eig=1e-6)
        self.Sig_blend_ = _sym_psd(0.5 * Q_r + 0.5 * (Q_f + self.Sig_o_), min_eig=1e-6)
        bridge_phys_pool = np.sum(bridge_phys_list, axis=0) / n_an
        self.bridge_std_ = bridge_phys_pool / np.sqrt(max(r_t, 1e-6))

        self.ct_params_ = {
            "F_raw": F_r,
            "c_raw": c_r,
            "Sigma_raw": S_r,
            "F_fast": F_f,
            "c_fast": c_f,
            "Sigma_fast": S_f,
            "lam_o": lam_o_pool,
            "Sig_o_rate": Sig_o_rate,
            "bridge_phys_pool": bridge_phys_pool,
            "order2": order2,
        }
        sr = guard_fast_var2(A1_r, A2_r)
        sf = guard_fast_var2(A1_f, A2_f)
        self.diagnostics_ = {
            "clock_mode": self.canonical_mode,
            "target_rate_hz": r_t,
            "dt_target_s": dt_t,
            "n_eigs_projected": int(n_projected),
            "donor_param_dispersion": _param_dispersion(donor_vecs),
            "raw_rho": float(sr.radius_before),
            "raw_g12": float(sr.gain_before),
            "fast_rho": float(sf.radius_before),
            "fast_g12": float(sf.gain_before),
        }
        return self

    def retarget_clock(self, step_frames: int, target_rate_hz: float) -> "PhysicalClockMacroPrior":
        """Re-discretize pooled clock-invariant parameters to a new target (H, rate_hz) in O(1)."""
        out = copy.copy(self)
        H_new = int(step_frames)
        r_new = float(target_rate_hz)
        dt_new = float(H_new) / max(r_new, 1e-6)
        d = int(self.dim_)
        out.step_frames_ = H_new

        if self._pooled_discrete_ is not None:
            pd = self._pooled_discrete_
            out.phi_o_base_ = np.clip(np.exp(-pd["lam_o_pool"] * dt_new), 0.0, 0.995)
            out.Sig_o_ = _sym_psd(pd["sig_o_rate"] * dt_new, min_eig=1e-6)
            out.Sig_blend_ = _sym_psd(pd["sig_b_rate"] * dt_new, min_eig=1e-6) if pd["sig_b_rate"] is not None else np.eye(d) * 1e-2
            out.bridge_std_ = pd["bridge_phys_pool"] / np.sqrt(max(r_new, 1e-6))
            return out

        if self.ct_params_ is not None:
            cp = self.ct_params_
            order2 = bool(cp["order2"])
            M_r, br_m, Q_r_m = van_loan_discretize(cp["F_raw"], cp["Sigma_raw"], dt_new, c=cp["c_raw"])
            M_f, bf_m, Q_f_m = van_loan_discretize(cp["F_fast"], cp["Sigma_fast"], dt_new, c=cp["c_fast"])

            def _to_v2(M_mat: np.ndarray, b_vec: np.ndarray, Q_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                # Same legacy approximation used when fitting the pilot.
                if not order2:
                    return M_mat.copy(), np.zeros((d, d), dtype=np.float64), b_vec.copy(), Q_mat.copy()
                M11, M12 = M_mat[:d, :d], M_mat[:d, d:]
                inv_dt = 1.0 / max(dt_new, 1e-6)
                A1_e = M11 + inv_dt * M12
                A2_e = -inv_dt * M12
                A1_s, A2_s = _unpack_var2_coef(_pack_var2_coef(A1_e, A2_e, b_vec[:d]), d, self.max_spectral_radius)[:2]
                return A1_s, A2_s, b_vec[:d].copy(), _sym_psd(Q_mat[:d, :d], min_eig=1e-6)

            A1_r, A2_r, b_r, Q_r = _to_v2(M_r, br_m, Q_r_m)
            A1_f, A2_f, b_f, Q_f = _to_v2(M_f, bf_m, Q_f_m)
            out.raw_params_ = (A1_r, A2_r, b_r)
            out.fast_params_ = (A1_f, A2_f, b_f)
            out.W_raw_ = _pack_var2_coef(A1_r, A2_r, b_r)
            out.W_fast_ = _pack_var2_coef(A1_f, A2_f, b_f)
            Ao_t, _, Qo_t = van_loan_discretize(-np.diag(cp["lam_o"]), cp["Sig_o_rate"], dt_new)
            out.phi_o_base_ = np.clip(np.diag(Ao_t), 0.0, 0.995)
            out.Sig_o_ = _sym_psd(Qo_t, min_eig=1e-6)
            out.Sig_blend_ = _sym_psd(0.5 * Q_r + 0.5 * (Q_f + out.Sig_o_), min_eig=1e-6)
            out.bridge_std_ = cp["bridge_phys_pool"] / np.sqrt(max(r_new, 1e-6))
            return out

        return out

    def discretize_raw_at(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (A(dt), Q(dt)) in the continuous-time generator's native state space."""
        if self.ct_params_ is None:
            raise RuntimeError("discretize_raw_at requires a continuous-time mode (B0-D1 or B0-D2)")
        A_dt, _, Q_dt = van_loan_discretize(self.ct_params_["F_raw"], self.ct_params_["Sigma_raw"], float(dt))
        return A_dt, Q_dt
