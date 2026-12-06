"""A2 Dev-41, fold 2: D8.1 blackout with matched DFM/KF anchor contrasts.

The DFM fits frame-level factors and idiosyncratic AR(1) state. The anchored
arm fits on y minus the lagged D5.3 anchor, treats that causal anchor mean as
an offset, and does not include anchor-process uncertainty in KF coverage.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    CausalPCAChart,
    DynamicFactorModelBaseline,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
)
from decoder.autonomous_realization import _norm_es  # noqa: E402
from decoder.orthogonal_anchor import orthogonal_residual_std  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d8_1_interruption_recovery as d81  # noqa: E402

DFM_RANK = 6
MC_DRAWS = 24
BOOTSTRAP_DRAWS = 2_000
SCHEDULE_MODE = "blackout_60s"
ARM_NAMES = (
    "DFM_KF",
    "DFM_KF_AdaptiveAnchor",
    "StandardPCA3KF",
    "MAGIDDigitalTwin",
)
Z90 = 1.6448536269514722

BOOTSTRAP_METRICS = (
    "blackout_rmse",
    "first_recovery_rmse",
    "resync_rmse_1block",
    "resync_rmse_3block",
    "recovery_steady_rmse",
    "blackout_cov90",
    "first_recovery_cov90",
    "recovery_cov90",
)


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------


def _sym_psd(mat: np.ndarray, min_eig: float = 1e-10) -> np.ndarray:
    """Symmetrise a square matrix and floor its eigenvalues."""
    s = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    evals, evecs = np.linalg.eigh(s)
    evals = np.maximum(evals, float(min_eig))
    out = (evecs * evals[None, :]) @ evecs.T
    return 0.5 * (out + out.T)


def _chol_psd(mat: np.ndarray, min_var: float = 1e-12) -> np.ndarray:
    return np.linalg.cholesky(_sym_psd(mat, min_eig=min_var))



@dataclass
class _DFMFilterState:
    """Gaussian state over ``[f; e]`` in a rank-``k`` + diagonal form.

    ``P_ff`` and ``m_f`` are exact.  The idiosyncratic block is represented as
    ``P_ee = U U^T + diag(d)`` and ``P_fe = X Y^T``.  For an observed frame the
    cross-covariance is degenerate (``e = a - L f``) and this representation
    encodes that exact constraint (``d = 0``, ``U = L chol(P_ff)``,
    ``X = -chol(P_ff)``, ``Y = L chol(P_ff)``).
    """

    m_f: np.ndarray
    P_ff: np.ndarray
    m_e: np.ndarray
    U: np.ndarray
    d: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    observed: bool
    transition_from_observed: bool = False
    transition_chol: np.ndarray | None = None

    def copy(self) -> "_DFMFilterState":
        return _DFMFilterState(
            m_f=self.m_f.copy(),
            P_ff=self.P_ff.copy(),
            m_e=self.m_e.copy(),
            U=self.U.copy(),
            d=self.d.copy(),
            X=self.X.copy(),
            Y=self.Y.copy(),
            observed=bool(self.observed),
            transition_from_observed=bool(self.transition_from_observed),
            transition_chol=None if self.transition_chol is None else self.transition_chol.copy(),
        )


def _state_finite(state: _DFMFilterState) -> bool:
    return bool(
        np.isfinite(state.m_f).all()
        and np.isfinite(state.P_ff).all()
        and np.isfinite(state.m_e).all()
        and np.isfinite(state.U).all()
        and np.isfinite(state.d).all()
        and np.isfinite(state.X).all()
        and np.isfinite(state.Y).all()
    )


class _DFMInnovationKF:
    """Exact linear-Gaussian KF for a fitted ``DynamicFactorModelBaseline``.

    Model (frame level)::

        f_t = A f_{t-1} + b + w_t,          w_t ~ N(0, Q_f)
        e_t = phi * e_{t-1} + v_t,          v_t ~ N(0, diag(q_e))
        y_t = mu + L f_t + e_t              (no separate observation noise)

    The filter uses the fitted ``A_f_``, ``b_f_``, ``L_f_``, ``phi_e_`` and
    ``sig_e_`` from ``DynamicFactorModelBaseline``.  The calibrated temperature
    ``temp_`` is applied to both process-noise covariances (``temp_^2``), i.e. the
    same noise scale used by the fitted baseline's predictive distribution.
    """

    def __init__(self, model: DynamicFactorModelBaseline, process_scale: float | None = None):
        if (
            model.mu_ is None
            or model.C_load_ is None
            or model.A_f_ is None
            or model.b_f_ is None
            or model.L_f_ is None
            or model.phi_e_ is None
            or model.sig_e_ is None
        ):
            raise RuntimeError("DynamicFactorModelBaseline must be fitted before constructing the KF")
        self.mu = np.asarray(model.mu_, dtype=np.float64).copy()
        self.L = np.asarray(model.C_load_, dtype=np.float64).copy()
        self.A = np.asarray(model.A_f_, dtype=np.float64).copy()
        self.b = np.asarray(model.b_f_, dtype=np.float64).copy()
        self.phi = np.asarray(model.phi_e_, dtype=np.float64).copy()
        scale = float(model.temp_) if process_scale is None else float(process_scale)
        if not np.isfinite(scale) or scale < 0.0:
            scale = 1.0
        self.process_scale = scale
        self.Q = _sym_psd(np.asarray(model.L_f_, dtype=np.float64) @ np.asarray(model.L_f_, dtype=np.float64).T * (scale**2), min_eig=1e-12)
        self.Lq = _chol_psd(self.Q, min_var=1e-12)
        self.q = np.maximum((np.asarray(model.sig_e_, dtype=np.float64) * scale) ** 2, 1e-14)
        self.C = int(self.L.shape[0])
        self.k = int(self.L.shape[1])

    # -- state construction -------------------------------------------------

    def _observed_state(self, m_f: np.ndarray, P_ff: np.ndarray, a: np.ndarray) -> _DFMFilterState:
        """Collapse to the exact observed-frame representation ``e = a - L f``."""
        P_ff = _sym_psd(P_ff, min_eig=1e-10)
        Lp = _chol_psd(P_ff, min_var=1e-12)
        m_e = np.asarray(a, dtype=np.float64) - self.L @ m_f
        U = self.L @ Lp
        return _DFMFilterState(
            m_f=np.asarray(m_f, dtype=np.float64).copy(),
            P_ff=P_ff,
            m_e=m_e,
            U=U,
            d=np.zeros(self.C, dtype=np.float64),
            X=-Lp,
            Y=self.L @ Lp,
            observed=True,
            transition_from_observed=False,
            transition_chol=None,
        )

    def initial_state(self, residual_u: np.ndarray, init_var: float = 1e-4) -> _DFMFilterState:
        """D8.1-style oracle initialisation from the origin frame only."""
        a = np.asarray(residual_u, dtype=np.float64) - self.mu
        m_f = self.L.T @ a
        P_ff = np.eye(self.k, dtype=np.float64) * float(init_var)
        return self._observed_state(m_f, P_ff, a)

    # -- prediction ---------------------------------------------------------

    def propagate(self, state: _DFMFilterState) -> _DFMFilterState:
        """One-frame prior propagation ``b_{t-1} -> b_t^-``."""
        prev_chol = _chol_psd(state.P_ff, min_var=1e-12) if state.observed else None
        m_f = self.A @ state.m_f + self.b
        P_ff = _sym_psd(self.A @ state.P_ff @ self.A.T + self.Q, min_eig=1e-10)
        m_e = self.phi * state.m_e
        U = self.phi[:, None] * state.U
        d = np.maximum((self.phi**2) * state.d + self.q, 0.0)
        X = self.A @ state.X
        Y = self.phi[:, None] * state.Y
        return _DFMFilterState(
            m_f=m_f,
            P_ff=P_ff,
            m_e=m_e,
            U=U,
            d=d,
            X=X,
            Y=Y,
            observed=False,
            transition_from_observed=bool(state.observed),
            transition_chol=prev_chol,
        )

    def predictive_moments(self, state: _DFMFilterState, o_lag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Marginal ``y_mean`` and ``y_var_diag`` of the next frame (no observation)."""
        m_y = o_lag + self.mu + self.L @ state.m_f + state.m_e
        diag_ff = np.einsum("ck,kl,cl->c", self.L, state.P_ff, self.L)
        diag_fe = np.einsum("ck,kr,cr->c", self.L, state.X, state.Y)
        diag_ee = np.sum(state.U * state.U, axis=1) + state.d
        y_var = np.maximum(diag_ff + 2.0 * diag_fe + diag_ee, 1e-12)
        return m_y, y_var

    # -- observation update -------------------------------------------------

    def _general_factors(self, state: _DFMFilterState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(B, M, d)`` with ``S = diag(d) + B M B^T`` for a general prior."""
        r = int(state.U.shape[1])
        k = self.k
        M = np.zeros((k + 3 * r, k + 3 * r), dtype=np.float64)
        M[:k, :k] = np.eye(k)
        M[k : k + r, k + r : k + 2 * r] = np.eye(r)
        M[k + r : k + 2 * r, k : k + r] = np.eye(r)
        M[k + 2 * r :, k + 2 * r :] = np.eye(r)
        Lp = _chol_psd(state.P_ff, min_var=1e-12)
        B = np.concatenate([self.L @ Lp, self.L @ state.X, state.Y, state.U], axis=1)
        return B, M, np.maximum(state.d, 0.0)

    def update(self, state_prior: _DFMFilterState, y_res: np.ndarray) -> tuple[_DFMFilterState, dict[str, Any]]:
        """Exact Kalman update after observing ``y_res`` at this frame."""
        y_res = np.asarray(y_res, dtype=np.float64)
        P_fe = state_prior.X @ state_prior.Y.T
        B_f = state_prior.P_ff @ self.L.T + P_fe
        innov = y_res - self.mu - self.L @ state_prior.m_f - state_prior.m_e
        prior_trace_factor = float(np.trace(state_prior.P_ff))
        prior_trace_joint = prior_trace_factor + float(np.sum(state_prior.U * state_prior.U) + np.sum(state_prior.d))

        if state_prior.transition_from_observed and state_prior.transition_chol is not None:
            # Stable PSD low-rank form for S when the previous frame was observed:
            # S = diag(q) + U1 U1^T + U2 U2^T.
            U1 = (self.L @ self.A - self.phi[:, None] * self.L) @ state_prior.transition_chol
            U2 = self.L @ self.Lq
            Uf = np.concatenate([U1, U2], axis=1)
            d = np.maximum(state_prior.d, 1e-14)
            dinv = 1.0 / d
            T = np.eye(Uf.shape[1], dtype=np.float64) + (Uf.T * dinv) @ Uf
            T = 0.5 * (T + T.T)
            BfD = B_f * dinv[None, :]
            K = BfD - ((BfD @ Uf) @ np.linalg.solve(T, Uf.T * dinv))
            u = dinv * innov
            w = np.linalg.solve(T, Uf.T @ u)
            sinv_innov = u - dinv * (Uf @ w)
            nis = float(innov @ sinv_innov) / float(max(self.C, 1))
        else:
            # General missing-data prior: direct C x C solve (at most once after a
            # blackout per record; C is small enough for this exact fallback).
            B, M, d = self._general_factors(state_prior)
            S = np.diag(d) + B @ M @ B.T
            S = _sym_psd(S, min_eig=1e-10)
            K = np.linalg.solve(S, B_f.T).T
            nis = float(innov @ np.linalg.solve(S, innov)) / float(max(self.C, 1))

        m_post = state_prior.m_f + K @ innov
        P_post = _sym_psd(state_prior.P_ff - K @ B_f.T, min_eig=1e-10)
        a = y_res - self.mu
        post = self._observed_state(m_post, P_post, a)
        post_trace_factor = float(np.trace(post.P_ff))
        post_trace_joint = 2.0 * post_trace_factor  # L^T L = I_k
        info = {
            "prior_trace_factor": prior_trace_factor,
            "post_trace_factor": post_trace_factor,
            "prior_trace_joint": prior_trace_joint,
            "post_trace_joint": post_trace_joint,
            "contraction_macro": post_trace_factor / max(prior_trace_factor, 1e-30),
            "contraction_joint": post_trace_joint / max(prior_trace_joint, 1e-30),
            "nis": nis,
        }
        return post, info

    # -- exact predictive sampling -----------------------------------------

    def sample_initial(self, state: _DFMFilterState, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``(f, e)`` from the current posterior (observed or missing)."""
        m = int(n_samples)
        P_ff = _sym_psd(state.P_ff, min_eig=1e-12)
        Lp = _chol_psd(P_ff, min_var=1e-12)
        f = state.m_f[None, :] + rng.standard_normal((m, self.k)) @ Lp.T
        if state.observed:
            e = state.m_e[None, :] - (f - state.m_f[None, :]) @ self.L.T
            return f, e

        PX = np.linalg.solve(P_ff, state.X)  # P_ff^{-1} X, (k, r)
        K_e = state.Y @ PX.T  # Y X^T P_ff^{-1}, (C, k)
        # U and Y are the same factor (both start at L chol(P_ff) and are
        # propagated by phi). Combine before flooring the Schur complement.
        G = np.eye(state.Y.shape[1]) - state.X.T @ PX
        evals, evecs = np.linalg.eigh(0.5 * (G + G.T))
        root = (state.Y @ evecs) * np.sqrt(np.maximum(evals, 0.0))
        eta = rng.standard_normal((m, root.shape[1])) @ root.T
        eta += rng.standard_normal((m, self.C)) * np.sqrt(state.d)
        e = state.m_e[None, :] + (f - state.m_f[None, :]) @ K_e.T + eta
        return f, e

    def sample_block(
        self,
        state: _DFMFilterState,
        o_lag_seq: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw exact joint predictive paths over a block of ``H`` frames."""
        f, e = self.sample_initial(state, n_samples, rng)
        H = int(o_lag_seq.shape[0])
        out = np.empty((int(n_samples), H, self.C), dtype=np.float64)
        sqrt_q = np.sqrt(self.q)
        for j in range(H):
            f = f @ self.A.T + self.b[None, :] + rng.standard_normal((int(n_samples), self.k)) @ self.Lq.T
            e = self.phi[None, :] * e + rng.standard_normal((int(n_samples), self.C)) * sqrt_q[None, :]
            out[:, j, :] = o_lag_seq[j][None, :] + self.mu[None, :] + f @ self.L.T + e
        return out


# ---------------------------------------------------------------------------
# Adaptive-anchor driver (mean-only input into the DFM KF)
# ---------------------------------------------------------------------------


class _AdaptiveAnchorDriver:
    """Mean-only causal driver around the D5.3 ``AdaptiveOrthogonalAnchor``.

    Prediction contract:
      * ``o_lag_t`` is the anchor state after frame ``t-1`` (lagged one frame).
      * When a frame is observed, the anchor is updated with ``z_t`` only after that
        frame has been scored / observed: ``o_t = step(o_{t-1}, z_t)``.
      * When a frame is missing, the anchor mean is propagated with its fitted OU
        law and no observation.
    """

    def __init__(self, generator: IntegratedMAGIDGenerator):
        if generator.adaptive_anchor is None:
            raise RuntimeError("IntegratedMAGIDGenerator.adaptive_anchor is not fitted")
        self.anch = generator.adaptive_anchor
        self.anchor = self.anch.anchor
        self.project = generator._project_perp
        self.mu = self.project(np.asarray(self.anchor.mu_, dtype=np.float64))
        phi_fit = np.asarray(self.anchor.phi_, dtype=np.float64)
        phi = 1.0 - float(self.anch.lambda_shrink_) * (1.0 - phi_fit)
        if float(self.anch.anchor_temp_) > 0.0:
            phi = np.minimum(phi, float(self.anch.stochastic_phi_cap))
        self.phi = phi
        self.C = int(self.mu.size)

    def lag_sequence(self, o0: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
        """Return lagged anchor means and the propagated end state (no observations)."""
        out = np.empty((int(n_frames), self.C), dtype=np.float64)
        o = np.asarray(o0, dtype=np.float64).copy()
        for j in range(int(n_frames)):
            out[j] = o
            o = self.project(self.mu + self.phi * (o - self.mu))
        return out, o

    def step(self, o_lag: np.ndarray, z_t: np.ndarray) -> np.ndarray:
        return self.project(self.anchor.step(o_lag, z_t))


def _anchor_lagged_sequences(
    chart: CausalPCAChart,
    driver: _AdaptiveAnchorDriver,
    y_fit: np.ndarray,
    y_cal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exactly the lagged anchor sequences used by ``AdaptiveOrthogonalAnchor.fit``."""
    z_fit = orthogonal_residual_std(chart, y_fit)
    z_cal = orthogonal_residual_std(chart, y_cal)
    o_fit, state_fit = driver.anchor.predict_sequence(z_fit)
    o_cal, _ = driver.anchor.predict_sequence(z_cal, o0=state_fit)
    return driver.project(o_fit), driver.project(o_cal)


def _anchor_prefix(
    chart: CausalPCAChart,
    driver: _AdaptiveAnchorDriver,
    y_prefix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(o_lag_u, o_post_u)`` for the origin frame ``u`` (prefix <= u)."""
    z_prefix = orthogonal_residual_std(chart, y_prefix)
    o_lag, state = driver.anchor.predict_sequence(z_prefix)
    return driver.project(o_lag[-1]), driver.project(state)


# ---------------------------------------------------------------------------
# Block-level DFM arm mechanics
# ---------------------------------------------------------------------------


def _dfm_predict_block(
    kf: _DFMInnovationKF,
    state: _DFMFilterState,
    o_lag_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, _DFMFilterState]:
    H = int(o_lag_seq.shape[0])
    y_mean = np.empty((H, kf.C), dtype=np.float64)
    y_var = np.empty((H, kf.C), dtype=np.float64)
    cur = state
    for j in range(H):
        cur = kf.propagate(cur)
        m_j, v_j = kf.predictive_moments(cur, o_lag_seq[j])
        y_mean[j] = m_j
        y_var[j] = v_j
    return y_mean, y_var, cur


def _dfm_assimilate_block(
    kf: _DFMInnovationKF,
    state: _DFMFilterState,
    o_lag_start: np.ndarray,
    driver: _AdaptiveAnchorDriver | None,
    chart: CausalPCAChart,
    y_obs_block: np.ndarray,
) -> tuple[_DFMFilterState, np.ndarray, dict[str, Any]]:
    """Sequentially assimilate an observed block (called only after scoring)."""
    H = int(y_obs_block.shape[0])
    cur = state
    o = np.asarray(o_lag_start, dtype=np.float64).copy()
    z_block = orthogonal_residual_std(chart, y_obs_block) if driver is not None else None
    info: dict[str, Any] = {}
    for j in range(H):
        prior = kf.propagate(cur)
        offset = o if driver is not None else np.zeros(kf.C, dtype=np.float64)
        cur, info = kf.update(prior, y_obs_block[j] - offset)
        if driver is not None and z_block is not None:
            o = driver.step(o, z_block[j])
    return cur, o, info


def _score_block(y_mean, y_var, samples, truth):
    if not all(np.isfinite(a).all() for a in (y_mean, y_var, samples, truth)):
        raise ValueError("Nonfinite blackout predictive distribution")
    return {
        "rmse": float(np.sqrt(np.mean((y_mean - truth) ** 2))),
        "cov90": float(np.mean(np.abs(y_mean - truth) <= Z90 * np.sqrt(np.maximum(y_var, 1e-10)))),
        "es_norm": _norm_es(samples, truth),
    }


# ---------------------------------------------------------------------------
# Fitting / initialization
# ---------------------------------------------------------------------------


def _fit_record_models(p: Mapping[str, Any], H: int, seed: int) -> dict[str, Any]:
    chart = p["chart"]
    y_std = p["y_std"]
    x, s, o = p["x"], p["s"], p["o"]
    fs, fe, cs, ce = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"]
    yf, yc = y_std[fs:fe], y_std[cs:ce]

    gen = IntegratedMAGIDGenerator().fit(
        chart,
        yf,
        x[fs:fe],
        s[fs:fe],
        o[fs:fe],
        yc,
        x[cs:ce],
        s[cs:ce],
        o[cs:ce],
        dt=float(p["dt"]),
        step_frames=H,
        seed=seed,
    )
    twin = MAGIDDigitalTwin(gen)

    std_kf = d81.StandardMacroAR1KF(step_frames=H).fit(
        chart,
        yf,
        x[fs:fe],
        yc,
        x[cs:ce],
    )

    dfm_plain = DynamicFactorModelBaseline(rank=DFM_RANK).fit(
        yf, yc, step_frames=H, seed=seed + 11
    )
    kf_plain = _DFMInnovationKF(dfm_plain)

    driver = _AdaptiveAnchorDriver(gen)
    o_fit, o_cal = _anchor_lagged_sequences(chart, driver, yf, yc)
    dfm_anchor = DynamicFactorModelBaseline(rank=DFM_RANK).fit(
        yf - o_fit, yc - o_cal, step_frames=H, seed=seed + 11
    )
    kf_anchor = _DFMInnovationKF(dfm_anchor)

    return {
        "twin": twin,
        "std_kf": std_kf,
        "kf_plain": kf_plain,
        "driver": driver,
        "kf_anchor": kf_anchor,
    }


def _initial_states(
    models: Mapping[str, Any],
    p: Mapping[str, Any],
    H: int,
    u0: int,
) -> tuple[dict[str, Any], np.ndarray]:
    y_std, x, s, o, chart = p["y_std"], p["x"], p["s"], p["o"], p["chart"]
    kf_plain: _DFMInnovationKF = models["kf_plain"]
    kf_anchor: _DFMInnovationKF = models["kf_anchor"]
    driver: _AdaptiveAnchorDriver = models["driver"]
    std_kf = models["std_kf"]
    twin: MAGIDDigitalTwin = models["twin"]

    st_plain = kf_plain.initial_state(y_std[u0])
    o_lag_u, anchor_state = _anchor_prefix(chart, driver, y_std[: u0 + 1])
    st_anchor = kf_anchor.initial_state(y_std[u0] - o_lag_u)
    st_std = std_kf.initial_state_at(u0, y_std[: u0 + 1], x[: u0 + 1])
    b_twin = twin.initial_belief_at(
        u0,
        y_std[: u0 + 1],
        x[: u0 + 1],
        s[: u0 + 1],
        o[: u0 + 1],
    )
    return (
        {
            "DFM_KF": st_plain,
            "DFM_KF_AdaptiveAnchor": st_anchor,
            "StandardPCA3KF": st_std,
            "MAGIDDigitalTwin": b_twin,
        },
        anchor_state,
    )


def _run_schedule(models, initial, initial_anchor, p, y_std, H, seed, u0, mask, *, capture=False):
    """Predict every block from the previous state, score, then update only if observed."""
    chart = p["chart"]
    twin, std_kf, driver = models["twin"], models["std_kf"], models["driver"]
    states = {arm: st.copy() for arm, st in initial.items()}
    anchor_state = initial_anchor.copy()
    C = y_std.shape[1]
    no_anchor = np.zeros((H, C), dtype=np.float64)
    blocks = {arm: [] for arm in ARM_NAMES}
    predictions = {arm: [] for arm in ARM_NAMES} if capture else None

    for k, observed in enumerate(mask):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        rng_seed = seed + 1000 + k * 37
        truth = y_std[sl]
        for arm, model, aware in (
            ("DFM_KF", models["kf_plain"], False),
            ("DFM_KF_AdaptiveAnchor", models["kf_anchor"], True),
        ):
            offsets, o_end = driver.lag_sequence(anchor_state, H) if aware else (no_anchor, None)
            state = states[arm]
            y_mean, y_var, nxt = _dfm_predict_block(model, state, offsets)
            samples = model.sample_block(state, offsets, MC_DRAWS, np.random.default_rng(rng_seed))
            row = _score_block(y_mean, y_var, samples, truth)
            if observed:
                nxt, o_end, update = _dfm_assimilate_block(
                    model, state, offsets[0], driver if aware else None, chart, truth,
                )
                row["factor_contraction"] = update["contraction_macro"]
            if aware:
                anchor_state = o_end
            if not _state_finite(nxt):
                raise ValueError("Nonfinite DFM posterior")
            states[arm] = nxt
            blocks[arm].append(row)
            if capture:
                predictions[arm].append(y_mean)

        arm = "StandardPCA3KF"
        st = states[arm]
        nxt, mom = std_kf.predict_block(st)
        mu, var = mom["y_mean"], mom["y_var_diag"]
        rng = np.random.default_rng(rng_seed)
        samples = mu + rng.standard_normal((MC_DRAWS, H, C)) * np.sqrt(var)
        blocks[arm].append(_score_block(mu, var, samples, truth))
        states[arm] = std_kf.assimilate_block(st, truth)[0] if observed else nxt
        if capture:
            predictions[arm].append(mu)

        arm = "MAGIDDigitalTwin"
        st = states[arm]
        nxt, mom = twin.predict_block(st)
        sim = twin.simulate(st, n_macro_steps=1, num_samples=MC_DRAWS,
                            rng=np.random.default_rng(rng_seed), stochastic=True)
        blocks[arm].append(_score_block(mom["y_mean"], mom["y_var_diag"], sim["y"], truth))
        states[arm] = twin.assimilate_block(st, truth)[0] if observed else nxt
        if capture:
            predictions[arm].append(mom["y_mean"])
    return blocks, predictions


def _phase_indices(mask: np.ndarray) -> dict[str, Any]:
    """Exact D8.1 phase definitions over block indices."""
    n = int(mask.size)
    blk = np.flatnonzero(~np.asarray(mask, dtype=bool))
    if blk.size == 0:
        return {
            "pre": list(range(1, n)),
            "blackout": [],
            "first_recovery": None,
            "resync1": None,
            "resync3": [],
            "steady": list(range(1, n)),
        }
    first_blk = int(blk[0])
    last_blk = int(blk[-1])
    pre = list(range(max(1, first_blk - 3), first_blk))
    rec_start = last_blk + 1
    if rec_start < n:
        after_rec1 = min(rec_start + 1, n - 1)
        resync3 = list(range(after_rec1, min(after_rec1 + 3, n)))
        steady = list(range(after_rec1, n))
    else:
        after_rec1 = None
        resync3 = []
        steady = []
    return {
        "pre": pre,
        "blackout": [int(v) for v in blk],
        "first_recovery": rec_start if rec_start < n else None,
        "resync1": after_rec1,
        "resync3": resync3,
        "steady": steady,
    }


def _evaluate_record(p, H, seed, *, leak_check=False):
    y_std = p["y_std"]
    u0 = max(p["test_start"], H)
    avail = (p["test_end"] - (u0 + 1)) // H
    mask, info = d81._schedule_masks(avail, SCHEDULE_MODE)
    phases = _phase_indices(mask)
    if not phases["blackout"] or not phases["steady"]:
        raise ValueError("Blackout schedule lacks a paired recovery window")
    models = _fit_record_models(p, H, seed)
    init, anchor = _initial_states(models, p, H, u0)
    blocks, predictions = _run_schedule(models, init, anchor, p, y_std, H, seed, u0, mask, capture=leak_check)
    leak_diff = None
    if leak_check:
        corrupted = y_std.copy()
        for k in phases["blackout"]:
            corrupted[u0 + 1 + k * H:u0 + 1 + (k + 1) * H] = 1e6
        _, perturbed = _run_schedule(models, init, anchor, p, corrupted, H, seed, u0, mask, capture=True)
        leak_diff = {a: float(np.max(np.abs(np.asarray(predictions[a]) - perturbed[a]))) for a in ARM_NAMES}
    arms = {}
    for arm, stats in blocks.items():
        def avg(metric, indices):
            return float(np.mean([stats[i][metric] for i in indices]))

        first, one = phases["first_recovery"], phases["resync1"]
        arms[arm] = {
            "blackout_rmse": avg("rmse", phases["blackout"]),
            "blackout_cov90": avg("cov90", phases["blackout"]),
            "blackout_es_norm": avg("es_norm", phases["blackout"]),
            "first_recovery_rmse": stats[first]["rmse"],
            "first_recovery_cov90": stats[first]["cov90"],
            "resync_rmse_1block": stats[one]["rmse"],
            "resync_rmse_3block": avg("rmse", phases["resync3"]),
            "recovery_steady_rmse": avg("rmse", phases["steady"]),
            "recovery_cov90": avg("cov90", phases["steady"]),
            "recovery_es_norm": avg("es_norm", phases["steady"]),
        }
    return {
        "schedule": {
            **info, "mask": mask.tolist(), "phase_indices": phases, "u0": u0, "H_frames": H,
            "blackout_seconds": float(len(phases["blackout"]) * H * p["dt"]),
        },
        "arms": arms, "per_block": blocks, "leak_max_abs_prediction_diff": leak_diff,
        "rank": models["kf_plain"].k,
    }


def _aggregate(rows):
    return {
        arm: {m: float(np.mean([r["arms"][arm][m] for r in rows])) for m in rows[0]["arms"][arm]}
        for arm in ARM_NAMES
    }


def _paired_bootstrap(rows, seed):
    rng = np.random.default_rng(seed + 9000)
    ids = rng.integers(0, len(rows), size=(BOOTSTRAP_DRAWS, len(rows)))
    paired = {}
    for i, a in enumerate(ARM_NAMES):
        for b in ARM_NAMES[i + 1:]:
            pair = paired[f"{a}_minus_{b}"] = {}
            for m in BOOTSTRAP_METRICS:
                diff = np.asarray([r["arms"][a][m] - r["arms"][b][m] for r in rows])
                lo, hi = np.percentile(diff[ids].mean(axis=1), (2.5, 97.5))
                pair[m] = {"mean": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}
    return paired


def run_benchmark(output_path: Path, seed: int = 20261206) -> dict[str, Any]:
    """Run four matched arms on all Dev-41 records and emit paired results."""
    if output_path.exists():
        raise FileExistsError(output_path)
    cohorts = d2._load_cohort_records()
    if sum(map(len, cohorts.values())) != 41:
        raise ValueError("Expected exactly 41 development records")
    by_cohort = {}
    rows = []
    for cohort, entries in cohorts.items():
        result = by_cohort[cohort] = []
        for i, item in enumerate(entries):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            H = int(rec.get("H_step", d2.h6_core.H))
            row = _evaluate_record(p, H, seed + i, leak_check=not rows)
            row.update(record_id=str(rec["record_id"]), cohort=cohort)
            result.append(row)
            rows.append(row)
        print(f"[A2 DFM blackout] {cohort}: {len(result)} records", flush=True)
    leak = rows[0]["leak_max_abs_prediction_diff"]
    payload = {
        "schema": "magi_d.a2_dfm_blackout.v1", "firewall": "Dev41_only", "fold": 2,
        "schedule_mode": SCHEDULE_MODE, "n_records": len(rows), "dfm_rank": DFM_RANK,
        "anchor": "D5.3 AdaptiveOrthogonalAnchor, causal mean offset; KF coverage conditional on anchor mean",
        "records": rows,
        "summary": {"ALL_41": _aggregate(rows), **{k: _aggregate(v) for k, v in by_cohort.items()}},
        "paired_whole_record_ci95": _paired_bootstrap(rows, seed),
        "gates": {"masked_truth_does_not_change_predictions": all(delta == 0.0 for delta in leak.values())},
    }
    with output_path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
    return payload
