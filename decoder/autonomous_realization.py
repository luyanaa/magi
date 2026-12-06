"""MAGI-D D5: Explicit-state stochastic autonomous neural realization.

Implements L1 stochastic slow-fast VAR(2) macro dynamics with frame-level
Brownian-bridge substepping, L2 adaptive persistence-shrinkage orthogonal slow
anchors, and L3 frame-level calcium reporter + colored residual evolution under
pure `Simulate` mode (zero assimilation of future observations).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np

from .chart import CausalPCAChart
from .d2_decoders import OrthogonalStatefulDecoder
from .macro_dynamics import SlowFastLinearMacro
from .orthogonal_anchor import CausalOrthogonalAnchor, orthogonal_residual_std


def _stabilize_var2(
    A1: np.ndarray,
    A2: np.ndarray,
    max_radius: float = 0.985,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale VAR(2) companion eigenvalues radially if spectral radius >= max_radius."""
    d = A1.shape[0]
    top = np.concatenate([A1, A2], axis=1)
    bot = np.concatenate([np.eye(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)], axis=1)
    comp = np.concatenate([top, bot], axis=0)
    rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
    if rho >= max_radius and rho > 1e-12:
        g = float(max_radius) / rho
        return A1 * g, A2 * (g * g)
    return A1.copy(), A2.copy()


def _safe_cholesky_cov(cov: np.ndarray, min_var: float = 1e-6) -> np.ndarray:
    c = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(c)
    evals = np.maximum(evals, min_var)
    c_pd = (evecs * evals[None, :]) @ evecs.T
    c_pd = 0.5 * (c_pd + c_pd.T)
    return np.linalg.cholesky(c_pd)


def _norm_es(samples: np.ndarray, target: np.ndarray) -> float:
    """Fast vectorized Energy Score: samples (M, N, C), target (N, C)."""
    M, _, C = samples.shape
    scale = np.sqrt(float(max(C, 1)))
    t1 = float(np.mean(np.sqrt(np.sum((samples - target[None, :, :]) ** 2, axis=2) + 1e-12) / scale))
    if M < 2:
        return t1
    pair_sum = 0.0
    n_pairs = 0
    for i in range(M):
        d = samples[i + 1 :] - samples[i : i + 1]
        if d.size:
            pair_sum += float(np.sum(np.mean(np.sqrt(np.sum(d * d, axis=2) + 1e-12) / scale, axis=1)))
            n_pairs += (M - 1 - i)
    return float(t1 - 0.5 * (pair_sum / float(max(n_pairs, 1))))


@dataclass
class AutonomousState:
    """Explicit complete Markov state Z_t for pure Simulate-mode rollout."""

    x: np.ndarray
    x_prev: np.ndarray
    s: np.ndarray
    s_prev: np.ndarray
    o: np.ndarray
    o_perp: np.ndarray
    r: np.ndarray
    e: np.ndarray

    def copy(self) -> "AutonomousState":
        return AutonomousState(
            x=self.x.copy(),
            x_prev=self.x_prev.copy(),
            s=self.s.copy(),
            s_prev=self.s_prev.copy(),
            o=self.o.copy(),
            o_perp=self.o_perp.copy(),
            r=self.r.copy(),
            e=self.e.copy(),
        )

    def as_batch(self, num_samples: int) -> "AutonomousState":
        def _rep(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim == 1:
                return np.repeat(a[None, :], num_samples, axis=0)
            if a.shape[0] != num_samples:
                raise ValueError(f"Batch size {a.shape[0]} != num_samples {num_samples}")
            return a.copy()

        return AutonomousState(
            x=_rep(self.x),
            x_prev=_rep(self.x_prev),
            s=_rep(self.s),
            s_prev=_rep(self.s_prev),
            o=_rep(self.o),
            o_perp=_rep(self.o_perp),
            r=_rep(self.r),
            e=_rep(self.e),
        )


class StochasticSlowFastMacro:
    """Stochastic dual-branch VAR(2) macro generator + Brownian-bridge frame substepping."""

    def __init__(
        self,
        step_frames: int,
        noise_temp_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
        o_shrink_grid: Sequence[float] = (0.0, 0.5, 1.0),
        max_spectral_radius: float = 0.985,
    ):
        self.step_frames = int(step_frames)
        self.noise_temp_grid = tuple(float(v) for v in noise_temp_grid)
        self.o_shrink_grid = tuple(float(v) for v in o_shrink_grid)
        self.max_spectral_radius = float(max_spectral_radius)

        self.base = SlowFastLinearMacro(step_frames=step_frames)
        self.raw_params_: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.fast_params_: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.alpha_blend_: float = 0.5
        self.mu_o_: Optional[np.ndarray] = None
        self.phi_o_base_: Optional[np.ndarray] = None
        self.phi_o_: Optional[np.ndarray] = None
        self.L_o_: Optional[np.ndarray] = None
        self.L_blend_: Optional[np.ndarray] = None
        self.bridge_std_: Optional[np.ndarray] = None
        self.noise_temp_: float = 1.0
        self.o_shrink_: float = 0.5

    def fit(
        self,
        x_full: np.ndarray,
        s_full: np.ndarray,
        o_full: np.ndarray,
        fit_end: int,
        cal_end: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "StochasticSlowFastMacro":
        H = self.step_frames
        self.base.fit(
            x_full=x_full,
            s_full=s_full,
            o_full=o_full,
            fit_end=fit_end,
            cal_end=cal_end,
            eval_steps=eval_steps,
        )
        A1_r, A2_r, b_r = self.base.raw_params_  # type: ignore[misc]
        A1_f, A2_f, b_f = self.base.fast_params_  # type: ignore[misc]
        A1_r, A2_r = _stabilize_var2(A1_r, A2_r, self.max_spectral_radius)
        A1_f, A2_f = _stabilize_var2(A1_f, A2_f, self.max_spectral_radius)
        self.raw_params_ = (A1_r, A2_r, b_r.copy())
        self.fast_params_ = (A1_f, A2_f, b_f.copy())
        self.alpha_blend_ = float(self.base.alpha_blend_)

        d = x_full.shape[1]
        o_fit = np.asarray(o_full[:fit_end], dtype=np.float64)
        self.mu_o_ = np.mean(o_fit, axis=0)
        if fit_end > H + 3:
            oc = o_fit - self.mu_o_[None, :]
            num = np.sum(oc[H:] * oc[:-H], axis=0)
            den = np.sum(oc[:-H] * oc[:-H], axis=0) + 1e-8
            phi_o = np.clip(num / den, 0.0, 0.995)
            err_o = oc[H:] - phi_o[None, :] * oc[:-H]
            cov_o = (err_o.T @ err_o) / float(max(err_o.shape[0] - 1, 1))
        else:
            phi_o = np.full(d, 0.9, dtype=np.float64)
            cov_o = np.eye(d, dtype=np.float64) * 1e-3
        self.phi_o_base_ = phi_o
        self.L_o_ = _safe_cholesky_cov(cov_o, min_var=1e-6)

        # Blended 1-macro-step innovation covariance on fit.
        idx = np.arange(H, max(fit_end - H, H + 1), dtype=np.int64)
        if idx.size > 4:
            x_det_r = x_full[idx] @ A1_r.T + x_full[idx - H] @ A2_r.T + b_r[None, :]
            s_det_f = s_full[idx] @ A1_f.T + s_full[idx - H] @ A2_f.T + b_f[None, :]
            o_pred = self.mu_o_[None, :] + phi_o[None, :] * (o_full[idx] - self.mu_o_[None, :])
            x_pred = (1.0 - self.alpha_blend_) * x_det_r + self.alpha_blend_ * (s_det_f + o_pred)
            res_x = x_full[idx + H] - x_pred
            cov_x = (res_x.T @ res_x) / float(max(res_x.shape[0] - 1, 1))
        else:
            cov_x = np.eye(d, dtype=np.float64) * 1e-2
        self.L_blend_ = _safe_cholesky_cov(cov_x, min_var=1e-6)

        # Frame-level Brownian bridge diffusion scale on s_fit.
        if H > 1 and fit_end >= 2 * H:
            s_fit = np.asarray(s_full[:fit_end], dtype=np.float64)
            num_j = []
            for start in range(0, fit_end - H, H):
                s0 = s_fit[start]
                s1 = s_fit[start + H]
                for j in range(1, H):
                    frac = float(j) / float(H)
                    chord = s0 + frac * (s1 - s0)
                    diff = s_fit[start + j] - chord
                    w = float(j) * (1.0 - frac)
                    num_j.append((diff * diff) / max(w, 1e-6))
            self.bridge_std_ = np.sqrt(np.maximum(np.mean(num_j, axis=0), 1e-8)) if num_j else np.full(d, 0.05)
        else:
            self.bridge_std_ = np.zeros(d, dtype=np.float64)

        # Calibrate o_shrink_ and noise_temp_ strictly on final.cal open-loop rollouts.
        n_roll = max(eval_steps)
        step_idx = np.asarray([k - 1 for k in eval_steps], dtype=np.int64)
        cal_origins = np.arange(max(fit_end, H), cal_end - n_roll * H, H, dtype=np.int64)
        if cal_origins.size == 0:
            self.o_shrink_ = 0.5
            self.phi_o_ = 1.0 - self.o_shrink_ * (1.0 - self.phi_o_base_)
            self.noise_temp_ = 1.0
            return self

        targets = np.concatenate([x_full[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0)
        cal_std = np.maximum(np.std(targets, axis=0), 1e-4)

        best_o_err = float("inf")
        best_os = 0.5
        for os_val in self.o_shrink_grid:
            self.o_shrink_ = float(os_val)
            self.phi_o_ = 1.0 - self.o_shrink_ * (1.0 - self.phi_o_base_)
            preds = []
            for u in cal_origins:
                xm, _, _, _ = self.rollout_macro_substepped(
                    x_full[u], x_full[u - H], s_full[u], s_full[u - H], o_full[u],
                    n_steps=n_roll, num_samples=1, stochastic=False, substep_bridge=False,
                )
                preds.append(xm[0, step_idx, :])
            mse = float(np.mean((np.concatenate(preds, axis=0) - targets) ** 2))
            if mse < best_o_err:
                best_o_err = mse
                best_os = float(os_val)
        self.o_shrink_ = best_os
        self.phi_o_ = 1.0 - best_os * (1.0 - self.phi_o_base_)

        best_score = float("inf")
        best_temp = 1.0
        for temp in self.noise_temp_grid:
            self.noise_temp_ = float(temp)
            rng = np.random.default_rng(seed)
            ens = []
            for u in cal_origins:
                xm, _, _, _ = self.rollout_macro_substepped(
                    x_full[u], x_full[u - H], s_full[u], s_full[u - H], o_full[u],
                    n_steps=n_roll, num_samples=8, rng=rng, stochastic=True, substep_bridge=False,
                )
                ens.append(xm[:, step_idx, :])
            samples = np.concatenate(ens, axis=1)  # (8, N_cal, d)
            es = _norm_es(samples, targets)
            sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
            score = es + 0.10 * abs(float(np.log(np.clip(sr, 0.05, 20.0))))
            if score < best_score:
                best_score = score
                best_temp = float(temp)
        self.noise_temp_ = best_temp
        return self

    def rollout_macro_substepped(
        self,
        x0: np.ndarray,
        x_prev: np.ndarray,
        s0: np.ndarray,
        s_prev: np.ndarray,
        o0: np.ndarray,
        n_steps: int,
        num_samples: int = 1,
        rng: Optional[np.random.Generator] = None,
        stochastic: bool = True,
        substep_bridge: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
        """Rollout n_steps of size H and bridge-substep to n_steps*H frames.

        Returns ``(x_macro, x_sub, s_sub, o_sub, end_tuple)``?
        Actually returns ``(x_macro, s_sub, o_sub, end_tuple)``? Wait: let's return
        ``(x_macro, (x_sub, s_sub, o_sub), end_tuple)`` cleanly! Let's keep return
        as ``(x_macro, (x_sub, s_sub, o_sub), end_tuple)`` via explicit helper.
        Wait — docstring & callers match: let's return ``(x_macro, x_sub, s_sub, o_sub)``
        and have ``step_end`` tuple when needed, or return 4-tuple cleanly!
        """
        if (
            self.raw_params_ is None
            or self.fast_params_ is None
            or self.mu_o_ is None
            or self.phi_o_ is None
            or self.L_o_ is None
            or self.L_blend_ is None
            or self.bridge_std_ is None
        ):
            raise RuntimeError("StochasticSlowFastMacro must be fitted before rollout")
        if stochastic and rng is None:
            rng = np.random.default_rng(0)

        def _batch(a: np.ndarray) -> np.ndarray:
            arr = np.asarray(a, dtype=np.float64)
            return np.repeat(arr[None, :], num_samples, axis=0) if arr.ndim == 1 else arr.copy()

        xc = _batch(x0)
        xp = _batch(x_prev)
        sc = _batch(s0)
        sp = _batch(s_prev)
        oc = _batch(o0)
        M, d = xc.shape
        H = self.step_frames
        A1_r, A2_r, b_r = self.raw_params_
        A1_f, A2_f, b_f = self.fast_params_
        a = self.alpha_blend_
        scale = float(np.sqrt(max(self.noise_temp_, 0.0))) if stochastic else 0.0

        x_macro = np.empty((M, n_steps, d), dtype=np.float64)
        s_macro = np.empty((M, n_steps, d), dtype=np.float64)
        o_macro = np.empty((M, n_steps, d), dtype=np.float64)
        x_sub = np.empty((M, n_steps * H, d), dtype=np.float64)
        s_sub = np.empty((M, n_steps * H, d), dtype=np.float64)
        o_sub = np.empty((M, n_steps * H, d), dtype=np.float64)

        prev_x, prev_s, prev_o = xc.copy(), sc.copy(), oc.copy()
        for k in range(n_steps):
            o_next = self.mu_o_[None, :] + (oc - self.mu_o_[None, :]) * self.phi_o_[None, :]
            if stochastic and scale > 0.0:
                o_next = o_next + scale * (rng.standard_normal((M, d)) @ self.L_o_.T)
            x_r = xc @ A1_r.T + xp @ A2_r.T + b_r[None, :]
            s_f = sc @ A1_f.T + sp @ A2_f.T + b_f[None, :]
            x_next = (1.0 - a) * x_r + a * (s_f + o_next)
            if stochastic and scale > 0.0:
                x_next = x_next + scale * (rng.standard_normal((M, d)) @ self.L_blend_.T)
            s_next = x_next - o_next

            x_macro[:, k, :] = x_next
            s_macro[:, k, :] = s_next
            o_macro[:, k, :] = o_next

            # Frame-level Brownian bridge substepping over j=1..H (zero at j=H).
            frac = np.arange(1, H + 1, dtype=np.float64)[None, :, None] / float(H)
            x_chord = prev_x[:, None, :] + frac * (x_next - prev_x)[:, None, :]
            s_chord = prev_s[:, None, :] + frac * (s_next - prev_s)[:, None, :]
            o_chord = prev_o[:, None, :] + frac * (o_next - prev_o)[:, None, :]
            if stochastic and substep_bridge and H > 1 and scale > 0.0:
                incr = rng.standard_normal((M, H, d)) * (self.bridge_std_[None, None, :] * scale)
                W = np.cumsum(incr, axis=1)
                B = W - frac * W[:, -1:, :]
                s_chord = s_chord + B
                x_chord = s_chord + o_chord

            sl = slice(k * H, (k + 1) * H)
            x_sub[:, sl, :] = x_chord
            s_sub[:, sl, :] = s_chord
            o_sub[:, sl, :] = o_chord

            xp, xc = xc, x_next
            sp, sc = sc, s_next
            oc = o_next
            prev_x, prev_s, prev_o = x_next, s_next, o_next

        # x_macro has shape (M, n_steps, d); caller can get end tuple from last two steps + prev.
        return x_macro, s_sub, o_sub, (x_macro, s_macro, o_macro, x0 if x_prev is not None else xc, s0)


class AdaptiveOrthogonalAnchor:
    """Adaptive persistence-shrinkage orthogonal slow anchor with optional low-rank noise."""

    def __init__(
        self,
        lam_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
        temp_grid: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0),
        rank_grid: Sequence[int] = (0, 4, 8),
        stochastic_phi_cap: float = 0.9985,
    ):
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.temp_grid = tuple(float(v) for v in temp_grid)
        self.rank_grid = tuple(int(r) for r in rank_grid)
        self.stochastic_phi_cap = float(stochastic_phi_cap)

        self.anchor = CausalOrthogonalAnchor()
        self.lambda_shrink_: float = 0.5
        self.phi_eff_: Optional[np.ndarray] = None
        self.anchor_temp_: float = 0.5
        self.rank_perp_: int = 0
        self.B_perp_: Optional[np.ndarray] = None
        self.d_perp_: Optional[np.ndarray] = None

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        y_std_cal: np.ndarray,
        dt: float,
        step_frames: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "AdaptiveOrthogonalAnchor":
        self.anchor.fit(chart, y_std_fit, y_std_cal, dt=dt)
        z_fit = orthogonal_residual_std(chart, y_std_fit)
        z_cal = orthogonal_residual_std(chart, y_std_cal)
        o_fit, state_fit = self.anchor.predict_sequence(z_fit)
        o_cal, _ = self.anchor.predict_sequence(z_cal, o0=state_fit)

        phi_fit = np.asarray(self.anchor.phi_, dtype=np.float64)
        mu = np.asarray(self.anchor.mu_, dtype=np.float64)
        innov_std = np.asarray(self.anchor.innov_std_, dtype=np.float64)
        C = z_fit.shape[1]

        # Fit low-rank spatial increment covariance on o_fit innovations.
        if o_fit.shape[0] >= 4:
            xc = o_fit - mu[None, :]
            err = xc[1:] - phi_fit[None, :] * xc[:-1]
            cov = (err.T @ err) / float(max(err.shape[0] - 1, 1))
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            evals = np.maximum(evals[order], 0.0)
            evecs = evecs[:, order]
            diag_full = np.maximum(np.diag(cov), 1e-8)
        else:
            evals = np.zeros(C, dtype=np.float64)
            evecs = np.eye(C, dtype=np.float64)
            diag_full = np.square(np.maximum(innov_std, 1e-6))

        # Select lambda_shrink_ strictly on final.cal open-loop W_46 MSE.
        H = int(step_frames)
        n_roll = max(eval_steps)
        offsets = np.asarray(eval_steps, dtype=np.int64) * H
        cal_origins = np.arange(0, max(z_cal.shape[0] - n_roll * H, 0), H, dtype=np.int64)
        if cal_origins.size > 0:
            best_mse = float("inf")
            best_lam = 0.5
            # Post-update state at u in cal is anchor.step(o_cal[u], z_cal[u]).
            o_u = np.stack([self.anchor.step(o_cal[u], z_cal[u]) for u in cal_origins], axis=0)
            tgt = np.stack([z_cal[u + offsets] for u in cal_origins], axis=0)  # (N_u, n_k, C)
            scale_c = np.maximum(np.var(z_fit, axis=0), 1e-4)[None, None, :]
            for lam in self.lam_grid:
                phi_cand = 1.0 - float(lam) * (1.0 - phi_fit)
                # Closed-form mean forecast at lags offsets: mu + phi^k * (o_u - mu).
                powers = phi_cand[None, :] ** offsets[:, None]  # (n_k, C)
                pred = mu[None, None, :] + powers[None, :, :] * (o_u - mu[None, :])[:, None, :]
                mse = float(np.mean(((pred - tgt) ** 2) / scale_c))
                if mse < best_mse:
                    best_mse = mse
                    best_lam = float(lam)
            self.lambda_shrink_ = best_lam
        else:
            self.lambda_shrink_ = 0.5

        self.phi_eff_ = 1.0 - self.lambda_shrink_ * (1.0 - phi_fit)

        # Fit rank & anchor_temp_ on cal W_46 variance/ES match.
        best_r = 0
        best_B = None
        best_d = innov_std.copy()
        best_temp = 0.5
        if cal_origins.size > 0:
            tgt_flat = tgt.reshape(-1, C)
            cal_std = np.maximum(np.std(tgt_flat, axis=0), 1e-4)
            best_score = float("inf")
            for r in self.rank_grid:
                r_eff = min(int(r), C - 1) if C > 1 else 0
                if r_eff > 0:
                    lr_evals = np.maximum(evals[:r_eff] - np.median(evals[r_eff:]), 0.0)
                    B0 = evecs[:, :r_eff] * np.sqrt(lr_evals)[None, :]
                    d0 = np.sqrt(np.maximum(diag_full - np.sum(B0 * B0, axis=1), 1e-8))
                else:
                    B0 = None
                    d0 = innov_std.copy()
                for temp in self.temp_grid:
                    self.anchor_temp_ = float(temp)
                    self.rank_perp_ = r_eff
                    self.B_perp_ = None if B0 is None else B0 * np.sqrt(float(temp))
                    self.d_perp_ = d0 * np.sqrt(float(temp))
                    rng = np.random.default_rng(seed)
                    # Roll batched over cal_origins for speed: (8, N_u, n_roll*H, C) -> take offsets.
                    o_u_rep = np.repeat(o_u[None, :, :], 8, axis=0).reshape(8 * o_u.shape[0], C)
                    seq = self.rollout_batch(
                        o_u_rep, n_roll * H, rng=rng, stochastic=(temp > 0.0), low_rank=(r_eff > 0)
                    ).reshape(8, o_u.shape[0], n_roll * H, C)[:, :, offsets - 1, :]
                    samples = seq.reshape(8, -1, C)
                    es = _norm_es(samples, tgt_flat)
                    sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
                    score = es + 0.10 * abs(float(np.log(np.clip(sr, 0.05, 20.0))))
                    if score < best_score:
                        best_score = score
                        best_r = r_eff
                        best_B = self.B_perp_
                        best_d = self.d_perp_
                        best_temp = float(temp)
        self.rank_perp_ = best_r
        self.B_perp_ = best_B
        self.d_perp_ = best_d
        self.anchor_temp_ = best_temp
        return self

    def rollout_batch(
        self,
        o0: np.ndarray,
        n_frames: int,
        rng: Optional[np.random.Generator] = None,
        stochastic: bool = True,
        low_rank: bool = False,
        lam_override: Optional[float] = None,
    ) -> np.ndarray:
        """Vectorized frame-level autonomous rollout of orthogonal anchor -> (M, n_frames, C)."""
        if self.anchor.mu_ is None or self.anchor.phi_ is None or self.anchor.innov_std_ is None:
            raise RuntimeError("AdaptiveOrthogonalAnchor must be fitted before rollout")
        if stochastic and rng is None:
            rng = np.random.default_rng(0)

        state = np.asarray(o0, dtype=np.float64).copy()
        if state.ndim == 1:
            state = state[None, :]
        M, C = state.shape
        mu = np.asarray(self.anchor.mu_, dtype=np.float64)[None, :]
        phi_fit = np.asarray(self.anchor.phi_, dtype=np.float64)
        lam = self.lambda_shrink_ if lam_override is None else float(lam_override)
        phi = 1.0 - lam * (1.0 - phi_fit)
        if stochastic:
            phi = np.minimum(phi, self.stochastic_phi_cap)
        phi_b = phi[None, :]

        d_std = self.d_perp_ if self.d_perp_ is not None else np.asarray(self.anchor.innov_std_, dtype=np.float64) * np.sqrt(max(self.anchor_temp_, 0.0))
        B = self.B_perp_ if (low_rank and self.B_perp_ is not None) else None
        out = np.empty((M, int(n_frames), C), dtype=np.float64)

        for t in range(int(n_frames)):
            state = mu + phi_b * (state - mu)
            if stochastic and self.anchor_temp_ > 0.0:
                noise = rng.standard_normal((M, C)) * d_std[None, :]
                if B is not None:
                    noise = noise + rng.standard_normal((M, B.shape[1])) @ B.T
                state = state + noise
            out[:, t, :] = state
        return out


class AutonomousRealizationGenerator:
    """Unified Simulate-mode generative realization over L1/L2/L3 explicit state."""

    def __init__(
        self,
        noise_temp_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
        lam_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ):
        self.noise_temp_grid = tuple(float(v) for v in noise_temp_grid)
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.chart: Optional[CausalPCAChart] = None
        self.macro: Optional[StochasticSlowFastMacro] = None
        self.adaptive_anchor: Optional[AdaptiveOrthogonalAnchor] = None
        self.decoder: Optional[OrthogonalStatefulDecoder] = None
        self.dt_: float = 0.5
        self.step_frames_: int = 10

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_cal: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        dt: float,
        step_frames: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "AutonomousRealizationGenerator":
        self.chart = chart
        self.dt_ = float(dt)
        self.step_frames_ = int(step_frames)

        x_full = np.concatenate([x_fit, x_cal], axis=0)
        s_full = np.concatenate([s_fit, s_cal], axis=0)
        o_full = np.concatenate([o_fit, o_cal], axis=0)
        fit_end = x_fit.shape[0]
        cal_end = x_full.shape[0]

        self.macro = StochasticSlowFastMacro(
            step_frames=step_frames, noise_temp_grid=self.noise_temp_grid
        ).fit(x_full, s_full, o_full, fit_end=fit_end, cal_end=cal_end, eval_steps=eval_steps, seed=seed)

        self.adaptive_anchor = AdaptiveOrthogonalAnchor(lam_grid=self.lam_grid).fit(
            chart, y_std_fit, y_std_cal, dt=dt, step_frames=step_frames, eval_steps=eval_steps, seed=seed
        )

        self.decoder = OrthogonalStatefulDecoder()
        self.decoder.fit(
            chart,
            y_std_fit, x_fit, s_fit, o_fit,
            y_std_cal, x_cal, s_cal, o_cal,
            dt=dt,
        )
        return self

    def initial_state_at(
        self,
        u: int,
        y_std_prefix: np.ndarray,
        x_prefix: np.ndarray,
        s_prefix: np.ndarray,
        o_prefix: np.ndarray,
    ) -> AutonomousState:
        """Build causal Markov state at origin u using strictly frames <= u."""
        if self.chart is None or self.decoder is None or self.adaptive_anchor is None:
            raise RuntimeError("AutonomousRealizationGenerator must be fitted before initial_state_at")
        H = self.step_frames_
        if u < H:
            raise ValueError(f"origin u={u} must be >= step_frames={H}")

        z_prefix = orthogonal_residual_std(self.chart, y_std_prefix[: u + 1])
        o_perp_pred, _ = self.adaptive_anchor.anchor.predict_sequence(z_prefix)
        o_perp_u = self.adaptive_anchor.anchor.step(o_perp_pred[u], z_prefix[u])
        r_seq, _ = self.decoder.stateful.predict_mean_sequence(
            x_prefix[: u + 1], s_prefix[: u + 1], o_prefix[: u + 1], dt=self.dt_
        )
        r_u = r_seq[u]
        e_u = y_std_prefix[u] - (r_u + o_perp_u)
        return AutonomousState(
            x=x_prefix[u].copy(),
            x_prev=x_prefix[u - H].copy(),
            s=s_prefix[u].copy(),
            s_prev=s_prefix[u - H].copy(),
            o=o_prefix[u].copy(),
            o_perp=o_perp_u.copy(),
            r=r_u.copy(),
            e=e_u.copy(),
        )

    def rollout_simulate(
        self,
        init_state: AutonomousState,
        n_macro_steps: int,
        num_samples: int = 16,
        rng: Optional[np.random.Generator] = None,
        stochastic: bool = True,
        substep_bridge: bool = True,
        low_rank_anchor: bool = False,
        lam_override: Optional[float] = None,
        include_obs_noise: bool = True,
    ) -> Tuple[np.ndarray, AutonomousState]:
        """Pure Simulate-mode autonomous realization over n_macro_steps*H frames."""
        if self.macro is None or self.adaptive_anchor is None or self.decoder is None:
            raise RuntimeError("AutonomousRealizationGenerator must be fitted before rollout_simulate")
        if rng is None:
            rng = np.random.default_rng(0)

        st = init_state.as_batch(num_samples)
        H = self.step_frames_
        T_out = int(n_macro_steps) * H
        M, C = st.r.shape

        x_macro, s_sub, o_sub, end_macro = self.macro.rollout_macro_substepped(
            st.x, st.x_prev, st.s, st.s_prev, st.o,
            n_steps=int(n_macro_steps),
            num_samples=M,
            rng=rng,
            stochastic=stochastic,
            substep_bridge=substep_bridge,
        )
        x_m_hist, s_m_hist, o_m_hist, _, _ = end_macro

        o_perp_sub = self.adaptive_anchor.rollout_batch(
            st.o_perp,
            n_frames=T_out,
            rng=rng,
            stochastic=stochastic,
            low_rank=low_rank_anchor,
            lam_override=lam_override,
        )

        # Advance explicit reporter r_t at frame resolution dt across all M draws.
        sf = self.decoder.stateful
        W = sf.W_
        tau_ch = sf.tau_per_channel_
        decay = np.where(tau_ch > 0.0, np.exp(-self.dt_ / np.maximum(tau_ch, 1e-6)), 0.0)
        one_minus = 1.0 - decay
        s_prev_seq = np.concatenate([st.s[:, None, :], s_sub[:, :-1, :]], axis=1)
        ones = np.ones((M, T_out, 1), dtype=np.float64)
        F_seq = np.concatenate([s_sub, s_prev_seq, o_sub, ones], axis=2)  # (M, T_out, 3d+1)
        drives = np.einsum("mtp,pc->mtc", F_seq, W)

        r_sub = np.empty((M, T_out, C), dtype=np.float64)
        r_curr = st.r.copy()
        for t in range(T_out):
            r_curr = decay[None, :] * r_curr + one_minus[None, :] * drives[:, t, :]
            r_sub[:, t, :] = r_curr

        # Advance colored AR(1) + low-rank observation noise explicitly from st.e.
        e_sub = np.zeros((M, T_out, C), dtype=np.float64)
        e_curr = st.e.copy()
        if stochastic and include_obs_noise and self.decoder.diag_std_ is not None:
            d_std = np.maximum(self.decoder.diag_std_, 1e-6)
            B_lr = self.decoder.low_rank_factor_
            phi_obs = self.decoder.ar1_phi_
            u_seq = rng.standard_normal((M, T_out, C)) * d_std[None, None, :]
            if B_lr is not None and B_lr.size > 0 and B_lr.shape[1] > 0:
                u_seq = u_seq + np.einsum("mtr,cr->mtc", rng.standard_normal((M, T_out, B_lr.shape[1])), B_lr)
            if phi_obs is not None:
                phi_c = np.clip(np.asarray(phi_obs, dtype=np.float64), 0.0, 0.99)[None, :]
                for t in range(T_out):
                    e_curr = phi_c * e_curr + u_seq[:, t, :]
                    e_sub[:, t, :] = e_curr
            else:
                e_sub = u_seq
                e_curr = u_seq[:, -1, :]

        y_samples = r_sub + o_perp_sub + e_sub

        x_end = x_m_hist[:, -1, :]
        x_end_prev = x_m_hist[:, -2, :] if n_macro_steps >= 2 else st.x
        s_end = s_m_hist[:, -1, :]
        s_end_prev = s_m_hist[:, -2, :] if n_macro_steps >= 2 else st.s
        o_end = o_m_hist[:, -1, :]
        end_state = AutonomousState(
            x=x_end.copy(),
            x_prev=x_end_prev.copy(),
            s=s_end.copy(),
            s_prev=s_end_prev.copy(),
            o=o_end.copy(),
            o_perp=o_perp_sub[:, -1, :].copy(),
            r=r_curr.copy(),
            e=e_curr.copy(),
        )
        return y_samples, end_state
