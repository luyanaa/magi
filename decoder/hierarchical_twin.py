"""MAGI-D D9-pre: Hierarchical Multi-Animal Probabilistic Belief State & Digital Twin Contract."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple
import numpy as np

from .autonomous_realization import StochasticSlowFastMacro
from .belief_state import BeliefState, MAGIDDigitalTwin, _sym_psd
from .chart import CausalPCAChart
from .integrated_magi_d import IntegratedMAGIDGenerator, IntegratedState
from .multi_animal import MultiAnimalChartAtlas, SharedMacroDynamicsPrior, _var2_normal_equations
from .population_covariance import CHI2_9_90, PopulationCovariancePrior, _sym_spd
from .support_selector import (
    DynamicsGateDecision,
    FastStability,
    compute_support_diagnostics,
    decide_dynamics_gate,
    guard_fast_var2,
    ridge_var2_dof,
)


def _encode_lam(lam: float) -> float | str:
    return "inf" if not np.isfinite(lam) else float(lam)


def _decode_lam(val: float | str) -> float:
    return float("inf") if isinstance(val, str) and val.lower() == "inf" else float(val)


def guard_integrated_fast_macro(
    generator: IntegratedMAGIDGenerator,
) -> tuple[IntegratedMAGIDGenerator, FastStability]:
    """Damp only the feedback on the physical fast subspace s=x-o."""
    macro: StochasticSlowFastMacro = generator.macro
    a1_raw, a2_raw, _ = macro.raw_params_
    a1_fast, a2_fast, _ = macro.fast_params_
    a = float(macro.alpha_blend_)
    guard = guard_fast_var2(
        (1.0 - a) * a1_raw + a * a1_fast,
        (1.0 - a) * a2_raw + a * a2_fast,
    )
    if not guard.accepted or guard.damping == 1.0:
        return generator, guard

    # Copy only what changes. Keep intercepts, slow anchors and innovations.
    guarded = copy.copy(generator)
    guarded.macro = copy.copy(macro)
    g = guard.damping
    for key in ("raw_params_", "fast_params_"):
        a1, a2, b = getattr(macro, key)
        setattr(guarded.macro, key, (g * a1, (g * g) * a2, b))
    return guarded, guard


@dataclass(frozen=True)
class W46CovarianceDecision:
    """An output covariance/interval policy, not a change to state dynamics."""

    reason: str
    n_cal: int
    gamma: float
    scale: float
    q90: float
    cal_nll_gain: float | None
    population_native: np.ndarray | None = None

    def transform(self, local_covs: np.ndarray) -> np.ndarray:
        if self.population_native is None:
            return self.scale * local_covs
        return self.scale * ((1.0 - self.gamma) * local_covs + self.gamma * self.population_native)


def fit_w46_covariance_gate(
    errors_cal: np.ndarray,
    covs_cal: np.ndarray,
    *,
    population: PopulationCovariancePrior | None,
    rotation: np.ndarray,
    n_fit_steps: int,
) -> W46CovarianceDecision:
    """Use residuals around the selected mean, including a persistence mean.

    Compatibility is improvement over the same scalar-calibrated local model.
    This empirical calibration reuses dependent origins; no coverage theorem is implied.
    """
    n = len(errors_cal)
    if n < 2 or not (np.isfinite(errors_cal).all() and np.isfinite(covs_cal).all()):
        return W46CovarianceDecision("low_or_invalid_cal_support", n, 0.0, 1.0, CHI2_9_90, None)
    calibrator = population if population is not None else PopulationCovariancePrior()
    cov_local = np.stack([_sym_spd(c, min_eig=calibrator.min_eig) for c in covs_cal])
    scale = calibrator.causal_scale_from_cal(errors_cal, cov_local)
    covariance = cov_local * scale
    gamma, gain, native = 0.0, None, None
    reason = "no_population_support"

    if population is not None and population.n_animals_ >= 2 and population.n_origins_total_ >= 2:
        proposed_gamma = population.default_gamma(n_fit_steps)
        proposed_native = population.transport_covariance(rotation)
        shrunk = (1.0 - proposed_gamma) * cov_local + proposed_gamma * proposed_native
        proposed_scale = population.causal_scale_from_cal(errors_cal, shrunk)
        proposed = shrunk * proposed_scale
        score = population.score_9d_predictions
        gain = score(errors_cal, covariance, CHI2_9_90)["nll_9d"] - score(
            errors_cal, proposed, CHI2_9_90
        )["nll_9d"]
        reason = "population_incompatible"
        if np.isfinite(gain) and gain > 0.0:
            scale, gamma, native = proposed_scale, proposed_gamma, proposed_native
            covariance, reason = proposed, "population_compatible"

    # Same local quantile/shrinkage convention as D9.2.
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), errors_cal[..., None])[..., 0]
    d2 = np.sum(whitened ** 2, axis=1)
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - calibrator.target_alpha))) / n)
    q90 = float(np.clip(
        (n * np.quantile(d2, level) + 4.0 * CHI2_9_90) / (n + 4.0),
        0.8 * CHI2_9_90, 60.0,
    ))
    if native is not None:
        q90 = population.hierarchical_conformal_threshold(q90, n, gamma=gamma)
    return W46CovarianceDecision(reason, n, gamma, scale, q90, gain, native)


def _slice_integrated_state(st: IntegratedState, idx: np.ndarray) -> IntegratedState:
    return IntegratedState(
        x=st.x[idx].copy(),
        x_prev=st.x_prev[idx].copy(),
        s=st.s[idx].copy(),
        s_prev=st.s_prev[idx].copy(),
        o=st.o[idx].copy(),
        o_perp=st.o_perp[idx].copy(),
        r=st.r[idx].copy(),
        e=st.e[idx].copy(),
        psi=st.psi[idx].copy(),
    )


def _assign_integrated_state(dst: IntegratedState, idx: np.ndarray, src: IntegratedState) -> None:
    dst.x[idx] = src.x
    dst.x_prev[idx] = src.x_prev
    dst.s[idx] = src.s
    dst.s_prev[idx] = src.s_prev
    dst.o[idx] = src.o
    dst.o_perp[idx] = src.o_perp
    dst.r[idx] = src.r
    dst.e[idx] = src.e
    dst.psi[idx] = src.psi


@dataclass
class PopulationPriorBundle:
    """Frozen cross-animal population prior (D7 atlas + dynamics + optional 9D cov/conformal)."""

    atlas: MultiAnimalChartAtlas
    dynamics_prior: SharedMacroDynamicsPrior
    cov_prior_9d: Optional[np.ndarray] = None
    conformal_q90_prior: float = 14.68365657
    lambda_grid: Tuple[float, ...] = (0.0, 4.0, 25.0, 100.0, float("inf"))


@dataclass
class HierarchicalBeliefState:
    """Joint posterior b_{i,t}(X, theta_i) over latent state X and hierarchical shrinkage lambda."""

    member_beliefs: Tuple[BeliefState, ...]
    lambda_grid: Tuple[float, ...]
    lambda_weights: np.ndarray  # (K,) probability simplex
    R_align: np.ndarray         # (d, d) O(d) alignment matrix to canonical atlas
    n_assimilated_blocks: int = 0

    def copy(self) -> "HierarchicalBeliefState":
        return HierarchicalBeliefState(
            member_beliefs=tuple(mb.copy() for mb in self.member_beliefs),
            lambda_grid=tuple(self.lambda_grid),
            lambda_weights=self.lambda_weights.copy(),
            R_align=self.R_align.copy(),
            n_assimilated_blocks=int(self.n_assimilated_blocks),
        )

    def validate(self, V: Optional[np.ndarray] = None) -> None:
        K = len(self.lambda_grid)
        if len(self.member_beliefs) != K or self.lambda_weights.shape != (K,):
            raise ValueError(f"Mismatched K={K} across member_beliefs/lambda_weights")
        if not np.isfinite(self.lambda_weights).all() or np.any(self.lambda_weights < 0.0):
            raise ValueError("HierarchicalBeliefState.lambda_weights must be finite and >= 0")
        w_sum = float(np.sum(self.lambda_weights))
        if not np.isclose(w_sum, 1.0, atol=1e-5):
            raise ValueError(f"HierarchicalBeliefState.lambda_weights must sum to 1.0, got {w_sum}")
        d = self.R_align.shape[0]
        if self.R_align.shape != (d, d) or not np.allclose(self.R_align @ self.R_align.T, np.eye(d), atol=1e-6):
            raise ValueError("HierarchicalBeliefState.R_align must be an orthogonal (d, d) matrix")
        for mb in self.member_beliefs:
            mb.validate(V=V)

    def prior_mass(self, min_lambda: float = 25.0) -> float:
        return float(sum(float(w) for w, lam in zip(self.lambda_weights, self.lambda_grid) if float(lam) >= float(min_lambda)))

    def expected_macro_mean(self) -> np.ndarray:
        return np.sum([float(w) * mb.macro_mean for w, mb in zip(self.lambda_weights, self.member_beliefs)], axis=0)

    def expected_macro_cov(self) -> np.ndarray:
        mu_bar = self.expected_macro_mean()
        cov = np.zeros_like(self.member_beliefs[0].macro_cov)
        for w, mb in zip(self.lambda_weights, self.member_beliefs):
            diff = mb.macro_mean - mu_bar
            cov += float(w) * (mb.macro_cov + np.outer(diff, diff))
        return _sym_psd(cov, min_eig=1e-10)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magi_d.hierarchical_belief_state.v1",
            "member_beliefs": [mb.to_dict() for mb in self.member_beliefs],
            "lambda_grid": [_encode_lam(l) for l in self.lambda_grid],
            "lambda_weights": self.lambda_weights.tolist(),
            "R_align": self.R_align.tolist(),
            "n_assimilated_blocks": int(self.n_assimilated_blocks),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HierarchicalBeliefState":
        if payload.get("schema") != "magi_d.hierarchical_belief_state.v1":
            raise ValueError(f"Unexpected HierarchicalBeliefState schema: {payload.get('schema')!r}")
        st = cls(
            member_beliefs=tuple(BeliefState.from_dict(d) for d in payload["member_beliefs"]),
            lambda_grid=tuple(_decode_lam(v) for v in payload["lambda_grid"]),
            lambda_weights=np.asarray(payload["lambda_weights"], dtype=np.float64),
            R_align=np.asarray(payload["R_align"], dtype=np.float64),
            n_assimilated_blocks=int(payload.get("n_assimilated_blocks", 0)),
        )
        st.validate()
        return st


class HierarchicalMultiAnimalTwin:
    """Unified D7 population-prior + D8 belief-state Hierarchical Digital Twin."""

    def __init__(
        self,
        population_prior: PopulationPriorBundle,
        chart: CausalPCAChart,
        labels: Sequence[str],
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
        align_mode: str = "label_procrustes",
        seed: int = 20261206,
        noise_temp_override: Optional[float] = None,
    ):
        self.population_prior = population_prior
        self.chart = chart
        self.dt = float(dt)
        self.H = int(step_frames)
        self.C = int(y_std_fit.shape[1])
        self.V = np.asarray(chart.components_, dtype=np.float64)
        self.d = int(self.V.shape[1])

        self.alignment_ = population_prior.atlas.align_animal(
            self.V, labels, mode=align_mode, x_fit=x_fit, seed=seed
        )
        self.R_align = np.asarray(self.alignment_["R"], dtype=np.float64)
        self.lambda_grid = tuple(float(l) for l in population_prior.lambda_grid)

        # Shared local residual/reporter/anchor backbone
        base_gen = IntegratedMAGIDGenerator(
            macro_cov_scale_grid=(1.0,),
        ).fit(
            chart, y_std_fit, x_fit, s_fit, o_fit,
            y_std_cal, x_cal, s_cal, o_cal,
            dt=self.dt, step_frames=self.H, seed=seed,
        )
        self.base_gen = base_gen

        self.member_gens: list[IntegratedMAGIDGenerator] = []
        self.member_twins: list[MAGIDDigitalTwin] = []
        for lam in self.lambda_grid:
            g_k = copy.deepcopy(base_gen)
            if not np.isfinite(lam):
                mac = population_prior.dynamics_prior.build_hierarchical_macro(
                    x_fit, s_fit, o_fit, x_cal, s_cal, o_cal,
                    self.R_align, step_frames=self.H, mode="zero_shot", seed=seed,
                )
            else:
                mac = population_prior.dynamics_prior.build_hierarchical_macro(
                    x_fit, s_fit, o_fit, x_cal, s_cal, o_cal,
                    self.R_align, step_frames=self.H, mode="hierarchical",
                    prior_weight_grid=(float(lam),), seed=seed,
                )
            if noise_temp_override is not None:
                mac.noise_temp_ = float(noise_temp_override)
            g_k.macro = mac
            g_k.base_macro_noise_temp_ = float(mac.noise_temp_)
            g_k.macro_cov_scale_ = 1.0
            self.member_gens.append(g_k)
            self.member_twins.append(MAGIDDigitalTwin(g_k))

    def with_fast_stability_guard(self) -> tuple["HierarchicalMultiAnimalTwin", tuple[FastStability, ...]]:
        """Build a guarded view without mutating the frozen D9.1 candidate."""
        guarded = copy.copy(self)
        guarded.member_gens = []
        guarded.member_twins = []
        reports = []
        for gen, twin in zip(self.member_gens, self.member_twins):
            safe_gen, report = guard_integrated_fast_macro(gen)
            guarded.member_gens.append(safe_gen)
            guarded.member_twins.append(twin if safe_gen is gen else MAGIDDigitalTwin(safe_gen))
            reports.append(report)
        return guarded, tuple(reports)

    def decide_w46_dynamics(
        self,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        lambda_weights: np.ndarray,
        stability: Sequence[FastStability],
        *,
        n_cal: int,
        cal_mse: float,
        persist_cal_mse: float,
    ) -> DynamicsGateDecision:
        """Evaluate actual local flexibility, not an unregularized 21-df proxy."""
        n_eff = compute_support_diagnostics(x_fit, len(x_fit), len(x_fit), self.H)["n_eff"]
        gram_x, _, _ = _var2_normal_equations(x_fit, self.H)
        gram_s, _, _ = _var2_normal_equations(s_fit, self.H)
        a = float(self.population_prior.dynamics_prior.alpha_blend_)
        d_eff = sum(
            float(w) * (
                (1.0 - a) * ridge_var2_dof(gram_x, self.d, lam)
                + a * ridge_var2_dof(gram_s, self.d, lam)
            )
            for w, lam in zip(lambda_weights, self.lambda_grid) if w > 0.0
        )
        return decide_dynamics_gate(
            n_eff=n_eff, d_eff=d_eff, n_cal=n_cal,
            stable=all(s.accepted for w, s in zip(lambda_weights, stability) if w > 0.0),
            cal_mse=cal_mse, persist_cal_mse=persist_cal_mse,
        )

    def initial_belief_at(
        self,
        u: int,
        y_std_prefix: np.ndarray,
        x_prefix: np.ndarray,
        s_prefix: np.ndarray,
        o_prefix: np.ndarray,
        u_prefix: Optional[np.ndarray] = None,
        prior_lambda_weights: Optional[Sequence[float]] = None,
        init_macro_var: float = 1e-6,
        init_channel_var: float = 1e-6,
    ) -> HierarchicalBeliefState:
        K = len(self.member_twins)
        mbs = tuple(
            tw.initial_belief_at(
                u, y_std_prefix, x_prefix, s_prefix, o_prefix,
                u_prefix=u_prefix, init_macro_var=init_macro_var, init_channel_var=init_channel_var,
            )
            for tw in self.member_twins
        )
        if prior_lambda_weights is None:
            lw = np.full(K, 1.0 / float(K), dtype=np.float64)
        else:
            lw = np.asarray(prior_lambda_weights, dtype=np.float64).copy()
            lw = np.maximum(lw, 0.0)
            lw /= float(np.sum(lw))
        hb = HierarchicalBeliefState(
            member_beliefs=mbs,
            lambda_grid=self.lambda_grid,
            lambda_weights=lw,
            R_align=self.R_align.copy(),
            n_assimilated_blocks=0,
        )
        hb.validate(V=self.V)
        return hb

    def predict_block(
        self,
        h_belief: HierarchicalBeliefState,
        u_block: Optional[np.ndarray] = None,
    ) -> Tuple[HierarchicalBeliefState, dict[str, np.ndarray]]:
        """Propagate mixture belief across K shrinkage levels using exact Law of Total Variance."""
        K = len(self.member_twins)
        next_mbs = []
        y_means, y_vars, r_means, op_means, e_means, xm_means = [], [], [], [], [], []
        for k in range(K):
            mb_next, mom_k = self.member_twins[k].predict_block(h_belief.member_beliefs[k], u_block=u_block)
            next_mbs.append(mb_next)
            y_means.append(mom_k["y_mean"])
            y_vars.append(mom_k["y_var_diag"])
            r_means.append(mom_k["r_sub_mean"])
            op_means.append(mom_k["o_perp_sub_mean"])
            e_means.append(mom_k["e_sub_mean"])
            xm_means.append(mom_k["x_end_mean"])

        w = h_belief.lambda_weights
        y_mean = np.sum([float(wk) * ym for wk, ym in zip(w, y_means)], axis=0)
        y_var_alea = np.sum([float(wk) * yv for wk, yv in zip(w, y_vars)], axis=0)
        y_var_epi = np.sum([float(wk) * ((ym - y_mean) ** 2) for wk, ym in zip(w, y_means)], axis=0)
        y_var_tot = np.maximum(y_var_alea + y_var_epi, 1e-10)

        nxt = HierarchicalBeliefState(
            member_beliefs=tuple(next_mbs),
            lambda_grid=h_belief.lambda_grid,
            lambda_weights=w.copy(),
            R_align=h_belief.R_align.copy(),
            n_assimilated_blocks=int(h_belief.n_assimilated_blocks),
        )
        return nxt, {
            "y_mean": y_mean,
            "y_var_diag": y_var_tot,
            "y_var_aleatoric": y_var_alea,
            "y_var_epistemic_lambda": y_var_epi,
            "r_sub_mean": np.sum([float(wk) * rm for wk, rm in zip(w, r_means)], axis=0),
            "o_perp_sub_mean": np.sum([float(wk) * om for wk, om in zip(w, op_means)], axis=0),
            "e_sub_mean": np.sum([float(wk) * em for wk, em in zip(w, e_means)], axis=0),
            "x_end_mean": np.sum([float(wk) * xm for wk, xm in zip(w, xm_means)], axis=0),
            "x_end_cov": nxt.expected_macro_cov()[0:self.d, 0:self.d],
        }

    def assimilate_block(
        self,
        h_belief: HierarchicalBeliefState,
        y_obs_block: Optional[np.ndarray] = None,
        u_block: Optional[np.ndarray] = None,
        obs_channel_mask: Optional[np.ndarray] = None,
        log_lik_temp: float = 1.0,
    ) -> Tuple[HierarchicalBeliefState, dict[str, Any]]:
        """Update member Gaussian beliefs and Bayesian shrinkage posterior p(lambda | F_{k+1})."""
        K = len(self.member_twins)
        posts = []
        infos = []
        for k in range(K):
            pb_k, info_k = self.member_twins[k].assimilate_block(
                h_belief.member_beliefs[k],
                y_obs_block=y_obs_block,
                u_block=u_block,
                obs_channel_mask=obs_channel_mask,
            )
            posts.append(pb_k)
            infos.append(info_k)

        if y_obs_block is None or not any(bool(inf.get("assimilated", False)) for inf in infos):
            nxt = HierarchicalBeliefState(
                member_beliefs=tuple(posts),
                lambda_grid=h_belief.lambda_grid,
                lambda_weights=h_belief.lambda_weights.copy(),
                R_align=h_belief.R_align.copy(),
                n_assimilated_blocks=int(h_belief.n_assimilated_blocks),
            )
            return nxt, {
                "assimilated": False,
                "nis_macro": None,
                "nis_channel": None,
                "log_lik": 0.0,
                "lambda_weights": nxt.lambda_weights.copy(),
            }

        ll = np.asarray([float(inf.get("log_lik", 0.0)) for inf in infos], dtype=np.float64) / max(float(log_lik_temp), 1e-3)
        log_w = np.log(np.maximum(h_belief.lambda_weights, 1e-12)) + ll
        log_w -= float(np.max(log_w))
        w_post = np.exp(log_w)
        w_post = np.maximum(w_post, 1e-9)
        w_post /= float(np.sum(w_post))

        # Weighted NIS diagnostics
        nis_m_vals = [(float(wk), inf["nis_macro"]) for wk, inf in zip(w_post, infos) if inf.get("nis_macro") is not None]
        nis_c_vals = [(float(wk), inf["nis_channel"]) for wk, inf in zip(w_post, infos) if inf.get("nis_channel") is not None]
        nis_m = float(sum(wk * v for wk, v in nis_m_vals) / max(sum(wk for wk, _ in nis_m_vals), 1e-12)) if nis_m_vals else None
        nis_c = float(sum(wk * v for wk, v in nis_c_vals) / max(sum(wk for wk, _ in nis_c_vals), 1e-12)) if nis_c_vals else None
        mean_ll = float(np.sum(h_belief.lambda_weights * ll))

        nxt = HierarchicalBeliefState(
            member_beliefs=tuple(posts),
            lambda_grid=h_belief.lambda_grid,
            lambda_weights=w_post,
            R_align=h_belief.R_align.copy(),
            n_assimilated_blocks=int(h_belief.n_assimilated_blocks) + 1,
        )
        return nxt, {
            "assimilated": True,
            "nis_macro": nis_m,
            "nis_channel": nis_c,
            "log_lik": mean_ll,
            "lambda_weights": w_post.copy(),
            "prior_mass_25": nxt.prior_mass(25.0),
        }

    def simulate(
        self,
        h_belief: HierarchicalBeliefState,
        n_macro_steps: int,
        num_samples: int = 16,
        rng: Optional[np.random.Generator] = None,
        u_seq: Optional[np.ndarray] = None,
        stochastic: bool = True,
        substep_bridge: bool = True,
        init_states: Optional[IntegratedState] = None,
        lambda_indices: Optional[np.ndarray] = None,
        epistemic_ens_indices: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Trajectory-frozen mixture simulation preserving semigroup exactness across segments."""
        if rng is None:
            rng = np.random.default_rng(0)
        M = int(num_samples)
        K = len(self.member_twins)
        n_steps = int(n_macro_steps)
        H, C = self.H, self.C

        if lambda_indices is None:
            lam_idx = rng.choice(K, size=M, replace=True, p=h_belief.lambda_weights)
        else:
            lam_idx = np.asarray(lambda_indices, dtype=np.int64).copy()
            if lam_idx.shape != (M,):
                raise ValueError(f"Expected lambda_indices shape {(M,)}, got {lam_idx.shape}")

        if init_states is None:
            # Draw initial particle (X_0^{(m)}, theta^{(m)}) conditioned on frozen lambda_idx[m]
            parts: list[Optional[IntegratedState]] = [None] * M
            ens_idx = np.empty(M, dtype=np.int64)
            for k in range(K):
                idx_k = np.flatnonzero(lam_idx == k)
                if idx_k.size == 0:
                    continue
                st_k, e_k = self.member_twins[k].sample_initial_states(
                    h_belief.member_beliefs[k], num_samples=int(idx_k.size), rng=rng
                )
                for pos, m_i in enumerate(idx_k.tolist()):
                    parts[m_i] = _slice_integrated_state(st_k, np.array([pos], dtype=np.int64))
                    ens_idx[m_i] = e_k[pos]
            curr = IntegratedState(
                x=np.concatenate([p.x for p in parts if p is not None], axis=0),
                x_prev=np.concatenate([p.x_prev for p in parts if p is not None], axis=0),
                s=np.concatenate([p.s for p in parts if p is not None], axis=0),
                s_prev=np.concatenate([p.s_prev for p in parts if p is not None], axis=0),
                o=np.concatenate([p.o for p in parts if p is not None], axis=0),
                o_perp=np.concatenate([p.o_perp for p in parts if p is not None], axis=0),
                r=np.concatenate([p.r for p in parts if p is not None], axis=0),
                e=np.concatenate([p.e for p in parts if p is not None], axis=0),
                psi=np.concatenate([p.psi for p in parts if p is not None], axis=0),
            )
            if epistemic_ens_indices is not None:
                ens_idx = np.asarray(epistemic_ens_indices, dtype=np.int64).copy()
        else:
            curr = init_states.as_batch(M)
            if epistemic_ens_indices is None:
                ens_idx = np.zeros(M, dtype=np.int64)
            else:
                ens_idx = np.asarray(epistemic_ens_indices, dtype=np.int64).copy()

        T_out = n_steps * H
        if u_seq is not None:
            u_arr = np.asarray(u_seq, dtype=np.float64)
            if u_arr.shape[0] < T_out:
                raise ValueError(f"u_seq length {u_arr.shape[0]} < {T_out}")
        else:
            u_arr = None

        y_out = np.empty((M, T_out, C), dtype=np.float64)
        for k_blk in range(n_steps):
            u_b = None if u_arr is None else u_arr[k_blk * H : (k_blk + 1) * H]
            sl = slice(k_blk * H, (k_blk + 1) * H)
            for k in range(K):
                idx_k = np.flatnonzero(lam_idx == k)
                if idx_k.size == 0:
                    continue
                st_k = _slice_integrated_state(curr, idx_k)
                res_k = self.member_twins[k]._step_single_block(
                    st_k,
                    rng=rng,
                    u_block=u_b,
                    stochastic=stochastic,
                    substep_bridge=substep_bridge,
                    epistemic_ens_indices=ens_idx[idx_k],
                )
                y_out[idx_k, sl, :] = res_k["y"]
                _assign_integrated_state(curr, idx_k, res_k["end_state"])

        return {
            "y": y_out,
            "end_state": curr,
            "lambda_indices": lam_idx,
            "epistemic_ens_indices": ens_idx,
        }

    @staticmethod
    def prefix_prior_weights(lambda_grid: Sequence[float], n_fit_steps: int) -> np.ndarray:
        """Empirical-Bayes prefix-length prior favoring stronger shrinkage on tiny fit prefixes."""
        nf = max(float(n_fit_steps), 1.0)
        strength = 0.40 * (20.0 / max(nf, 5.0))
        scores = np.empty(len(lambda_grid), dtype=np.float64)
        for i, lam in enumerate(lambda_grid):
            lp = float(lam)
            local_ratio = 0.0 if not np.isfinite(lp) else nf / (nf + max(lp, 1.0))
            scores[i] = -strength * local_ratio
        scores -= float(np.max(scores))
        w = np.exp(scores)
        return w / float(np.sum(w))

    def calibrate_lambda_posterior_on_cal(
        self,
        y_std_fc: np.ndarray,
        x_fc: np.ndarray,
        s_fc: np.ndarray,
        o_fc: np.ndarray,
        fit_end: int,
        cal_end: int,
        log_lik_temp: float = 2.5,
        prior_lambda_weights: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, dict[str, Any]]:
        """Causally assimilate blocks strictly inside [fit_end, cal_end) to infer p(lambda | D_cal)."""
        fe = int(fit_end)
        ce = int(cal_end)
        u_start = max(fe - 1, self.H)
        y_arr = np.asarray(y_std_fc[:ce], dtype=np.float64)
        x_arr = np.asarray(x_fc[:ce], dtype=np.float64)
        s_arr = np.asarray(s_fc[:ce], dtype=np.float64)
        o_arr = np.asarray(o_fc[:ce], dtype=np.float64)

        hb = self.initial_belief_at(
            u_start,
            y_arr[: u_start + 1],
            x_arr[: u_start + 1],
            s_arr[: u_start + 1],
            o_arr[: u_start + 1],
            prior_lambda_weights=prior_lambda_weights,
        )
        pos = u_start + 1
        while pos + self.H <= ce:
            hb, _ = self.assimilate_block(hb, y_obs_block=y_arr[pos : pos + self.H], log_lik_temp=log_lik_temp)
            pos += self.H

        return hb.lambda_weights.copy(), {
            "n_cal_blocks": int(hb.n_assimilated_blocks),
            "prior_mass_25": hb.prior_mass(25.0),
            "expected_log_lambda": float(
                np.sum([
                    float(wk) * np.log1p(min(float(lm), 500.0) if np.isfinite(lm) else 500.0)
                    for wk, lm in zip(hb.lambda_weights, self.lambda_grid)
                ])
            ),
        }
