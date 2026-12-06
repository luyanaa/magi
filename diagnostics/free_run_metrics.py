"""Free-run metric suite for generative models of neural dynamics.

Design source: the C. elegans corpus (master thesis Ch. 2-5, rSLDS seminar,
TDE-RICA bake-off).  Its central lesson is that no single metric decides a
generator: correlation-structure fidelity, temporal realism, and state
dynamics are separate axes, and models trade them off (TSMixer wins
correlation MSE 0.031 but loses temporal realism; the GMM family is the
reverse).  Generative-model checks must therefore be reported as a suite,
never as one number.

This module implements the corpus-validated, species-agnostic axes:

  * correlation-structure fidelity  -> corr_matrix_mse()
  * marginal scale fidelity         -> variance_ratio()
  * temporal correlation profile    -> autocorr_profile_mse()
  * discrete-state dynamics         -> state_path_stats() / chattering_index()

Deliberately NOT here: spectral/1-f slope targets (human-EEG-specific per
2026-09 decision; physics.statistics.compute_1f_exponent is the EEG-only
spot), and predictive R2 on time splits (the corpus shows time-split
prediction fails for principled drift reasons - it is not a generator
quality metric).

Offline bookkeeping only (numpy).  All functions accept (T, N) arrays
(time x components/neurons); the axis along the "signal" is always time.
"""

import numpy as np
from typing import Dict, List, Optional, Sequence


def _as_2d(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be (T, N); got shape {a.shape}")
    if a.shape[0] < 3:
        raise ValueError(f"{name} needs >= 3 time steps; got {a.shape[0]}")
    return a

def sde_transition_diagnostics(
    initial_state: np.ndarray,
    z_next_samples: np.ndarray,
    transition_mean_samples: np.ndarray,
    factor_samples: np.ndarray,
    diagonal_std_samples: np.ndarray,
    factor_basis: np.ndarray,
    dt=1.0,
) -> Dict[str, object]:
    """Summarize sampled transition-path and diffusion-parameter health.

    Sampled transition arrays are ``(S, B, K, D)`` except factors, which are
    ``(S, B, K, D, R)``. These diagnostics use model-generated states and
    conditional means: residual RMS/autocorrelation assess the sampler, not
    agreement with observed transitions or latent-state sufficiency.
    ``trace_Q`` is the rate-normalized ``P_D = E[trace Q(z)]``. The drift
    power ``P_f = E[||f(z)||^2]`` divides each conditional-mean increment by
    its actual substep duration before taking the squared latent norm.
    """
    initial = np.asarray(initial_state, dtype=float)
    z_next = np.asarray(z_next_samples, dtype=float)
    mean = np.asarray(transition_mean_samples, dtype=float)
    factor = np.asarray(factor_samples, dtype=float)
    diagonal_std = np.asarray(diagonal_std_samples, dtype=float)
    basis = np.asarray(factor_basis, dtype=float)
    if z_next.ndim != 4 or mean.shape != z_next.shape:
        raise ValueError("SDE state and mean samples must share shape (S,B,K,D)")
    if z_next.shape[0] < 1 or z_next.shape[2] < 1:
        raise ValueError("SDE diagnostics require samples and rollout steps")
    _, batch_size, steps, latent_dim = z_next.shape
    if initial.shape != (batch_size, latent_dim):
        raise ValueError("initial_state must have shape (B,D)")
    if diagonal_std.shape != z_next.shape:
        raise ValueError("diagonal_std_samples must match state samples")
    if (factor.ndim != 5 or factor.shape[:4] != z_next.shape
            or factor.shape[-1] < 1):
        raise ValueError("factor_samples must have shape (S,B,K,D,R)")
    rank = factor.shape[-1]
    if basis.shape != (latent_dim, rank):
        raise ValueError("factor_basis must have shape (D,R)")
    step_dt = np.asarray(dt, dtype=float)
    if step_dt.ndim == 0:
        step_dt = np.full(batch_size, float(step_dt))
    elif step_dt.shape == (batch_size, 1):
        step_dt = step_dt[:, 0]
    if (step_dt.shape != (batch_size,)
            or not np.isfinite(step_dt).all()
            or np.any(step_dt <= 0.0)):
        raise ValueError("dt must be positive and scalar or shaped (B,)")
    previous = np.empty_like(z_next)
    previous[:, :, 0, :] = initial[None, :, :]
    if steps > 1:
        previous[:, :, 1:, :] = z_next[:, :, :-1, :]
    drift_increment = mean - previous
    noise_increment = z_next - mean
    drift_rms = float(np.sqrt(np.mean(np.square(drift_increment))))
    noise_rms = float(np.sqrt(np.mean(np.square(noise_increment))))
    gram_error = basis.T @ basis - np.eye(rank)
    q_diagonal = np.square(factor).sum(axis=-1) + np.square(diagonal_std)
    drift_rate = drift_increment / step_dt[None, :, None, None]
    drift_power_pf = float(
        np.mean(np.square(drift_rate).sum(axis=-1)))
    trace_q = q_diagonal.sum(axis=-1)
    noise_scale = np.sqrt(
        q_diagonal * step_dt[None, :, None, None])
    standardized_noise = noise_increment / np.maximum(noise_scale, 1e-12)
    sampler_metrics = {
        "sampler_standardized_noise_rms": float(
            np.sqrt(np.mean(np.square(standardized_noise)))),
    }
    available_noise_lags = []
    for lag in (1, 2, 4, 8):
        if lag >= steps:
            continue
        available_noise_lags.append(lag)
        left = standardized_noise[:, :, :-lag].reshape(-1, latent_dim)
        right = standardized_noise[:, :, lag:].reshape(-1, latent_dim)
        left = left - left.mean(axis=0, keepdims=True)
        right = right - right.mean(axis=0, keepdims=True)
        denominator = left.std(axis=0) * right.std(axis=0)
        covariance = np.mean(left * right, axis=0)
        correlations = np.divide(
            covariance,
            denominator,
            out=np.zeros_like(covariance),
            where=denominator > 1e-12,
        )
        sampler_metrics[
            f"sampler_noise_lag_autocorr_rms_{lag}"] = float(
                np.sqrt(np.mean(np.square(correlations))))
    sampler_metrics["sampler_noise_autocorrelation_available_lags"] = (
        available_noise_lags)
    return {
        "sde_factor_basis_gram_drift": float(
            np.linalg.norm(gram_error, ord="fro") / np.sqrt(rank)),
        "sampler_drift_increment_rms": drift_rms,
        "sampler_noise_increment_rms": noise_rms,
        "sampler_noise_to_drift_rms_ratio": float(
            noise_rms / max(drift_rms, 1e-12)),
        "sde_drift_power_pf": drift_power_pf,
        "sde_trace_q": float(np.mean(trace_q)),
        "sde_diffusion_rms": float(
            np.sqrt(np.mean(trace_q / latent_dim))),
        **sampler_metrics,
    }


def spectral_kda_transition_diagnostics(
    initial_state: np.ndarray,
    z_next_samples: np.ndarray,
    transition_mean_samples: np.ndarray,
    spectral_state_samples: np.ndarray,
    spectral_mean_samples: np.ndarray,
    integrated_covariance_samples: np.ndarray,
    dt=1.0,
) -> Dict[str, object]:
    """Summarize sampled KDA transitions using their integrated covariance.

    State and mean arrays have shape ``(S,B,T,D)``; spectral arrays have
    shape ``(S,B,T,K)`` and covariances have shape ``(S,B,T,K,K)``.
    ``integrated_covariance_samples`` is the already-integrated ``Q_h`` from
    the KDA kernel. This function whitens innovations with ``Q_h`` directly;
    it must not multiply or divide that covariance by the step duration.
    """
    initial = np.asarray(initial_state, dtype=float)
    z_next = np.asarray(z_next_samples, dtype=float)
    mean = np.asarray(transition_mean_samples, dtype=float)
    spectral_state = np.asarray(spectral_state_samples, dtype=float)
    spectral_mean = np.asarray(spectral_mean_samples, dtype=float)
    covariance = np.asarray(integrated_covariance_samples, dtype=float)
    if z_next.ndim != 4 or mean.shape != z_next.shape:
        raise ValueError("state and mean samples must share shape (S,B,T,D)")
    sample_count, batch_size, steps, latent_dim = z_next.shape
    if sample_count < 1 or steps < 1:
        raise ValueError("KDA diagnostics require samples and rollout steps")
    if initial.shape != (batch_size, latent_dim):
        raise ValueError("initial_state must have shape (B,D)")
    if spectral_state.ndim != 4 or spectral_mean.shape != spectral_state.shape:
        raise ValueError(
            "spectral state and mean samples must share shape (S,B,T,K)")
    if spectral_state.shape[:3] != (sample_count, batch_size, steps):
        raise ValueError("spectral sample dimensions must match latent states")
    spectral_dim = spectral_state.shape[-1]
    if (spectral_dim < 1
            or covariance.shape != (
                sample_count, batch_size, steps, spectral_dim, spectral_dim)):
        raise ValueError(
            "integrated covariance samples must have shape (S,B,T,K,K)")
    step_dt = np.asarray(dt, dtype=float)
    if step_dt.ndim == 0:
        step_dt = np.full(batch_size, float(step_dt))
    elif step_dt.shape == (batch_size, 1):
        step_dt = step_dt[:, 0]
    if (step_dt.shape != (batch_size,)
            or not np.isfinite(step_dt).all()
            or np.any(step_dt <= 0.0)):
        raise ValueError("dt must be positive and scalar or shaped (B,)")
    if not all(np.isfinite(value).all() for value in (
            initial, z_next, mean, spectral_state, spectral_mean, covariance)):
        raise ValueError("KDA transition inputs must be finite")
    asymmetry = covariance - covariance.swapaxes(-1, -2)
    covariance_scale = np.maximum(
        np.linalg.norm(covariance, axis=(-2, -1)), 1e-12)
    if np.any(
            np.linalg.norm(asymmetry, axis=(-2, -1))
            > 1e-5 * covariance_scale):
        raise ValueError("integrated covariance samples must be symmetric")
    covariance = 0.5 * (covariance + covariance.swapaxes(-1, -2))
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalue_scale = np.maximum(
        np.max(np.abs(eigenvalues), axis=-1, keepdims=True), 1e-12)
    if np.any(eigenvalues < -1e-6 * eigenvalue_scale):
        raise ValueError("integrated covariance samples must be PSD")

    previous = np.empty_like(z_next)
    previous[:, :, 0, :] = initial[None, :, :]
    if steps > 1:
        previous[:, :, 1:, :] = z_next[:, :, :-1, :]
    drift_increment = mean - previous
    latent_innovation = z_next - mean
    spectral_innovation = spectral_state - spectral_mean
    covariance_flat = covariance.reshape(-1, spectral_dim, spectral_dim)
    try:
        covariance_root = np.linalg.cholesky(covariance_flat)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "integrated covariance must be positive definite to whiten "
            "sampled innovations") from exc
    innovation_flat = spectral_innovation.reshape(-1, spectral_dim, 1)
    whitened = np.linalg.solve(covariance_root, innovation_flat).reshape(
        sample_count, batch_size, steps, spectral_dim)
    integrated_trace = np.trace(covariance, axis1=-2, axis2=-1)
    drift_rate = drift_increment / step_dt[None, :, None, None]
    return {
        "spectral_kda_drift_power_per_unit_time": float(
            np.mean(np.square(drift_rate).sum(axis=-1))),
        "spectral_kda_sampler_drift_increment_rms": float(
            np.sqrt(np.mean(np.square(drift_increment)))),
        "spectral_kda_sampler_latent_innovation_rms": float(
            np.sqrt(np.mean(np.square(latent_innovation)))),
        "spectral_kda_sampler_spectral_innovation_rms": float(
            np.sqrt(np.mean(np.square(spectral_innovation)))),
        "spectral_kda_integrated_covariance_trace_mean": float(
            np.mean(integrated_trace)),
        "spectral_kda_integrated_covariance_rms": float(
            np.sqrt(np.mean(integrated_trace / spectral_dim))),
        "spectral_kda_whitened_innovation_rms": float(
            np.sqrt(np.mean(np.square(whitened)))),
    }


def encoded_transition_residual_diagnostics(
    observed_next_states: np.ndarray,
    predictive_endpoint_samples: np.ndarray,
    sigma_min: float = 1e-6,
) -> Dict[str, object]:
    """Compare observed encodings with sampled multi-substep endpoints.

    ``observed_next_states`` has shape ``(B,K,D)`` and endpoint draws have
    shape ``(S,B,K,D)``. Standardized residuals are reported only where the
    unbiased endpoint standard deviation exceeds ``sigma_min``. This is a
    descriptive encoded-space proxy, not a true innovation or evidence of
    latent-state Markov sufficiency.
    """
    observed = np.asarray(observed_next_states, dtype=float)
    endpoint_samples = np.asarray(predictive_endpoint_samples, dtype=float)
    if observed.ndim != 3:
        raise ValueError("observed states must have shape (B,K,D)")
    if endpoint_samples.ndim != 4 or endpoint_samples.shape[1:] != observed.shape:
        raise ValueError(
            "predictive endpoint samples must have shape (S,B,K,D)")
    if endpoint_samples.shape[0] < 2:
        raise ValueError(
            "at least two endpoint samples are required to estimate variance")
    if not np.isfinite(sigma_min) or sigma_min < 0:
        raise ValueError("sigma_min must be finite and non-negative")
    batch, steps, latent_dim = observed.shape
    if steps < 1:
        raise ValueError("encoded transition diagnostics need at least one step")
    if not np.isfinite(observed).all() or not np.isfinite(endpoint_samples).all():
        raise ValueError("encoded transition inputs must be finite")

    predictive_mean = endpoint_samples.mean(axis=0)
    predictive_variance = endpoint_samples.var(axis=0, ddof=1)
    predictive_std = np.sqrt(predictive_variance)
    trusted = predictive_std > float(sigma_min)
    residual = observed - predictive_mean
    standardized = np.zeros_like(residual)
    np.divide(
        residual,
        predictive_std,
        out=standardized,
        where=trusted,
    )
    trusted_count = int(np.count_nonzero(trusted))
    trusted_standardized_rms = (
        float(np.sqrt(np.mean(np.square(standardized[trusted]))))
        if trusted_count else None
    )

    metrics: Dict[str, object] = {
        "encoded_transition_residual_raw_rms": float(
            np.sqrt(np.mean(np.square(residual)))),
        "encoded_transition_residual_trusted_standardized_rms": (
            trusted_standardized_rms),
        "encoded_transition_residual_transition_count": int(batch * steps),
        "encoded_transition_residual_predictive_sample_count": int(
            endpoint_samples.shape[0]),
        "encoded_transition_residual_predictive_variance_mean": float(
            np.mean(predictive_variance)),
        "encoded_transition_residual_predictive_std_min": float(sigma_min),
        "encoded_transition_residual_predictive_std_median": float(
            np.median(predictive_std)),
        "encoded_transition_residual_predictive_std_p05": float(
            np.percentile(predictive_std, 5)),
        "encoded_transition_residual_predictive_std_p95": float(
            np.percentile(predictive_std, 95)),
        "encoded_transition_residual_valid_dimension_count": trusted_count,
        "encoded_transition_residual_valid_dimension_fraction": float(
            np.mean(trusted)),
    }
    available_lags = []
    for lag in (1, 2, 4, 8):
        if lag >= steps:
            continue
        available_lags.append(lag)
        pair_trusted = trusted[:, :-lag, :] & trusted[:, lag:, :]
        correlations = []
        for dimension in range(latent_dim):
            valid_pairs = pair_trusted[:, :, dimension]
            if np.count_nonzero(valid_pairs) < 2:
                continue
            left = standardized[:, :-lag, dimension][valid_pairs]
            right = standardized[:, lag:, dimension][valid_pairs]
            left = left - left.mean()
            right = right - right.mean()
            denominator = left.std() * right.std()
            if denominator > 1e-12:
                correlations.append(float(np.mean(left * right) / denominator))
        metrics[
            f"encoded_transition_residual_lag_autocorr_rms_{lag}"] = (
                float(np.sqrt(np.mean(np.square(correlations))))
                if correlations else None
            )
    metrics["encoded_transition_residual_available_lags"] = available_lags
    return metrics


def _corr_matrix(a: np.ndarray) -> np.ndarray:
    """Pairwise Pearson correlation with NaN (constant column) -> 0.0."""
    a = a - a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-12] = 1.0
    a = a / sd[None, :]
    c = a.T @ a / a.shape[0]
    if not np.isfinite(c).all():
        c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0)
    return c


def corr_matrix_mse(real: np.ndarray, generated: np.ndarray) -> float:
    """Mean squared error of the off-diagonal pairwise correlation matrices.

    Correlation structure is the corpus's headline free-run metric (thesis:
    TSMixer 0.031 vs gKDR-GMM 0.041 on this quantity).  The diagonal is
    excluded because it is identically 1 for both and would dilute the
    signal.
    """
    r = _as_2d(real, "real")
    g = _as_2d(generated, "generated")
    cr, cg = _corr_matrix(r), _corr_matrix(g)
    iu = np.triu_indices(cr.shape[0], k=1)
    return float(np.mean((cr[iu] - cg[iu]) ** 2))


def variance_ratio(real: np.ndarray, generated: np.ndarray) -> Dict[str, float]:
    """Per-component generated/real variance ratio (1.0 = right scale).

    Corpus anchor: real TDE-RICA occurrence components span 2.7-4.4x in std
    across components, so the mean alone hides scale mismatch; report the
    spread as well.
    """
    r = _as_2d(real, "real")
    g = _as_2d(generated, "generated")
    if r.shape[1] != g.shape[1]:
        raise ValueError(f"component mismatch: {r.shape[1]} vs {g.shape[1]}")
    vr = g.var(axis=0) / np.maximum(r.var(axis=0), 1e-12)
    return {
        "mean": float(np.mean(vr)),
        "median": float(np.median(vr)),
        "min": float(np.min(vr)),
        "max": float(np.max(vr)),
        "n_components": int(r.shape[1]),
        # log-space mean error: 0 = perfect, penalises over/under equally
        "log_rmse": float(np.sqrt(np.mean(np.log(vr) ** 2))),
    }


def autocorr_profile_mse(real: np.ndarray, generated: np.ndarray,
                         max_lag: Optional[int] = None) -> Dict[str, float]:
    """MSE between normalised autocorrelation profiles (per component,
    averaged).

    Catches 'wrong colour but right variance': e.g. white noise and an
    OU process can share variance yet have very different lag structure.
    max_lag defaults to min(T/3, 200).  Returned 'mse' is the mean over
    components and lags of (acf_real - acf_gen)^2.
    """
    r = _as_2d(real, "real")
    g = _as_2d(generated, "generated")
    if max_lag is None:
        max_lag = min(r.shape[0] // 3, 200)
    max_lag = max(1, int(max_lag))

    def _profile(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(axis=0)
        sd = a.std(axis=0)
        sd[sd < 1e-12] = 1.0
        a = a / sd[None, :]
        T = a.shape[0]
        out = np.empty((max_lag + 1, a.shape[1]))
        for lag in range(max_lag + 1):
            out[lag] = np.mean(a[: T - lag] * a[lag:], axis=0)
        return out

    pr, pg = _profile(r), _profile(g)
    return {
        "mse": float(np.mean((pr - pg) ** 2)),
        "max_lag": max_lag,
        "lag_of_first_zero_real": float(_first_zero(pr)),
        "lag_of_first_zero_gen": float(_first_zero(pg)),
    }


def _first_zero(profile: np.ndarray) -> float:
    """Return first zero crossing, or the last measured lag if absent."""
    mean_prof = profile.mean(axis=1)
    for lag in range(1, len(mean_prof)):
        if mean_prof[lag] <= 0.0:
            return float(lag)
    return float(len(mean_prof) - 1)


def state_path_stats(path: np.ndarray,
                     min_dwell: int = 2) -> Dict[str, float]:
    """Dwell/switch statistics of a discrete state path (frames).

    Corpus anchor: chattering (rapid unrealistic state switching) was a
    central rSLDS failure mode, cured with stickiness kappa=200; dwell
    statistics are therefore a first-class generator check.
    """
    s = np.asarray(path).ravel().astype(int)
    if s.size == 0:
        return {}
    # run lengths
    changes = np.flatnonzero(s[1:] != s[:-1]) + 1
    bounds = np.concatenate(([0], changes, [s.size]))
    runs = np.diff(bounds)
    dwells_by_state = {k: runs[s[bounds[:-1]] == k].tolist()
                       for k in np.unique(s)}
    mean_dwell = float(np.mean(runs))
    median_dwell = float(np.median(runs))
    n_runs = int(runs.size)
    switch_rate = float((n_runs - 1) / s.size)
    short = runs[runs <= min_dwell]
    return {
        "n_states": int(np.unique(s).size),
        "n_switches": int(n_runs - 1),
        "mean_dwell": mean_dwell,
        "median_dwell": median_dwell,
        "switch_rate": switch_rate,
        "chattering_fraction": float(short.size / n_runs) if n_runs else 0.0,
        "dwells_by_state": dwells_by_state,
    }


def chattering_index(path: np.ndarray, min_dwell: int = 2) -> float:
    """Fraction of state runs shorter than min_dwell (0 = no chatter)."""
    return float(state_path_stats(path, min_dwell=min_dwell)
                 .get("chattering_fraction", 0.0))


def run_free_run_suite(real: np.ndarray, generated: np.ndarray,
                       state_real: Optional[Sequence] = None,
                       state_gen: Optional[Sequence] = None,
                       max_lag: Optional[int] = None,
                       dt: float = 1.0) -> Dict[str, object]:
    """Full three-axis suite for one (real, generated) pair.

    If state paths are given, state dynamics are included.  dt (seconds per
    frame) converts dwell times to seconds so the same numbers are portable
    across species/sampling rates.
    """
    out: Dict[str, object] = {
        "corr_matrix_mse": corr_matrix_mse(real, generated),
        "variance_ratio": variance_ratio(real, generated),
        "autocorr": autocorr_profile_mse(real, generated, max_lag=max_lag),
    }
    if state_real is not None and state_gen is not None:
        sr = state_path_stats(state_real)
        sg = state_path_stats(state_gen)
        out["state_real"] = sr
        out["state_gen"] = sg
        out["dwell_mean_ratio"] = (sg.get("mean_dwell", float("nan"))
                                   / max(sr.get("mean_dwell", 1e-9), 1e-9))
        out["switch_rate_ratio"] = (sg.get("switch_rate", float("nan"))
                                    / max(sr.get("switch_rate", 1e-9), 1e-9))
        out["chatter_diff"] = (sg.get("chattering_fraction", 0.0)
                               - sr.get("chattering_fraction", 0.0))
        for key in ("mean_dwell", "median_dwell"):
            out[f"{key}_s_real"] = sr.get(key, float("nan")) * dt
            out[f"{key}_s_gen"] = sg.get(key, float("nan")) * dt
    return out


def intrinsic_rollout_stats(states: np.ndarray) -> Dict[str, float]:
    """Autonomy statistics for an unforced latent rollout.

    ``states`` is ``(B, K, D)``: a free run of the latent dynamics in which no
    observation is injected after the first step.  This is what "free-run
    stability" means for a dynamical system — how far the state travels per
    step, and whether the trajectory contracts toward a fixed point or expands
    without bound.

    Comparing a one-step decoder output against its target measures *prediction*
    quality, not autonomy, and should never be reported as a free run.

    Returns ``step_norm_mean`` (mean ``||z_{k+1} - z_k||``), ``step_norm_last``
    (the final step, where contraction shows up first) and ``tail_std_ratio``
    (per-component spread over the last third relative to the first third;
    ``1.0`` is stationary, ``< 1`` contracts, ``> 1`` expands).
    """
    s = np.asarray(states, dtype=float)
    if s.ndim != 3 or s.shape[1] < 3:
        raise ValueError("states must be (B, K, D) with K >= 3")

    steps = np.linalg.norm(np.diff(s, axis=1), axis=-1)  # (B, K-1)
    window = max(1, s.shape[1] // 3)
    head = float(s[:, :window, :].std(axis=1).mean())
    tail = float(s[:, -window:, :].std(axis=1).mean())
    return {
        "steps": int(s.shape[1]),
        "step_norm_mean": float(steps.mean()),
        "step_norm_last": float(steps[:, -1].mean()),
        "tail_std_ratio": tail / max(head, 1e-12),
    }

def pareto_dominates(candidate: Dict[str, float], incumbent: Dict[str, float],
                     directions: Dict[str, str]) -> bool:
    """Return whether candidate is no worse on every metric and better on one."""
    keys = tuple(directions)
    if any(key not in candidate or key not in incumbent
           or not np.isfinite(candidate[key]) or not np.isfinite(incumbent[key])
           for key in keys):
        return False
    no_worse = True
    strictly_better = False
    for key, direction in directions.items():
        c, i = float(candidate[key]), float(incumbent[key])
        if direction == "min":
            no_worse &= c <= i
            strictly_better |= c < i
        elif direction == "max":
            no_worse &= c >= i
            strictly_better |= c > i
        else:
            raise ValueError("directions must be 'min' or 'max'")
    return bool(no_worse and strictly_better)


def pareto_front(reports: Sequence[Dict[str, object]],
                 directions: Dict[str, str]) -> List[int]:
    """Return indices of non-dominated metric reports."""
    front = []
    for index, report in enumerate(reports):
        metrics = report.get("metrics", report)
        dominated = any(
            pareto_dominates(other.get("metrics", other), metrics, directions)
            for other in reports if other is not report)
        if not dominated:
            front.append(index)
    return front


def threshold_status(metrics: Dict[str, float], thresholds: Dict[str, Dict[str, float]]) -> Dict[str, bool]:
    """Evaluate explicit min/max thresholds without combining units."""
    status = {}
    for key, bounds in thresholds.items():
        value = metrics.get(key)
        ok = value is not None and np.isfinite(value)
        if "min" in bounds:
            ok = ok and value >= float(bounds["min"])
        if "max" in bounds:
            ok = ok and value <= float(bounds["max"])
        status[key] = bool(ok)
    return status

def free_run_metric_vector(report: Dict[str, object]) -> Dict[str, float]:
    """Extract comparable minimization metrics from evaluator JSON.

    The vector intentionally contains unit-preserving errors: raw standard
    deviation error is distance from one, and occurrence is the absolute gap
    between real and generated lag-1 occurrence. TDE-RICA distribution and
    transition metrics must come from the same fixed basis before comparison.
    """
    aggregate = report.get("aggregate", {})

    def finite_mean(value: object) -> Optional[float]:
        if isinstance(value, dict):
            return None
        try:
            values = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None
        finite = values[np.isfinite(values)]
        return float(np.mean(finite)) if finite.size else None

    def aggregate_mean(name: str) -> Optional[float]:
        value = aggregate.get(name) if isinstance(aggregate, dict) else None
        if isinstance(value, dict):
            value = value.get("mean")
        return finite_mean(value)

    def nested(*keys: str) -> Optional[float]:
        value: object = report
        for key in keys:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return finite_mean(value)

    raw_std = aggregate_mean("raw_std_ratio")
    if raw_std is None:
        raw_std = nested("raw_std_ratio")
    w1 = aggregate_mean("tderica_w1")
    if w1 is None:
        w1 = aggregate_mean("tderica_wasserstein_global")
    if w1 is None:
        w1 = nested("tderica", "distribution", "wasserstein_global")
    kl = aggregate_mean("tderica_kl_mean")
    if kl is None:
        kl = nested("tderica", "distribution", "kl_divergence")
    kernel = aggregate_mean("tderica_kernel_transition")
    if kernel is None:
        kernel = nested("tderica", "dynamics", "kernel_transition")
    real_occ = aggregate_mean("real_occurrence_lag1")
    gen_occ = aggregate_mean("generated_occurrence_lag1")
    if real_occ is None:
        real_occ = nested("real_occurrence_lag1")
    if gen_occ is None:
        gen_occ = nested("generated_occurrence_lag1")
    corr = aggregate_mean("native_corr_matrix_mse")
    acf = aggregate_mean("native_autocorr_mse")
    vector = {}
    if raw_std is not None:
        vector["raw_std_error"] = abs(raw_std - 1.0)
    if w1 is not None:
        vector["w1"] = w1
    if kl is not None:
        vector["kl_mean"] = kl
    if kernel is not None:
        vector["kernel_transition"] = kernel
    if real_occ is not None and gen_occ is not None:
        vector["occurrence_lag1_gap"] = abs(real_occ - gen_occ)
    if corr is not None:
        vector["native_corr_matrix_mse"] = corr
    if acf is not None:
        vector["native_autocorr_mse"] = acf
    return vector


def tderica_biological_report(
    real: np.ndarray,
    generated: np.ndarray,
    *,
    dt_s: float,
    max_lag: Optional[int] = None,
    include_d3: bool = True,
    d3_fast: bool = True,
    tderica_path: Optional[str] = None,
) -> Dict[str, object]:
    """Compare real and generated trajectories using the TDE-RICA toolbox.

    Inputs are ``(T, N)`` arrays. The report uses TDE-RICA's independent
    component-space similarity suite when the neighboring toolbox is
    available, while retaining this module's correlation, scale, and
    autocorrelation metrics as an always-on audit. No fitting or motif
    leakage is performed here: callers must provide a pre-fit projection or
    use the separate TDE-RICA fit workflow.

    ``dt_s`` is required because TDE-RICA's biological dwell and transition
    interpretation is clock-dependent. D3 metrics are optional because they
    are expensive and high-dimensional estimators need conservative use.
    """
    real_2d = _as_2d(real, "real")
    generated_2d = _as_2d(generated, "generated")
    if real_2d.shape != generated_2d.shape:
        raise ValueError(
            f"real and generated must share shape; got {real_2d.shape} and "
            f"{generated_2d.shape}")
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")

    report: Dict[str, object] = {
        "native": run_free_run_suite(
            real_2d, generated_2d, max_lag=max_lag, dt=float(dt_s)),
        "dt_s": float(dt_s),
        "tderica": None,
    }
    try:
        import sys
        if tderica_path:
            path = str(tderica_path)
            if path not in sys.path:
                sys.path.insert(0, path)
        from tderica import similarity_report
    except ImportError as exc:
        report["tderica_import_error"] = str(exc)
        return report

    previous_limit = sys.getrecursionlimit()
    required_limit = 4 * real_2d.shape[0] + 1000
    if required_limit > previous_limit:
        sys.setrecursionlimit(required_limit)
    try:
        report["tderica"] = similarity_report(
            real_2d, generated_2d, include_d3=include_d3, d3_fast=d3_fast)
    finally:
        if sys.getrecursionlimit() != previous_limit:
            sys.setrecursionlimit(previous_limit)
    return report
