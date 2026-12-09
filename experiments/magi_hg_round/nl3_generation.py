"""NL3 generation, assimilation and black-window evaluation machinery.

Conditional generation: posterior-predictive latent rollouts decoded through
the frozen NL1 readout with the shared diagonal observation noise, scored with
the PG2-lineage metrics of nl1_generation bitwise.  Free generation: stationary
rollouts against the seven non-overlapping 360-frame truth blocks.  Partial
assimilation: exact linear-Gaussian measurement updates with even probe
channels revealed through the frozen readout.  Black window: open-loop coasting
and post-resumption recovery.  Everything causal, per-origin loops, seeded by
the protocol seed rule.
"""
from __future__ import annotations

import numpy as np

from .nl0_residual_diagnostics import DiagnosticError
from .nl2_statespace import _sym
from . import nl3_statespace as n3
from .nl1_chart import decode_rollout
from .nl1_generation import ensemble, score, reference_of, window_summary
from .nl3_analysis import ARMS, STATE_SPACE, predictive_model


def rollout_rng(base_seed: int, fish_index: int, arm_index: int, kind: int, origin: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([base_seed, fish_index, arm_index, kind, origin]))


def generation_origins(proto: dict) -> np.ndarray:
    """NL1 rule bitwise: stride-55 non-overlapping grid, 16 evenly spaced selections."""
    info = proto['information']
    first = info['first_eligible_generation_origin']
    stop = info['score_frames'][1]
    frames = proto['evaluation']['conditional_generation']['frames']
    count = 16  # protocol text: 16 evenly spaced integer-floor selections
    grid = np.arange(first, stop - frames, frames)
    if len(grid) < count:
        raise DiagnosticError('Insufficient nonoverlapping generation origins')
    return grid[np.linspace(0, len(grid) - 1, count, dtype=int)]


def evenly_spaced_origins(lo: int, hi: int, count: int) -> np.ndarray:
    """count evenly spaced integer origins in [lo, hi] inclusive."""
    return np.unique(np.linspace(lo, hi, count, dtype=int))


# ---------------------------------------------------------------------------
# Conditional generation


def conditional_latent_paths(fit, arm: str, filts: dict, latent_score: np.ndarray, origin_rel: int,
                             frames: int, draws: int, floor: float, rng: np.random.Generator) -> np.ndarray:
    """Latent x-space rollout paths (draws, frames, d); frame 0 is origin+1."""
    if arm == 'm0':
        return n3.conditional_rollout_m0(latent_score[origin_rel], fit.m0, frames, draws, rng)
    if arm == 'm0h':
        return n3.conditional_rollout_m0h(latent_score[origin_rel], latent_score[origin_rel - 1], fit.m0h,
                                          frames, draws, rng)
    if arm == 'sp':
        return n3.conditional_rollout_sp(latent_score[origin_rel], fit.sp, frames, draws, rng)
    filt = filts[arm]
    model = predictive_model(fit, arm, floor)
    return n3.conditional_rollout_state_space(filt.filt_mean[origin_rel], filt.filt_cov[origin_rel],
                                              model, frames, draws, rng)


def freeze_conditional(fit, chart, filts: dict, latent_score: np.ndarray, gen_origins_abs: np.ndarray,
                       proto: dict, fish_index: int) -> dict:
    """Freeze all conditional generation ensembles before probe release.

    Returns per-arm list of {'origin', 'paths'} with decoded probe paths.
    Decode noise consumes the same per-origin stream after the rollout noise.
    """
    info = proto['information']
    score_start = info['score_frames'][0]
    cfg = proto['evaluation']['conditional_generation']
    frames, draws = cfg['frames'], cfg['draws']
    base = proto['base_seed']
    floor = proto['estimation']['em']['eigenvalue_floor']
    out = {}
    for arm in ARMS:
        rows = []
        for origin_abs in gen_origins_abs:
            o_rel = int(origin_abs) - score_start
            rng = rollout_rng(base, fish_index, ARMS.index(arm), 0, int(origin_abs))
            latent_paths = conditional_latent_paths(fit, arm, filts, latent_score, o_rel, frames, draws,
                                                    floor, rng)
            decoded = decode_rollout(chart, latent_paths, rng)
            if not np.isfinite(decoded).all():
                raise DiagnosticError(f'{arm}: nonfinite conditional rollout at origin {origin_abs}')
            rows.append({'origin': int(origin_abs), 'paths': decoded})
        out[arm] = rows
    return out


def freeze_stationary(fit, chart, proto: dict, fish_index: int) -> dict:
    """Freeze stationary free-generation ensembles before probe release."""
    cfg = proto['evaluation']['free_generation']
    frames, burn, draws = cfg['frames'], cfg['burnin_frames'], cfg['draws']
    base = proto['base_seed']
    floor = proto['estimation']['em']['eigenvalue_floor']
    out = {}
    for arm in ARMS:
        rng = rollout_rng(base, fish_index, ARMS.index(arm), 1, 0)
        try:
            latent_paths = np.empty((draws, frames, latent_dim(chart)))
            for k in range(draws):
                if arm == 'm0':
                    latent_paths[k] = n3.stationary_rollout_m0(fit.m0, frames, burn, rng)
                elif arm == 'm0h':
                    latent_paths[k] = n3.stationary_rollout_m0h(fit.m0h, frames, burn, rng)
                elif arm == 'sp':
                    latent_paths[k] = n3.stationary_rollout_sp(fit.sp, frames, burn, rng)
                else:
                    model = predictive_model(fit, arm, floor)
                    latent_paths[k] = n3.stationary_rollout_state_space(model, frames, burn, rng)
            decoded = decode_rollout(chart, latent_paths, rng)
            valid = bool(np.isfinite(decoded).all())
            out[arm] = {'valid': valid, 'paths': decoded if valid else None}
        except (DiagnosticError, np.linalg.LinAlgError) as exc:
            out[arm] = {'valid': False, 'paths': None, 'failure': str(exc)}
    return out


def latent_dim(chart) -> int:
    return len(chart.latent_sd)


def score_conditional(frozen: dict, probe_score_std: np.ndarray, proto: dict) -> dict:
    """Score frozen conditional ensembles against the probe truth after release."""
    score_start = proto['information']['score_frames'][0]
    frames = proto['evaluation']['conditional_generation']['frames']
    out = {}
    for arm, rows in frozen.items():
        windows = []
        for entry in rows:
            ro = entry['origin'] - score_start
            window = probe_score_std[ro + 1: ro + 1 + frames]
            if len(window) != frames:
                raise DiagnosticError(f"generation window at origin {entry['origin']} escapes the score phase")
            ens = ensemble(entry['paths'])
            windows.append({'origin': entry['origin'], **score(ens, window, reference_of(window))})
        out[arm] = window_summary(windows)
    return out


def score_stationary(frozen: dict, probe_score_std: np.ndarray, proto: dict) -> dict:
    """Score frozen stationary ensembles against the seven 360-frame truth blocks."""
    frames = proto['evaluation']['free_generation']['frames']
    out = {}
    nblocks = len(probe_score_std) // frames
    for arm, entry in frozen.items():
        if not entry['valid'] or entry['paths'] is None:
            out[arm] = {'valid': False, 'mean': None, 'windows': []}
            continue
        ens = ensemble(entry['paths'])
        rows = []
        for blk in range(nblocks):
            window = probe_score_std[blk * frames:(blk + 1) * frames]
            rows.append({'block': blk, **score(ens, window, reference_of(window))})
        out[arm] = {'valid': True, **window_summary(rows)}
    return out


# ---------------------------------------------------------------------------
# Partial-observation assimilation


def probe_observation_operator(chart) -> tuple[np.ndarray, np.ndarray]:
    """Compose the frozen readout into y = beta + x @ M (standardized probe units)."""
    readout = chart.readout
    scale, center = readout.scale, readout.center
    M = readout.weight / scale[:, None]
    beta = readout.intercept - (center / scale) @ readout.weight
    return M.copy(order='C'), beta.copy(order='C')


def _kalman_update(mu: np.ndarray, P: np.ndarray, Ho: np.ndarray, z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact linear-Gaussian measurement update with observation matrix Ho."""
    S = _sym(Ho @ P @ Ho.T + R)
    eig, vec = np.linalg.eigh(S)
    if eig[0] <= 1e-13 or not np.isfinite(eig).all():
        raise DiagnosticError('Degenerate assimilation innovation covariance')
    Sinv = (vec / eig) @ vec.T
    K = P @ Ho.T @ Sinv
    resid = z - Ho @ mu
    mu_new = mu + K @ resid
    IKH = np.eye(len(mu)) - K @ Ho
    P_new = _sym(IKH @ P @ IKH.T + K @ R @ K.T)
    return mu_new, P_new


def assimilate_window(fit, arm: str, filts: dict, models: dict, latent_score: np.ndarray,
                      probe_std: np.ndarray, M: np.ndarray, beta: np.ndarray, obs_var: np.ndarray,
                      even: np.ndarray, t: int, W: int, floor: float) -> tuple[np.ndarray, float | None]:
    """Predictive mean of the full probe vector at frame t+W, plus the assimilation NIS.

    Returns (prediction, nis_probe): the predictive probe mean and, for
    state-space arms, the accumulated probe-update NIS over the window
    (None for exact-state arms).  All arms consume context frames [t, t+W);
    state-space arms additionally assimilate the even probe channels at those
    frames through the frozen readout composition.  Exact-state arms cannot
    exploit the probe channel (their state is the context projection) and
    propagate the transition one final step from the last in-window context frame.
    """
    Hp = M.T  # (probes, d): y - beta = M^T x + noise, x = H u for state-space arms
    if arm in STATE_SPACE:
        model = models[arm]
        F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
        filt = filts[arm]
        mu = np.array(filt.pred_mean[t], dtype=np.float64, order='C')
        P = np.array(filt.pred_cov[t], dtype=np.float64, order='C')
        Ho_c = H
        Ho_p = Hp[even] @ H
        R_p = np.diag(obs_var[even])
        nis_probe = 0.0
        for k in range(W):
            frame = t + k
            z_c = latent_score[frame]
            mu, P = _kalman_update(mu, P, Ho_c, z_c, RR)
            z_p = probe_std[frame, even] - beta[even]
            # assimilation NIS of the partial probe update, accumulated per window
            S_p = _sym(Ho_p @ P @ Ho_p.T + R_p)
            eig, vec = np.linalg.eigh(S_p)
            resid = z_p - Ho_p @ mu
            nis_probe += float(resid @ ((vec / eig) @ vec.T) @ resid)
            mu, P = _kalman_update(mu, P, Ho_p, z_p, R_p)
            mu = F @ mu + c
            P = _sym(F @ P @ F.T + QQ)
        x_mean = H @ mu
        return beta + x_mean @ M, nis_probe
    # exact-state arms: context through t+W-1 exactly known; propagate one step
    last = t + W - 1
    if arm == 'm0':
        A, b = fit.m0['A'], fit.m0['b']
        x_mean = A @ latent_score[last] + b
    elif arm == 'm0h':
        x_mean = fit.m0h['A1'] @ latent_score[last] + fit.m0h['A2'] @ latent_score[last - 1] + fit.m0h['b']
    else:
        mu0, phi = fit.sp['mu'], fit.sp['phi']
        x_mean = mu0 + phi * (latent_score[last] - mu0)
    return beta + x_mean @ M, None


# ---------------------------------------------------------------------------
# Black window


def black_window_state_space(filt, model, latent_score: np.ndarray, t0: int, L: int,
                             recovery_frames: int) -> dict:
    """Coast L frames open-loop from the posterior at t0, then resume assimilation.

    Returns coasting sync loss (RMSE of the x-space predictive mean at t0+L in
    chart units), the post-resume posterior-mean error series, and the recovery
    time with the frozen epsilon rule.
    """
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    d = RR.shape[0]
    # baseline filtering error over the 16 frames preceding the black window
    lo = max(0, t0 - 15)
    base_err = []
    for tau in range(lo, t0 + 1):
        diff = H @ filt.filt_mean[tau] - latent_score[tau]
        base_err.append(float(diff @ diff / d) ** 0.5)
    baseline = float(np.mean(base_err))
    # coast from filt posterior at t0
    mu = np.array(filt.filt_mean[t0], dtype=np.float64, order='C')
    P = np.array(filt.filt_cov[t0], dtype=np.float64, order='C')
    for _ in range(L):
        mu = F @ mu + c
        P = _sym(F @ P @ F.T + QQ)
    x_coast = H @ mu
    target = latent_score[t0 + L]
    diff = x_coast - target
    sync_loss = float((diff @ diff / d) ** 0.5)
    # resume assimilation at t0+L+1 for recovery_frames frames
    post_err = []
    for k in range(recovery_frames):
        frame = t0 + L + 1 + k
        if frame >= len(latent_score):
            break
        if k == 0:
            # the coasted prediction targets t0+L; advance one frame so the
            # first resumed update at t0+L+1 uses the correct prior
            mu = F @ mu + c
            P = _sym(F @ P @ F.T + QQ)
        z = latent_score[frame]
        mu, P = _kalman_update(mu, P, H, z, RR)
        diff = H @ mu - z
        post_err.append(float((diff @ diff / d) ** 0.5))
        mu = F @ mu + c
        P = _sym(F @ P @ F.T + QQ)
    recovery = len(post_err)
    threshold = 1.5 * baseline + 1e-12
    for k, e in enumerate(post_err):
        if e <= threshold:
            recovery = k + 1
            break
    return {'sync_loss': sync_loss, 'post_error': np.array(post_err), 'recovery_time': int(recovery),
            'baseline_error': baseline}


def black_window_exact_state(fit, arm: str, latent_score: np.ndarray, t0: int, L: int) -> dict:
    """Coasting sync loss of an exact-state arm; post-resume error is exactly zero."""
    d = latent_score.shape[1]
    if arm == 'm0':
        mu = np.array(latent_score[t0], dtype=np.float64, order='C')
        A, b = fit.m0['A'], fit.m0['b']
        for _ in range(L):
            mu = A @ mu + b
    elif arm == 'm0h':
        cur = np.array(latent_score[t0], dtype=np.float64, order='C')
        prev = np.array(latent_score[t0 - 1], dtype=np.float64, order='C')
        A1, A2, b = fit.m0h['A1'], fit.m0h['A2'], fit.m0h['b']
        for _ in range(L):
            nxt = A1 @ cur + A2 @ prev + b
            prev, cur = cur, nxt
        mu = cur
    else:
        mu = np.array(latent_score[t0], dtype=np.float64, order='C')
        for _ in range(L):
            mu = fit.sp['mu'] + fit.sp['phi'] * (mu - fit.sp['mu'])
    diff = mu - latent_score[t0 + L]
    sync_loss = float((diff @ diff / d) ** 0.5)
    return {'sync_loss': sync_loss, 'post_error': np.zeros(1), 'recovery_time': 1, 'baseline_error': 0.0}
