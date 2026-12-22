"""Synthetic-only tests of the NL5-Fix kernel-instrument repair experiment.

The positive-control battery is the instrument validation: it measures out-of-time
detection power of the exact production pipeline (center grid, blocked-CV selection,
nested construction) on autocorrelated synthetic worlds with known injected nonlinear
margins, plus false-positive control at zero margin. Gate interpretation in the report
is contingent on these measured power statements.
"""
import numpy as np

from experiments.magi_hg_round import nl5_fix_kernel as fix
from experiments.magi_hg_round import nl5_kernel as kernel


def ar1(rng, n, d, rho):
    """Stationary AR(1) input process with the probe-like lag-1 autocorrelation."""
    x = np.empty((n, d))
    e = rng.standard_normal((n, d))
    x[0] = e[0]
    a = np.sqrt(1.0 - rho * rho)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + a * e[t]
    return x


def synthetic_world(dim, margin, rho, kind, seed, n=3716, n_eval=400, channels=32, gap=1260):
    """Linear channel mixture plus an injected variance-fraction nonlinear component.

    margin is the fraction of signal variance carried by the nonlinear component.
    Noise floor: 5 percent of the linear channel scale, matching the probe regime.
    The evaluation block is separated from the fit segment by gap frames, mirroring
    the real experiment's 1260-frame fit-to-score offset. Returns fit rows/targets
    and out-of-time evaluation rows/targets.
    """
    rng = np.random.default_rng(seed)
    x = ar1(rng, n + gap + n_eval, dim, rho)
    w = rng.standard_normal((dim, channels)) / np.sqrt(dim)
    lin = x @ w
    if kind == 'loworder':
        z = x[:, :4]
        feats = np.column_stack([z[:, 0] * z[:, 1], z[:, 2] ** 2 - 1.0, z[:, 0] * z[:, 3], z[:, 1] * z[:, 2]])
        nr = feats @ rng.standard_normal((4, channels)) / 2.0
    elif kind == 'diffuse':
        b = rng.standard_normal((dim, dim)) / np.sqrt(dim)
        nr = np.tanh(x @ b) @ rng.standard_normal((dim, channels)) / np.sqrt(dim)
    else:
        raise ValueError(kind)
    scale = lin.std(axis=0) / np.maximum(nr.std(axis=0), 1e-12)
    nonlin = nr * scale
    signal = lin * np.sqrt(1.0 - margin) + nonlin * np.sqrt(margin) if margin > 0 else lin.copy()
    y = signal + 0.05 * rng.standard_normal(signal.shape) * lin.std(axis=0)[None, :]
    ev = slice(n + gap, n + gap + n_eval)
    return x[:n], y[:n], x[ev], y[ev]


def nested_gain(fit_x, fit_y, ev_x, ev_y):
    """Out-of-time nested-oracle relative MSE gain in percent, exact production pipeline."""
    idx = fix.center_indices(len(fit_x))
    folds = fix.fold_blocks(len(idx))
    slope, shift, machine = fix.nested_oracle_fit(fit_x, fit_y, idx, fit_x[idx], fit_y[idx], folds, 1e-3)
    slope_a, shift_a = kernel.affine_oracle_fit(fit_x, fit_y, 1e-3)
    lin_err = float(np.square(ev_y - (ev_x @ slope_a + shift_a)).mean())
    nest_err = float(np.square(ev_y - (ev_x @ slope + shift + machine(ev_x))).mean())
    return 100.0 * (lin_err - nest_err) / lin_err, machine


def test_center_indices_near_uniform_and_deterministic():
    idx = fix.center_indices(3716)
    assert len(idx) == 1024 and idx[0] == 0 and idx[-1] == 3715
    gaps = np.diff(idx)
    assert gaps.min() >= 2 and gaps.max() <= 5
    assert np.array_equal(idx, fix.center_indices(3716))


def test_fold_blocks_contiguous_complete_remainder_to_earliest():
    folds = fix.fold_blocks(1024)
    sizes = [len(f) for f in folds]
    assert sizes == [205, 205, 205, 205, 204]
    joined = np.concatenate(folds)
    assert np.array_equal(joined, np.arange(1024))
    for f in folds:
        assert np.array_equal(f, np.arange(f[0], f[-1] + 1))


def test_tie_break_keeps_larger_mult_then_larger_lam():
    """Noiseless constant targets make every hyperparameter error exactly zero;
    the selection must then keep the first-iterated pair (largest mult, largest lam)."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1024, 6))
    y = np.zeros((1024, 4))
    machine = fix.ReducedKernelRidge(x, y, fix.fold_blocks(1024))
    assert machine.mult == max(fix.MULT_GRID) and machine.lam == max(fix.LAM_GRID)
    assert machine.cv_error == 0.0


def test_bandwidth_is_per_input_space():
    rng = np.random.default_rng(5)
    folds = fix.fold_blocks(1024)
    narrow = fix.ReducedKernelRidge(rng.standard_normal((1024, 8)), rng.standard_normal((1024, 3)), folds)
    wide = fix.ReducedKernelRidge(10.0 * rng.standard_normal((1024, 8)), rng.standard_normal((1024, 3)), folds)
    assert wide.sigma > 5.0 * narrow.sigma
    assert wide.gamma0 < narrow.gamma0 / 20.0


def test_out_of_fold_residual_sd_is_honest_not_in_sample():
    """A noiseless smooth target fit with the widest kernel and weakest penalty
    interpolates in-sample; the reported sd must reflect out-of-fold error instead."""
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.standard_normal((1024, 2)), axis=0) / 8.0
    y = np.column_stack([np.sin(x[:, 0]) + 0.3 * x[:, 1], np.cos(x[:, 1])])
    machine = fix.ReducedKernelRidge(x, y, fix.fold_blocks(1024))
    sd = machine.residual_sd(1e-9)
    in_sample = y - machine(x) - 0.0
    in_var = np.einsum('ij,ij->j', in_sample, in_sample) / len(in_sample)
    oof_var = np.einsum('ij,ij->j', machine.oof_resid, machine.oof_resid) / len(machine.oof_resid)
    assert np.allclose(sd ** 2, np.maximum(oof_var, 1e-9), rtol=1e-9, atol=0.0)
    assert np.all(oof_var >= in_var - 1e-12)


def test_nested_oracle_matches_independent_reimplementation_bitwise():
    rng = np.random.default_rng(11)
    x = np.cumsum(rng.standard_normal((1500, 5)), axis=0) / 4.0
    y = x[:, :1] ** 2 + rng.standard_normal((1500, 3)) * 0.1 + x[:, 1:4]
    idx = fix.center_indices(len(x))
    folds = fix.fold_blocks(len(idx))
    slope, shift, machine = fix.nested_oracle_fit(x, y, idx, x[idx], y[idx], folds, 1e-3)
    # independent reimplementation
    s_ref, sh_ref = kernel.affine_oracle_fit(x, y, 1e-3)
    assert np.array_equal(slope, s_ref) and np.array_equal(shift, sh_ref)
    resid = np.empty_like(y[idx])
    for f in folds:
        lo, hi = int(idx[f[0]]), int(idx[f[-1]])
        keep = np.ones(len(x), dtype=bool)
        keep[lo:hi + 1] = False
        s2, sh2 = kernel.affine_oracle_fit(x[keep], y[keep], 1e-3)
        resid[f] = y[idx][f] - (x[idx][f] @ s2 + sh2)
    ref_machine = fix.ReducedKernelRidge(x[idx], resid, folds)
    probe = rng.standard_normal((17, 5))
    assert np.array_equal(machine(probe), ref_machine(probe))


def _windowed_gates(fit_x, fit_y, ev_x, ev_y, n_windows=8, seed_key=0):
    """Gate-level emulation: per-window nested-over-affine gains with the production
    paired circular-block bootstrap decision machinery."""
    from experiments.magi_hg_round.nl2_analysis import circular_block_indices
    from experiments.magi_hg_round import nl4_obs_zebrafish_dev as obs
    idx = fix.center_indices(len(fit_x))
    folds = fix.fold_blocks(len(idx))
    slope, shift, machine = fix.nested_oracle_fit(fit_x, fit_y, idx, fit_x[idx], fit_y[idx], folds, 1e-3)
    slope_a, shift_a = kernel.affine_oracle_fit(fit_x, fit_y, 1e-3)
    n = len(ev_x)
    per = n // n_windows
    base_series, cand_series = [], []
    for w in range(n_windows):
        rows = slice(w * per, (w + 1) * per)
        base_series.append(float(np.square(ev_y[rows] - (ev_x[rows] @ slope_a + shift_a)).mean()))
        cand_series.append(float(np.square(ev_y[rows] - (ev_x[rows] @ slope + shift + machine(ev_x[rows]))).mean()))
    rng = np.random.default_rng(np.random.SeedSequence([1234567, seed_key]))
    bootstrap = np.array([circular_block_indices(n_windows, 2, rng) for _ in range(512)])
    paired = obs._paired(np.asarray(base_series), np.asarray(cand_series), bootstrap, relative=True)
    fires = (paired['gain'] >= 10.0 and paired['window_block_percentiles_95'][0] > 0)
    return {'gain': paired['gain'], 'q025': paired['window_block_percentiles_95'][0],
            'fires': bool(fires), 'mult': machine.mult, 'lam': machine.lam,
            'raw_gain': 100.0 * (float(np.mean(base_series)) - float(np.mean(cand_series))) / float(np.mean(base_series))}


def _battery():
    rows = []
    configs = [
        (8, 0.0, 'loworder'), (8, 0.1, 'loworder'), (8, 0.2, 'loworder'),
        (32, 0.0, 'loworder'), (32, 0.1, 'loworder'), (32, 0.2, 'loworder'),
        (32, 0.2, 'diffuse'), (512, 0.0, 'diffuse'), (512, 0.2, 'diffuse'),
    ]
    for dim, margin, kind in configs:
        for seed in (0, 1):
            fit_x, fit_y, ev_x, ev_y = synthetic_world(dim, margin, 0.995, kind, seed)
            gate = _windowed_gates(fit_x, fit_y, ev_x, ev_y, seed_key=dim * 100 + seed)
            rows.append({'dim': dim, 'margin': margin, 'kind': kind, 'seed': seed, **gate})
    return rows


def test_positive_control_battery_gate_level():
    rows = _battery()

    def entry(dim, margin, kind, seed):
        return [r for r in rows
                if (r['dim'], r['margin'], r['kind'], r['seed']) == (dim, margin, kind, seed)][0]

    # null worlds: the gate must never fire without injected nonlinearity
    for dim, kind in ((8, 'loworder'), (32, 'loworder'), (512, 'diffuse')):
        for seed in (0, 1):
            assert not entry(dim, 0.0, kind, seed)['fires'], (dim, kind, seed, rows)
    # detectable reference regime: low-order nonlinearity in 8 dimensions
    assert entry(8, 0.2, 'loworder', 0)['fires'], rows
    assert entry(8, 0.2, 'loworder', 1)['fires'], rows
    global BATTERY
    BATTERY = rows
