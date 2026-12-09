"""Paired M3-style CPU forecast heads for nested fit windows and transition horizons."""
from __future__ import annotations

import numpy as np

from . import m3_ibl_abc_neural as neural
from . import m3_ibl_launch as v1

_need = v1._require


def _bins(raw):
    _need(raw.ndim == 2 and raw.shape[1] == 40 and len(raw) % 20 == 0
          and np.issubdtype(raw.dtype, np.integer) and (raw >= 0).all(),
          "M4 requires whole seconds on the nonnegative 50-ms fixed panel")
    phases = {ms: raw.reshape(-1, ms // 50, 40).sum(axis=1) for ms in (100, 250, 1000)}
    for ms in (100, 250):
        v1._check_conservation(phases[ms], phases[1000], ms)
    return phases


def _target(phase, origins, horizons):
    return neural._targets_for_origins(v1._region_counts(phase[1000]), v1._region_counts(phase[100]),
                                       origins, horizons)


def _design(phase, bin_ms, basis, dim):
    space, lag = neural._second_stats(phase[bin_ms], bin_ms, basis, dim)
    return np.concatenate((space, lag), axis=2) if lag.shape[2] else space


def _dimension(design, dim, max_dim, bin_ms):
    q = dim // 2
    n_space = max_dim // 2 - 1
    return np.concatenate((design[..., :q - 1], design[..., n_space:n_space + q * (1000 // bin_ms - 1)]), axis=2)


def _matrix_info(singular, n, p):
    tol = np.finfo(np.float64).eps * max(n, p) * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    return {"n": n, "p": p, "rank": rank,
            "condition": float(singular[0] / singular[-1]) if rank == p else None}, tol


def _effective_n(residual):
    series = residual - residual.mean(axis=0)
    variance = (series * series).sum(axis=0)
    gain = np.zeros(residual.shape[1])
    active = variance > 0
    for lag in range(1, min(30, len(series) - 1) + 1):
        if not active.any():
            break
        rho = np.divide((series[lag:] * series[:-lag]).sum(axis=0), variance,
                        out=np.zeros_like(variance), where=active)
        active &= rho > 0
        gain[active] += rho[active]
    return len(series) / (1 + 2 * gain)


def _augment(values):
    augmented = np.empty((len(values), values.shape[1] + 1), dtype=np.float64)
    augmented[:, 0] = 1.0
    augmented[:, 1:] = values
    return augmented


def _fit_head(train, valid, residual, validation_residual, names, regularizers, ridge):
    center, scale = neural._standardize_fit(train)
    design = _augment((train - center) / scale)
    n, p = design.shape
    weights, diagnostic = {}, None
    if "ols" in regularizers:
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        train_info, tol = _matrix_info(s, n, p)
        keep = s > tol
        weights["ols"] = vt[keep].T @ ((u[:, keep].T @ residual) / s[keep, None])
        aux = _augment((valid - center) / scale)
        val_info, _ = _matrix_info(np.linalg.svd(aux, compute_uv=False), len(aux), p)
        diagnostic = {"p_slopes": p - 1}
        for label, info, r in (("fit", train_info, residual), ("validation", val_info, validation_residual)):
            eff = _effective_n(r)
            diagnostic[label] = {**info, "n_eff": dict(zip(names, eff.tolist(), strict=True)),
                                 "n_eff_over_p": dict(zip(names, (eff / p).tolist(), strict=True))}
    if "ridge" in regularizers:
        gram = design.T @ design
        diagonal = np.arange(1, p)
        gram[diagonal, diagonal] += ridge * n
        weights["ridge"] = np.linalg.solve(gram, design.T @ residual)
    return center, scale, weights, diagnostic


def _last_second(train, cal, evaluation, fit_origins, val_origins, eval_origins):
    return (train[fit_origins - 1], cal[val_origins - 1],
            np.concatenate((cal[-1:], evaluation[:eval_origins[-1]]), axis=0))


def _heads(features, counter, base, truths, names, regularizers, ridge, prefixes):
    train, val, test = features
    residual = truths[0] - base[0]
    validation = None if val is None else truths[1] - base[1]
    scores = {key: np.zeros(len(names)) for key in regularizers}
    diagnostic = []
    worst = 0.0
    for region in range(2):
        center, scale, weights, diag = _fit_head(train[:, region], None if val is None else val[:, region],
                                                 residual[:, :, region],
                                                 None if validation is None else validation[:, :, region],
                                                 names, regularizers, ridge)
        diagnostic.append(diag)
        z = _augment((test[:, region] - center) / scale)
        poisoned = [_augment((f[:, region] - center) / scale) for f, _ in counter]
        for label, coef in weights.items():
            pred = base[2][:, :, region] + z @ coef
            scores[label] += np.square(pred - truths[2][:, :, region]).mean(axis=0) / 2
            for pz, (_, pb), n in zip(poisoned, counter, prefixes, strict=True):
                alt = pb[:, :, region] + pz @ coef
                worst = max(worst, float(np.max(np.abs(pred[:n] - alt[:n]))))
    _need(worst == 0.0, "Future IBL bins changed a past-origin prediction")
    _need(all(np.isfinite(x).all() for x in scores.values()), "Nonfinite M4 MSE")
    return {k: dict(zip(names, v.tolist(), strict=True)) for k, v in scores.items()}, diagnostic, worst


def _run_fit(fit, cal, evaluation, poisoned, cfg, *, support, transition):
    a, b = cfg["support_2a"], cfg["transition_2b"]
    horizons = tuple(sorted(set(a["horizons_ms"] if support else ()) | set(b["horizons_ms"] if transition else ())))
    ridge = a["ridge_relative"]
    fit_chart = v1._chart_fit(fit[1000], 1000, 2, ridge, neural.RHO_BOUND)
    project = lambda phase: v1._chart_project(fit_chart, phase[1000], 1000)
    eval_cal = project(cal)
    train_o, fstate, fmean = v1._fit_states(project(fit), 1000, 30)
    val_o, vstate, vmean = v1._fit_states(eval_cal, 1000, 30)
    eval_o, estate, emean = v1._eval_states(eval_cal, project(evaluation), 1000, 30)
    _need(np.array_equal(eval_o, np.arange(151)), "M4 requires exactly 151 shared evaluation origins")
    base = tuple(neural._base_arrays(fit_chart, state, m, horizons)
                 for state, m in ((fstate, fmean), (vstate, vmean), (estate, emean)))
    true = tuple(_target(phase, origin, horizons) for phase, origin in
                 ((fit, train_o), (cal, val_o), (evaluation, eval_o)))
    alternatives = [neural._base_arrays(fit_chart, *v1._eval_states(eval_cal, project(alt), 1000, 30)[1:], horizons)
                    for alt in poisoned]
    prefixes = [int(np.searchsorted(eval_o, cut, side="right")) for cut in cfg["information"]["prefix_cut_offsets_s"]]
    basis, _ = neural._spatial_basis(fit[100])

    def solve(ms, dim, regularizers, relevant):
        columns = [horizons.index(h) for h in relevant]
        names = list(map(str, relevant))
        subset_base = tuple(x[:, columns] for x in base)
        subset_true = tuple(x[:, columns] for x in true)
        max_dim = max(a["dimensions"]) if ms == a["bin_ms"] else b["dimension"]
        if ms not in cache:
            cache[ms] = [_design(phase, ms, basis, max_dim) for phase in (fit, cal, evaluation, *poisoned)]
        blocks = [_dimension(x, dim, max_dim, ms) if dim != max_dim else x for x in cache[ms]]
        features = _last_second(*blocks[:3], train_o, val_o, eval_o)
        counter = [(np.concatenate((blocks[1][-1:], block[:eval_o[-1]]), axis=0), pred[:, columns])
                   for block, pred in zip(blocks[3:], alternatives, strict=True)]
        return _heads(features, counter, subset_base, subset_true, names, regularizers, ridge, prefixes)

    cache = {}
    support_scores, transition_scores = {}, {}
    checks = 0
    if support:
        for dim in a["dimensions"]:
            score, design, _ = solve(a["bin_ms"], dim, a["regularizers"], a["horizons_ms"])
            support_scores[str(dim)] = {**score, "design": dict(zip(cfg["information"]["regions_in_order"], design, strict=True))}
            checks += len(a["regularizers"]) * len(prefixes)
    if transition:
        coarse = solve(1000, b["dimension"], ["ridge"], b["horizons_ms"])[0]["ridge"]
        quarter = solve(250, b["dimension"], ["ridge"], b["horizons_ms"])[0]["ridge"]
        transition_scores = {h: {"mse_1s_hz2": coarse[h], "mse_250ms_hz2": quarter[h]} for h in coarse}
        checks += 2 * len(prefixes)
    return support_scores, transition_scores, checks


def score_panel(old_counts, right_counts, cfg):
    """Both coordinates share identical physical labels and integer-second origins."""
    split = cfg["split"]
    lengths = split["training_lengths_s"]
    _need([len(x) for x in old_counts] == [3600] * 3
          and [len(x) // 20 for x in right_counts] == [max(lengths), split["calibration_s"], split["evaluation_s"]],
          "A frozen M4 phase has the wrong length")

    def prepare(phases):
        shifted = []
        for cut in cfg["information"]["prefix_cut_offsets_s"]:
            x = phases[2].copy()
            t = np.arange(len(x) - 20 * cut)[:, None] % 7 + 1
            x[20 * cut:] += t * (1 + np.arange(40))
            shifted.append(_bins(x))
        return (*map(_bins, phases), shifted)

    _, old, checks = _run_fit(*prepare(old_counts), cfg, support=False, transition=True)
    fit, cal, evaluation, poisoned = prepare(right_counts)
    support, transition = {}, {"old_180": old}
    for length in lengths:
        suffix = {ms: x[-(length * (1000 // ms)):] for ms, x in fit.items()}
        mode = f"right_{length}"
        arms, trace, count = _run_fit(suffix, cal, evaluation, poisoned, cfg, support=True,
                                      transition=mode in cfg["transition_2b"]["conditions"])
        support[str(length)] = arms
        if trace:
            transition[mode] = trace
        checks += count
    return {"support": support, "transition": transition,
            "prefix": {"pass": True, "max_abs_delta": 0.0, "model_cut_pairs": checks,
                       "cut_offsets_s": cfg["information"]["prefix_cut_offsets_s"]},
            "origins": {"evaluation_offsets_s": list(range(151)), "fit_offsets_inclusive_s":
                        {str(length): [1, length - 30] for length in lengths},
                        "validation_offsets_inclusive_s": [1, 150]}}
