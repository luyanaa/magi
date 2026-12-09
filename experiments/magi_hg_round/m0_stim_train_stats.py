"""Diagnostic effects and blocked intervals on already isolated M0-Stim training pairs."""
import numpy as np


def _ratio(num, denom):
    return np.divide(num, denom, out=np.full_like(num, np.nan, dtype=float), where=denom > 0.)


def block_weights(rng, blocks, draws):
    """First row is the exact point estimate; subsequent rows count sampled blocks."""
    samples = rng.integers(blocks, size=(draws, blocks))
    weights = np.empty((draws + 1, blocks), dtype=float)
    weights[0] = 1.
    weights[1:] = np.count_nonzero(samples[..., None] == np.arange(blocks), axis=1)
    return weights


def summary(draws, probabilities, min_finite):
    point, boot = draws[0], draws[1:]
    finite = np.isfinite(boot)
    count = int(finite.sum())
    interval = (np.quantile(boot[finite], probabilities).tolist()
                if count and count / len(boot) >= min_finite else None)
    return {"estimate": float(point) if np.isfinite(point) else None,
            "blocked_percentile95": interval, "finite_bootstrap_draws": count}


def paired_r(early, late, block, weights, *, block_centered):
    """Each resample treats the two summaries of a trial as a matched pair."""
    nr, nc = early.shape
    x = (early - early.mean(axis=0)).reshape(-1, block, nc)
    y = (late - late.mean(axis=0)).reshape(-1, block, nc)
    if block_centered:
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
    totals = np.stack((x.sum(axis=1), y.sum(axis=1), (x*x).sum(axis=1),
                       (y*y).sum(axis=1), (x*y).sum(axis=1)), axis=1)
    sx, sy, xx, yy, xy = (weights @ totals.reshape(len(totals), -1)).reshape(-1, 5, nc).transpose(1, 0, 2)
    cov = xy - sx * sy / nr
    vx, vy = np.maximum(0., xx - sx*sx/nr), np.maximum(0., yy - sy*sy/nr)
    return np.clip(_ratio(cov, np.sqrt(vx * vy)), -1., 1.)


def _histories(pre, selection, settings, resample):
    b = selection["baseline_window_ms_half_open"][0]
    width = selection["bin_ms"]
    i, j = ((x - b) // width for x in settings["early_ms_half_open"])
    k, l = ((x - b) // width for x in settings["late_ms_half_open"])
    early, late = pre[:, :, i:j].mean(axis=2), pre[:, :, k:l].mean(axis=2)
    block = settings["chronological_block_pairs"]
    return [{"raw_r": paired_r(early[s], late[s], block, resample, block_centered=False),
             "block_centered_r": paired_r(early[s], late[s], block, resample, block_centered=True)} for s in range(2)]


def _prestate_readout(histories, columns, cfg, summarize):
    streams = {}
    support = []
    for label, stats in zip(("true", "shifted"), histories, strict=True):
        curves = {key: v[:, columns] for key, v in stats.items()}
        # No nanmedian: all registered EEG channels must contribute to every scored draw.
        whole = {k: summarize(np.median(x, axis=1)) for k, x in curves.items()}
        if curves["raw_r"].shape[1] > 1:
            whole["fixed_channel_order"] = [{k: summarize(x[:, j]) for k, x in curves.items()}
                                            for j in range(curves["raw_r"].shape[1])]
        chosen = whole["block_centered_r"]
        r, ci = chosen["estimate"], chosen["blocked_percentile95"]
        support.append(None if r is None or ci is None else r >= cfg["min_block_centered_r"] and ci[0] > 0.)
        streams[label] = whole
    status = "unscored" if None in support else "supported" if all(support) else "not_supported"
    return {"streams": streams, "status": status}


def waveform_repeats(contrast, block, draws_by_half):
    """Cross-fit the fixed early/late halves using exact sufficient statistics per block."""
    n = len(contrast) // 2
    flat = contrast.reshape(2, n // block, block, -1)
    means = flat.mean(axis=2)
    powers = np.einsum("hbtd,hbtd->hb", flat, flat) / (flat.shape[-1] * block)
    sizes = n // block
    a, b = (weights @ x / sizes for weights, x in zip(draws_by_half, means, strict=True))
    e0, e1 = (weights @ v / sizes for weights, v in zip(draws_by_half, powers, strict=True))
    dim = a.shape[1]
    aa = np.einsum("nd,nd->n", a, a) / dim
    bb = np.einsum("nd,nd->n", b, b) / dim
    cross = np.einsum("nd,nd->n", a, b) / dim
    noise = .5 * n / (n - 1) * (np.maximum(0., e0 - aa) + np.maximum(0., e1 - bb))
    return {"cross_power": cross, "split_mean_cosine": np.clip(_ratio(cross, np.sqrt(aa * bb)), -1., 1.),
            "within_half_single_trial_residual_power": noise, "signed_cross_power_to_residual": _ratio(cross, noise),
            "gain_fit_early_score_late": _ratio(2. * cross - aa, e1),
            "gain_fit_late_score_early": _ratio(2. * cross - bb, e0),
            "gain_pooled": _ratio(4. * cross - aa - bb, e0 + e1)}


def _response_readout(diagnostics, cfg, summarize):
    values = {k: {stat: summarize(x) for stat, x in v.items()} for k, v in diagnostics.items()}
    main = values["paired_shape"]
    gain, early, late = (main[k]["estimate"] for k in ("gain_pooled", "gain_fit_early_score_late", "gain_fit_late_score_early"))
    ci = main["cross_power"]["blocked_percentile95"]
    if None in (gain, early, late, ci):
        status = "unscored"
    else:
        status = ("supported" if early > 0. and late > 0. and gain >= cfg["min_crossfit_relative_mse_gain"] and ci[0] > 0.
                  else "not_supported")
    return {"components": values, "status": status}


def evaluate(pre, post, protocol):
    """Never accepts nontraining rows, even when called without the archive loader."""
    s, p, r, b = (protocol[k] for k in ("selection", "prestate", "response", "bootstrap"))
    n, eeg = s["training_pairs_half_open"][1], s["n_eeg"]
    if pre.shape != (2, n, 18, eeg + 2) or post.shape != (2, n, 28, eeg + 2):
        raise ValueError("Statistics require only the committed 28 paired training rows")
    if not np.isfinite(pre).all() or not np.isfinite(post).all():
        raise ValueError("Nonfinite training arrays cannot be included")
    # Share resampled trial-pair membership across all readouts and all controls.
    pre_draws = block_weights(np.random.default_rng(b["pre_seed"]), n // p["chronological_block_pairs"], b["draws"])
    history = _histories(pre, s, p, pre_draws)
    half_rng = np.random.default_rng(b["response_seed"])
    repeat_block = r["bootstrap_block_pairs_within_half"]
    half_draws = tuple(block_weights(half_rng, n // 2 // repeat_block, b["draws"]) for _ in range(2))
    delta = post - pre.mean(axis=2, keepdims=True)
    shape = delta - delta.mean(axis=2, keepdims=True)
    contrasts = {"paired_shape": shape[0] - shape[1], "paired_uncentered": delta[0] - delta[1],
                 "true_shape": shape[0], "shifted_shape": shape[1]}
    selections = {"EEG": slice(0, eeg), **{region: slice(eeg+i, eeg+i+1) for i, region in enumerate(s["regions"])}}

    def summarize(x):
        return summary(x, b["percentiles"], p["min_finite_bootstrap_fraction"])

    return {key: {"units": "uV" if key == "EEG" else "spikes/s/unit",
                  "prestate_consistency": _prestate_readout(history, columns, p, summarize),
                  "response_repeatability": _response_readout(
                      {name: waveform_repeats(data[..., columns], repeat_block, half_draws) for name, data in contrasts.items()},
                      r, summarize)} for key, columns in selections.items()}
