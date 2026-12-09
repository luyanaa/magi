"""Covariance-aware identification and exact population risk in synthetic models."""
from dataclasses import dataclass, replace
import math

import numpy as np

from . import id01_launch as legacy


def need(condition, message):
    if not condition:
        raise ValueError(message)


def max_abs(x):
    return float(np.max(np.abs(x)))


@dataclass(frozen=True)
class System:
    a: np.ndarray
    b: np.ndarray
    h: np.ndarray
    x0: np.ndarray
    p0: np.ndarray
    q: np.ndarray
    r: np.ndarray

    def similar(self, t):
        inv = np.linalg.inv(t)
        return System(t @ self.a @ inv, t @ self.b, self.h @ inv, t @ self.x0,
                      t @ self.p0 @ t.T, t @ self.q @ t.T, self.r)


def mean_path(system, inputs):
    x = system.x0
    means = [system.h @ x]
    for u in inputs:
        x = system.a @ x + system.b @ u
        means.append(system.h @ x)
    return np.concatenate(means)


def output_covariance(system, steps):
    """Cov(y_t,y_s) = H A^(t-s) P_s H^T for t>=s, plus R on the diagonal."""
    n = steps + 1
    m = system.h.shape[0]
    cov = np.empty((n, m, n, m))
    p = system.p0
    for s in range(n):
        cross = p @ system.h.T
        cov[s, :, s, :] = system.h @ cross + system.r
        for t in range(s + 1, n):
            cross = system.a @ cross
            cell = system.h @ cross
            cov[t, :, s, :] = cell
            cov[s, :, t, :] = cell.T
        if s < steps:
            p = system.a @ p @ system.a.T + system.q
    return cov.reshape(n * m, n * m)


def gain_derivative(system, inputs):
    """Differentiate the output mean with respect to row-major entries of B."""
    partial = np.zeros((2, 4))
    rows = [system.h @ partial]
    for u in inputs:
        partial = system.a @ partial + np.kron(np.eye(2), u)
        rows.append(system.h @ partial)
    return np.concatenate(rows)


def designs(steps, seed):
    need(steps > 0 and steps % 4 == 0, "Balanced excitation needs complete four-pattern blocks")
    blocks = np.tile(np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]), (steps // 4, 1))
    full = np.random.default_rng(seed).permutation(blocks, axis=0)
    fixed = np.column_stack((full.sum(axis=1), np.zeros(steps)))
    return {"rank1": fixed, "rank2": full, "zero": np.zeros_like(full)}


def _rank_from_spectrum(values, tol):
    return int(np.count_nonzero(values > tol * max(float(values.max()), 0.0)))


def _covariance_terms(system, size, cfg):
    cov = output_covariance(system, size)
    factor = np.linalg.cholesky(cov)
    ds = output_covariance(replace(system, p0=np.zeros_like(system.p0), r=np.zeros_like(system.r)), size)
    whitened_left = np.linalg.solve(factor, ds)
    whitened = np.linalg.solve(factor, whitened_left.T).T
    noise_fisher = float(.5 * np.sum(whitened * whitened))
    step = cfg["derivative_step"]
    q_plus = output_covariance(replace(system, q=math.exp(step) * system.q), size)
    q_minus = output_covariance(replace(system, q=math.exp(-step) * system.q), size)
    fd_error = max_abs((q_plus - q_minus) / (2 * step) - ds)
    obs = system.h
    blocks = [obs]
    for _ in range(size):
        obs = obs @ system.a
        blocks.append(obs)
    singular = np.linalg.svd(np.vstack(blocks), compute_uv=False)
    return cov, factor, noise_fisher, fd_error, singular


def fisher_benchmark(cfg):
    a, b, x0, p0, q = (np.asarray(cfg[k], dtype=float) for k in
                        ("transition", "input_gains", "initial_mean", "initial_covariance", "process_covariance"))
    h = np.asarray(cfg["mixed_readout"], dtype=float)
    r = cfg["measurement_variance"]
    steps, tol, fd = cfg["steps"], cfg["rank_relative_tolerance"], cfg["derivative_step"]
    by_readout = {"full": System(a, b, np.eye(2), x0, p0, q, r * np.eye(2)),
                  "mixed": System(a, b, h, x0, p0, q, np.array([[r]])),
                  "hidden": System(np.diag(np.diag(a)), b, np.array([[1., 0.]]), x0, p0, q, np.array([[r]]))}
    spectra = {k: _covariance_terms(v, steps, cfg) for k, v in by_readout.items()}
    inputs = designs(steps, cfg["input_seed"])
    grams = {k: u.T @ u for k, u in inputs.items()}
    energies = {k: float(np.trace(g)) for k, g in grams.items()}
    need(energies == {"rank1": steps, "rank2": steps, "zero": 0}, "Excitation energy changed")
    rows = []
    for scenario in cfg["scenarios"]:
        readout = scenario["readout"]
        system, u = by_readout[readout], inputs[scenario["input"]]
        J = gain_derivative(system, u)
        derivatives = []
        for direction in np.eye(4).reshape(4, 2, 2):
            high = mean_path(replace(system, b=b + fd * direction), u)
            low = mean_path(replace(system, b=b - fd * direction), u)
            derivatives.append((high - low) / (2 * fd))
        mean_fd = max_abs(J - np.column_stack(derivatives))
        _, factor, q_info, q_fd, singular = spectra[readout]
        whitened = np.linalg.solve(factor, J)
        info = whitened.T @ whitened
        eigen = np.linalg.eigvalsh(info)
        rank = _rank_from_spectrum(eigen, tol)
        state_rank = _rank_from_spectrum(singular, tol)
        need(state_rank == scenario["state_rank"] and rank == scenario["gain_rank"]
             and eigen.min() >= -tol * max(1., float(eigen.max())), f"ID0 rank or PSD witness failed: {scenario['name']}")
        need(max(mean_fd, q_fd) <= cfg["derivative_atol"] and q_info > 0., f"ID0 derivative witness failed: {scenario['name']}")
        rows.append({"name": scenario["name"], "readout": readout, "input": scenario["input"],
                     "state_observability_rank": state_rank, "state_observability_singular_values": singular.tolist(),
                     "B_fisher_rank": rank, "B_fisher": info.tolist(), "B_fisher_eigenvalues": eigen.tolist(),
                     "log_process_variance_fisher": q_info, "log_process_variance_mean_term": 0.,
                     "full_B_plus_log_q_rank": rank + 1, "max_abs_mean_derivative_fd_error": mean_fd,
                     "max_abs_covariance_derivative_fd_error": q_fd})

    mixed = by_readout["mixed"]
    t = np.asarray(cfg["similarity"], dtype=float)
    transformed = mixed.similar(t)
    mean_error = max_abs(mean_path(mixed, inputs["rank2"]) - mean_path(transformed, inputs["rank2"]))
    cov_error = max_abs(spectra["mixed"][0] - output_covariance(transformed, steps))
    changes = {k: max_abs(getattr(mixed, k) - getattr(transformed, k)) for k in ("a", "b", "h", "x0", "p0", "q")}
    need(max(mean_error, cov_error) <= cfg["moment_identity_atol"] and min(changes.values()) > cfg["moment_identity_atol"],
         "The locked nontrivial stochastic similarity is not observation-equivalent")
    return {"scenarios": rows, "input_grams": {k: g.tolist() for k, g in grams.items()}, "input_energy": energies,
            "realized_rank2_input": inputs["rank2"].tolist(), "moment_similarity": {"max_abs_mean_delta": mean_error,
                "max_abs_covariance_delta": cov_error, "max_abs_parameter_changes": changes}}


@dataclass(frozen=True)
class Prestate:
    z_weights: np.ndarray
    background_weights: np.ndarray
    z_explained: float
    noise_var_remaining: np.ndarray
    z_noise_cov_remaining: np.ndarray


def prestate(ar, baseline, pre_bins, gap_bins, post_bins, oracle):
    """Gaussian conditional coefficients for either [past mean] or [past mean,z]."""
    early = np.arange(pre_bins)
    late = np.arange(pre_bins + gap_bins, pre_bins + gap_bins + post_bins)
    pre_noise_var = float(np.mean(ar ** np.abs(early[:, None] - early[None, :])))
    post_pre_cov = np.mean(ar ** (late[:, None] - early[None, :]), axis=1)
    variance = baseline * baseline + pre_noise_var
    S = np.array([[variance, baseline], [baseline, 1.]]) if oracle else np.array([[variance]])
    z_cov = np.array([baseline, 1.]) if oracle else np.array([baseline])
    noise_cov = np.vstack((post_pre_cov, np.zeros(post_bins))) if oracle else post_pre_cov[None, :]
    weights = np.linalg.solve(S, np.column_stack((z_cov, noise_cov)))
    zw, nw = weights[:, 0], weights[:, 1:]
    explained = 1.0 if oracle else float(z_cov @ zw)
    return Prestate(zw, baseline * zw[:, None] + nw, explained,
                    1. - np.sum(noise_cov * nw, axis=0), -(z_cov @ nw))


def population_mse(geometry, snr, baseline, moderation, k1):
    """Return exact risk for three predictions with matched side information."""
    mod = math.sqrt(snr) * moderation * k1
    z_load = baseline + mod
    cond = float(np.mean(geometry.noise_var_remaining + (1. - geometry.z_explained) * z_load**2
                         + 2 * z_load * geometry.z_noise_cov_remaining))
    moderation_power = snr * moderation**2 * geometry.z_explained
    fixed_only = cond + moderation_power
    no_response = fixed_only + snr * (1. - moderation**2)
    need(cond > 0. and np.isfinite(no_response), "Oracle population risk is not positive and finite")
    return {"no_response": no_response, "fixed_kernel": fixed_only, "conditional_kernel": cond}


def _mc_witness(cell, index, settings, v1, kernels):
    n = settings["validation_trials_per_cell"]
    pre, gap, post = v1.pre_bins, settings["guard_gap_bins"], v1.post_bins
    rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], index]))
    z = rng.standard_normal(n)
    ar, b, snr, f = (cell[k] for k in ("noise_ar1", "state_baseline_sd", "snr_power", "interaction_fraction"))
    e = legacy._ar1(rng, (n, pre + gap + post), ar)
    past = b * z + e[:, :pre].mean(axis=1)
    k0, k1 = kernels
    fixed = math.sqrt(snr * (1. - f**2)) * k0
    mod = math.sqrt(snr) * f * k1
    truth = e[:, -post:] + (b + mod) * z[:, None] + fixed
    rows = {}
    for mode in settings["information_sets"]:
        oracle = mode == "pre_mean_plus_oracle_state"
        geom = prestate(ar, b, pre, gap, post, oracle)
        risks = population_mse(geom, snr, b, f, k1)
        X = np.column_stack((past, z)) if oracle else past[:, None]
        err = X @ geom.background_weights
        np.subtract(truth, err, out=err)
        checks = {}
        for key in settings["models"]:
            if key == "fixed_kernel":
                err -= fixed
            elif key == "conditional_kernel":
                err -= (X @ geom.z_weights)[:, None] * mod
            y = np.einsum("ij,ij->i", err, err) / post
            mean = float(y.mean())
            se = float(y.std(ddof=1) / math.sqrt(n))
            z_score = abs(mean - risks[key]) / se
            need(z_score <= settings["maximum_abs_z_mc_se"], "MC oracle risk and analytic variance disagree")
            checks[key] = {"analytic_mse": risks[key], "trial_mean_mse": mean, "mc_se": se, "abs_mc_z": z_score}
        rows[mode] = checks
    return {"cell": cell, "trials": n, "information_sets": rows}


def oracle_benchmark(settings, v1):
    pre, gap, post = v1.pre_bins, settings["guard_gap_bins"], v1.post_bins
    kernels = legacy._normalized_kernels(post)
    need((pre, gap, post) == (18, 4, 28) and tuple(settings["models"]) == ("no_response", "fixed_kernel", "conditional_kernel"),
         "Oracle weights require the frozen split and axes")
    rows = []
    for ar in v1.noise_ar1:
        for b in v1.state_baseline_sd:
            for mode in settings["information_sets"]:
                oracle = mode == "pre_mean_plus_oracle_state"
                geom = prestate(ar, b, pre, gap, post, oracle)
                for f in v1.kernel_state_interaction_fraction:
                    levels, crossings = [], {}
                    for snr in v1.snr_power:
                        risks = population_mse(geom, snr, b, f, kernels[1])
                        c = risks["conditional_kernel"]
                        gain = {k: (v - c) / v for k, v in risks.items() if k != "conditional_kernel"}
                        for key, value in gain.items():
                            if value >= settings["risk_gain_gate"] and key not in crossings:
                                crossings[key] = snr
                        null_increment = snr == 0 or f == 0 or (b == 0 and not oracle)
                        need((not null_increment or abs(gain["fixed_kernel"]) <= 1e-11)
                             and (snr != 0 or abs(gain["no_response"]) <= 1e-11), "A structural oracle null produced signal")
                        levels.append({"snr_power": snr, "population_mse": risks, "conditional_gain_over": gain})
                    rows.append({"noise_ar1": ar, "state_baseline_sd": b, "interaction_fraction": f, "information_set": mode,
                                 "pre_state_r2": geom.z_explained,
                                 "first_registered_population_gain_ge_gate": {k: crossings.get(k) for k in ("no_response", "fixed_kernel")},
                                 "levels": levels})
    witnesses = [_mc_witness(c, i, settings, v1, kernels) for i, c in enumerate(settings["witness_cells"])]
    return {"population_gain_gate": settings["risk_gain_gate"], "strata": rows, "independent_trial_witnesses": witnesses}
