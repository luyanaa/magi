"""Freeze the M7-1 conditional-increment protocol amendment (I2/I3 arms).

Pre-execution freeze: simulation recovery gate thresholds, input-channel
standardization, rollout indexing semantics, scoring seeds, endpoint
definitions.  Nothing herein may change after the gate or any real-data fit
has executed.  Output: results/magi_hg/m7_1_protocol.json (SHA-256 pinned in
the M7-1 runner).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m7_1_protocol.json"

M7_0_PROTOCOL = "results/magi_hg/m7_v1_protocol.json"
M7_0_SHA = "db478de1d78c872e6ecee617371849bbc17ed488f0a741d01fa108cf41feff66"

doc = {
    "schema": "magi_hg.m7_1.protocol.v3",
    "phase": "M7-1 conditional increment (I2/I3)",
    "base_protocol": {"path": M7_0_PROTOCOL, "sha256": M7_0_SHA,
                      "note": "windows, cohort, geometry, custodian artifacts, input channel definitions "
                              "and rollout freeze rules are inherited unchanged from the frozen M7-0 protocol."},

    "arms": {
        "I2": {
            "name": "neural history, no input",
            "model": "z_{t+1} = A z_t + w_t; y_{i,t}|z_t ~ Poisson(dt * exp(c_i z_t + b_i)); k=4",
            "fitter": "m6_plds.fit_plds Laplace-EM, arm='poisson'",
        },
        "I3": {
            "name": "neural history + additive known input",
            "model": "z_{t+1} = A z_t + B u_t + w_t; emission as I2; A independent of u",
            "u_channels": ["wheel_speed_signed", "wheel_speed_abs", "stim_recency", "fb_recency",
                           "signed_contrast", "in_trial", "trialstart_recency"],
            "u_definition": "u_t = z-scored values of F channels 0..6 at the START of bin t, "
                            "standardized with the SAME fit-window mean/std stored in the animal's I1 fit ledger "
                            "(identical rows, identical statistics as the GLM arm).",
            "transition_indexing": "the transition from bin s to bin s+1 consumes u at the start of bin s.",
        },
    },

    "estimation": {
        "latent_k": 4,
        "em_max_iterations": 50,
        "em_rel_tol": 1e-5,
        "n_inits": 2,
        "init_rule": "moment initialization plus frozen-seed jitter, select higher fit-window Laplace log-likelihood; identical across animals within an arm",
        "jitter_seed_base": 20261216,
        "spectral_cap": 0.995,
        "ridge": 1e-6,
        "m_inner": 25,
        "m_tol": 1e-8,
        "max_newton": 50,
        "newton_tol": 1e-9,
        "I3_extra": "joint ridge regression of z_{t+1} on [z_t; u_t]; B initialized at zeros; "
                    "gauge normalization rescales z, Q, V0, mu0, C exactly as m6_plds; B rescales with the latent scale",
    },

    "scoring": {
        "origins": "48 origins at bins 2400+20*oi (t0+120 .. t0+167), horizon 20 bins = 1 s, inherited",
        "filter_history": "causal filter consumes counts in bins strictly before O over the concatenated "
                          "fit+eval rows (same memoized-prefix construction as m6_count_lds_v3); transitions "
                          "inside history consume true as-of u rows (all causally available at O)",
        "horizon_inputs": [
            "transition into bin O consumes the TRUE as-of u row at bin O-1 (available at O)",
            "transitions into bins O+1..O+19 consume frozen rollout u rows 0..18, constructed by the "
            "M7-0 frozen rollout rules (recencies/in_trial recompute exactly; wheel/contrast channels frozen "
            "at origin values) and z-scored with the same fit-window statistics",
        ],
        "mc_draws": 256,
        "mc_seed_base": 90601,
        "seed_rule": "seed = 90601 + oi*7919 + 0, IDENTICAL for I2 and I3 (paired draws)",
        "n_grid_max": 200,
        "tail_semantics": "final lattice bin is the tail event {N >= 200}; rows normalized to 1e-9",
        "cap_hit_reporting": True,
        "scoring_unit": "per-unit marginal NLL mean over origins x units x horizon bins",
        "i2_refit": "I2 is refit on the M7 in-task fit windows (NOT the M6 windows); "
                    "M6 fit bytes are never reused",
    },

    "endpoints": {
        "primary": {"name": "E_hist_given_U", "definition": "R(I3) - R(I1)",
                    "interpretation": "negative = neural history adds predictive value beyond inputs"},
        "secondary": [
            {"name": "E_input_given_F", "definition": "R(I3) - R(I2)"},
            {"name": "E_hist", "definition": "R(I2) - R(I0)"},
            {"name": "E_input", "definition": "R(I1) - R(I0)", "note": "already archived in M7-0"},
        ],
        "telescoping": "E_hist_given_U - E_hist == E_input_given_F - E_input must hold exactly (same pairing); validated per animal",
        "wilcoxon": "exact one-sided Wilcoxon over animals, n=7, min p = 1/128 = 0.0078",
    },

    "simulation_recovery_gate": {
        "seed": 41700,
        "T": 2200, "n_units": 60, "k": 4, "dt": 0.05,
        "truth_construction": {
            "A": "eye(k)*0.95 + rng.standard_normal((k,k))*0.03, scaled to spectral radius 0.95",
            "Q": "eye(k)*0.02", "V0": "eye(k)*0.05", "mu0": "zeros(k)",
            "C": "rng.standard_normal((n,k))*0.35",
            "b": "log of rates uniform in [0.5, 30] Hz",
            "B": "rng.standard_normal((k,7))*0.15, then scaled by the FIXED calibration factor c = sqrt(tr(Sigma_noise)/tr(Sigma_input_raw)) "
                 "where Sigma_noise/Sigma_input_raw are the exact discrete-Lyapunov stationary covariances of the input-free "
                 "and raw-input-driven recursions; the split holds input-driven and noise-driven stationary latent variance "
                 "equal (1:1, total marginal std ~0.5, inside the M6-0-validated numerical regime of the Laplace machine)",
            "u": "independent AR(1) per channel, rho=0.9, unit variance stationary, continuous amplitude "
                 "(machine recovery probe; real channels standardized the same way)",
        },
        "fit_config": "identical EM config to the real-data fits",
        "criteria": {
            "determinism": "two fits with identical seeds produce bitwise-identical A,B,Q,C,b and Laplace loglik",
            "latent_recovery": {"min_recovered_dims": 3, "min_subspace_abs_corr": 0.8,
                                "method": "centered least-squares alignment of fitted z_mean to true z, per-dimension absolute correlation"},
            "input_response_recovery": {"min_cosine": 0.8, "horizon_steps": 10,
                                        "method": "impulse responses C A^h B e_j in observation space are exactly gauge-invariant; "
                                                  "cosine similarity of concatenated (all 7 channels x h=0..9) fitted vs true response vectors"},
            "power_probe": "on synthetic input-driven truth, E_input_given_F = R(I3) - R(I2) at 48 synthetic origins "
                           "must be negative (scoring machine detects input-driven benefit when present). "
                           "Rollout construction mirrors the real scoring structure: channels 2,3,5,6 (the recency/in-trial "
                           "analogs, exactly recomputable in real scoring) use TRUE future input values; channels 0,1,4 "
                           "(wheel-speed and contrast analogs, frozen in real scoring) are frozen at the origin rows.",
            "pmf_normalization": "predictive pmf rows sum to 1 within 1e-9",
        },
        "gate_pass_rule": "all five criteria must pass BEFORE any real-data I2/I3 fit; failure terminates M7-1 with an archived negative result",
    },

    "validation_tests": {
        "input_causality_truncation": "truncating all inputs after O* = t0+120 leaves filtered states at bins "
                                      "strictly before O* bitwise identical",
        "placebo_inputs": "5 circular-shift realizations (seeds 771000+r, SHARED with the M7-0 placebo construction) "
                          "refit I3 end-to-end; E_hist_given_U under placebo must not go below the frozen threshold",
        "placebo_threshold_nats_per_bin": -0.001,
    },

    "fit_isolation": "fit actions read only fit-window artifacts; eval counts/inputs are opened only at score time "
                     "after all fit artifacts are sealed and SHA-verified",
    "amendment_v1_to_v2": {
        "v1_sha256": "51a7383a374ce89f37e5aa0b4cc0bedabba10e4884786de3dfe182712f787af3",
        "reason": "v1 truth construction drove latent marginal std to 4-5 (zmax ~17), an order of magnitude outside the "
                  "M6-0-validated numerical regime; the Laplace machine diverged numerically (non-positive-definite Schur "
                  "complement) for BOTH the input-driven and the input-free arms on identical data, proving a construction "
                  "defect in the recovery probe, not an I3 implementation defect. No real-data fit had occurred; pre-execution "
                  "amendment is legitimate. v1 crash evidence is archived in the M7-1 report.",
        "change": "B calibration rule added (1:1 stationary variance split); all other frozen content unchanged",
        "timing": "amended after exactly one gate execution attempt of v1, before any real-data I2/I3 fit",
    },
    "amendment_v2_to_v3": {
        "v2_sha256": "bf3dec1e6b00936bd0b0a16398ac1e48cab6cca95d79f6e076090c6ddfbe64dc",
        "reason": "the v2 gate executed with 4/5 criteria passing (determinism, latent recovery 4/4 dims at |corr|>=0.8, "
                  "impulse-response cosine 0.977, pmf normalization) but the power probe failed (+8.02). Diagnosis by "
                  "three-construction comparison on identical fits: all-frozen rollout +8.02 (the v2 probe), realistic-split "
                  "rollout -3.05, oracle rollout -4.54. The v2 probe construction (ALL channels frozen constant) is "
                  "structurally unfaithful to real scoring, where 4 of 7 channels recompute exactly; mean-reverting AR(1) "
                  "inputs frozen flat accrue bias amplified by the input-driven gain. The scoring machine itself is "
                  "sensitive (realistic-split negative). No real-data fit had occurred; pre-execution amendment is "
                  "legitimate. v2 gate evidence is archived in results/magi_hg/m7_1_simgate_v2_failed.json.",
        "change": "power-probe rollout construction fixed to the realistic split; all other frozen content unchanged",
        "timing": "amended after exactly one gate execution of v2, before any real-data I2/I3 fit",
    },
    "scored": False,
    "promotion": "none",
}


def main():
    blob = json.dumps(doc, indent=1, sort_keys=True).encode() + b"\n"
    sha = hashlib.sha256(blob).hexdigest()
    OUT.write_bytes(blob)
    print(f"wrote {OUT}")
    print(f"sha256: {sha}")


if __name__ == "__main__":
    main()
