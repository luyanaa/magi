"""Generate / freeze the MAGI-HG M5-A observation coarse-graining x dynamics
complexity protocol.

Default mode is a dry run: builds the protocol in memory, prints its SHA-256,
and writes neither the protocol JSON nor the runner SHA pin.  Pass ``--write``
to write the protocol file byte-deterministically and patch
``PROTOCOL_SHA256`` in the M5-A runner (runner must exist first).

Usage:
    .venv/bin/python scripts/magi_hg_m5a_freeze_protocol.py
    .venv/bin/python scripts/magi_hg_m5a_freeze_protocol.py --write
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M3_PROTOCOL = ROOT / "results/magi_hg/m3_ibl_short_replication_v1_protocol.json"
DEFAULT_M3_RESULTS = ROOT / "results/magi_hg/m3_ibl_short_replication_v1_results.json"
DEFAULT_M3_SPLIT = ROOT / "results/magi_hg/m3_ibl_short_replication_v1_split.json"
DEFAULT_NL1_PROTOCOL = ROOT / "results/magi_hg/nl1_zebrafish_mechanisms_v1_protocol.json"
DEFAULT_PREREG_DOC = ROOT / "docs/MAGI_HG_M5_A_COARSE_GRAINING.zh-CN.md"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/m5a_coarse_graining_v1_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/m5a_coarse_graining.py"

EXPECTED_SUBJECTS = ["ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094"]
REGIONS = ["Isocortex", "TH"]
UNITS_PER_REGION = 20
RESOLUTIONS_MS = [100, 250, 500, 1000]
HORIZON_MS = 1000
FIT_END_S = 110
EMBARGO_END_S = 120
EVAL_ORIGIN_FIRST_S = 120
EVAL_ORIGIN_LAST_S = 167


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(Path(path).resolve())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_protocol(created_utc: str | None = None) -> dict:
    m3_protocol = json.loads(DEFAULT_M3_PROTOCOL.read_text(encoding="utf-8"))
    m3_results = json.loads(DEFAULT_M3_RESULTS.read_text(encoding="utf-8"))
    nl1_protocol = json.loads(DEFAULT_NL1_PROTOCOL.read_text(encoding="utf-8"))

    subjects = [a["subject"] for a in m3_results["animals"]]
    if subjects != EXPECTED_SUBJECTS:
        raise ValueError(f"M3-short cohort order differs from the frozen expectation: {subjects}")

    animals = []
    for a in m3_results["animals"]:
        if not a["engineering_pass"]:
            raise ValueError(f"{a['subject']} is not engineering-pass in the archive")
        panel = a["panel"]
        if len(panel) != 2 or any(len(region) != UNITS_PER_REGION for region in panel):
            raise ValueError(f"{a['subject']} panel is not a 20+20 two-region list")
        animals.append({
            "subject": a["subject"],
            "eid": a["eid"],
            "pid": a["pid"],
            "lab": a["lab"],
            "windows_s_half_open": a["windows_s_half_open"],
            "panel": panel,
        })

    est = nl1_protocol["estimation"]
    protocol = {
        "schema": "magi_hg.m5a_coarse_graining.protocol.v1",
        "status": "locked_before_empirical_m5a_execution",
        "question": (
            "On the six engineering-pass M3-short-replication mice, does the relative prediction gain of "
            "switching or smooth-nonlinear dynamics over a matched linear baseline interact with observation "
            "resolution (100/250/500/1000 ms) at a fixed physical 1 s horizon in z-scored regional-mean-rate "
            "fixed-chart observed state space? Two rival pre-registered readings: H-A1 complexity gain "
            "increases toward finer resolutions; H-A2 complexity gain is <= 1% or negative at every "
            "resolution (NL1 null reproduced on mouse spiking data). scored=false, no_promotion."
        ),
        "promotion": "none",
        "scored": False,
        "parents": {
            "m3_short_protocol": {"path": _rel(DEFAULT_M3_PROTOCOL), "sha256": _sha_file(DEFAULT_M3_PROTOCOL)},
            "m3_short_results": {"path": _rel(DEFAULT_M3_RESULTS), "sha256": _sha_file(DEFAULT_M3_RESULTS)},
            "m3_short_split": {"path": _rel(DEFAULT_M3_SPLIT), "sha256": _sha_file(DEFAULT_M3_SPLIT)},
            "nl1_protocol": {"path": _rel(DEFAULT_NL1_PROTOCOL), "sha256": _sha_file(DEFAULT_NL1_PROTOCOL)},
            "prereg_doc": {"path": _rel(DEFAULT_PREREG_DOC), "sha256": _sha_file(DEFAULT_PREREG_DOC)},
        },
        "circularity": (
            "Cohort is exactly the six M3-short-replication engineering-pass mice already used for the "
            "250 ms vs 1 s linear comparison; declared soft circularity. M5-A conclusions must not be used "
            "to retroactively modify M3/M4 predictors, backbone hyperparameters or evaluation conventions."
        ),
        "data": {
            "animals": animals,
            "regions": REGIONS,
            "units_per_region": UNITS_PER_REGION,
            "spike_source": (
                "Offline byte-range cache replay of the raw spike times pinned in the M3-short replication "
                "transport ledger (ibl-m3-short-replication-v1 cache); zero new downloads; footer SHA and "
                "range-hash ledger verified on every replay."
            ),
        },
        "factor_design": {
            "resolutions_ms": RESOLUTIONS_MS,
            "horizon_ms_physical": HORIZON_MS,
            "steps_per_resolution": {str(r): HORIZON_MS // r for r in RESOLUTIONS_MS},
            "observation_interface": (
                "Regional mean rates (spikes/s/unit, 20-unit pooling) z-scored with fit-phase mean/std; "
                "fixed-chart observed-state formulation, no continuous latent-state posterior (NL1 warning "
                "carried verbatim)."
                " Mean pooling is a positive linear scaling of the M3-sum interface, therefore the"
                " z-scored chart state is invariant to the pooling choice; the spikes-per-second division"
                " rescales across resolutions which the per-resolution z-scoring absorbs exactly."
            ),
            "phases": {
                "fit_s_half_open_within_window": [0, FIT_END_S],
                "embargo_s_half_open_within_window": [FIT_END_S, EMBARGO_END_S],
                "evaluation_origins_s_within_window": [EVAL_ORIGIN_FIRST_S, EVAL_ORIGIN_LAST_S],
                "n_evaluation_origins": EVAL_ORIGIN_LAST_S - EVAL_ORIGIN_FIRST_S + 1,
                "grid_alignment": (
                    "Bin grids anchored at window-local 0 s; 1 s divides every resolution so integer-second "
                    "evaluation origins align exactly on every grid; no rounding freedom."
                ),
            },
            "multistep_propagation": {
                "c0_linear": "exact matrix power: E[x_{t+h}|x_t] = A^h x_t + (I+A+...+A^{h-1}) b",
                "switching_nonlinear": (
                    "frozen-seed Monte Carlo mean propagation per NL1 rollout mechanism: 32 fixed-seed draws "
                    "per origin, regime paths and state noise sampled under the predictive regime posterior; "
                    "seed derivation np.random.default_rng([20261602, animal_idx, window_idx, resolution_ms, arm_idx, K]); "
                    "MC error is part of attribution, 32 draws inherited frozen from NL1"
                ),
            },
        },
        "arms": {
            "C0": {
                "family": "linear",
                "equation": "x_{t+1} = A x_t + b + eps, eps ~ N(0,Q)",
                "fitting": est["linear_and_shared"],
            },
            "C1_mean": {
                "family": "switch_mean",
                "regimes": [2, 3],
                "main_K": 2,
                "sensitivity_K": 3,
                "equation": "x_{t+1} = A x_t + b + delta_{z_t} + eps, eps ~ N(0,Q); A,b,Q inherited exactly from C0",
                "em": est["switching_em"],
            },
            "C1_cov": {
                "family": "switch_cov",
                "regimes": [2, 3],
                "main_K": 2,
                "sensitivity_K": 3,
                "equation": "x_{t+1} = A x_t + b + eps, eps ~ N(0, Q_{z_t}); A,b inherited exactly from C0; regime covariances shrink toward linear Q by 0.08",
                "em": est["switching_em"],
            },
            "C2": {
                "family": "smooth_nonlinear",
                "equation": "x_{t+1} = A x_t + b + U tanh(V x_t) + eps, eps ~ N(0,Q), rank 2 with U 2x2 and V 2x2 (d=2 mouse chart caps rank at 2, coinciding with the NL1 frozen rank)",
                "estimation": "NL1 frozen hyperparameters ported verbatim",
            },
            "excluded": "rSLDS and full SLDS belong to M5-B; count-explicit observation models are out of scope; no behavioral/stimulus conditioning",
        },
        "evaluation": {
            "primary_functional": (
                "physical 1 s ahead prediction MSE on the z-scored regional-mean-rate vector, paired per "
                "window per origin (same-origin arm comparisons, animal as the statistical unit)"
            ),
            "gain_definition": "gain_C(R) = 1 - MSE_C(R) / MSE_C0(R), per animal per resolution",
            "noise_matched_control": {
                "arm": "C0_noise_matched",
                "rule": (
                    "coarse observations are degraded toward the finest-resolution noise level (the "
                    "physically possible direction: coarse binning has strictly lower noise): independent "
                    "Gaussian noise injected per (bin, region) into regional mean rates of resolutions "
                    "250/500/1000 ms before z-scoring, with injected variance v_inj(D) = lam/(20*0.1) - "
                    "lam/(20*D), lam = fit-phase regional mean rate (spikes/s/unit), D in seconds; targets "
                    "remain the native uninjected trace for all arms; the 100 ms reference receives no "
                    "injection; seed derivation np.random.default_rng([20261601, animal_idx, window_idx, "
                    "resolution_ms]); interpretation rule: if the fine-resolution C0 gain vanishes after "
                    "noise equalization, the gain is attributed to noise scaling rather than temporal detail"
                ),
            },
            "hypotheses": {
                "HM1": (
                    "interaction main test: Spearman trend of gain_C1combined(R) (per-animal max of C1_mean "
                    "and C1_cov, merge rule frozen to avoid double reporting) and gain_C2(R) against the "
                    "resolution order 100->250->500->1000 ms. H-A1 supported iff at least one family shows "
                    "significant positive trend (Holm-adjusted p < 0.05 across the six animals) AND its gain "
                    "at 100 ms exceeds 1%; H-A2 supported iff both families gain <= 1% or negative at 100 ms; "
                    "otherwise undecided, archived as-is"
                ),
                "HM2": (
                    "resolution main effect within the linear family: C0 gain of 100/250/500 ms over 1000 ms "
                    "at the fixed physical 1 s horizon; descriptive, no promotion"
                ),
                "HM3": (
                    "nested consistency: K=3 minus K=2 gain for C1_mean/C1_cov; reported as-is, no adjustment "
                    "in this wave (adjustment belongs to M5-B)"
                ),
            },
        },
        "device_selfcheck": {
            "count_conservation": (
                "bitwise per-unit count conservation: every resolution grid equals the exact block sum of "
                "a shared 50 ms reference grid (50 divides 100/250/500/1000 exactly; the resolution grids "
                "are NOT mutually nested since 250 does not divide 100) for every unit and every window"
            ),
            "nonfinite_zero_tolerance": (
                "any nonfinite fit or EM nonconvergence voids only that arm/window, quarantine isolation, "
                "never silent retry"
            ),
            "overwrite_guard": "existing archive refuses execution; atomic write",
        },
        "artifacts": {
            "protocol": "results/magi_hg/m5a_coarse_graining_v1_protocol.json",
            "results": "results/magi_hg/m5a_coarse_graining_v1_results.json",
        },
        "not_done": [
            "no new downloads of any data",
            "no new animal enrollment; no panel reselection",
            "no free-generation promotion, no behavioral causality, no online acquisition",
            "no rSLDS/full SLDS (M5-B), no Bayesian nonparametric regime inference",
            "no per-animal per-resolution hyperparameter tuning",
        ],
        "created_utc": created_utc or datetime.now(timezone.utc).isoformat(),
    }
    return protocol


def _patch_runner_sha(runner_path: Path, new_sha: str) -> None:
    src = Path(runner_path).read_text(encoding="utf-8")
    new_src, n_sub = re.subn(
        r'PROTOCOL_SHA256 = (?:"[0-9a-f]{64}"|"__PENDING_FREEZE__")',
        f'PROTOCOL_SHA256 = "{new_sha}"',
        src,
        count=1,
    )
    if n_sub != 1:
        raise ValueError(f"PROTOCOL_SHA256 substitution count {n_sub} != 1 in {runner_path}")
    Path(runner_path).write_text(new_src, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--created-utc", default=None)
    ap.add_argument("--write", action="store_true", help="write protocol JSON and patch runner PROTOCOL_SHA256")
    args = ap.parse_args()

    protocol = build_protocol(created_utc=args.created_utc)
    payload = json.dumps(protocol, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"[M5-A-freeze] protocol sha256 = {digest}")
    if not args.write:
        print("[M5-A-freeze] dry run: nothing written")
        return
    if DEFAULT_PROTOCOL.exists():
        raise FileExistsError(f"protocol already exists (frozen artifacts are immutable): {DEFAULT_PROTOCOL}")
    if not DEFAULT_RUNNER.exists():
        raise FileNotFoundError(f"runner must exist before --write so its SHA pin can be patched: {DEFAULT_RUNNER}")
    DEFAULT_PROTOCOL.write_text(payload, encoding="utf-8")
    _patch_runner_sha(DEFAULT_RUNNER, digest)
    print(f"[M5-A-freeze] wrote {DEFAULT_PROTOCOL}; patched {DEFAULT_RUNNER}")


if __name__ == "__main__":
    main()
