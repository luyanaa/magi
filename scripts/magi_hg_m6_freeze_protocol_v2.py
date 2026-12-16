"""Generate / freeze the MAGI-HG M6-0 count-observation-law (Count LDS) protocol.

Default mode is a dry run: builds the protocol in memory, prints its SHA-256,
and writes neither the protocol JSON nor the runner SHA pin.  Pass ``--write``
to write the protocol file byte-deterministically and patch
``PROTOCOL_SHA256`` in the M6-0 runner (runner must exist first).

Usage:
    .venv/bin/python scripts/magi_hg_m6_freeze_protocol.py
    .venv/bin/python scripts/magi_hg_m6_freeze_protocol.py --write
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/m6_count_lds_v2_protocol.json"
DEFAULT_RUNNER = ROOT / "experiments/magi_hg_round/m6_count_lds_v2.py"
DEFAULT_PLDS = ROOT / "experiments/magi_hg_round/m6_plds.py"
DEFAULT_BASE = ROOT / "results/magi_hg/m0_ibl_v1_protocol.json"
DEFAULT_MS_PROTOCOL = ROOT / "results/magi_hg/m4_ibl_multiscale_v1_protocol.json"
DEFAULT_FF_PROTOCOL = ROOT / "results/magi_hg/m4_ibl_fit_first_v1_protocol.json"
DEFAULT_DESIGN_DOC = ROOT / "docs/MAGI_HG_M6_0_COUNT_LDS_DESIGN.zh-CN.md"
DEFAULT_DIRECTION = ROOT / "docs/MAGI_HG_DIRECTION_FREEZE_M6_INTERFACE.zh-CN.md"


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(Path(path).resolve())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Frozen candidate identities: census ranks 37-44 at the inherited gate
# (>=15 gross units/region in both Isocortex+TH), reproduced offline from the
# frozen registry rules with zero network access.  All eight are never
# nominated, never signal-opened in any prior experiment.
CANDIDATES = [
    {"rank": 37, "subject": "CSHL045", "lab": "churchlandlab", "probe_name": "probe00",
     "eid": "034e726f-b35f-41e0-8d6c-a22cc32391fb", "pid": "8fbfa285-d721-4a1a-8c18-f36652c17909",
     "gross_units": [19, 30]},
    {"rank": 38, "subject": "ZM_1897", "lab": "mainenlab", "probe_name": "probe00",
     "eid": "dd4da095-4a99-4bf3-9727-f735077dba66", "pid": "8f2e16c4-893b-4f8f-bfb2-94fa452710ec",
     "gross_units": [19, 95]},
    {"rank": 39, "subject": "CSH_ZAD_025", "lab": "zadorlab", "probe_name": "probe00",
     "eid": "c557324b-b95d-414c-888f-6ee1329a2329", "pid": "d8dae4d0-e11d-4b4d-8bd9-103c13491eb7",
     "gross_units": [67, 18]},
    {"rank": 40, "subject": "CSH_ZAD_026", "lab": "zadorlab", "probe_name": "probe00",
     "eid": "15763234-d21e-491f-a01b-1238eb96d389", "pid": "8ca1a850-26ef-42be-8b28-c2e2d12f06d6",
     "gross_units": [18, 133]},
    {"rank": 41, "subject": "CSHL053", "lab": "churchlandlab", "probe_name": "probe00",
     "eid": "0deb75fb-9088-42d9-b744-012fb8fc4afb", "pid": "188fe7d5-fd1c-494f-88bc-672d77b9779e",
     "gross_units": [34, 17]},
    {"rank": 42, "subject": "PL050", "lab": "hausserlab", "probe_name": "probe00",
     "eid": "0cf6d255-8f2f-463e-84fb-c54bacb79f51", "pid": "c5b9e063-f640-4936-b851-f7602cb6659b",
     "gross_units": [24, 17]},
    {"rank": 43, "subject": "KS043", "lab": "cortexlab", "probe_name": "probe01",
     "eid": "9468fa93-21ae-4984-955c-e8402e280c83", "pid": "0c42a3d2-beb7-4b7b-a9b5-1eea6c51e1f4",
     "gross_units": [40, 16]},
    {"rank": 44, "subject": "UCLA048", "lab": "churchlandlab_ucla", "probe_name": "probe00",
     "eid": "dc962048-89bb-4e6a-96a9-b062a2be1426", "pid": "ee3345e6-540d-4cea-9e4a-7f1b2fb9a4e4",
     "gross_units": [33, 15]},
]

# 36 excluded identities: 18 previously signal-opened (frozen in
# m4_ibl_multiscale_v1_protocol.json excluded_identities) + 12
# multiscale-nominated + 6 fit-first-nominated.  The fit-first six are excluded
# conservatively despite being nominally signal-unopened: their identities are
# frozen inside the fit-first protocol and reuse would entangle M6-0 with that
# experiment; ibl_witten_13's ap_meta ambiguity is unresolved.
EXCLUDED_SUBJECTS = sorted([
    # 18 previously used
    "CSHL052", "CSHL058", "CSH_ZAD_019", "CSH_ZAD_029", "DY_010", "DY_020",
    "KS023", "KS094", "MFD_07", "MFD_09", "UCLA006", "UCLA034", "UCLA037",
    "ZFM-01935", "ZFM-01936", "ZFM-02373", "ZM_2240", "ZM_2241",
    # 12 multiscale-nominated
    "KS096", "CSHL059", "UCLA036", "SWC_054", "DY_014", "KS044",
    "CSHL055", "KS051", "NYU-48", "UCLA015", "DY_008", "DY_011",
    # 6 fit-first-nominated
    "ZFM-01576", "ibl_witten_18", "DY_018", "ZFM-02368", "CSHL049", "ibl_witten_13",
])


def build_protocol(created_utc: str | None = None) -> dict:
    ms_protocol = json.loads(DEFAULT_MS_PROTOCOL.read_text(encoding="utf-8"))
    base_pin = ms_protocol["sources"]["base"]

    ms_nominated = [c["subject"] for c in ms_protocol["candidates_in_order"]]
    ff_protocol = json.loads(DEFAULT_FF_PROTOCOL.read_text(encoding="utf-8"))
    ff_nominated = [c["subject"] for c in ff_protocol["candidates"]]
    prior = [e["subject"] for e in ms_protocol["excluded_identities"]]
    if sorted(prior + ms_nominated + ff_nominated) != EXCLUDED_SUBJECTS:
        raise ValueError("Exclusion set drifted from the frozen parent protocols")

    protocol = {
        "schema": "magi_hg.m6_count_lds.protocol.v2",
        "status": "locked_before_empirical_m6_execution",
        "question": (
            "On six NEW never-opened IBL mice (census ranks 37-44 in frozen order, first six passing "
            "engineering AND fit-support gates), does a discrete count observation law beat a Gaussian "
            "observation law when the latent dynamical structure is held fixed (linear latent LDS, k=4)? "
            "Primary endpoint: mean per-animal paired delta NLL (Poisson-arm minus Gaussian-arm) of 1 s "
            "open-loop predictive count distributions, causal-filtered at frozen origins 120..167 s on "
            "50 ms bins, proper log-scored on the non-negative integer lattice. Negative delta means the "
            "count arm predicts better. scored=false, no_promotion."
        ),
        "promotion": "none",
        "scored": False,
        "inputs": {
            "base": base_pin,
            "multiscale_protocol": {"path": _rel(DEFAULT_MS_PROTOCOL), "sha256": _sha_file(DEFAULT_MS_PROTOCOL)},
            "fit_first_protocol": {"path": _rel(DEFAULT_FF_PROTOCOL), "sha256": _sha_file(DEFAULT_FF_PROTOCOL)},
            "design_doc": {"path": _rel(DEFAULT_DESIGN_DOC), "sha256": _sha_file(DEFAULT_DESIGN_DOC)},
            "direction_freeze": {"path": _rel(DEFAULT_DIRECTION), "sha256": _sha_file(DEFAULT_DIRECTION)},
            "runner_sha256_prefreeze": _sha_file(DEFAULT_RUNNER),
            "plds_module_sha256_prefreeze": _sha_file(DEFAULT_PLDS) if DEFAULT_PLDS.exists() else None,
        },
        "candidates": CANDIDATES,
        "excluded_subjects": EXCLUDED_SUBJECTS,
        "cohort_rule": (
            "Screen all eight candidates in frozen ascending-rank order (metadata only, zero signal "
            "events). The first six passing the engineering gates (AP RMS proxy, bpod clock gate, AP "
            "anchor coverage of [0,180)s, identity sidecar verification, projected-bytes cap) enter the "
            "custodian stage. The custodian applies the fit-support gate: at least 10 qualified units "
            "per region with at least 10 spikes in the fit span [0,110)s. The first six passing BOTH "
            "gates form the cohort; ranks 7-8 are the frozen reserve, never examined beyond the "
            "frozen-order admission ledger. Zero replacement, zero re-picking after any failure."
        ),
        "enrollment": {
            "registry_distinct_mouse_rank_limit": 139,
            "required_targets": 6,
            "reserve_targets": 2,
            "regions": ["Isocortex", "TH"],
            "units_per_region": 10,
            "units_per_region_min": 10,
            "ap_amplitude_rms_proxy_min": 3.0,
            "fit_min_spikes_per_unit": 10,
            "min_complete_trials_per_phase": 20,
            "window_note": (
                "units_per_region=10 is the M6-0 relaxed support gate (design doc declared relaxation "
                "from the multiscale 20). ALL qualified units passing fit-support are used per region; "
                "no fixed truncation, so unit counts vary per animal."
            ),
        },
        "data_interface": {
            "window_s_half_open": [0, 180],
            "fit_end_s": 110,
            "embargo_s_half_open": [110, 120],
            "eval_origins_s": list(range(120, 168)),
            "horizon_s": 1.0,
            "bin_ms": 50,
            "bins_per_second": 20,
            "fit_bins": 2200,
            "eval_bins_including_embargo": 1400,
            "binning": (
                "exact half-open 50 ms bins over [0,180)s; bin b covers [b*0.05, (b+1)*0.05) session "
                "seconds. Per-unit conservation invariant: bin counts sum exactly equals the number of "
                "clipped spike events per unit; verified at custodian time for fit and eval artifacts "
                "separately."
            ),
            "artifact_split": (
                "fit artifact = bins [0,2200) covering [0,110)s; eval artifact = bins [0,1400) covering "
                "[110,180)s. The eval artifact includes the embargo span because causal filtering at "
                "origin O may consume counts in [110,O) as history; those counts are causally legal but "
                "must remain sealed until scoring. The fit stage never opens eval bytes."
            ),
        },
        "model": {
            "latent_k": 4,
            "latent_dynamics": "z_{t+1} = A z_t + w_t, w_t ~ N(0, Q), z_0 ~ N(mu0, V0)",
            "arms": {
                "G": (
                    "Gaussian observation y = C z + b + eps, eps ~ N(0, diag(R)), on raw counts; exact "
                    "Kalman-smoother EM; predictive count distribution = exact Gaussian predictive "
                    "marginal per unit discretized onto the non-negative integer lattice by integrating "
                    "over [n-0.5, n+0.5) with n=0 integrated from -inf. This is the frozen proper-scoring "
                    "interface."
                ),
                "P": (
                    "Poisson observation N_i | z ~ Poisson(dt * exp(c_i^T z + b_i)); Laplace-EM in "
                    "experiments/magi_hg_round/m6_plds.py; predictive count pmf by Monte-Carlo mixture "
                    "over the Laplace-filtered latent, 256 draws, frozen per-origin seeds."
                ),
                "NB": (
                    "Negative-binomial observation with mean dt*exp(c_i^T z + b_i) and per-unit "
                    "overdispersion; same Laplace-EM machinery as P."
                ),
                "H0": (
                    "homogeneous-Poisson baseline: constant per-unit rate = mean fit-window count rate; "
                    "no latent state. Endpoints P/NB minus H0 measure latent dynamical value."
                ),
            },
        },
        "estimation": {
            "em_max_iterations": 50,
            "em_rel_tol": 1e-5,
            "n_inits": 2,
            "jitter_seed_base": 20261216,
            "init_rule": (
                "two deterministic initializations (moment initialization plus frozen-seed jitter), "
                "select higher fit-window log-likelihood; identical across animals within an arm."
            ),
        },
        "simulation_gate": {
            "seed": 60501,
            "T": 2200,
            "n_units": 60,
            "min_subspace_abs_corr": 0.8,
            "min_recovered_dims": 3,
            "rule": (
                "synthetic PLDS ground truth (k=4, T=2200, 60 units, rates log-spread 0.5-30 Hz, "
                "dt=0.05). Gate passes iff: (a) PLDS fit bitwise deterministic under identical inputs; "
                "(b) Gaussian exact-EM log-likelihood finite and non-decreasing-terminating; (c) fitted "
                "latent subspace recovers at least 3 of 4 dimensions at absolute correlation >= 0.8 "
                "after linear alignment; (d) predictive pmf rows normalized within 1e-9. Gate failure "
                "terminates the experiment as an implementation-failure negative report; the failure "
                "is archived with the same evidentiary weight as any outcome."
            ),
        },
        "scoring": {
            "mc_seed_base": 90601,
            "mc_draws": 256,
            "n_grid_max": 200,
            "count_capping": (
                "observed counts n > n_grid_max are scored at the lattice cap; pmf rows renormalized. "
                "At 50 ms bins and <= 133 gross units per region the cap is rarely reached; hits are "
                "counted and reported per animal."
            ),
            "causality": (
                "at each frozen origin O the filter consumes only counts in bins strictly before O "
                "([0,O) absolute); the 1 s horizon rows [O, O+1) are never filtered. The embargo span "
                "[110,120) is usable as filter history but never scored."
            ),
            "causal_memoization": (
                "implementation note: the causal per-origin filtered states are computed by a single "
                "deterministic forward pass over the longest required history; the state at any row is "
                "the exact result of filtering exactly that row's prefix (identical arithmetic sequence), "
                "so slicing it per origin is semantically identical to independent refiltering. One "
                "redundant covariance re-symmetrization at the handoff introduces at most machine-epsilon "
                "(~1e-16) differences versus literal refiltering, orders below the Monte-Carlo predictive "
                "noise; repeated-call bitwise determinism is unaffected and gate-verified."
            ),
            "pairing": "per-animal paired deltas over identical origins, units and horizon bins",
        },
        "decision": {
            "primary_endpoint": "mean per-animal delta NLL (P minus G), averaged over origins, units, horizon bins",
            "rule": (
                "Poisson observation law supported iff one-sided Wilcoxon signed-rank p <= 0.05 across "
                "animals on per-animal mean delta NLL (P-G) being negative AND at least 5 of 6 animals "
                "have negative mean delta. Gaussian supported iff the mirror-image criteria hold with "
                "positive deltas. Otherwise indecisive; archived as-is with the same evidentiary weight."
            ),
            "secondary_endpoints": {
                "NB_minus_P": "overdispersion necessity, descriptive with same Wilcoxon template",
                "P_minus_H0": "latent dynamical value of the count arm, descriptive",
            },
            "sensitivities": [
                {"name": "bin250", "change": "250 ms bins (exact block sums of the sealed 50 ms grid); horizons in 4 bins; arms refit"},
                {"name": "k2", "change": "latent dimensionality 2 instead of 4; arms refit"},
            ],
        },
        "isolation": {
            "custodial_architecture": (
                "The custodian stage is the only pipeline stage touching raw IBL bytes. It decodes the "
                "planned byte ranges once per animal, applies exact half-open binning, verifies per-unit "
                "count conservation, emits the sealed fit/eval artifacts, and registers SHA-256 of both "
                "before any fit. The analysis (fit) stage reads only the fit artifact. The eval artifact "
                "SHA is frozen as a seal at emission; scoring opens it only after every fit artifact is "
                "written. This is process-level custodial isolation: strictly stronger than the "
                "process-internal masking used in the scored multiscale experiments, honestly weaker "
                "than byte-physical isolation, which is structurally impossible for passingSpikes.table "
                "at any window choice (M4 blocker root cause)."
            ),
            "no_signal_before_freeze": (
                "zero spike events of any M6-0 candidate were opened before this protocol freeze; the "
                "screen stage is metadata-only (manifest listings, footer probe, row-group time "
                "statistics, quality sidecars)."
            ),
            "general": (
                "Do not read, hash, rerun, or modify Blind-6, salt, taxis, human imagery/metadata, "
                "Kondo signals, stimulation files, or historical experiments. No full sorted file, no "
                "new insertion or frozen subject substitution, no observed score during intake, no "
                "credentials, no write access to the public bucket."
            ),
        },
        "transport": {
            "cache_dir_name": "ibl-m6-count-lds-v1",
            "screen_max_http_gets": 400,
            "screen_max_total_bytes": 268435456,
            "max_sort_logical_object_bytes": 536870912,
            "max_footer_bytes": 8388608,
            "max_projected_bytes_per_target": 67108864,
            "socket_timeout_s": 22,
            "rule": (
                "Anonymous read-only official bucket; per-candidate byte-range projection only "
                "(times/samples/clusters columns of the row groups covering [0,180)s, typically row "
                "group 0, ~14 MB per animal). One transient pre-response retry inherited; no "
                "post-response fallback; no AP/LFP payload beyond the quality sidecars required by the "
                "engineering gates."
            ),
        },
        "runtime_note": (
            "single-runtime execution: all fitting, scoring and endpoint computation on the same host "
            "Python runtime (.venv). Cross-architecture bitwise comparison of floating-point fits is "
            "downgraded to tolerance checks; same-runtime bitwise determinism remains the frozen "
            "invariant for repeated runs of identical inputs."
        ),
        "execution_revisions": [
            (
                "Window redesign relative to design doc section 4: the design anticipated a fit window "
                "inside a [0,600)s intake; implementation uses a single fixed [0,180)s intake window "
                "(fit bins [0,110), embargo [110,120), origins 120..167 with 1 s horizons requiring "
                "data to 168 s < 180 s). Rationale: intake simplicity and uniform machinery; declared "
                "here before freeze."
            ),
            (
                "Behavior/trial coverage is recorded in the admission ledger but NOT gated: M6-0 uses "
                "no trial structure. The bpod clock gate and AP-anchor coverage of the fixed window "
                "are retained as engineering gates."
            ),
            (
                "V2 PRE-EXECUTION REPAIR, declared before any custodian/fit/score execution. The v1 "
                "protocol (results/magi_hg/m6_count_lds_v1_protocol.json, sha256 "
                "efd5b40ee97117ffecf125f8414edadf04ee5b7386cb18e1c964340a9630c740) was frozen and its "
                "screen stage was executed once; every one of the eight frozen candidates was rejected. "
                "Forensic audit against cached bytes and direct range-reads of the published objects "
                "proved three v1 implementation defects rather than cohort quality failures: "
                "(1) v1 required the first spike of the first row group to occur within 1 microsecond "
                "of session start -- a nonsense criterion conflating spike sparsity with coverage; "
                "passingSpikes row groups are time-sorted (empirically verified on CSH_ZAD_025 rg0/rg1: "
                "monotonic non-decreasing within and across group boundaries), so the minimal prefix of "
                "row groups whose upper time bounds reach 180 s is complete BY CONSTRUCTION for a "
                "time-sorted file, and decode-time orderedness checks re-assert this invariant; the "
                "check is removed in v2. "
                "(2) the wheel/trial sidecars are irrelevant to M6-0 yet could block admission through "
                "inherited size caps (CSHL053); wheel sidecars are now optional -- fetched and audited "
                "when present, null-recorded when absent or oversized. "
                "(3) the AP-anchor lower-bound check had zero tolerance, rejecting sessions whose first "
                "sync knot sits microseconds after session start (KS043 at +2.5 us); v2 admits a "
                "protocol-declared half-bin (25 ms) lower-anchor slack: spikes in the unverified "
                "sub-25-ms prefix use extrapolated mapping, bounded to at most 0.014% of the window "
                "and confined to the first bin; the upper bound remains strict (no extrapolation past "
                "the final knot). "
                "The v1 screen outcome (results/magi_hg/m6_count_lds_v1_admission.json) is archived "
                "unchanged as evidence of the aborted v1 execution; v1 produced zero signal decoding, "
                "zero fits, zero scores. Genuinely failing candidates remain failures under v2: "
                "CSHL045 and ZM_1897 carry degenerate two-knot identity sync anchors [[0,0],[1,1]] "
                "(published file sha256-verified) and cannot anchor-cover any window -- a data-quality "
                "rejection, not a runner defect."
            ),
        ],
        "artifacts": {
            "protocol": "results/magi_hg/m6_count_lds_v2_protocol.json",
            "admission": "results/magi_hg/m6_count_lds_v2_admission.json",
            "custodian": "results/magi_hg/m6_count_lds_v2_custodian.json",
            "fit": "results/magi_hg/m6_count_lds_v2_fit.json",
            "results": "results/magi_hg/m6_count_lds_v2_results.json",
            "sealed_counts": "artifacts/magi_hg/m6_count_lds_v2/",
        },
        "not_done": [
            "no switching or nonlinear latent dynamics (M6-3/M6-1 scope, downstream)",
            "no cross-animal shared latent structure",
            "no free-generation promotion, no behavioral causality claims",
            "no per-animal hyperparameter tuning",
            "no use of the 36 excluded identities for any purpose",
        ],
        "created_utc": created_utc or datetime.now(timezone.utc).isoformat(),
    }
    return protocol


def _patch_runner_sha(runner_path: Path, new_sha: str) -> None:
    src = Path(runner_path).read_text(encoding="utf-8")
    new_src, n_sub = re.subn(
        r'PROTOCOL_SHA256 = (?:"[0-9a-f]{64}"|"__PENDING_FREEZE__"|"0"\s*\*\s*64)',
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
    print(f"[M6-freeze] protocol sha256 = {digest}")
    if not args.write:
        print("[M6-freeze] dry run: nothing written")
        return
    if DEFAULT_PROTOCOL.exists():
        raise FileExistsError(f"protocol already exists (frozen artifacts are immutable): {DEFAULT_PROTOCOL}")
    if not DEFAULT_RUNNER.exists():
        raise FileNotFoundError(f"runner must exist before --write: {DEFAULT_RUNNER}")
    DEFAULT_PROTOCOL.write_text(payload, encoding="utf-8")
    _patch_runner_sha(DEFAULT_RUNNER, digest)
    print(f"[M6-freeze] wrote {DEFAULT_PROTOCOL}; patched {DEFAULT_RUNNER}")


if __name__ == "__main__":
    main()
