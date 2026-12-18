"""Freeze protocol for MAGI-HG P1 joint shared-state + drift identifiability.

Reads only frozen artifacts/design doc/templates; writes the new protocol JSON.
No archived files are modified. Run from repo root with PYTHONPATH="$(pwd)".
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = "results/magi_hg/p1_joint_drift_identifiability_protocol.json"
FREEZE_SCRIPT = "scripts/magi_hg_p1_joint_drift_identifiability_freeze_protocol.py"
DESIGN_DOC = "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md"
ERRATA = "docs/MAGI_HG_P2_OBSERVATION_SCALING_ERRATUM.zh-CN.md"
ERRATA_V2 = "docs/MAGI_HG_P2_OBSERVATION_SCALING_ERRATUM_V2.zh-CN.md"
P1_EXTERNAL_PROTOCOL = "results/magi_hg/p1_external_mouse_replication_protocol.json"
P1_EXTERNAL_SCORE = "results/magi_hg/p1_external_mouse_replication_score.json"
P1_EXTERNAL_CELL_DIR = "results/magi_hg/p1_external_mouse_replication_cells"
P1_JOINT_STOCHASTIC_PROTOCOL = "results/magi_hg/p1_joint_stochastic_realization_protocol.json"
TEMPLATES_PATH = "results/magi_hg/p1_joint_drift_identifiability_templates.json"
MODEL_PATH = "experiments/magi_hg_round/p1_joint_drift_model.py"
P0A_PROTOCOL = "results/magi_hg/p0a_moment_audit_protocol.json"
P0B_PROTOCOL = "results/magi_hg/p0b_distribution_ablation_protocol.json"
P0B_RESULTS_DOC = "docs/MAGI_HG_P0B_DISTRIBUTION_ABLATION_RESULTS.zh-CN.md"
P0C_PROTOCOL = "results/magi_hg/p0c_high_dim_repair_protocol.json"

UPSTREAM_ARTIFACTS = [
    "experiments/magi_hg_round/launch_contract.py",
    "experiments/magi_hg_round/m0_ibl.py",
    "experiments/magi_hg_round/m0_ibl_ranges.py",
    "experiments/magi_hg_round/m0_ibl_sources.py",
    "experiments/magi_hg_round/m1_ibl_temporal.py",
    "experiments/magi_hg_round/m2_ibl_loao_v2.py",
    "experiments/magi_hg_round/m2_ibl_v3_replay.py",
    "experiments/magi_hg_round/m2_ibl_v3_screen.py",
    "experiments/magi_hg_round/m3_ibl_abc_neural.py",
    "experiments/magi_hg_round/m3_ibl_launch.py",
    "experiments/magi_hg_round/m3_ibl_short_assay.py",
    "experiments/magi_hg_round/m3_ibl_short_replication.py",
    "experiments/magi_hg_round/m6_1a_machinery_v3.py",
    "experiments/magi_hg_round/m6_count_lds_v3.py",
    "experiments/magi_hg_round/m6_plds.py",
    "experiments/magi_hg_round/p2_cosmoothing.py",
    "experiments/magi_hg_round/p2_obs_scaling.py",
    "experiments/magi_hg_round/p1_external_mouse_replication.py",
    "results/magi_hg/m0_ibl_v1_protocol.json",
    "results/magi_hg/m3_ibl_short_replication_v1_protocol.json",
    "results/magi_hg/m3_ibl_short_replication_v1_results.json",
    "results/magi_hg/m3_ibl_short_replication_v1_split.json",
]

ANIMALS = ("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")
PRIORITY_ANIMALS = ("CSH_ZAD_029", "KS094")
PROBES = (12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)
POOL = (1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24, 25, 27,
        28, 29, 31, 32, 33, 34, 36, 37, 38, 39)
TRUTHS = ("T_SHARED", "T_IND_OU", "T_SHARED_OU", "T_SHARED_RW")
BIN_MS = 250
DT = 0.25
TOTAL_BINS = 720
FIT_BINS = 440
EVAL_BINS = 280
K_LATENT = 4
LAGS = 4
ETA_CLIP = 40.0
PHI_GRID = (0.70, 0.80, 0.88, 0.93, 0.96)
TAU_GRID = (0.6, 0.7, 0.8, 0.9, 1.0)
RW_GRID = (0.02, 0.03, 0.045, 0.06, 0.08)
SEED_PREFIX = "magi_hg.p1_joint_drift_identifiability.v1|"
PHI_MAX = 0.995
SIGMA2_FLOOR = 1e-4
V0_FLOOR = 1e-4
SPECTRAL_CAP = 0.995
SPEC_RIDGE = 1e-3
RIDGE = 1e-6
M_INNER = 15
M_TOL = 1e-7
E_STEP_MAX_NEWTON = 50
E_STEP_TOL = 1e-8
MAX_NEWTON = 40
NEWTON_TOL = 1e-8
MAX_ITERATIONS = 40
REL_TOL = 1e-7
COORD_ITERS = 25
PLUGIN_ITERS = 50
NULL_ITERS = 60
SHARED_ONLY_EM_CFG = {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}
ESTIMATOR_CFG = {
    "max_iterations": MAX_ITERATIONS,
    "rel_tol": REL_TOL,
    "ridge": RIDGE,
    "spectral_cap": SPECTRAL_CAP,
    "phi_max": PHI_MAX,
    "sigma2_floor": SIGMA2_FLOOR,
    "v0_floor": V0_FLOOR,
    "m_inner": M_INNER,
    "m_tol": M_TOL,
    "e_step_max_newton": E_STEP_MAX_NEWTON,
    "e_step_tol": E_STEP_TOL,
    "null_iters": NULL_ITERS,
    "spec_ridge": SPEC_RIDGE,
    "coord_iters": COORD_ITERS,
    "plugin_iters": PLUGIN_ITERS,
    "max_newton": MAX_NEWTON,
    "newton_tol": NEWTON_TOL,
}
PHI_CAP_THRESHOLD = 0.99
DD0 = 0.0
VAR_FLOOR = 1e-30
LYAPUNOV_Q_FLOOR = 1e-12
SPECTRAL_TOL = 1e-9
ALLOWED_COORD_STOPS = ("max_coord", "rel_tol", "no_improvement")

EXPECTED_SHA = {
    DESIGN_DOC: "71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc",
    ERRATA: "be1620f7d513fd9e51ff2295e4b739632bd4902adbe335a7af0871e8ffcb83d3",
    ERRATA_V2: "9823021c2d97afd0826323773433ec0a963182d8a1bc9afd722e9580b8baf492",
    P1_EXTERNAL_PROTOCOL: "d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941",
    P1_EXTERNAL_SCORE: "00c66d3f5435ae128a2f1fe694de1a465820ffd35f473a0c2fc7539bb15bc2b2",
    P1_JOINT_STOCHASTIC_PROTOCOL: "7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b",
    TEMPLATES_PATH: "f6aa2e135927ff9f708b88d6e4548a3222bc075d1de35ef6d57eadf24d1b3571",
    MODEL_PATH: "55d0e7130f0f13ebd66f870dc0782e775397cc03294f886b21b1f4ccf3274f98",
    "results/magi_hg/p1_external_mouse_replication_cells/ZM_2240_external_mouse_replication_cell.json":
        "3b6bcfa0b2d32f617543d8f3713c166be003c2ba2636f8bc522eae445f7dbfac",
    "results/magi_hg/p1_external_mouse_replication_cells/ZFM-02373_external_mouse_replication_cell.json":
        "d63a31ed16b6deec04b92893ed41df9e083999cf3708856573f03518d9069cf5",
    "results/magi_hg/p1_external_mouse_replication_cells/UCLA034_external_mouse_replication_cell.json":
        "3bf9fa645eaf365c8d4ef19feea5deaa175eacead767027e3c2bd3544ae4a675",
    "results/magi_hg/p1_external_mouse_replication_cells/ZM_2241_external_mouse_replication_cell.json":
        "af19586f40e7fbac977b52f689a14cabd8794ce3afa738a504fa677c80ee139a",
    "results/magi_hg/p1_external_mouse_replication_cells/CSH_ZAD_029_external_mouse_replication_cell.json":
        "b654630ab2d79b1b47fd06fb4e08b130b03593cc6c0f490cc3846f4c476203b5",
    "results/magi_hg/p1_external_mouse_replication_cells/KS094_external_mouse_replication_cell.json":
        "4736b4004fddbb85034efa18c31bced3c54b61cdde3da0a42047492a3d86db05",
    P0A_PROTOCOL: "3dc389e039227463b7fb0fd6425478fbe217019456a5dfd2ef18f0aa4dd922b5",
    P0B_PROTOCOL: "cf9e1ea926edcef853ee285572745e8cdaec7a4417cded02fbfaa96786adcebc",
    P0C_PROTOCOL: "9faad729a0054009bdf38e891823cc89f844e641e4961ec459055df37366030e",
    P0B_RESULTS_DOC: "b2ab8036cfe4d0a29f65eecb2d83ca3d5603615ba5836289b12e80dae0f096db",
}


def _sha(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main() -> None:
    refs_paths = list(UPSTREAM_ARTIFACTS) + [
        DESIGN_DOC, ERRATA, ERRATA_V2, P1_EXTERNAL_PROTOCOL, P1_EXTERNAL_SCORE,
        P1_JOINT_STOCHASTIC_PROTOCOL, TEMPLATES_PATH, MODEL_PATH,
        P0A_PROTOCOL, P0B_PROTOCOL, P0B_RESULTS_DOC, P0C_PROTOCOL,
        FREEZE_SCRIPT,
    ] + [
        f"{P1_EXTERNAL_CELL_DIR}/{a}_external_mouse_replication_cell.json"
        for a in ANIMALS
    ]
    refs = {}
    for rel in refs_paths:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(rel)
        sha = _sha(rel)
        if rel in EXPECTED_SHA and sha != EXPECTED_SHA[rel]:
            raise RuntimeError(f"reference SHA mismatch: {rel}: {sha} != {EXPECTED_SHA[rel]}")
        refs[rel] = sha
    design_sha = _sha(DESIGN_DOC)
    refs[DESIGN_DOC] = design_sha

    tpl_raw = json.loads((ROOT / TEMPLATES_PATH).read_text(encoding="utf-8"))
    if tpl_raw.get("schema") != "magi_hg.p1_joint_drift_identifiability.templates.v1":
        raise RuntimeError("templates schema mismatch")
    if tpl_raw.get("scored") is not False or tpl_raw.get("promotion") != "none":
        raise RuntimeError("templates flags mismatch")
    if tpl_raw.get("source_protocol") != P1_EXTERNAL_PROTOCOL:
        raise RuntimeError("templates source_protocol mismatch")
    if tpl_raw.get("source_protocol_sha256") != refs[P1_EXTERNAL_PROTOCOL]:
        raise RuntimeError("templates source_protocol_sha256 mismatch")
    if tuple(tpl_raw.get("animals_order", [])) != ANIMALS:
        raise RuntimeError("templates animals_order mismatch")
    animals = {}
    for animal in ANIMALS:
        cell_rel = f"{P1_EXTERNAL_CELL_DIR}/{animal}_external_mouse_replication_cell.json"
        cell = json.loads((ROOT / cell_rel).read_text(encoding="utf-8"))
        ver = tpl_raw["templates"][animal]["verification"]
        if ver["source_cell"] != cell_rel or ver["source_cell_sha256"] != refs[cell_rel]:
            raise RuntimeError(f"template cell binding mismatch: {animal}")
        mf = cell["model_full"]
        counts_sha = cell["source"]["counts_sha256"]
        if ver["counts_sha256"] != counts_sha:
            raise RuntimeError(f"template counts_sha256 mismatch: {animal}")
        if cell.get("scored") is not False or cell.get("promotion") != "none":
            raise RuntimeError(f"P1 external cell flags mismatch: {animal}")
        if int(mf["seed"]) != int(ver["fit_seed_archived"]):
            raise RuntimeError(f"fit seed mismatch: {animal}")
        if float(mf["fit_loglik_laplace"]) != float(ver["fit_loglik_laplace_archived"]):
            raise RuntimeError(f"fit loglik mismatch: {animal}")
        if int(mf["em_iterations"]) != int(ver["em_iterations_archived"]):
            raise RuntimeError(f"em_iterations mismatch: {animal}")
        if float(mf["spectral_radius_A"]) != float(ver["spectral_radius_A_archived"]):
            raise RuntimeError(f"spectral_radius_A mismatch: {animal}")
        base = tpl_raw["templates"][animal]["base"]
        shared = tpl_raw["templates"][animal]["shared"]
        if len(base) != 40 or len(shared) != 720 or len(shared[0]) != 40:
            raise RuntimeError(f"template shape mismatch: {animal}")
        if abs(min(base) - ver["base_min"]) > 0 or abs(max(base) - ver["base_max"]) > 0:
            raise RuntimeError(f"template base range mismatch: {animal}")
        smin = min(min(row) for row in shared)
        smax = max(max(row) for row in shared)
        if abs(smin - ver["shared_min"]) > 0 or abs(smax - ver["shared_max"]) > 0:
            raise RuntimeError(f"template shared range mismatch: {animal}")
        animals[animal] = {
            "source_cell": cell_rel,
            "source_cell_sha256": refs[cell_rel],
            "counts_sha256": counts_sha,
            "counts_shape": list(cell["source"]["counts_shape"]),
            "fit_loglik_laplace_archived": float(mf["fit_loglik_laplace"]),
            "em_iterations_archived": int(mf["em_iterations"]),
            "spectral_radius_A_archived": float(mf["spectral_radius_A"]),
            "fit_seed_archived": int(mf["seed"]),
            "base_min": float(ver["base_min"]),
            "base_max": float(ver["base_max"]),
            "shared_min": float(ver["shared_min"]),
            "shared_max": float(ver["shared_max"]),
            "shared_absmax": float(ver["shared_absmax"]),
            "template_base_shape": [40],
            "template_shared_shape": [720, 40],
        }

    gate_thresholds = {
        "structural": {
            "all_reported_scalars_finite": True,
            "spectral_radius_A_max": SPECTRAL_CAP + SPECTRAL_TOL,
            "phi_min": 0.0,
            "phi_max": PHI_MAX,
            "sigma2_min": SIGMA2_FLOOR,
            "v0_min": V0_FLOOR,
            "pool_units": len(POOL),
            "require_counts_sha256_match_template": True,
            "require_arrays_length_pool": True,
            "allowed_coord_stops": list(ALLOWED_COORD_STOPS),
            "coord_steps_max": COORD_ITERS,
            "require_converged": False,
            "require_shared_only_newton_finite": True,
            "require_joint_newton_finite": True,
        },
        "T_SHARED": {
            "per_animal": {
                "delta_ll_vs_drift_only_min": 300.0,
                "drift_share_med_max": 0.20,
                "phi_med_max": 0.35,
                "phi_cap_fraction_max": 0.10,
            },
            "cohort": {"n_animals": 6},
            "description": "纯共享真值不产生虚假独立漂移：联合似然显著高于纯独立漂移零模型，估计漂移份额与 phi 中位数低，饱和到 phi_max 的单元比例低；同时报告 llJ-llS，但不以其正负单独设门。",
        },
        "T_IND_OU": {
            "per_animal": {
                "delta_ll_vs_drift_only_max": 150.0,
                "delta_ll_vs_shared_only_min": 500.0,
                "drift_share_med_min": 0.45,
                "spurious_shared_fraction_med_max": 0.55,
                "phi_mae_max": 0.30,
            },
            "cohort": {
                "drift_share_med_median_min": 0.50,
                "phi_corr_median_min": 0.20,
                "n_phi_corr_ge_min": 4,
                "phi_corr_ge_threshold": 0.10,
            },
            "description": "纯独立 OU 真值不产生虚假共享潜态：联合似然相对纯独立漂移零模型的增益小；估计漂移份额中位数高、虚假共享份额低；漂移 phi 恢复在集合级方向正确（中位相关与至少4/6正相关）；仍报告残余虚假共享份额，不宣称其为0。",
        },
        "T_SHARED_OU": {
            "per_animal": {
                "delta_ll_vs_drift_only_min": 200.0,
                "delta_ll_vs_shared_only_min": 500.0,
                "drift_share_corr_min": 0.70,
                "drift_share_mae_max": 0.20,
                "phi_mae_max": 0.25,
            },
            "cohort": {
                "phi_corr_median_min": 0.15,
                "n_phi_corr_ge_min": 4,
                "phi_corr_ge_threshold": 0.05,
                "drift_share_corr_median_min": 0.80,
            },
            "description": "共享+OU 真值能分离共享与独立方差来源并恢复漂移相关：联合似然显著优于两零模型；逐单元漂移份额与拟合窗样本方差份额相关高且绝对误差低；phi 绝对误差低且在集合级方向正确。",
        },
        "T_SHARED_RW": {
            "per_animal": {
                "delta_ll_vs_drift_only_min": 200.0,
                "drift_share_overestimate_max": 0.15,
                "drift_share_med_max": 0.50,
            },
            "cohort": {
                "phi_med_median_min": 0.50,
            },
            "description": "共享+RW 真值报告非平稳辨识边界而不高估分离：联合似然优于纯独立漂移零模型；估计漂移份额中位数不超过拟合窗描述性样本方差份额+0.15且绝对值不虚高；不要求恢复 phi=1 或 phi_med 饱和，不要求 share_corr 为正，不以其 llJ-llS 大小设门；phi_med 仅要求集合中位体现高持续性；完整报告边界指标。",
        },
        "overall": {
            "require_all_four_truth_gates": True,
            "real_panel_joint_fit_authorized_only_if_all_four_pass": True,
            "real_panel_joint_fit_in_this_protocol": False,
        },
    }

    gates = {
        "G-PROTO": "protocol SHA equals PROTOCOL_SHA256 constant; schema, design SHA, reference_artifact SHA, template bindings, flags scored=false/promotion=none pass",
        "G-DATA": "frozen template artifact SHA and per-animal counts_sha256/counts_shape/source cell SHA/model_full archived fields match P1 external evidence; probes/pool partition 40 units; no raw data modified",
        "G-FIN": "all reported scalars and arrays finite; joint spectral_radius_A <= 0.995+1e-9; phi in [0,0.995]; sigma2>=1e-4; v0>=1e-4; pool arrays length 28",
        "G-OPT": "coordinate EM terminates in allowed stops {max_coord,rel_tol,no_improvement} with coord_steps<=25; converged is reported not gated; all reported opt/newton fields finite; shared-only and joint Laplace E-steps finite",
        "G-SHARED": "T_SHARED per-animal thresholds and cohort size pass (see gate_thresholds.T_SHARED)",
        "G-IND-OU": "T_IND_OU per-animal thresholds and cohort correlation/median thresholds pass (see gate_thresholds.T_IND_OU)",
        "G-SHARED-OU": "T_SHARED_OU per-animal thresholds and cohort correlation/median thresholds pass (see gate_thresholds.T_SHARED_OU)",
        "G-SHARED-RW": "T_SHARED_RW per-animal thresholds and cohort phi_med median pass (see gate_thresholds.T_SHARED_RW)",
        "G-ALL": "all four truth gates pass on all 24 cells; otherwise all_four_truth_gates_pass=false and real_panel_joint_fit_authorized=false",
        "G-NO-REAL": "no real 6-animal joint model fit and no added independent drift parameters are executed in this protocol; all cells are simulated from frozen templates",
    }

    protocol = {
        "schema": "magi_hg.p1_joint_drift_identifiability.protocol.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scored": False,
        "promotion": "none",
        "design_doc": DESIGN_DOC,
        "design_doc_sha256": design_sha,
        "scope": "MAGI-HG P1 design section 5: independent-protocol four-truth simulated identifiability of the joint shared-state (k=4 PLDS) + per-unit drift (OU/RW) Poisson-lognormal model on the frozen 6-mouse 720x40 geometry; no real joint fit.",
        "independence": {
            "cohort_is_independent_from_7panel": False,
            "cohort_note": "6 mice (ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094) are disjoint from the 7-panel mice but belong to the same public IBL Brain-Wide Map release; they are the same 6 mice used by the existing P1 external mouse replication. Not an independent cohort replication.",
            "p2_7panel_and_cosmoothing_are_independent": False,
            "p2_erratum_note": "P2 second erratum: H(p*,q)=H(p*)+D_KL(p*||q); a negative E_REAL-E_BAYES_H alone cannot be used to infer over-dispersion.",
            "source_side_partitions": 0,
            "source_side_note": "M3/M4 certified_source_side_partitions=0; within-session time splits are not source-side isolation.",
            "m8_k1_rw_plds": "not_usable",
            "m8_note": "M8 k=1 RW-PLDS is not_usable and is not reused.",
            "external_validation": False,
            "existing_p1_joint_stochastic_realization": {
                "path": P1_JOINT_STOCHASTIC_PROTOCOL,
                "sha256": refs[P1_JOINT_STOCHASTIC_PROTOCOL],
                "truths": ["S_PLDS", "S_IND", "S_GLM"],
                "distinct_model_and_protocol": True,
                "scores_reused_as_evidence": False,
                "note": "Different model, protocol, and simulation truths; its scores are not reused as evidence for this P1 joint drift model.",
            },
            "templates_note": "Shared component templates are derived from the frozen P1 external 6-mouse fits; this simulation study is not empirical evidence of joint-model fit on real data.",
            "scoring_layer_note": "Scoring-layer calibration is not full generative-model calibration.",
            "s3_note": "S3 modifies only the predictive distribution, not A,Q or the generative law; no unified stochastic implementation is claimed.",
        },
        "source_artifacts": {
            "m3_protocol": "results/magi_hg/m3_ibl_short_replication_v1_protocol.json",
            "m3_results": "results/magi_hg/m3_ibl_short_replication_v1_results.json",
            "m3_split": "results/magi_hg/m3_ibl_short_replication_v1_split.json",
            "design_doc": DESIGN_DOC,
            "p2_errata": ERRATA,
            "p2_errata_v2": ERRATA_V2,
            "p1_external_protocol": P1_EXTERNAL_PROTOCOL,
            "p1_external_score": P1_EXTERNAL_SCORE,
            "p1_joint_templates": TEMPLATES_PATH,
            "p1_joint_stochastic_protocol": P1_JOINT_STOCHASTIC_PROTOCOL,
            "p0a_protocol": P0A_PROTOCOL,
            "p0b_protocol": P0B_PROTOCOL,
            "p0b_results_doc": P0B_RESULTS_DOC,
            "p0c_protocol": P0C_PROTOCOL,
            "model_module": MODEL_PATH,
            "freeze_script": FREEZE_SCRIPT,
        },
        "reference_artifacts": refs,
        "animals_order": list(ANIMALS),
        "priority_animals": list(PRIORITY_ANIMALS),
        "animals": animals,
        "geometry": {
            "bin_ms": BIN_MS,
            "dt": DT,
            "total_bins": TOTAL_BINS,
            "fit_bins": FIT_BINS,
            "eval_bins": EVAL_BINS,
            "fit_span_s": [0, 110],
            "eval_span_s": [110, 180],
            "n_units": 40,
            "probes": list(PROBES),
            "pool": list(POOL),
            "probe_count": len(PROBES),
            "pool_count": len(POOL),
            "partition_note": "probes and pool are disjoint and cover all 40 units; joint model is fit only on Y[:440][:, pool]",
            "k_latent": K_LATENT,
            "lags": LAGS,
        },
        "templates": {
            "path": TEMPLATES_PATH,
            "sha256": refs[TEMPLATES_PATH],
            "schema": tpl_raw["schema"],
            "source_protocol": P1_EXTERNAL_PROTOCOL,
            "source_protocol_sha256": tpl_raw["source_protocol_sha256"],
            "template_rule": tpl_raw["template_rule"],
            "arrays_in_protocol": False,
            "rule": "For each animal load base (40,) and shared (720,40) as float64 from the frozen templates JSON; shared template is used only for truth kinds starting with T_SHARED; T_IND_OU uses zero shared component; independent drift is simulated from frozen grids and seed stream.",
        },
        "model": {
            "state_equations": [
                "z_{t+1} = A z_t + w_t, w_t ~ N(0, Q), z_t in R^4",
                "u_{i,t+1} = phi_i u_{i,t} + eps_{i,t}, eps ~ N(0, sigma_i^2), per-unit independent",
                "Y_{i,t} ~ Poisson(dt * exp(b_i + c_i^T z_t + u_{i,t}))",
            ],
            "poisson_dt": DT,
            "eta_clip": ETA_CLIP,
            "k_latent": K_LATENT,
            "estimator": "fit_coord(Yfit, k=4, dt=0.25, cfg) -> fs; plugin_drift(Yfit, fs, dt=0.25, cfg, iters=50) -> pp; est_final=laplace_estep(Yfit, pp, dt=0.25, x_init=fs['X'], max_newton=50, tol=1e-8) (module p1_joint_drift_model.fit_estimator)",
            "estimator_cfg": ESTIMATOR_CFG,
            "fit_subset": "Y[:440][:, pool] (440 x 28 float64)",
            "ll_joint_definition": "fs['loglik'] at the coordinate-EM selected parameters (pre-plugin); used for likelihood gates and delta_ll comparisons",
            "ll_plugin_final_definition": "laplace_estep(Yfit, pp, dt, x_init=fs['X'], max_newton=50, tol=1e-8)['loglik']; reported only, not used for gate thresholds",
            "drift_only_baseline": "sum over 28 pool units of fit_unit_null(Yfit[:,j], dt=0.25, cfg, iters=60)['loglik']",
            "shared_only_baseline": "m6.fit_plds(Yfit, k=4, dt=0.25, arm='poisson', cfg=SHARED_ONLY_EM_CFG, rng=default_rng(seed_m6)) with phi=0, sigma2=1e-4, v0=1e-4; ll_shared_only = laplace_estep(Yfit, params, dt=0.25, x_init=None, max_newton=50, tol=1e-8)['loglik']",
            "shared_only_em_cfg": SHARED_ONLY_EM_CFG,
            "shared_only_seed_parts": ["m6_shared", "truth", "animal"],
            "seed_rule": "int(sha256(SEED_PREFIX + '|'.join(str(p) for p in parts)).hexdigest()[:12], 16) % (2**31)",
            "seed_prefix": SEED_PREFIX,
            "phi_max": PHI_MAX,
            "sigma2_floor": SIGMA2_FLOOR,
            "v0_floor": V0_FLOOR,
            "spectral_cap": SPECTRAL_CAP,
            "spec_ridge": SPEC_RIDGE,
            "alpha_policy": "coordinate line search accepts only strict improvement >1e-7 in phase 2; phase 1 accepts >= ll - 1e-8*max(1,|ll|); no post-hoc optimizer change",
            "metric_scope": "all drift metrics computed on 28 pool units from pp (post-plugin parameters); truth phi on pool units; sample-variance truth shares use first 440 bins of simulated truth on pool units with ddof=0",
        },
        "simulation": {
            "truths": list(TRUTHS),
            "n_cells": len(TRUTHS) * len(ANIMALS),
            "animal_order": list(ANIMALS),
            "priority_animals": list(PRIORITY_ANIMALS),
            "template_rule": "shared_component = templates[animal].shared for kinds starting with T_SHARED, else zeros((720,40)); base = templates[animal].base",
            "phi_grid": list(PHI_GRID),
            "tau_grid": list(TAU_GRID),
            "rw_grid": list(RW_GRID),
            "phi_assignment": "phi_i = phi_grid[i % 5] for per-unit drift kinds",
            "tau_assignment": "tau_i = tau_grid[(i + 2) % 5] for per-unit drift kinds",
            "rw_assignment": "rw_i = rw_grid[i % 5] for T_SHARED_RW",
            "T_SHARED": "u=0, phi=0, tau=0, sigma=0; shared=template",
            "T_IND_OU": "shared=0; phi=phi_grid[i%5]; tau=tau_grid[(i+2)%5]; sigma=tau*sqrt(max(1-phi^2,1e-12)); u[0]~N(0,tau^2); u[t+1]=phi*u[t]+sigma*N(0,1)",
            "T_SHARED_OU": "shared=template; same independent OU block as T_IND_OU",
            "T_SHARED_RW": "shared=template; phi=1, tau=0, sigma=rw_grid[i%5]; u[0]=0; u[t+1]=u[t]+rw_grid[i%5]*N(0,1)",
            "eta_clip": ETA_CLIP,
            "eta_rule": "eta = clip(base + shared_true + u, -40, 40)",
            "counts_rule": "Y = rng.poisson(0.25 * exp(eta)).astype(float64); rng = np.random.default_rng(sim_seed)",
            "sim_seed_parts": ["sim", "truth", "animal"],
            "seed_prefix": SEED_PREFIX,
            "seed_rule": "int(sha256(SEED_PREFIX + '|'.join(str(p) for p in parts)).hexdigest()[:12], 16) % (2**31)",
            "simulator_function": "experiments.magi_hg_round.p1_joint_drift_model.simulate_template_truth",
            "draw_order_note": "Poisson and normal draws are interleaved per n=40 row exactly as implemented in simulate_template_truth; do not reorder or vectorize across bins",
            "counts_shape": [720, 40],
            "fit_counts_shape": [440, 28],
        },
        "metrics": {
            "phi_corr": "Pearson correlation across 28 pool units between pp.phi and truth phi; None when std(truth)=0 or std(est)=0",
            "phi_mae": "mean(abs(pp.phi - truth_phi)) over 28 pool units",
            "phi_med": "median(pp.phi) over 28 pool units",
            "phi_cap_fraction": "mean(pp.phi >= 0.99) over 28 pool units",
            "sigma2_med": "median(pp.sigma2) over 28 pool units",
            "drift_stationary_var_hat": "pp.sigma2 / max(1 - pp.phi^2, 1e-30) elementwise (uses capped phi; for RW this is a capped stationary proxy, not a true stationary variance)",
            "shared_stationary_var_hat": "einsum('ui,ij,uj->u', C, Pz, C) with Pz = solve_discrete_lyapunov(A, sym_floor(Q, 1e-12)), clamped >=0",
            "drift_share_hat": "drift_stationary_var_hat / (shared_stationary_var_hat + drift_stationary_var_hat + 1e-30)",
            "drift_share_real_sample": "dv_real / (sv_real + dv_real + 1e-30) if truth has drift, with sv_real=var(shared_true_pool[:440], axis=0, ddof=0), dv_real=var(u_pool[:440], axis=0, ddof=0); T_SHARED sets 0.0; T_IND_OU sets 1.0 by ratio; used descriptively for OU/RW, not as a stationarity claim",
            "T_SHARED_metrics": "spurious_drift_fraction_hat=drift_share_hat; report drift_share_med, drift_share_mae=mean(drift_share_hat), phi_med, phi_mae, phi_cap_fraction, sigma2_med; no share_corr",
            "T_IND_OU_metrics": "spurious_shared_fraction_hat=1-drift_share_hat; report spurious_shared_fraction_med/mean, drift_share_med, phi_corr, phi_mae, phi_med, sigma2_med; no share_corr/share_mae against a degenerate truth; truth drift_share_real_sample=1.0 is descriptive only",
            "T_SHARED_OU_metrics": "drift_share_corr and drift_share_mae compare drift_share_hat to drift_share_real_sample; report medians, phi_corr, phi_mae, phi_med, sigma2_med",
            "T_SHARED_RW_metrics": "report drift_share_med_hat, drift_share_real_sample_med, drift_share_overestimate=drift_share_med_hat-drift_share_real_sample_med, drift_share_corr/mae (descriptive only), phi_med, phi_mae, phi_cap_fraction, sigma2_med; drift_stationary_var_hat is capped proxy; no stationary claim",
            "ddof": DD0,
            "variance_floor": VAR_FLOOR,
            "lyapunov_q_floor": LYAPUNOV_Q_FLOOR,
        },
        "gates": gates,
        "gate_thresholds": gate_thresholds,
        "disclosures": [
            "scoring-layer calibration is not full generative-model calibration",
            "S3 modifies only the predictive distribution, not A,Q or the generative law; no unified stochastic implementation is claimed",
            "the 6 mice are disjoint from the 7-panel but belong to the same public IBL Brain-Wide Map release and are the same 6 mice as the existing P1 external mouse replication; this is not an independent cohort replication",
            "P2 7-panel and Co-Smoothing are not independent cohorts",
            "P2 second erratum: H(p*,q)=H(p*)+D_KL(p*||q); a negative E_REAL-E_BAYES_H alone cannot be used to infer over-dispersion",
            "M3/M4 certified_source_side_partitions=0; within-session time splits are not source-side isolation",
            "M8 k=1 RW-PLDS is not_usable and is not reused",
            "no external validation is performed",
            "gate thresholds and definitions are frozen in this protocol before simulation runs; gate failures are archived as-is and thresholds are never adjusted post hoc; archived cells are not rerun to change gates",
            "this protocol is distinct from p1_joint_stochastic_realization (truths S_PLDS/S_IND/S_GLM, protocol SHA 7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b); its scores are not reused as evidence",
            "T_IND_OU gate permits residual estimated shared stationary variance fraction up to 0.55 (pilot range 0.253-0.467); the residual spurious shared fraction is reported, not claimed zero",
            "T_SHARED_RW is a nonstationary boundary case: phi is capped at 0.995, drift_stationary_var_hat is a capped proxy, phi recovery is not gated, share_corr is not gated, and llJ-llS gain is reported but not gated (pilot ZM_2241 gain 84.5)",
            "shared components are reconstructed from the frozen P1 6-mouse fits as templates; independent OU/RW truth is simulated from frozen grids; no real joint model fit is performed until all four truth gates pass",
            "all new JSON outputs carry scored=false and promotion=none; these are identifiability diagnostics, not a scorecard",
        ],
        "non_goals": [
            "no joint model fit on the real 6-animal panel in this protocol",
            "no increase in the number of independent drift parameters",
            "no modification of frozen protocols, templates, archived results, or design docs",
            "no post-hoc adjustment of thresholds, definitions, seeds, grids, or optimizer settings",
            "no claim of independent cohort replication, external validation, or full generative-model calibration",
            "no reuse of p1_joint_stochastic_realization scores as evidence",
            "no claim that residual spurious shared fraction in T_IND_OU is zero, or that T_SHARED_RW recovers phi=1/share separation",
        ],
    }
    out = ROOT / OUT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(protocol, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(f"wrote {OUT_PATH}")
    print(f"protocol_sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
