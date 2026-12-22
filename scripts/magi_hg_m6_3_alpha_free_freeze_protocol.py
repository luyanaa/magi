"""Freeze the M6-3 alpha-free PEM refit audit protocol (design doc v1).

Deterministic serialization: json.dumps(proto, indent=1, sort_keys=True) + "\n".
SHA-256 of the exact file bytes is printed and is the protocol pin recorded in
every cell artifact.  Optional load-shed revisions are appended to
execution_revisions via --revision-json (after timing per design §8) and the
file is re-frozen with a new SHA.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m6_3_alpha_free_protocol.json"
TIMING = ROOT / "results/magi_hg/m6_3_alpha_free_timing.json"


def base_proto():
    return {
        "schema": "magi_hg.m6_3_alpha_free.protocol.v1",
        "frozen_at_utc": "__NOW__",
        "name": "M6-3 alpha-free PEM refit audit (design v1)",
        "nature": "pure simulation; no real-data contact; scored=false; promotion=none",
        "supersedes": "none (new sibling chain; v2 audit archive remains untouched)",
        "design_doc": "docs/MAGI_HG_M6_3_ALPHA_FREE_DESIGN.zh-CN.md",
        "reference_archive": {
            "analysis": "results/magi_hg/m6_audit_v2_analysis.json",
            "cells_dir": "artifacts/magi_hg/m6_audit/cells",
            "protocol": "results/magi_hg/m6_audit_v2_protocol.json",
            "protocol_sha256": "1650352006351795cf432727624ce596a32310e46b13f3d378dd3d638754ef38",
            "note": "d-only archive used for endpoint-to-endpoint comparison; read-only",
        },
        "motivation": {
            "user_audit_quote": (
                "将 f(z)=alpha*z+d*(tanh z - z) 作为候选参数化，在两种推断机器"
                "(laplace/grid)中均允许 alpha 自由估计，并比较 d=0 与 d!=0 的严格嵌套模型。"
                "动机：现有 matched-PEM 冻结 a 为线性基拟合值、仅拟 d，不能完全排除"
                "'基础线性参数估计误差与非线性补偿之间的交互'。"
            ),
            "question": (
                "Are the M6-3 phantom / power-failure / operator-error findings sensitive to "
                "fixing the linear gain a at the linear-base fit? Refit the matched-PEM tier with "
                "a_total free (alpha-free parameterization) and compare strictly nested d=0 vs "
                "d-free models on the frozen v2 panels."
            ),
        },
        "parameterization": {
            "candidate": "f(z) = alpha*z + d*(tanh(z) - z) = (alpha - d)*z + d*tanh(z)",
            "implementation": "transition_matrix(a_total, d, Q, z, dz) with f = a_total*z + d*tanh(z)",
            "mapping": "a_total = alpha - d  <=>  alpha = a_total + d",
            "truth_mapping": "truth simulated as f = a_true*z + d_true*tanh(z), so alpha_true = a_true + d_true and d_true unchanged",
            "nesting": "d=0 reduces f to alpha*z; tanh(z)-z has zero value and zero slope at z=0, so alpha is the pure linear gain at origin and d is the pure nonlinear increment; full vs restricted models differ by 1 parameter on the boundary d=0",
            "boundary_lrt": "descriptive only, Self-Liang 50:50 chi2_0 / chi2_1 mixture; no formal test verdict; primary endpoint remains held-out NLL difference",
        },
        "scope": {
            "frozen_from_linp": ["Q", "C", "b", "mu0", "V0"],
            "free_parameters": ["a_total", "d"],
            "explicit_limitation": "interaction with linear OBSERVATION parameter (C,b) and initialization errors is NOT tested; Q is NOT freed; only the dynamical linear gain alpha is freed",
        },
        "scale": {
            "model": "k=1 scalar latent MJD/PLDS with tanh nonlinearity",
            "dt": 0.05,
            "n_units": 20,
            "grid_zmax": 6.0,
            "grid_M": 241,
            "n_grid_max": 200,
        },
        "panel": {
            "T": 2600,
            "dt": 0.05,
            "fit_split": 2200,
            "horizon_bins": 20,
            "n_origins": 9,
            "n_units": 20,
            "origin_spacing_bins": 40,
            "scoring_geometry": (
                "replica of m6_3_pem.gate_scoring strict-causal protocol: memoized causal filter "
                "pass over fit+eval[:max_r0]; per-origin posterior state at "
                "state_idx = fit_split + r0 - 1; open-loop rollout of horizon bins; per-bin "
                "predictive count NLL summed over units x origins x horizon; mean NLL per unit "
                "per bin; tail cap at n_grid_max=200 with v3 semantics"
            ),
        },
        "truth_family": {
            "a": "uniform in [0.93, 0.97]",
            "Q": 0.15,
            "C": "1.0 * N(0,1) per unit (n=20)",
            "b": "-1.3 + 0.3 * N(0,1) per unit",
            "mu0": "zeros(1)",
            "V0": "0.1 * eye(1)",
            "d_true": {
                "linear": 0.0,
                "nonlinear": "|d| uniform in [0.15, 0.30], random sign",
            },
            "alpha_true": "a_true + d_true (linear truth: alpha_true = a_true)",
            "regime_rejection": "resample until 3 <= zmax <= 6 AND 8 <= ymax <= 150, uniform across truth panels",
        },
        "seeds": [101, 202, 303, 404, 505],
        "ridges": [1.0, 10.0, 100.0],
        "primary_ridge": 10.0,
        "fit_discipline": {
            "linear_base": "m6_audit_run.fit_linear_base_k1(Yfit) (m6_plds.fit_plds k=1); Q,C,b,mu0,V0 frozen",
            "full_model": {
                "x": "[a_total, d]",
                "starts": [
                    "[linp_A, 0.0]",
                    "[0.95, 0.0]",
                ],
                "pick": "two starts optimized separately; keep the one with smaller objective",
                "ridge": "ridge * d**2 only; a_total is NEVER penalized",
                "objective": "negative (sum causal predictive loglik on Yfit - ridge * d**2), minimized by L-BFGS-B",
                "optimizer": {"method": "L-BFGS-B", "maxiter": 200, "ftol": 1e-9, "gtol": 1e-5,
                              "maxfun": 6000, "eps": 1e-6},
                "laplace_path": "new numba fast objective supporting (a_total, d) via ukf_predict_nb with A=[[a_total]], D=[[d]]",
                "grid_path": "pem_predll_grid_ad using transition_matrix(a_total, d, Q, z, dz) + _pem_filter_core_numba; ll_tab and prior precomputed per cell",
            },
            "restricted_model": {
                "name": "LINfit-d0-alphafree",
                "x": "[a_total]",
                "d": 0.0,
                "starts": ["[linp_A]", "[0.95]"],
                "pick": "two starts optimized separately; keep the one with smaller objective",
                "ridge": "none (d fixed at 0)",
                "objective": "negative sum causal predictive loglik on Yfit",
                "optimizer": "same L-BFGS-B options",
            },
            "reported_quantities": ["a_total", "d", "alpha = a_total + d", "converged", "nit", "nfev", "message", "fit_seconds"],
        },
        "inference_machines": {
            "laplace": "m6_pem_py filter_history_nl production UKF-style Laplace approximation, causal predictive likelihood, exact numpy reference re-eval of final objective",
            "grid": "m6_audit_grid exact Bayesian filtering on z in [-6,6], M=241 uniform grid, row-normalized transition matrix",
        },
        "integration_machines": {
            "primary_grid_exact": "BOTH inference arms scored with exact-grid rollout (score_pair); differences attributable to fitting/filtering machine",
            "secondary_mc_reference": "score_pair_mc replicating M6-3 production configuration; reported but not primary",
        },
        "oracle_tier": "unchanged: truth parameters only scored under both machines and both integrations; not fitted",
        "cells": {
            "structure": "5 seeds x 2 truth panels x 3 ridges x 2 inference machines (matched-PEM-alpha-free tier) + oracle tier per seed/truth",
            "delta_definition": "per cell/inference/ridge: delta = NLL(NLfit) - NLL(LINfit-d0-alphafree) on held-out eval window, primary grid-exact rollouts",
        },
        "endpoints": {
            "E1af_phantom_linear_truth": {
                "panel": "linear truth (d_true=0)",
                "definition": "delta per seed/inference/ridge; phantom = delta < 0; magnitude |delta|",
                "primary_ridge": 10.0,
                "decision": "criterion applies to the arm exhibiting the phantom (v2 archive: laplace arm, median -0.00218); grid arm archived median +0.00048 had no phantom and is reported as inference control layer, not subject to shrinkage verdict",
                "support_alpha_fix_driver": "phantom magnitude of the phantom-showing arm shrinks >= 80% relative to d-only archive OR sign flips positive",
                "narrow_to_filter_residual": "if phantom persists -> phantom unrelated to alpha fixing; mechanism narrows to filter residual itself",
                "power_linkage": "if E1af phantom vanishes AND E2af true-advantage survival rises vs d-only archive -> alpha fixing explains both phantom and power failure; if phantom vanishes but power still fails -> PEM identification failure is independent of alpha fixing (joint gain-nonlinearity non-identifiability), stronger conclusion",
            },
            "E2af_power_nonlinear_truth": {
                "panel": "nonlinear truth (|d| in [0.15, 0.30], random sign)",
                "definition": "same delta",
                "survival_rule": "per arm: seed median <= -2e-4 AND majority of seeds negative (with 5 seeds: >= 3/5; if seed load-shed to 3 seeds per revision: >= 2/3)",
            },
            "E3af_operator_error_alpha": {
                "definition": "operator error under true stationary measure (m6_audit_run.operator_error); report alpha_err = alpha_hat - alpha_true, d_err = d_hat - d_true, a_err = a_total_hat - a_true; identity a_err + d_err = alpha_err asserted",
                "restricted_model": "also report operator error of d=0 restricted model (alpha_hat = a_total_hat)",
                "alpha_curve_error": "report standardized weighted MSE for alpha parameterization and a_total decomposition",
            },
            "comparison_table": "endpoint-by-endpoint vs d-only archive (v2 analysis) at ridge=10 and all ridges",
        },
        "gates": {
            "a_linear_sanity_report_only": {
                "rule": "alpha-free restricted d=0 fit on linear truth reports alpha_hat close to linp_A; reported not gated",
                "gated": False,
            },
            "b_bitwise_panel_reuse": {
                "rule": "reused simulated panel Yfit/Yev SHA-256 must match v2 archived cell bitwise for every cell",
                "on_failure": "halt and report; do not bypass",
                "gated": True,
            },
            "c_normalization": {
                "rule": "grid filter posterior normalization error < 1e-9 at every timestep (_pem_filter_core_numba and filter_exact) and all NLL finite (no NaN/inf)",
                "on_failure": "halt and report",
                "gated": True,
            },
            "G2_grid_density": "not re-run; cite v2 archive gate_G2",
        },
        "timing_and_load_shed": {
            "timing_cell": {"seed": 101, "truth": "linear", "ridge": 10.0},
            "timing_output": "results/magi_hg/m6_3_alpha_free_timing.json",
            "extrapolation": "30 cells x 3 ridges x 2 machines (5 seeds x 2 truths x 3 ridges); separate numba first-compile from steady state",
            "threshold_cpu_minutes": 90.0,
            "plan_A": "ridge grid reduced to [1.0, 10.0] (keeps primary ridge=10 and weak ridge control)",
            "plan_B": "seeds reduced to [101, 202, 303] (majority rule becomes >= 2/3 negative)",
            "order": "A first; if A alone still > 90 minutes, stack B; revision recorded in execution_revisions and protocol re-frozen with new SHA before execution",
            "no_preselection": True,
        },
        "artifacts": {
            "cells_dir": "results/magi_hg/m6_3_alpha_free_cells",
            "analysis": "results/magi_hg/m6_3_alpha_free_analysis.json",
            "timing": "results/magi_hg/m6_3_alpha_free_timing.json",
            "results_report": "docs/MAGI_HG_M6_3_ALPHA_FREE_RESULTS.zh-CN.md",
        },
        "scored": False,
        "promotion": "none",
        "execution_revisions": [],
    }


def freeze(proto):
    proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
    sha = hashlib.sha256(blob.encode()).hexdigest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(blob)
    return sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision-json", default=None,
                    help="JSON object appended to execution_revisions; re-freezes protocol")
    args = ap.parse_args()
    if args.revision_json is not None:
        if not OUT.exists():
            raise SystemExit("protocol not frozen yet")
        proto = json.loads(OUT.read_text())
        rev = json.loads(args.revision_json)
        rev["recorded_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        proto.setdefault("execution_revisions", []).append(rev)
        proto["frozen_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        blob = json.dumps(proto, indent=1, sort_keys=True) + "\n"
        sha = hashlib.sha256(blob.encode()).hexdigest()
        OUT.write_text(blob)
        print("PROTOCOL_ALPHA_FREE_SHA256 =", sha)
        return
    proto = base_proto()
    sha = freeze(proto)
    print("PROTOCOL_ALPHA_FREE_SHA256 =", sha)


if __name__ == "__main__":
    main()
