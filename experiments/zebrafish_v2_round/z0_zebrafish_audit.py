"""MAGI v2 Phase 0 (Z0): Zebrafish Infrastructure, Data Corpus & Scaling Feasibility Audit."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_pkg = types.ModuleType("brain_moe_pinn")
_pkg.__path__ = [str(REPO_ROOT)]
sys.modules.setdefault("brain_moe_pinn", _pkg)
_dpkg = types.ModuleType("brain_moe_pinn.data")
_dpkg.__path__ = [str(REPO_ROOT / "data")]
sys.modules.setdefault("brain_moe_pinn.data", _dpkg)

_zspec = importlib.util.spec_from_file_location("brain_moe_pinn.data.zapbench", REPO_ROOT / "data" / "zapbench.py")
assert _zspec is not None and _zspec.loader is not None
zb = importlib.util.module_from_spec(_zspec)
sys.modules["brain_moe_pinn.data.zapbench"] = zb
_zspec.loader.exec_module(zb)

DEFAULT_OUT_PATH = ROUND_DIR / "z0_zebrafish_audit_results.json"


def _compute_scaling_table() -> list[dict[str, Any]]:
    rows = []
    for C, d in (
        (100, 3),      # MAGI v1 C. elegans baseline
        (294, 16),     # Zebrafish Z-Brain atlas region parcellation
        (1024, 32),    # Medium subset / coarse voxels
        (10000, 32),   # Subsampled whole brain
        (71721, 32),   # Full ZAPBench whole-brain cellular resolution
        (71721, 64),   # Higher-rank whole-brain cellular resolution
    ):
        dense_cov_mb = (C * C * 8) / (1024.0 * 1024.0)
        woodbury_obs_mb = (C * d * 8 + d * d * 8) / (1024.0 * 1024.0)
        dense_kf_flops = float(C ** 3)
        woodbury_kf_flops = float(C * d * d + d ** 3)
        # D8.3 VAR(2) DOF: dense d*(2d+1) vs region-sparse (k_deg=4 neighbors/region + rank-r global)
        dense_dof = d * (2 * d + 1)
        sparse_dof = min(dense_dof, d * (2 * 4 + 1) + 2 * d * 4)
        rows.append({
            "channels_C": C,
            "latent_dim_d": d,
            "dense_cov_matrix_mb": round(dense_cov_mb, 4),
            "woodbury_lowrank_mb": round(woodbury_obs_mb, 4),
            "dense_kf_step_flops_est": dense_kf_flops,
            "woodbury_kf_step_flops_est": woodbury_kf_flops,
            "speedup_factor_approx": round(dense_kf_flops / max(woodbury_kf_flops, 1.0), 1),
            "dense_var2_dof": dense_dof,
            "structured_sparse_lowrank_dof": sparse_dof,
        })
    return rows


def run_z0_audit(output_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    species_cfg = json.loads((REPO_ROOT / "configs" / "species" / "zebrafish.json").read_text(encoding="utf-8"))
    zap_cfg = json.loads((REPO_ROOT / "configs" / "data" / "zebrafish_zapbench.json").read_text(encoding="utf-8"))
    cross_cfg = json.loads((REPO_ROOT / "configs" / "data" / "zebrafish_crossrepo.json").read_text(encoding="utf-8"))

    # Inspect local ../data_ladder safely without failing if missing
    data_ladder_root = (REPO_ROOT.parent / "data_ladder").resolve()
    local_dirs = {}
    for sub in ("zebrafish_zapbench", "zebrafish_crossrepo"):
        p = data_ladder_root / sub
        exists = p.is_dir()
        has_manifest = (p / "manifest.csv").is_file() if exists else False
        n_manifest_rows = (len((p / "manifest.csv").read_text(encoding="utf-8").splitlines()) - 1) if has_manifest else 0
        local_dirs[sub] = {"exists": exists, "has_manifest": has_manifest, "n_manifest_rows": max(n_manifest_rows, 0)}

    zap_spans = zb.condition_spans()
    payload = {
        "schema": "magi_v2.z0_zebrafish_audit.v1",
        "zapbench_contract": {
            "subject": zb.ZEBRAFISH_SUBJECT,
            "n_animals": 1,
            "n_neurons_full": 71721,
            "n_volumes": int(zb.CONDITION_OFFSETS[-1]),
            "dt_s": float(zb.VOLUME_INTERVAL_S),
            "rate_hz": float(zb.DEFAULT_RATE_HZ),
            "reporter": "Tg(elavl3:H2B-GCaMP7f) nuclear-localized slow calcium",
            "stimulus_dim": 26,
            "conditions_total": len(zap_spans),
            "train_conditions": [s.name for s in zap_spans if s.index not in zb.CONDITIONS_HOLDOUT],
            "holdout_conditions": [s.name for s in zap_spans if s.index in zb.CONDITIONS_HOLDOUT],
            "condition_frames": {s.name: int(s.n_steps) for s in zap_spans},
            "valid_scope": "single_animal_whole_brain_scaling_and_cross_condition_transfer_only",
        },
        "repo_configs": {
            "species_zebrafish": {
                "latent_dim": species_cfg.get("latent_dim"),
                "channel_count": species_cfg["data"].get("channel_count"),
                "max_channels": species_cfg["data"].get("max_channels"),
                "sample_rate_hz": species_cfg["data"].get("sample_rate_hz"),
                "perturbation_dim": species_cfg["features"].get("perturbation_dim"),
                "atlas": species_cfg["data"].get("atlas"),
            },
            "zebrafish_zapbench": {
                "split_by": zap_cfg.get("split_by"),
                "seq_len": zap_cfg.get("seq_len"),
                "max_union_channels": zap_cfg.get("max_union_channels"),
                "modalities": zap_cfg.get("modalities"),
            },
            "zebrafish_crossrepo": {
                "split_by": cross_cfg.get("split_by"),
                "seq_seconds": cross_cfg.get("seq_seconds"),
                "max_union_channels": cross_cfg.get("max_union_channels"),
                "modalities": cross_cfg.get("modalities"),
            },
        },
        "local_data_ladder_inventory": local_dirs,
        "scaling_requirements": _compute_scaling_table(),
        "readiness_summary": {
            "zapbench_adapter_ready": True,
            "crossrepo_ingestor_ready": True,
            "local_zebrafish_data_acquired": any(v["has_manifest"] for v in local_dirs.values()),
            "dense_kf_feasible_at_71k": False,
            "woodbury_lowrank_required": True,
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Z0-Audit] ZAPBench n_cells=71721 n_animals=1 | local_data_acquired={payload['readiness_summary']['local_zebrafish_data_acquired']}", flush=True)
    return payload


if __name__ == "__main__":
    run_z0_audit()
