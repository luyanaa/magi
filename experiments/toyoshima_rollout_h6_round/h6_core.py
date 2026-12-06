"""Core metadata preflight, exact analytical moment controls, and frozen H6 rollout engine."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[2]
ROUND_DIR = Path(__file__).resolve().parent
DESIGN_DIR = ROOT / "experiments" / "toyoshima_rollout_h6_design"
PROTOCOL_PATH = DESIGN_DIR / "protocol.json"
B1_ROUND_DIR = ROOT / "experiments" / "toyoshima_state_kernel_b1_round"
B1_PARAM_DIR = B1_ROUND_DIR / "training_run_current_readiness"
B1_METADATA_PREFLIGHT_PATH = B1_ROUND_DIR / "metadata_preflight.json"
DATA_ROOT = (ROOT / "../data_ladder/c_elegans_salt").resolve()

_b1_path = str(B1_ROUND_DIR)
_added_b1_path = _b1_path not in sys.path
if _added_b1_path:
    sys.path.insert(0, _b1_path)
try:
    import kernel_core as b1_core  # type: ignore[import-not-found]
    import pipeline as b1_pipeline  # type: ignore[import-not-found]
finally:
    if _added_b1_path and _b1_path in sys.path:
        sys.path.remove(_b1_path)

H = 29
MACRO_STEPS = 6
FUTURE_FRAMES = 174
DRAWS_PER_BLOCK = 256
RECORD_FOLD_TASKS = (("4", 1), ("4", 2), ("6", 1), ("6", 2))
ENDPOINT_HORIZONS = (("H2", 1), ("H4", 3), ("H6", 5))
COVERAGE_LEVELS = (("50_percent", 0.25, 0.75), ("80_percent", 0.10, 0.90), ("90_percent", 0.05, 0.95))


class H6Failure(RuntimeError):
    """Structured failure for protocol, identity, analytical-control, or scoring errors."""

    def __init__(self, message: str, status: str = "h6_failure", context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON constant is forbidden: {value}")


def strict_json_loads(raw: bytes | str) -> Any:
    return json.loads(raw, parse_constant=_reject_constant)


def strict_json_load(path: Path) -> Any:
    try:
        return strict_json_loads(path.read_bytes())
    except Exception as error:
        raise H6Failure(f"cannot load strict JSON {path}: {error}", "invalid_json") from error


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise H6Failure("nonfinite float cannot be serialized", "nonfinite_artifact")
    return value


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return sha256_bytes(raw)


def derive_seed(protocol_id: str, record_id: str, fold: int, origin: int, model_id: str, stream: str) -> int:
    """Derive independent unsigned 64-bit PCG64 seed per protocol, task, origin, model, and block."""
    namespace = f"{protocol_id}|record={record_id}|fold={int(fold)}|origin={int(origin)}|model={model_id}|stream={stream}"
    return int.from_bytes(hashlib.sha256(namespace.encode("utf-8")).digest()[:8], "big", signed=False)


def inspect_npy_header_only(path: Path) -> dict[str, Any]:
    """Read only the NPY file header without decoding array data."""
    try:
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                shape, fortran_order, dtype = np.lib.format._read_array_header(handle, version, max_header_size=10000)
    except Exception as error:
        raise H6Failure(f"failed reading NPY header for {path}: {error}", "source_header_failure") from error
    dims = [int(v) for v in shape]
    if dtype.hasobject or any(v < 0 for v in dims):
        raise H6Failure(f"unsafe NPY header in {path}", "source_header_failure")
    return {"version": list(version), "shape": dims, "fortran_order": bool(fortran_order), "dtype": str(dtype)}


def load_protocol() -> tuple[dict[str, Any], str]:
    raw = PROTOCOL_PATH.read_bytes()
    digest = sha256_bytes(raw)
    protocol = strict_json_loads(raw)
    if protocol.get("schema") != "omp.toyoshima.rollout_h6_protocol" or protocol.get("protocol_id") != "TOYOSHIMA-H6-ROLLOUT":
        raise H6Failure("H6 protocol schema or protocol_id mismatch", "protocol_contract_error")
    if int(protocol["target_and_support"]["macro_steps"]) != MACRO_STEPS or int(protocol["target_and_support"]["future_frames"]) != FUTURE_FRAMES:
        raise H6Failure("H6 protocol macro_steps or future_frames mismatch", "protocol_contract_error")
    if int(protocol["input_contract"]["h_frames"]) != H or int(protocol["primary_score_and_sampling"]["draw_count_is_frozen"]) != DRAWS_PER_BLOCK:
        raise H6Failure("H6 protocol h_frames or draw_count mismatch", "protocol_contract_error")
    return protocol, digest


def enumerate_h6_origins(edges: Sequence[int], final_test_cycles: Sequence[int]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Enumerate integer origins u in [a, b) with u >= max(a, h) and u + 174 < b."""
    edge_array = np.asarray(edges, dtype=np.int64)
    c_start, c_stop = int(final_test_cycles[0]), int(final_test_cycles[1])
    if c_start < 0 or c_stop > edge_array.size - 1 or c_stop <= c_start:
        raise H6Failure("invalid final_test_cycles range", "support_failure", {"final_test_cycles": [c_start, c_stop]})
    a = int(edge_array[c_start])
    b = int(edge_array[c_stop])
    u_start = max(a, H)
    u_stop = b - FUTURE_FRAMES
    if u_stop <= u_start:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), {str(c): 0 for c in range(c_start, c_stop)}
    origins = np.arange(u_start, u_stop, dtype=np.int64)
    cycle_ids = np.searchsorted(edge_array, origins, side="right").astype(np.int64) - 1
    if np.any(cycle_ids < c_start) or np.any(cycle_ids >= c_stop):
        raise H6Failure("enumerated H6 origin fell outside frozen test cycles", "support_failure")
    per_cycle = {str(c): int(np.count_nonzero(cycle_ids == c)) for c in range(c_start, c_stop)}
    return origins, cycle_ids, per_cycle


def _manifest_row(manifest_path: Path, record_id: str) -> dict[str, str]:
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if str(row.get("sample_id")) == record_id]
    if len(rows) != 1:
        raise H6Failure(f"manifest must have exactly 1 row for sample_id={record_id}", "source_identity_mismatch")
    return rows[0]


@dataclass(frozen=True)
class StateK1Affine:
    """Affine conditional law x_{t+h} = b + A x_t + B x_{t-h} + G D_h(t) + eps, eps ~ N(0, Q)."""

    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    b: np.ndarray
    cond_cov_unit_temp: np.ndarray
    temperature: float
    Q: np.ndarray
    lower_Q: np.ndarray
    F: np.ndarray
    spectral_radius: float


def extract_state_k1_affine(model: b1_core.ConditionalGMM, temperature: float) -> StateK1Affine:
    """Extract exact affine parameters and T-scaled innovation covariance from saved K=1 state_h."""
    if model.components != 1 or model.input_dimension != 43 or model.output_dimension != 3:
        raise H6Failure("state_h must be K=1 with 43D input and 3D output", "model_contract_error")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise H6Failure("state_h temperature must be positive and finite", "invalid_temperature")
    d_x = 43
    joint_mean = np.asarray(model.joint_means[0], dtype=np.float64)
    joint_cov = np.asarray(model.joint_covariances[0], dtype=np.float64)
    mu_x, mu_z = joint_mean[:d_x], joint_mean[d_x:]
    sigma_xx = b1_core._require_spd(joint_cov[:d_x, :d_x], "state_h sigma_xx")
    lower_x = np.linalg.cholesky(sigma_xx)
    sigma_xz = joint_cov[:d_x, d_x:]
    sigma_zx = joint_cov[d_x:, :d_x]
    sigma_zz = joint_cov[d_x:, d_x:]
    h_mat = b1_core._chol_solve(lower_x, sigma_xz).T
    input_scale = np.asarray(model.input_scaler.scale, dtype=np.float64)
    input_mean = np.asarray(model.input_scaler.mean, dtype=np.float64)
    beta_raw = h_mat / input_scale[None, :]
    intercept = mu_z - h_mat @ (mu_x + input_mean / input_scale)
    A = beta_raw[:, :3].copy()
    B = beta_raw[:, 3:6].copy()
    G = beta_raw[:, 6:].copy()
    cond_cov = b1_core._require_spd(sigma_zz - sigma_zx @ b1_core._chol_solve(lower_x, sigma_xz), "state_h cond_cov")
    Q = b1_core._require_spd(float(temperature) * cond_cov, "state_h scaled Q")
    lower_Q = np.linalg.cholesky(Q)
    F = np.block([[A, B], [np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)]])
    radius = float(np.max(np.abs(np.linalg.eigvals(F))))
    return StateK1Affine(A, B, G, intercept, cond_cov, float(temperature), Q, lower_Q, F, radius)


def _load_fold_parameters(param_path: Path, record_id: str, fold: int) -> tuple[dict[str, Any], b1_core.PCAChart, b1_core.ConditionalGMM, float, b1_core.ConditionalGMM, float]:
    payload = strict_json_load(param_path)
    if payload.get("schema") != "toyoshima_b1_fold_parameters_v1" or payload.get("status") != "ok":
        raise H6Failure(f"invalid parameter schema or status in {param_path}", "parameter_contract_error")
    if str(payload.get("record_id")) != str(record_id) or int(payload.get("outer_fold")) != int(fold):
        raise H6Failure(f"record_id/outer_fold mismatch in {param_path}", "parameter_contract_error")
    chart = b1_core.PCAChart.from_json_dict(payload["pca_chart"])
    state_entry = payload["fit_heads"]["state_h"]
    clock_entry = payload["fit_heads"]["clock_h"]
    if state_entry.get("status") != "ok" or state_entry.get("kind") != "conditional_gmm":
        raise H6Failure(f"state_h invalid in {param_path}", "parameter_contract_error")
    if clock_entry.get("status") != "ok" or clock_entry.get("kind") != "conditional_gmm":
        raise H6Failure(f"clock_h invalid in {param_path}", "parameter_contract_error")
    state_model = b1_core.ConditionalGMM.from_json_dict(state_entry["model"])
    clock_model = b1_core.ConditionalGMM.from_json_dict(clock_entry["model"])
    if state_model.components != 1:
        raise H6Failure(f"expected state_h K=1 in {param_path}, got {state_model.components}", "parameter_contract_error")
    expected_clock_k = 2 if (str(record_id) == "4" and int(fold) == 1) else 1
    if clock_model.components != expected_clock_k:
        raise H6Failure(f"expected clock_h K={expected_clock_k} in {param_path}, got {clock_model.components}", "parameter_contract_error")
    t_state = float(state_entry["temperature"])
    t_clock = float(clock_entry["temperature"])
    if not math.isfinite(t_state) or t_state <= 0.0 or not math.isfinite(t_clock) or t_clock <= 0.0:
        raise H6Failure(f"invalid final temperature in {param_path}", "parameter_contract_error")
    return payload, chart, state_model, t_state, clock_model, t_clock


def run_preflight() -> dict[str, Any]:
    """Validate source hashes, NPY headers (without calcium decode), saved B1 models, and H6 support."""
    protocol, protocol_sha = load_protocol()
    b1_meta = strict_json_load(B1_METADATA_PREFLIGHT_PATH)
    param_dir = ROOT / str(protocol["frozen_models"]["parameter_directory"])
    manifest_path = (ROOT / str(protocol["source_identity"]["manifest"])).resolve()
    manifest_sha = sha256_file(manifest_path)

    record_receipts: dict[str, Any] = {}
    for record_id in ("4", "6"):
        rec_proto = protocol["source_identity"]["records"][record_id]
        b1_inputs = b1_meta["record_preflights"][record_id]["source_identity"]["inputs"]
        sig_path = (ROOT / rec_proto["processed_signal"]).resolve()
        lbl_path = (ROOT / rec_proto["literal_channel_labels"]).resolve()
        stm_path = (ROOT / rec_proto["stored_nominal_drive"]).resolve()
        trl_path = (ROOT / rec_proto["trial_metadata"]).resolve()

        file_checks: dict[str, Any] = {}
        for key, fpath in (("signal", sig_path), ("labels", lbl_path), ("stimulus", stm_path), ("trials", trl_path), ("manifest", manifest_path)):
            if not fpath.is_file():
                raise H6Failure(f"missing source file {fpath}", "source_missing")
            obs_sha = sha256_file(fpath)
            obs_bytes = int(fpath.stat().st_size)
            exp = b1_inputs[key]
            if obs_sha != exp["sha256"] or obs_bytes != int(exp["bytes"]):
                raise H6Failure(f"source file SHA/bytes mismatch for record {record_id}/{key}", "source_identity_mismatch")
            file_checks[key] = {"path": fpath.as_posix(), "sha256": obs_sha, "bytes": obs_bytes}

        # Inspect calcium header ONLY; do not decode payload!
        sig_hdr = inspect_npy_header_only(sig_path)
        if sig_hdr["shape"] != list(rec_proto["shape_channel_first"]) or sig_hdr["dtype"] != "float32":
            raise H6Failure(f"signal header mismatch for record {record_id}", "source_header_failure", sig_hdr)
        stm_hdr = inspect_npy_header_only(stm_path)
        if stm_hdr["shape"] != [1, 6000] or stm_hdr["dtype"] != "float32":
            raise H6Failure(f"stimulus header mismatch for record {record_id}", "source_header_failure", stm_hdr)

        labels = lbl_path.read_text(encoding="utf-8").splitlines()
        if len(labels) != int(rec_proto["shape_channel_first"][0]) or len(set(labels)) != len(labels):
            raise H6Failure(f"channel labels count/uniqueness failure for record {record_id}", "source_identity_mismatch")

        manifest_row = _manifest_row(manifest_path, record_id)
        if int(manifest_row["frames"]) != 6000:
            raise H6Failure(f"manifest frames != 6000 for record {record_id}", "source_identity_mismatch")
        phase_cfg = rec_proto["analysis_phase_round"]
        if float(manifest_row["stimulus_first_frame"]) != float(phase_cfg["first_frame"]) or float(manifest_row["stimulus_period_frames"]) != float(phase_cfg["half_period_frames"]):
            raise H6Failure(f"analysis phase mismatch vs manifest for record {record_id}", "source_identity_mismatch")

        u_raw = np.load(stm_path, allow_pickle=False)
        u_nom = np.asarray(u_raw[0], dtype=np.float64)
        del u_raw
        if u_nom.shape != (6000,) or not np.isfinite(u_nom).all():
            raise H6Failure(f"stimulus payload invalid for record {record_id}", "nonfinite_data")

        record_receipts[record_id] = {
            "files": file_checks,
            "signal_header_only": sig_hdr,
            "stimulus_header_only": stm_hdr,
            "channel_count": len(labels),
            "analysis_phase_round": dict(phase_cfg),
            "stimulus_min_max": [float(np.min(u_nom)), float(np.max(u_nom))],
        }

    expected_counts = protocol["target_and_support"]["expected_test_origin_counts_by_cycle"]
    fold_receipts: dict[str, Any] = {}
    for record_id, fold in RECORD_FOLD_TASKS:
        key = f"{record_id}_fold_{fold}"
        param_path = param_dir / f"record_{record_id}_outer_{fold}_parameters.json"
        npz_path = param_dir / f"record_{record_id}_outer_{fold}_test_artifacts.npz"
        if not param_path.is_file() or not npz_path.is_file():
            raise H6Failure(f"missing frozen B1 artifact for {key}", "artifact_missing")
        payload, _chart, state_model, t_state, clock_model, t_clock = _load_fold_parameters(param_path, record_id, fold)
        origins, cycle_ids, per_cycle = enumerate_h6_origins(payload["cycle_edges_frame"], payload["final_test_cycles"])
        exp = expected_counts[key]
        if int(origins.size) != int(exp["total"]) or per_cycle != {str(k): int(v) for k, v in exp["cycles"].items()}:
            raise H6Failure(f"re-enumerated H6 origin counts mismatch for {key}", "support_mismatch", {"observed": per_cycle, "expected": exp})

        with np.load(npz_path, allow_pickle=False) as b1_npz:
            b1_origins = np.asarray(b1_npz["origins"], dtype=np.int64)
            b1_cycles = np.asarray(b1_npz["origin_cycle_ids"], dtype=np.int64)
            origin_to_idx = {int(o): idx for idx, o in enumerate(b1_origins)}
            missing = [int(o) for o in origins if int(o) not in origin_to_idx]
            if missing:
                raise H6Failure(f"B1 test artifact missing H6 origins for {key}", "support_mismatch")
            indices = np.asarray([origin_to_idx[int(o)] for o in origins], dtype=np.int64)
            if not np.array_equal(b1_cycles[indices], cycle_ids):
                raise H6Failure(f"B1 cycle IDs mismatch H6 cycle IDs for {key}", "support_mismatch")
            for arr_key in ("es__state_plus_Y_GMM_direct_2h", "es_batches__state_plus_Y_GMM_direct_2h", "nll__state_plus_Y_GMM_direct_2h"):
                vals = np.asarray(b1_npz[arr_key][indices], dtype=np.float64)
                if not np.isfinite(vals).all():
                    raise H6Failure(f"B1 short-range anchor array {arr_key} contains nonfinite values on H6 support", "nonfinite_data")

        fold_receipts[key] = {
            "parameter_path": param_path.as_posix(),
            "parameter_sha256": sha256_file(param_path),
            "b1_test_artifacts_path": npz_path.as_posix(),
            "b1_test_artifacts_sha256": sha256_file(npz_path),
            "state_h_components": int(state_model.components),
            "state_h_final_temperature": t_state,
            "clock_h_components": int(clock_model.components),
            "clock_h_final_temperature": t_clock,
            "h6_origin_total": int(origins.size),
            "h6_cycle_origin_counts": per_cycle,
            "short_range_anchor_verified_finite": True,
        }

    return {
        "schema": "omp.toyoshima.rollout_h6_preflight.v1",
        "status": "passed",
        "protocol_path": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": protocol_sha,
        "manifest_sha256": manifest_sha,
        "real_calcium_payload_decoded": False,
        "records": record_receipts,
        "folds": fold_receipts,
    }


def propagate_var2_six_step_recursive(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    s0_x0: np.ndarray,
    s0_xminus: np.ndarray,
    step_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Method 1: Propagate exact 6-step mean (18,) and 18x18 covariance via 6D augmented state recursion."""
    F = np.block([[A, B], [np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)]])
    Q_aug = np.zeros((6, 6), dtype=np.float64)
    Q_aug[:3, :3] = Q
    mu_z = np.concatenate((np.asarray(s0_x0, dtype=np.float64), np.asarray(s0_xminus, dtype=np.float64)))
    sig_z: list[np.ndarray] = [np.zeros((6, 6), dtype=np.float64)]
    mu_steps: list[np.ndarray] = []

    for j in range(MACRO_STEPS):
        c_j = np.zeros(6, dtype=np.float64)
        c_j[:3] = step_offsets[j]
        mu_z = F @ mu_z + c_j
        mu_steps.append(mu_z[:3].copy())
        sig_prev = sig_z[-1]
        sig_curr = F @ sig_prev @ F.T + Q_aug
        sig_curr = (sig_curr + sig_curr.T) * 0.5
        sig_z.append(sig_curr)

    cov_full = np.zeros((18, 18), dtype=np.float64)
    # Build Cov(Z_j, Z_k) iteratively via F so later-by-earlier blocks stay exact and asymmetric.
    for k in range(1, MACRO_STEPS + 1):
        sl_k = slice(3 * (k - 1), 3 * k)
        cov_zk_zk = sig_z[k]
        cov_full[sl_k, sl_k] = cov_zk_zk[:3, :3]
        cross_z = cov_zk_zk.copy()
        for j in range(k + 1, MACRO_STEPS + 1):
            cross_z = F @ cross_z  # Cov(Z_j, Z_k) = F^{j-k} Cov(Z_k, Z_k)
            sl_j = slice(3 * (j - 1), 3 * j)
            block_jk = cross_z[:3, :3]  # Cov(X_j, X_k) = P Cov(Z_j, Z_k) P^T (later by earlier)
            cov_full[sl_j, sl_k] = block_jk
            cov_full[sl_k, sl_j] = block_jk.T
    cov_full = (cov_full + cov_full.T) * 0.5
    return np.concatenate(mu_steps), cov_full


def propagate_var2_six_step_block_matrix(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    s0_x0: np.ndarray,
    s0_xminus: np.ndarray,
    step_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Method 2: Solve global 18x18 block lower-triangular structural system L W = rhs + eps."""
    L = np.eye(18, dtype=np.float64)
    rhs = np.zeros(18, dtype=np.float64)
    for j in range(MACRO_STEPS):
        r0, r1 = 3 * j, 3 * (j + 1)
        off = np.asarray(step_offsets[j], dtype=np.float64)
        if j == 0:
            rhs[r0:r1] = off + A @ s0_x0 + B @ s0_xminus
        elif j == 1:
            L[r0:r1, 0:3] = -A
            rhs[r0:r1] = off + B @ s0_x0
        else:
            L[r0:r1, 3 * (j - 1) : 3 * j] = -A
            L[r0:r1, 3 * (j - 2) : 3 * (j - 1)] = -B
            rhs[r0:r1] = off
    mu_flat = solve_triangular(L, rhs, lower=True, check_finite=False)
    chol_q = np.linalg.cholesky(b1_core._require_spd(Q, "VAR(2) block-matrix Q"))
    innov_chol = np.kron(np.eye(MACRO_STEPS, dtype=np.float64), chol_q)
    w_factor = solve_triangular(L, innov_chol, lower=True, check_finite=False)
    cov_full = w_factor @ w_factor.T
    cov_full = (cov_full + cov_full.T) * 0.5
    return mu_flat, cov_full


def exact_clock_step_moments(
    clock_model: b1_core.ConditionalGMM,
    drivers_seq: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-step mixture means and covariances (including between-component term) for clock_h."""
    cond = clock_model.conditional(drivers_seq, temperature)
    weights = cond.weights  # (n_steps, K)
    comp_means = cond.means  # (n_steps, K, 3)
    comp_covs = temperature * cond.covariances  # (K, 3, 3)

    step_means = np.einsum("nk,nkd->nd", weights, comp_means)
    n_steps = drivers_seq.shape[0]
    within = np.einsum("nk,kij->nij", weights, comp_covs)
    diff = comp_means - step_means[:, None, :]
    between = np.einsum("nk,nki,nkj->nij", weights, diff, diff)
    step_covs = (within + between + np.swapaxes(within + between, -1, -2)) * 0.5
    return step_means, step_covs, within, between


def analytical_residual_cross_moment(
    cov_18: np.ndarray,
    mu_steps: np.ndarray,
    ref_means: np.ndarray,
    lag: int,
) -> np.ndarray:
    """Compute exact E[(1/(6-l)) sum_{j=1}^{6-l} (X_{j+l}-m_{j+l})(X_j-m_j)^T] preserving later x earlier^T."""
    if lag < 0 or lag >= MACRO_STEPS:
        raise ValueError(f"lag must be in 0..{MACRO_STEPS - 1}")
    count = MACRO_STEPS - lag
    total = np.zeros((3, 3), dtype=np.float64)
    delta = mu_steps - ref_means  # (6, 3)
    for j in range(count):
        k = j + lag
        cov_kj = cov_18[3 * k : 3 * (k + 1), 3 * j : 3 * (j + 1)]
        total += cov_kj + np.outer(delta[k], delta[j])
    return total / float(count)


def observed_residual_cross_moment(residuals: np.ndarray, lag: int) -> np.ndarray:
    """Compute empirical (1/(6-l)) sum_{j=1}^{6-l} r_{j+l} r_j^T for residuals of shape (6, 3)."""
    count = MACRO_STEPS - lag
    total = np.zeros((3, 3), dtype=np.float64)
    for j in range(count):
        total += np.outer(residuals[j + lag], residuals[j])
    return total / float(count)


def _control_state_h_k1(param_dir: Path) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    rng = np.random.Generator(np.random.PCG64(2026111601))
    for record_id, fold in RECORD_FOLD_TASKS:
        key = f"{record_id}_{fold}"
        p_path = param_dir / f"record_{record_id}_outer_{fold}_parameters.json"
        _payload, _chart, state_model, t_state, _clk, _tc = _load_fold_parameters(p_path, record_id, fold)
        aff = extract_state_k1_affine(state_model, t_state)

        s0_x0 = rng.standard_normal(3) * 0.5
        s0_xminus = rng.standard_normal(3) * 0.5
        drivers = rng.standard_normal((MACRO_STEPS, 37)) * 0.3

        # Verify step 1 conditional mean and covariance match ConditionalGMM.conditional directly.
        inp_1 = np.concatenate((s0_x0, s0_xminus, drivers[0]))[None, :]
        cond_1 = state_model.conditional(inp_1, t_state)
        exp_mean_1 = aff.b + aff.A @ s0_x0 + aff.B @ s0_xminus + aff.G @ drivers[0]
        mean_err_1 = float(np.max(np.abs(cond_1.means[0, 0] - exp_mean_1)))
        cov_err_1 = float(np.max(np.abs(t_state * cond_1.covariances[0] - aff.Q)))

        offsets = aff.b[None, :] + drivers @ aff.G.T
        mu_rec, cov_rec = propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, s0_x0, s0_xminus, offsets)
        mu_blk, cov_blk = propagate_var2_six_step_block_matrix(aff.A, aff.B, aff.Q, s0_x0, s0_xminus, offsets)
        mean_diff = float(np.max(np.abs(mu_rec - mu_blk)))
        cov_diff = float(np.max(np.abs(cov_rec - cov_blk)))
        asym_later_earlier = float(np.max(np.abs(cov_rec[3:6, 0:3] - cov_rec[0:3, 3:6])))

        if mean_err_1 > 1e-11 or cov_err_1 > 1e-11 or mean_diff > 1e-12 or cov_diff > 1e-12:
            raise H6Failure(f"state_h_k1 exact moment mismatch for {key}", "control_failure")
        if asym_later_earlier <= 1e-6:
            raise H6Failure(f"cross-step covariance block unexpectedly symmetric in {key}", "control_failure")
        if not aff.spectral_radius < 1.0:
            raise H6Failure(f"state_h spectral radius >= 1 in {key}", "control_failure")

        rows[key] = {
            "spectral_radius": aff.spectral_radius,
            "step1_mean_max_abs_diff": mean_err_1,
            "step1_cov_max_abs_diff": cov_err_1,
            "recursive_vs_block_mean_max_abs_diff": mean_diff,
            "recursive_vs_block_cov_max_abs_diff": cov_diff,
            "cov_x2_x1_asymmetry_max_abs": asym_later_earlier,
            "status": "passed",
        }
    return {"status": "passed", "folds": rows}


def _control_clock_h_k1_k2(param_dir: Path) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    rng = np.random.Generator(np.random.PCG64(2026111602))
    for record_id, fold in RECORD_FOLD_TASKS:
        key = f"{record_id}_{fold}"
        p_path = param_dir / f"record_{record_id}_outer_{fold}_parameters.json"
        _payload, _chart, _sm, _ts, clock_model, t_clock = _load_fold_parameters(p_path, record_id, fold)
        drivers = rng.standard_normal((MACRO_STEPS, 37)) * 0.6
        step_means, step_covs, within, between = exact_clock_step_moments(clock_model, drivers, t_clock)

        # Independently verify by brute-force enumeration of all K^6 Gaussian product components.
        cond = clock_model.conditional(drivers, t_clock)
        n_comp = clock_model.components
        mean_direct = np.zeros(18, dtype=np.float64)
        second_moment = np.zeros((18, 18), dtype=np.float64)
        # Enumerate product indices (k_0, ..., k_5) in {0, ..., K-1}^6
        for idx_int in range(n_comp ** MACRO_STEPS):
            digits = [(idx_int // (n_comp ** s)) % n_comp for s in range(MACRO_STEPS)]
            prob = 1.0
            comp_m = np.zeros(18, dtype=np.float64)
            comp_c = np.zeros((18, 18), dtype=np.float64)
            for s, k in enumerate(digits):
                prob *= float(cond.weights[s, k])
                comp_m[3 * s : 3 * (s + 1)] = cond.means[s, k]
                comp_c[3 * s : 3 * (s + 1), 3 * s : 3 * (s + 1)] = t_clock * cond.covariances[k]
            mean_direct += prob * comp_m
            second_moment += prob * (comp_c + np.outer(comp_m, comp_m))
        cov_direct = second_moment - np.outer(mean_direct, mean_direct)
        cov_block = np.zeros((18, 18), dtype=np.float64)
        for s in range(MACRO_STEPS):
            cov_block[3 * s : 3 * (s + 1), 3 * s : 3 * (s + 1)] = step_covs[s]

        mean_diff = float(np.max(np.abs(step_means.reshape(-1) - mean_direct)))
        cov_diff = float(np.max(np.abs(cov_block - cov_direct)))
        offdiag_mask = np.ones((18, 18), dtype=bool)
        for s in range(MACRO_STEPS):
            offdiag_mask[3 * s : 3 * (s + 1), 3 * s : 3 * (s + 1)] = False
        max_offdiag_cov = float(np.max(np.abs(cov_direct[offdiag_mask])))
        between_norm = float(np.max(np.abs(between)))
        if mean_diff > 1e-12 or cov_diff > 1e-12 or max_offdiag_cov > 1e-12:
            raise H6Failure(f"clock_h_k1_k2 moment check failed for {key}", "control_failure")
        if n_comp == 2 and between_norm <= 1e-8:
            raise H6Failure(f"K=2 between-component covariance unexpectedly zero in {key}", "control_failure")

        rows[key] = {
            "components": int(n_comp),
            "between_component_max_abs": between_norm,
            "product6_mean_max_abs_diff": mean_diff,
            "product6_cov_max_abs_diff": cov_diff,
            "cross_step_cov_max_abs": max_offdiag_cov,
            "status": "passed",
        }
    return {"status": "passed", "folds": rows}


def _control_positive_var2() -> dict[str, Any]:
    A1 = np.diag([0.25, 0.20, 0.15])
    A2 = np.diag([0.08, 0.05, 0.03])
    Q = np.asarray([[1.0, 0.2, -0.1], [0.2, 1.0, 0.15], [-0.1, 0.15, 1.0]], dtype=np.float64)
    F = np.block([[A1, A2], [np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)]])
    radius = float(np.max(np.abs(np.linalg.eigvals(F))))
    if not radius < 1.0:
        raise H6Failure("VAR(2) positive control companion is not stable", "control_failure")
    x0 = np.asarray([0.6, -0.4, 0.3], dtype=np.float64)
    xminus = np.asarray([-0.2, 0.5, -0.1], dtype=np.float64)
    offsets = np.zeros((MACRO_STEPS, 3), dtype=np.float64)
    mu_rec, cov_rec = propagate_var2_six_step_recursive(A1, A2, Q, x0, xminus, offsets)
    mu_blk, cov_blk = propagate_var2_six_step_block_matrix(A1, A2, Q, x0, xminus, offsets)
    mean_diff = float(np.max(np.abs(mu_rec - mu_blk)))
    cov_diff = float(np.max(np.abs(cov_rec - cov_blk)))
    c21 = cov_rec[3:6, 0:3]
    c12 = cov_rec[0:3, 3:6]
    asymmetry = float(np.max(np.abs(c21 - c21.T)))
    expected_c21 = A1 @ Q
    c21_diff = float(np.max(np.abs(c21 - expected_c21)))
    if mean_diff > 1e-13 or cov_diff > 1e-13 or c21_diff > 1e-13 or asymmetry <= 1e-3:
        raise H6Failure("positive_var2 check failed", "control_failure")
    return {
        "status": "passed",
        "companion_spectral_radius": radius,
        "recursive_vs_block_mean_diff": mean_diff,
        "recursive_vs_block_cov_diff": cov_diff,
        "cov_x2_x1_vs_A1Q_diff": c21_diff,
        "cov_x2_x1_transpose_asymmetry": asymmetry,
        "transpose_error_detectable": bool(float(np.max(np.abs(c12 - expected_c21))) > 1e-3),
    }


def _control_nonorthogonal_chart() -> dict[str, Any]:
    M = np.asarray([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3], [0.1, 0.0, 1.0]], dtype=np.float64)
    c = np.asarray([0.3, -0.5, 0.2], dtype=np.float64)
    mu_s = np.asarray([0.1, -0.2, 0.4], dtype=np.float64)
    Q = np.asarray([[1.0, 0.2, -0.1], [0.2, 1.0, 0.15], [-0.1, 0.15, 1.0]], dtype=np.float64)
    s_eval = np.asarray([0.45, -0.35, 0.25], dtype=np.float64)

    mu_x = M.T @ mu_s + c
    cov_x = M.T @ Q @ M
    x_eval = M.T @ s_eval + c

    log_ps = float(b1_core._logpdf_cholesky(s_eval[None, :], mu_s[None, :], np.linalg.cholesky(Q))[0])
    log_px = float(b1_core._logpdf_cholesky(x_eval[None, :], mu_x[None, :], np.linalg.cholesky(cov_x))[0])
    sign, logabsdet = np.linalg.slogdet(M)
    if sign <= 0.0:
        raise H6Failure("M determinant sign error", "control_failure")
    expected_log_px = log_ps - float(logabsdet)
    jac_err = abs(log_px - expected_log_px)

    rng = np.random.Generator(np.random.PCG64(2026111604))
    z = rng.standard_normal((50000, 3))
    s_samp = mu_s[None, :] + z @ np.linalg.cholesky(Q).T
    x_samp = c[None, :] + s_samp @ M  # x = M^T s + c
    emp_mean_diff = float(np.max(np.abs(np.mean(x_samp, axis=0) - mu_x)))
    emp_cov_diff = float(np.max(np.abs(np.cov(x_samp, rowvar=False) - cov_x)))

    if jac_err > 1e-12 or emp_mean_diff > 0.03 or emp_cov_diff > 0.05 or abs(logabsdet) < 1e-4:
        raise H6Failure("nonorthogonal_chart check failed", "control_failure")
    return {
        "status": "passed",
        "log_abs_det_M": float(logabsdet),
        "logpdf_jacobian_abs_diff": jac_err,
        "mc_50k_mean_diff": emp_mean_diff,
        "mc_50k_cov_diff": emp_cov_diff,
    }


def _control_negative_lag3() -> dict[str, Any]:
    """Check lag-3 process r_{k+1}=lambda*r_{k-2}+sqrt(1-lambda^2)*eps conditional on S0=(r0,r-1)=0, r-2~N(0,I3)."""
    eye3 = np.eye(3, dtype=np.float64)
    results: dict[str, Any] = {}
    for lam in (0.0, 0.5):
        # 9D augmented state Z_k = (r_k, r_{k-1}, r_{k-2})
        F9 = np.zeros((9, 9), dtype=np.float64)
        F9[0:3, 6:9] = lam * eye3
        F9[3:6, 0:3] = eye3
        F9[6:9, 3:6] = eye3
        Q9 = np.zeros((9, 9), dtype=np.float64)
        Q9[0:3, 0:3] = (1.0 - lam * lam) * eye3
        mu_z = np.zeros(9, dtype=np.float64)
        sig_z0 = np.zeros((9, 9), dtype=np.float64)
        sig_z0[6:9, 6:9] = eye3  # r_{-2} ~ N(0, I_3), while (r_0, r_{-1}) = 0

        sig_list = [sig_z0]
        mu_list = []
        for _ in range(MACRO_STEPS):
            mu_z = F9 @ mu_z
            mu_list.append(mu_z[:3].copy())
            sig_list.append(F9 @ sig_list[-1] @ F9.T + Q9)

        cov_18 = np.zeros((18, 18), dtype=np.float64)
        for k in range(1, MACRO_STEPS + 1):
            sl_k = slice(3 * (k - 1), 3 * k)
            cov_18[sl_k, sl_k] = sig_list[k][:3, :3]
            cross = sig_list[k].copy()
            for j in range(k + 1, MACRO_STEPS + 1):
                cross = F9 @ cross
                sl_j = slice(3 * (j - 1), 3 * j)
                cov_18[sl_j, sl_k] = cross[:3, :3]
                cov_18[sl_k, sl_j] = cross[:3, :3].T

        m3_true = analytical_residual_cross_moment(cov_18, np.zeros((6, 3)), np.zeros((6, 3)), 3)
        expected_blocks = (lam * eye3, lam * (1.0 - lam * lam) * eye3, lam * (1.0 - lam * lam) * eye3)
        block_diffs = [
            float(np.max(np.abs(cov_18[3 * (j + 3) : 3 * (j + 4), 3 * j : 3 * (j + 1)] - expected_blocks[j])))
            for j in range(3)
        ]
        expected_m3 = ((lam + 2.0 * lam * (1.0 - lam * lam)) / 3.0) * eye3  # (5/12) I3 at lam=0.5
        m3_diff = float(np.max(np.abs(m3_true - expected_m3)))
        mean_norm = float(np.max(np.abs(np.concatenate(mu_list))))

        # Matched projected order-2 kernel is N(0, I_3) recursively iid -> M3 = 0.
        m3_proj = analytical_residual_cross_moment(np.eye(18, dtype=np.float64), np.zeros((6, 3)), np.zeros((6, 3)), 3)
        proj_diff = float(np.max(np.abs(m3_proj)))
        if max(block_diffs) > 1e-14 or m3_diff > 1e-14 or mean_norm > 1e-15 or proj_diff > 1e-15:
            raise H6Failure(f"negative_lag3 check failed at lambda={lam}", "control_failure")

        results[f"lambda_{lam:g}"] = {
            "mean_max_abs": mean_norm,
            "lag3_block_max_abs_diff": max(block_diffs),
            "true_M3_expected_coeff": float(m3_true[0, 0]),
            "analytic_expected_coeff": float(expected_m3[0, 0]),
            "M3_abs_diff": m3_diff,
            "projected_order2_M3_max_abs": proj_diff,
        }
    return {"status": "passed", **results}


def _control_shift_and_temperature(param_dir: Path) -> dict[str, Any]:
    """Verify temperature scales each conditional covariance once and shift injects zero extra noise."""
    rows: dict[str, Any] = {}
    probe_state = np.linspace(-0.25, 0.35, 43, dtype=np.float64)[None, :]
    probe_clock = np.linspace(-0.25, 0.35, 37, dtype=np.float64)[None, :]
    for record_id, fold in RECORD_FOLD_TASKS:
        key = f"{record_id}_{fold}"
        p_path = param_dir / f"record_{record_id}_outer_{fold}_parameters.json"
        _payload, _chart, state_model, t_state, clock_model, t_clock = _load_fold_parameters(p_path, record_id, fold)

        c_unit_s = state_model.conditional(probe_state, 1.0)
        c_temp_s = state_model.conditional(probe_state, t_state)
        s_factor_diff = float(np.max(np.abs(c_temp_s.lower_cholesky[0] - math.sqrt(t_state) * c_unit_s.lower_cholesky[0])))
        s_cov_diff = float(np.max(np.abs(c_temp_s.lower_cholesky[0] @ c_temp_s.lower_cholesky[0].T - t_state * c_unit_s.covariances[0])))
        s_mean_diff = float(np.max(np.abs(c_temp_s.means - c_unit_s.means)))

        # Verify sampled step covariance matches once-scaled T*Sigma and deterministic shift copies without noise.
        aff = extract_state_k1_affine(state_model, t_state)
        rng_a = np.random.Generator(np.random.PCG64(991 + int(record_id) * 10 + fold))
        rng_b = np.random.Generator(np.random.PCG64(991 + int(record_id) * 10 + fold))
        draw_1 = state_model.sample_one(probe_state, rng_a, t_state)
        draw_fast = c_temp_s.means[0, 0] + c_temp_s.lower_cholesky[0] @ rng_b.standard_normal(3)
        sample_diff = float(np.max(np.abs(draw_1 - draw_fast)))

        # Check shift: Cov((x_{j}, x_{j-1})) vs Cov(x_{j-1}) from earlier step (copied deterministically, not re-scaled by T)
        drivers = np.repeat(probe_clock, MACRO_STEPS, axis=0)
        offsets = aff.b[None, :] + drivers @ aff.G.T
        _, cov_18 = propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, np.zeros(3), np.zeros(3), offsets)
        # Step 2 uses deterministic copy of x_1 without adding noise to lag block: Cov(X_1, X_1) == Q (scaled once).
        shift_step1_cov_diff = float(np.max(np.abs(cov_18[0:3, 0:3] - aff.Q)))

        c_unit_c = clock_model.conditional(probe_clock, 1.0)
        c_temp_c = clock_model.conditional(probe_clock, t_clock)
        c_weight_diff = float(np.max(np.abs(c_temp_c.weights - c_unit_c.weights)))
        c_mean_diff = float(np.max(np.abs(c_temp_c.means - c_unit_c.means)))
        c_factor_diff = max(
            float(np.max(np.abs(c_temp_c.lower_cholesky[k] - math.sqrt(t_clock) * c_unit_c.lower_cholesky[k])))
            for k in range(clock_model.components)
        )

        if max(s_factor_diff, s_cov_diff, s_mean_diff, sample_diff, shift_step1_cov_diff, c_weight_diff, c_mean_diff, c_factor_diff) > 1e-12:
            raise H6Failure(f"shift_and_temperature check failed in {key}", "control_failure")

        rows[key] = {
            "state_factor_diff": s_factor_diff,
            "state_mean_invariant_diff": s_mean_diff,
            "state_sample_one_vs_factor_diff": sample_diff,
            "shift_step1_cov_diff": shift_step1_cov_diff,
            "clock_weight_invariant_diff": c_weight_diff,
            "clock_mean_invariant_diff": c_mean_diff,
            "clock_factor_diff": c_factor_diff,
            "status": "passed",
        }
    return {"status": "passed", "folds": rows}


def _control_residual_moment_identity(param_dir: Path) -> dict[str, Any]:
    """Verify M_l exact expectation (Cov(X_{j+l},X_j) + (mu_{j+l}-m_{j+l})(mu_j-m_j)^T) vs Monte Carlo."""
    p_path = param_dir / "record_4_outer_1_parameters.json"
    _payload, _chart, state_model, t_state, clock_model, t_clock = _load_fold_parameters(p_path, "4", 1)
    aff = extract_state_k1_affine(state_model, t_state)

    rng = np.random.Generator(np.random.PCG64(2026111607))
    x0 = np.asarray([0.8, -0.5, 0.4], dtype=np.float64)
    xminus = np.asarray([-0.3, 0.7, -0.2], dtype=np.float64)
    drivers = rng.standard_normal((MACRO_STEPS, 37)) * 0.5
    m_ref, _, _, _ = exact_clock_step_moments(clock_model, drivers, t_clock)
    offsets = aff.b[None, :] + drivers @ aff.G.T
    mu_18, cov_18 = propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x0, xminus, offsets)
    mu_6x3 = mu_18.reshape(MACRO_STEPS, 3)

    n_mc = 40000
    paths = sample_state_k1_block(aff, x0, xminus, drivers, rng, n_mc)  # (n_mc, 6, 3)
    residuals = paths - m_ref[None, :, :]

    lags_report: dict[str, Any] = {}
    for lag in range(4):
        exact_m = analytical_residual_cross_moment(cov_18, mu_6x3, m_ref, lag)
        emp_mats = np.empty((n_mc, 3, 3), dtype=np.float64)
        for j in range(MACRO_STEPS - lag):
            if j == 0:
                emp_mats = residuals[:, j + lag, :, None] * residuals[:, j, None, :]
            else:
                emp_mats += residuals[:, j + lag, :, None] * residuals[:, j, None, :]
        emp_mats /= float(MACRO_STEPS - lag)
        mc_mean = np.mean(emp_mats, axis=0)
        mc_se = np.std(emp_mats, axis=0, ddof=1) / math.sqrt(n_mc)
        max_z = float(np.max(np.abs(mc_mean - exact_m) / np.maximum(mc_se, 1e-12)))
        asym = float(np.max(np.abs(exact_m - exact_m.T))) if lag > 0 else 0.0
        if max_z > 4.5:
            raise H6Failure(f"residual_moment_identity MC z-score too large at lag={lag}: {max_z}", "control_failure")
        if lag > 0 and asym <= 1e-4:
            raise H6Failure(f"residual cross-moment unexpectedly symmetric at lag={lag}", "control_failure")
        lags_report[f"lag_{lag}"] = {
            "max_abs_mc_minus_exact": float(np.max(np.abs(mc_mean - exact_m))),
            "max_mc_z_score": max_z,
            "asymmetry_max_abs": asym,
        }
    return {"status": "passed", "n_mc": n_mc, "lags": lags_report}


def run_verification() -> dict[str, Any]:
    """Run all 7 deterministic analytic/moment controls without decoding real calcium signals."""
    protocol, protocol_sha = load_protocol()
    param_dir = ROOT / str(protocol["frozen_models"]["parameter_directory"])
    controls = {
        "state_h_k1": _control_state_h_k1(param_dir),
        "clock_h_k1_k2": _control_clock_h_k1_k2(param_dir),
        "positive_var2": _control_positive_var2(),
        "nonorthogonal_chart": _control_nonorthogonal_chart(),
        "negative_lag3": _control_negative_lag3(),
        "shift_and_temperature": _control_shift_and_temperature(param_dir),
        "residual_moment_identity": _control_residual_moment_identity(param_dir),
    }
    return {
        "schema": "omp.toyoshima.rollout_h6_verification.v1",
        "status": "passed",
        "protocol_sha256": protocol_sha,
        "real_calcium_payload_decoded": False,
        "no_synthetic_dataset_or_fit": True,
        "controls": controls,
    }


def sample_state_k1_block(
    affine: StateK1Affine,
    x0: np.ndarray,
    xminus: np.ndarray,
    drivers_seq: np.ndarray,
    rng: np.random.Generator,
    n_draws: int,
) -> np.ndarray:
    """Sample n_draws independent 6-step paths from frozen K=1 state_h without future observation feedback."""
    z = rng.standard_normal((n_draws, MACRO_STEPS, 3))
    noise = np.einsum("ij,nsj->nsi", affine.lower_Q, z)
    offsets = affine.b[None, :] + drivers_seq @ affine.G.T
    paths = np.empty((n_draws, MACRO_STEPS, 3), dtype=np.float64)
    prev2 = np.broadcast_to(xminus[None, :], (n_draws, 3)).copy()
    prev1 = np.broadcast_to(x0[None, :], (n_draws, 3)).copy()
    for j in range(MACRO_STEPS):
        next_x = offsets[j][None, :] + prev1 @ affine.A.T + prev2 @ affine.B.T + noise[:, j, :]
        paths[:, j, :] = next_x
        prev2 = prev1
        prev1 = next_x
    return paths


def sample_clock_product6_block(
    clock_model: b1_core.ConditionalGMM,
    drivers_seq: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
    n_draws: int,
) -> np.ndarray:
    """Sample n_draws independent 6-step paths from frozen K=1/2 clock_h product without state input."""
    cond = clock_model.conditional(drivers_seq, temperature)
    if clock_model.components == 1:
        z = rng.standard_normal((n_draws, MACRO_STEPS, 3))
        noise = np.einsum("ij,nsj->nsi", cond.lower_cholesky[0], z)
        return cond.means[:, 0, :][None, :, :] + noise
    # K=2: draw in exact step-wise scalar order matching ConditionalMixture.sample_one.
    paths = np.empty((n_draws, MACRO_STEPS, 3), dtype=np.float64)
    for i in range(n_draws):
        for j in range(MACRO_STEPS):
            comp = 0 if float(rng.random()) < float(cond.weights[j, 0]) else 1
            z_vec = rng.standard_normal(3)
            paths[i, j, :] = cond.means[j, comp] + cond.lower_cholesky[comp] @ z_vec
    return paths


def _energy_score_pairs(draws_a: np.ndarray, draws_b: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Compute paired-pair ES estimator mean(g_i) and numerical MCSE = std(g_i, ddof=1)/sqrt(N)."""
    term1 = np.linalg.norm(draws_a - target[None, :], axis=1)
    term2 = 0.5 * np.linalg.norm(draws_a - draws_b, axis=1)
    g_vals = term1 - term2
    es = float(np.mean(g_vals))
    mcse = float(np.std(g_vals, ddof=1) / math.sqrt(g_vals.size))
    if not math.isfinite(es) or not math.isfinite(mcse):
        raise H6Failure("energy score or MCSE is nonfinite", "nonfinite_score")
    return es, mcse


def _summarize_cycle_es(es_vals: np.ndarray, mcse_vals: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    mean_es = float(np.mean(es_vals[mask]))
    n_c = int(np.count_nonzero(mask))
    cycle_mcse = float(math.sqrt(float(np.sum(mcse_vals[mask] ** 2))) / n_c)
    return {"mean": mean_es, "mcse": cycle_mcse}


def evaluate_fold_h6(
    *,
    y_frames_by_channels: np.ndarray,
    u_nom: np.ndarray,
    parameters: Mapping[str, Any],
    b1_test_arrays: Mapping[str, np.ndarray],
    protocol: Mapping[str, Any],
    record_id: str,
    fold: int,
    draws_per_block: int = DRAWS_PER_BLOCK,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run frozen-model 6-macro-step H6 generation and moment diagnostics for one record-fold task."""
    y = np.asarray(y_frames_by_channels, dtype=np.float64)
    driver = np.asarray(u_nom, dtype=np.float64)
    if y.ndim != 2 or driver.ndim != 1 or y.shape[0] != driver.shape[0]:
        raise H6Failure("y and u_nom shapes are inconsistent", "invalid_shape")
    if not np.isfinite(y).all() or not np.isfinite(driver).all():
        raise H6Failure("y or u_nom contains nonfinite values", "nonfinite_data")

    chart = b1_core.PCAChart.from_json_dict(parameters["pca_chart"])
    state_entry = parameters["fit_heads"]["state_h"]
    clock_entry = parameters["fit_heads"]["clock_h"]
    state_model = b1_core.ConditionalGMM.from_json_dict(state_entry["model"])
    clock_model = b1_core.ConditionalGMM.from_json_dict(clock_entry["model"])
    t_state = float(state_entry["temperature"])
    t_clock = float(clock_entry["temperature"])
    aff = extract_state_k1_affine(state_model, t_state)

    x_all = chart.transform(y)
    origins, cycle_ids, per_cycle_counts = enumerate_h6_origins(parameters["cycle_edges_frame"], parameters["final_test_cycles"])
    n_origins = int(origins.size)
    if n_origins == 0:
        raise H6Failure(f"no H6 origins for record {record_id} fold {fold}", "support_failure")

    rec_meta = protocol["source_identity"]["records"][str(record_id)]
    first_frame = float(rec_meta["analysis_phase_round"]["first_frame"])
    half_period = float(rec_meta["analysis_phase_round"]["half_period_frames"])
    protocol_id = str(protocol["protocol_id"])

    # Compute exact state_h path covariance once (shared across origins for K=1).
    zero_offsets = np.zeros((MACRO_STEPS, 3), dtype=np.float64)
    _, state_exact_cov = propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, np.zeros(3), np.zeros(3), zero_offsets)
    state_step_vars_exact = np.diag(state_exact_cov).reshape(MACRO_STEPS, 3)

    observed_path = np.empty((n_origins, MACRO_STEPS, 3), dtype=np.float64)
    reference_m = np.empty((n_origins, MACRO_STEPS, 3), dtype=np.float64)
    state_exact_mean = np.empty((n_origins, MACRO_STEPS, 3), dtype=np.float64)
    clock_exact_step_cov = np.empty((n_origins, MACRO_STEPS, 3, 3), dtype=np.float64)

    es_18d_s = np.empty(n_origins, dtype=np.float64)
    mcse_18d_s = np.empty(n_origins, dtype=np.float64)
    es_18d_c = np.empty(n_origins, dtype=np.float64)
    mcse_18d_c = np.empty(n_origins, dtype=np.float64)

    ep_es_s = np.empty((n_origins, 3), dtype=np.float64)
    ep_mcse_s = np.empty((n_origins, 3), dtype=np.float64)
    ep_es_c = np.empty((n_origins, 3), dtype=np.float64)
    ep_mcse_c = np.empty((n_origins, 3), dtype=np.float64)

    observed_M = np.empty((n_origins, 4, 3, 3), dtype=np.float64)
    state_expected_M = np.empty((n_origins, 4, 3, 3), dtype=np.float64)
    clock_expected_M = np.empty((n_origins, 4, 3, 3), dtype=np.float64)

    # Accumulate per-origin per-step per-coordinate diagnostics for both models: (2, N, 6, 3).
    step_bias_emp = np.empty((2, n_origins, MACRO_STEPS, 3), dtype=np.float64)
    step_bias_exact = np.empty((2, n_origins, MACRO_STEPS, 3), dtype=np.float64)
    step_var_emp = np.empty((2, n_origins, MACRO_STEPS, 3), dtype=np.float64)
    step_var_exact = np.empty((2, n_origins, MACRO_STEPS, 3), dtype=np.float64)
    step_width = np.empty((2, 3, n_origins, MACRO_STEPS, 3), dtype=np.float64)
    step_covg = np.empty((2, 3, n_origins, MACRO_STEPS, 3), dtype=np.float64)

    quantile_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        # Observed past initial state ONLY enters state_h; future frames enter scoring only.
        x0 = x_all[u].copy()
        xminus = x_all[u - H].copy()
        target_steps = np.stack([x_all[u + j * H] for j in range(1, MACRO_STEPS + 1)], axis=0)
        target_18 = target_steps.reshape(18)
        observed_path[idx] = target_steps

        step_origins = np.asarray([u + j * H for j in range(MACRO_STEPS)], dtype=np.int64)
        drivers_seq = b1_pipeline.driver_features(driver, step_origins, H, first_frame, half_period)

        # Exact conditional means/covariances.
        m_ref, c_step_covs, _, _ = exact_clock_step_moments(clock_model, drivers_seq, t_clock)
        reference_m[idx] = m_ref
        clock_exact_step_cov[idx] = c_step_covs
        c_cov_18 = np.zeros((18, 18), dtype=np.float64)
        for s in range(MACRO_STEPS):
            c_cov_18[3 * s : 3 * (s + 1), 3 * s : 3 * (s + 1)] = c_step_covs[s]

        offsets = aff.b[None, :] + drivers_seq @ aff.G.T
        s_mu_18, _ = propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x0, xminus, offsets)
        s_mu_steps = s_mu_18.reshape(MACRO_STEPS, 3)
        state_exact_mean[idx] = s_mu_steps

        # Independent streams A and B per model.
        rng_sa = np.random.Generator(np.random.PCG64(derive_seed(protocol_id, str(record_id), fold, u, "state_h", "A")))
        rng_sb = np.random.Generator(np.random.PCG64(derive_seed(protocol_id, str(record_id), fold, u, "state_h", "B")))
        rng_ca = np.random.Generator(np.random.PCG64(derive_seed(protocol_id, str(record_id), fold, u, "clock_product6", "A")))
        rng_cb = np.random.Generator(np.random.PCG64(derive_seed(protocol_id, str(record_id), fold, u, "clock_product6", "B")))

        draws_sa = sample_state_k1_block(aff, x0, xminus, drivers_seq, rng_sa, draws_per_block)
        draws_sb = sample_state_k1_block(aff, x0, xminus, drivers_seq, rng_sb, draws_per_block)
        draws_ca = sample_clock_product6_block(clock_model, drivers_seq, t_clock, rng_ca, draws_per_block)
        draws_cb = sample_clock_product6_block(clock_model, drivers_seq, t_clock, rng_cb, draws_per_block)

        es_18d_s[idx], mcse_18d_s[idx] = _energy_score_pairs(draws_sa.reshape(draws_per_block, 18), draws_sb.reshape(draws_per_block, 18), target_18)
        es_18d_c[idx], mcse_18d_c[idx] = _energy_score_pairs(draws_ca.reshape(draws_per_block, 18), draws_cb.reshape(draws_per_block, 18), target_18)

        for ep_i, (_, step_idx) in enumerate(ENDPOINT_HORIZONS):
            ep_es_s[idx, ep_i], ep_mcse_s[idx, ep_i] = _energy_score_pairs(draws_sa[:, step_idx, :], draws_sb[:, step_idx, :], target_steps[step_idx])
            ep_es_c[idx, ep_i], ep_mcse_c[idx, ep_i] = _energy_score_pairs(draws_ca[:, step_idx, :], draws_cb[:, step_idx, :], target_steps[step_idx])

        # Per-step/coordinate diagnostics over pooled A+B conditional draws.
        clock_vars_exact = np.diagonal(c_step_covs, axis1=1, axis2=2)
        for m_i, (pooled, ex_mean, ex_var) in enumerate((
            (np.concatenate((draws_sa, draws_sb), axis=0), s_mu_steps, state_step_vars_exact),
            (np.concatenate((draws_ca, draws_cb), axis=0), m_ref, clock_vars_exact),
        )):
            step_bias_emp[m_i, idx] = np.mean(pooled, axis=0) - target_steps
            step_bias_exact[m_i, idx] = ex_mean - target_steps
            step_var_emp[m_i, idx] = np.var(pooled, axis=0, ddof=1)
            step_var_exact[m_i, idx] = ex_var
            qs = np.quantile(pooled, quantile_probs, axis=0)  # (6, 6, 3)
            for lvl_i in range(3):
                low, high = qs[2 * lvl_i], qs[2 * lvl_i + 1]
                step_width[m_i, lvl_i, idx] = high - low
                step_covg[m_i, lvl_i, idx] = ((target_steps >= low) & (target_steps <= high)).astype(np.float64)

        # Residual cross-moments relative to same frozen m_ref.
        obs_res = target_steps - m_ref
        for lag in range(4):
            observed_M[idx, lag] = observed_residual_cross_moment(obs_res, lag)
            state_expected_M[idx, lag] = analytical_residual_cross_moment(state_exact_cov, s_mu_steps, m_ref, lag)
            clock_expected_M[idx, lag] = analytical_residual_cross_moment(c_cov_18, m_ref, m_ref, lag)

    delta_es_18d = es_18d_s - es_18d_c
    delta_mcse_18d = np.sqrt(mcse_18d_s ** 2 + mcse_18d_c ** 2)

    # Align short-range B1 anchor (state_plus_Y_GMM_direct_2h) restricted to H6 origins.
    b1_origins = np.asarray(b1_test_arrays["origins"], dtype=np.int64)
    origin_to_idx = {int(o): i for i, o in enumerate(b1_origins)}
    anchor_indices = np.asarray([origin_to_idx[int(o)] for o in origins], dtype=np.int64)
    anchor_es = np.asarray(b1_test_arrays["es__state_plus_Y_GMM_direct_2h"][anchor_indices], dtype=np.float64)
    anchor_nll = np.asarray(b1_test_arrays["nll__state_plus_Y_GMM_direct_2h"][anchor_indices], dtype=np.float64)
    anchor_es_batches = np.asarray(b1_test_arrays["es_batches__state_plus_Y_GMM_direct_2h"][anchor_indices], dtype=np.float64)

    c_start, c_stop = int(parameters["final_test_cycles"][0]), int(parameters["final_test_cycles"][1])
    es_18d_cycles: dict[str, Any] = {}
    ep_cycles: dict[str, Any] = {name: {} for name, _ in ENDPOINT_HORIZONS}
    diag_cycles: dict[str, Any] = {"state_h": {}, "clock_product6": {}}
    moment_cycles: dict[str, Any] = {}
    anchor_cycles: dict[str, Any] = {}

    for cycle in range(c_start, c_stop):
        mask = cycle_ids == cycle
        c_str = str(cycle)
        n_c = int(np.count_nonzero(mask))
        s_row = _summarize_cycle_es(es_18d_s, mcse_18d_s, mask)
        c_row = _summarize_cycle_es(es_18d_c, mcse_18d_c, mask)
        d_mean = s_row["mean"] - c_row["mean"]
        d_mcse = math.sqrt(s_row["mcse"] ** 2 + c_row["mcse"] ** 2)
        es_18d_cycles[c_str] = {
            "origin_count": n_c,
            "state_h": s_row,
            "clock_product6": c_row,
            "delta_state_minus_clock": {"mean": d_mean, "mcse": d_mcse},
        }

        for ep_i, (ep_name, _) in enumerate(ENDPOINT_HORIZONS):
            es_ep_s = _summarize_cycle_es(ep_es_s[:, ep_i], ep_mcse_s[:, ep_i], mask)
            es_ep_c = _summarize_cycle_es(ep_es_c[:, ep_i], ep_mcse_c[:, ep_i], mask)
            ep_cycles[ep_name][c_str] = {
                "origin_count": n_c,
                "state_h": es_ep_s,
                "clock_product6": es_ep_c,
                "delta_state_minus_clock": {
                    "mean": es_ep_s["mean"] - es_ep_c["mean"],
                    "mcse": math.sqrt(es_ep_s["mcse"] ** 2 + es_ep_c["mcse"] ** 2),
                },
            }

        for m_i, m_name in enumerate(("state_h", "clock_product6")):
            per_step = []
            for s in range(MACRO_STEPS):
                coords = []
                for d in range(3):
                    coords.append({
                        "step_one_based": s + 1,
                        "horizon_frames": (s + 1) * H,
                        "coordinate": d,
                        "mean_bias_empirical": float(np.mean(step_bias_emp[m_i, mask, s, d])),
                        "mean_bias_exact": float(np.mean(step_bias_exact[m_i, mask, s, d])),
                        "predictive_variance_empirical": float(np.mean(step_var_emp[m_i, mask, s, d])),
                        "predictive_variance_exact": float(np.mean(step_var_exact[m_i, mask, s, d])),
                        "interval_width_50": float(np.mean(step_width[m_i, 0, mask, s, d])),
                        "coverage_50": float(np.mean(step_covg[m_i, 0, mask, s, d])),
                        "interval_width_80": float(np.mean(step_width[m_i, 1, mask, s, d])),
                        "coverage_80": float(np.mean(step_covg[m_i, 1, mask, s, d])),
                        "interval_width_90": float(np.mean(step_width[m_i, 2, mask, s, d])),
                        "coverage_90": float(np.mean(step_covg[m_i, 2, mask, s, d])),
                    })
                per_step.append(coords)
            diag_cycles[m_name][c_str] = {"origin_count": n_c, "per_step": per_step}

        m_rows: dict[str, Any] = {}
        for lag in range(4):
            obs_mean = np.mean(observed_M[mask, lag], axis=0)
            s_exp_mean = np.mean(state_expected_M[mask, lag], axis=0)
            c_exp_mean = np.mean(clock_expected_M[mask, lag], axis=0)
            m_rows[f"lag_{lag}"] = {
                "observed_mean_matrix": obs_mean.tolist(),
                "state_h_expected_matrix": s_exp_mean.tolist(),
                "state_h_minus_observed": (s_exp_mean - obs_mean).tolist(),
                "clock_product6_expected_matrix": c_exp_mean.tolist(),
                "clock_product6_minus_observed": (c_exp_mean - obs_mean).tolist(),
            }
        moment_cycles[c_str] = {"origin_count": n_c, **m_rows}

        batch_means = np.mean(anchor_es_batches[mask], axis=0)
        anchor_cycles[c_str] = {
            "origin_count": n_c,
            "es_mean": float(np.mean(anchor_es[mask])),
            "es_mcse": float(np.std(batch_means, ddof=1) / math.sqrt(batch_means.size)),
            "nll_mean": float(np.mean(anchor_nll[mask])),
        }

    # Cycle-equal summaries across the fold's planned test cycles (descriptive only, no animal-level inference).
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    n_cyc = float(len(cycle_keys))
    s_cyc_es = [es_18d_cycles[c]["state_h"]["mean"] for c in cycle_keys]
    c_cyc_es = [es_18d_cycles[c]["clock_product6"]["mean"] for c in cycle_keys]
    d_cyc_es = [es_18d_cycles[c]["delta_state_minus_clock"]["mean"] for c in cycle_keys]
    d_cyc_mcse = math.sqrt(sum(es_18d_cycles[c]["delta_state_minus_clock"]["mcse"] ** 2 for c in cycle_keys)) / n_cyc

    summary = {
        "schema": "omp.toyoshima.rollout_h6_fold_summary.v1",
        "status": "ok",
        "record_id": str(record_id),
        "outer_fold": int(fold),
        "draws_per_block": int(draws_per_block),
        "h6_origin_count": n_origins,
        "h6_cycle_origin_counts": per_cycle_counts,
        "state_h_spectral_radius": aff.spectral_radius,
        "state_h_final_temperature": t_state,
        "clock_h_components": int(clock_model.components),
        "clock_h_final_temperature": t_clock,
        "es_18d": {
            "per_cycle": es_18d_cycles,
            "cycle_equal_summary": {
                "state_h_mean": float(np.mean(s_cyc_es)),
                "clock_product6_mean": float(np.mean(c_cyc_es)),
                "delta_state_minus_clock_mean": float(np.mean(d_cyc_es)),
                "delta_cycle_median": float(np.median(d_cyc_es)),
                "delta_numerical_mcse": d_cyc_mcse,
                "negative_delta_cycles": int(sum(v < 0.0 for v in d_cyc_es)),
                "valid_cycles": len(cycle_keys),
            },
        },
        "endpoint_es_3d": ep_cycles,
        "per_step_coordinate_diagnostics": {
            "bias_definition": "forecast_mean_minus_observed",
            "draw_pool": f"pooled_A_and_B_{2 * draws_per_block}_conditional_draws",
            "per_cycle": diag_cycles,
        },
        "residual_moments_M_ell": {
            "reference_mean": "E_clock_h[x_j | D_h(u+(j-1)h)]",
            "direction": "later_by_earlier_E[(X_{j+l}-m_{j+l})(X_j-m_j)^T]",
            "per_cycle": moment_cycles,
        },
        "short_range_anchor_state_plus_Y_GMM_direct_2h": {
            "note": "Read-only B1 6D two-step target scores on exact H6 origin intersection; never subtract from H6 18D ES.",
            "per_cycle": anchor_cycles,
        },
    }
    arrays = {
        "origins": origins,
        "origin_cycle_ids": cycle_ids,
        "observed_path": observed_path,
        "reference_mean_m": reference_m,
        "state_exact_mean": state_exact_mean,
        "state_exact_cov": state_exact_cov,
        "clock_exact_step_cov": clock_exact_step_cov,
        "es_18d_state_h": es_18d_s,
        "es_18d_mcse_state_h": mcse_18d_s,
        "es_18d_clock_product6": es_18d_c,
        "es_18d_mcse_clock_product6": mcse_18d_c,
        "delta_es_18d": delta_es_18d,
        "delta_es_18d_mcse": delta_mcse_18d,
        "endpoint_es_state_h": ep_es_s,
        "endpoint_es_mcse_state_h": ep_mcse_s,
        "endpoint_es_clock_product6": ep_es_c,
        "endpoint_es_mcse_clock_product6": ep_mcse_c,
        "observed_M": observed_M,
        "state_expected_M": state_expected_M,
        "clock_expected_M": clock_expected_M,
        "short_range_anchor_es": anchor_es,
        "short_range_anchor_nll": anchor_nll,
        "short_range_anchor_es_batches": anchor_es_batches,
    }
    return summary, arrays
