"""Exact synthetic B1 calibration laws, source guards, and population moments.

This module never loads neural observations. The only numeric external payload it
can load is the pinned nominal stimulus, after the independent authorization and
preflight hashes have been checked by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[2]
ROUND_ROOT = Path(__file__).resolve().parent
DESIGN_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_calibration_design"
FROZEN_ROOT = ROOT / "experiments" / "toyoshima_state_kernel_b1_round"
PROTOCOL_PATH = DESIGN_ROOT / "protocol.json"
AUTHORIZATION_PATH = ROUND_ROOT / "execution_authorization.json"
PREFLIGHT_PATH = ROUND_ROOT / "preflight.json"
H = 29
TWO_H = 58
N_FRAMES = 6000
R_REPLICATES = 100
ETA_GRID = (0.05, 0.1, 0.25, 0.5, 1.0)
K2_SEEDS = tuple(range(8))
TEMPERATURES = tuple(10.0 ** (-1.0 + 0.025 * j) for j in range(81))
B1_CORE_SHA256 = {
    "kernel_core.py": "8381b79f7f039d889ecc8a035833adef2cb16f92db7aa566801a3b6530046922",
    "pipeline.py": "0e402b41f538dfc850578e7516384d2167dda5d77e0f6d3b87384299a18b3640",
}
CAL2_CM = np.asarray(
    [
        [0.25, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.25, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.10, 0.0],
    ],
    dtype=np.float64,
)


def _load_frozen_modules() -> tuple[Any, Any]:
    frozen = str(FROZEN_ROOT)
    if frozen not in sys.path:
        sys.path.insert(0, frozen)
    import kernel_core  # type: ignore[import-not-found]
    import pipeline  # type: ignore[import-not-found]
    if Path(kernel_core.__file__).resolve() != FROZEN_ROOT / "kernel_core.py":
        raise RuntimeError("the imported kernel_core is not the pinned frozen B1 source")
    if Path(pipeline.__file__).resolve() != FROZEN_ROOT / "pipeline.py":
        raise RuntimeError("the imported pipeline is not the pinned frozen B1 source")
    return kernel_core, pipeline


b1_core, b1_pipeline = _load_frozen_modules()


class CalibrationFailure(RuntimeError):
    """A declared calibration implementation/source failure with stable status."""

    def __init__(self, message: str, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant is forbidden: {value}")


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes(), parse_constant=_reject_constant)
    except Exception as error:
        raise CalibrationFailure(f"cannot load strict JSON {path}: {error}", "invalid_source_json") from error


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def derive_seed(namespace: str) -> int:
    return int.from_bytes(hashlib.sha256(namespace.encode("utf-8")).digest()[:8], "big", signed=False)


def namespaced_rng(namespace: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(derive_seed(namespace)))


def template_label(record_id: str, outer_fold: int) -> str:
    return f"{record_id}_{outer_fold}"


def correlation_matrix(bracket: str) -> np.ndarray:
    if bracket == "K_I":
        return np.eye(H, dtype=np.float64)
    if bracket == "K_AR095":
        idx = np.arange(H, dtype=np.int64)
        return np.power(0.95, np.abs(idx[:, None] - idx[None, :])).astype(np.float64)
    raise ValueError(f"unsupported frozen K bracket {bracket!r}")


def _chol_solve(cholesky: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, rhs))


def _require_spd(covariance: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise CalibrationFailure(f"{name} is not a finite square covariance", "nonfinite_covariance")
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise CalibrationFailure(f"{name} is not positive definite", "cholesky_failure") from error


def _source_record_paths(protocol: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(protocol["read_only_sources"]["state_h_templates"])


@dataclass(frozen=True)
class Template:
    record_id: str
    outer_fold: int
    source_path: str
    source_sha256: str
    source_temperature: float
    source_model: Any
    source_mean: np.ndarray
    source_scale: np.ndarray
    source_components: np.ndarray
    source_eigenvalues: np.ndarray
    observer_L: np.ndarray
    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    F: np.ndarray
    P: np.ndarray
    spectral_radius: float

    @property
    def label(self) -> str:
        return template_label(self.record_id, self.outer_fold)

    def observer(self, latent: Any) -> np.ndarray:
        values = np.asarray(latent, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise CalibrationFailure("latent observer input must be finite N x 3", "invalid_shape")
        return self.source_mean[None, :] + values @ self.observer_L.T


def _extract_template(path: Path, source_pin: Mapping[str, Any]) -> Template:
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    expected = str(source_pin["sha256"])
    if digest != expected:
        raise CalibrationFailure(f"pinned template SHA mismatch for {path}", "source_identity_mismatch", {"expected": expected, "observed": digest})
    payload = json.loads(raw, parse_constant=_reject_constant)
    head = payload["fit_heads"]["state_h"]
    serialized = head["model"]
    model = b1_core.ConditionalGMM.from_json_dict(serialized)
    if model.components != 1 or model.eta != 0.05 or model.input_dimension != 43 or model.output_dimension != 3:
        raise CalibrationFailure("saved state_h template is not the pinned K1/eta.05/43-to-3 law", "template_contract_error")
    temperature = float(head["temperature"])
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise CalibrationFailure("saved state_h final temperature is invalid", "template_contract_error")

    mean = np.asarray(payload["pca_chart"]["mean"], dtype=np.float64)
    scale = np.asarray(payload["pca_chart"]["scale"], dtype=np.float64)
    components = np.asarray(payload["pca_chart"]["components"], dtype=np.float64)
    eigenvalues = np.asarray(payload["pca_chart"]["eigenvalues"], dtype=np.float64)
    channels = 83 if str(source_pin["record_id"]) == "6" else 58
    if mean.shape != (channels,) or scale.shape != (channels,) or components.shape != (channels, 3) or eigenvalues.shape != (3,):
        raise CalibrationFailure("saved source PCA chart dimensions do not match record metadata", "template_contract_error")
    if not all(np.isfinite(value).all() for value in (mean, scale, components, eigenvalues)) or np.any(scale <= 0.0) or np.any(eigenvalues <= 1e-12):
        raise CalibrationFailure("saved source PCA chart contains invalid values", "template_contract_error")
    observer_L = scale[:, None] * components * np.sqrt(eigenvalues)[None, :]
    if np.linalg.matrix_rank(observer_L) != 3:
        raise CalibrationFailure("saved noiseless observer map is not full column rank", "observer_rank_failure")

    joint_mean = np.asarray(model.joint_means[0], dtype=np.float64)
    joint_cov = np.asarray(model.joint_covariances[0], dtype=np.float64)
    dx = 43
    mu_x, mu_z = joint_mean[:dx], joint_mean[dx:]
    sigma_xx = joint_cov[:dx, :dx]
    sigma_zx = joint_cov[dx:, :dx]
    sigma_xz = joint_cov[:dx, dx:]
    sigma_zz = joint_cov[dx:, dx:]
    lower_x = _require_spd(sigma_xx, "saved state_h input block")
    Hmat = _chol_solve(lower_x, sigma_xz).T
    input_scale = np.asarray(model.input_scaler.scale, dtype=np.float64)
    input_offset = np.asarray(model.input_scaler.mean, dtype=np.float64)
    beta_raw = Hmat / input_scale[None, :]
    intercept = mu_z - Hmat @ (mu_x + input_offset / input_scale)
    A = beta_raw[:, :3]
    B = beta_raw[:, 3:6]
    G = beta_raw[:, 6:]
    conditional_cov = sigma_zz - sigma_zx @ _chol_solve(lower_x, sigma_xz)
    Q = temperature * conditional_cov
    _require_spd(Q, "calibrated template innovation covariance")

    F = np.block([[A, B], [np.eye(3), np.zeros((3, 3))]])
    radius = float(np.max(np.abs(np.linalg.eigvals(F))))
    if not math.isfinite(radius) or not radius < 1.0:
        raise CalibrationFailure("saved state_h companion is not strictly stable; no stabilization is permitted", "unstable_template", {"spectral_radius": radius})
    W = np.zeros((6, 6), dtype=np.float64)
    W[:3, :3] = Q
    P_raw = solve_discrete_lyapunov(F, W)
    P = (P_raw + P_raw.T) * 0.5
    if not np.isfinite(P).all():
        raise CalibrationFailure("stationary Lyapunov solution is nonfinite", "lyapunov_failure")
    _require_spd(P, "stationary companion covariance")
    residual = F @ P @ F.T + W - P
    residual_scale = max(1.0, float(np.max(np.abs(P))))
    residual_max = float(np.max(np.abs(residual)))
    if residual_max > 1e-10 * residual_scale:
        raise CalibrationFailure("stationary Lyapunov residual exceeds numerical bound", "lyapunov_failure", {"max_abs_residual": residual_max})

    template = Template(
        str(source_pin["record_id"]), int(source_pin["outer_fold"]), str(source_pin["path"]), digest,
        temperature, model, mean, scale, components, eigenvalues, observer_L,
        A, B, G, intercept, Q, F, P, radius,
    )
    _verify_extracted_conditional(template)
    return template


def _verify_extracted_conditional(template: Template) -> None:
    raw = np.vstack(
        [
            np.zeros(43, dtype=np.float64),
            np.linspace(-0.4, 0.6, 43, dtype=np.float64),
            np.sin(np.arange(43, dtype=np.float64) * 0.37),
            np.cos(np.arange(43, dtype=np.float64) * 0.19),
        ]
    )
    conditional = template.source_model.conditional(raw, template.source_temperature)
    expected_mean = (
        template.b[None, :]
        + raw[:, :3] @ template.A.T
        + raw[:, 3:6] @ template.B.T
        + raw[:, 6:] @ template.G.T
    )
    actual_mean = conditional.means[:, 0, :]
    actual_cov = conditional.covariances[0] * template.source_temperature
    if not np.allclose(actual_mean, expected_mean, rtol=0.0, atol=2e-11):
        raise CalibrationFailure("raw affine conditional extraction differs from loaded K1 model", "template_extraction_mismatch")
    if not np.allclose(actual_cov, template.Q, rtol=0.0, atol=2e-11):
        raise CalibrationFailure("calibrated Schur covariance differs from loaded K1 model", "template_extraction_mismatch")


def load_templates(protocol: Mapping[str, Any]) -> dict[str, Template]:
    templates: dict[str, Template] = {}
    for pin in _source_record_paths(protocol):
        path = ROOT / str(pin["path"])
        template = _extract_template(path, pin)
        templates[template.label] = template
    if set(templates) != {"6_1", "6_2", "4_1", "4_2"}:
        raise CalibrationFailure("the four matched saved state_h templates are not all present", "template_contract_error")
    return templates


def _npy_header(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                shape, fortran_order, dtype = np.lib.format._read_array_header(handle, version)
    except Exception as error:
        raise CalibrationFailure(f"cannot read NPY header without payload for {path}: {error}", "source_header_failure") from error
    return {"version": list(version), "shape": list(shape), "fortran_order": bool(fortran_order), "dtype": str(dtype)}


def verify_pinned_sources(
    protocol: Mapping[str, Any],
    authorization: Mapping[str, Any],
    preflight: Mapping[str, Any],
    authorization_sha256: str | None = None,
    preflight_sha256: str | None = None,
) -> dict[str, Any]:
    protocol_raw = PROTOCOL_PATH.read_bytes()
    protocol_hash = sha256_bytes(protocol_raw)
    authorization_raw = AUTHORIZATION_PATH.read_bytes()
    preflight_raw = PREFLIGHT_PATH.read_bytes()
    auth_hash = sha256_bytes(authorization_raw)
    preflight_hash = sha256_bytes(preflight_raw)
    if authorization_sha256 is not None and auth_hash != authorization_sha256:
        raise CalibrationFailure("execution authorization hash differs from the explicit CLI binding", "authorization_hash_mismatch")
    if preflight_sha256 is not None and preflight_hash != preflight_sha256:
        raise CalibrationFailure("preflight hash differs from the explicit CLI binding", "preflight_hash_mismatch")
    design_hashes = (authorization["binding"]["finalized_design_protocol_sha256"], preflight["design_binding"]["sha256"])
    if protocol_hash != design_hashes[0] or protocol_hash != design_hashes[1]:
        raise CalibrationFailure("finalized design protocol hash does not match authorization and preflight", "design_binding_mismatch")
    if authorization.get("schema") != "toyoshima_b1_calibration_execution_authorization_v1" or preflight.get("schema") != "toyoshima_b1_calibration_preflight_v1":
        raise CalibrationFailure("authorization or preflight schema mismatch", "release_contract_error")
    execution = preflight.get("execution_configuration", {})
    if (execution.get("dataset_workers") != 1
            or execution.get("blas_threads_per_worker") != 1
            or execution.get("card_order") != ["B1-CAL-1", "B1-CAL-2"]
            or execution.get("resource_snapshot_persisted") is not False):
        raise CalibrationFailure("preflight execution configuration differs from the selected single-worker plan", "release_contract_error")
    if authorization.get("authorization_source") != "user_latest_exact_instruction" or authorization.get("exact_user_instruction") != "同意，请启动训练。":
        raise CalibrationFailure("separate execution authorization does not record the exact user instruction", "release_contract_error")
    if authorization.get("authorized_scope", {}).get("data_scope") != "synthetic_only":
        raise CalibrationFailure("authorization is not synthetic-only", "release_contract_error")
    if authorization.get("execution_gates", []) != [
        "Do not start production until the complete implementation and independent mathematical/source/anti-leak review gate pass.",
        "Run the full production cards sequentially: B1-CAL-1 then B1-CAL-2.",
        "Preserve all failures and report provenance/artifacts at the production review gate.",
    ]:
        raise CalibrationFailure("authorization execution gates differ from the fixed two-card sequence", "release_contract_error")

    model_protocol_path = ROOT / protocol["read_only_sources"]["b1_model_protocol"]["path"]
    model_protocol_hash = sha256_file(model_protocol_path)
    if model_protocol_hash != protocol["read_only_sources"]["b1_model_protocol"]["sha256"]:
        raise CalibrationFailure("immutable B1 model protocol SHA mismatch", "source_identity_mismatch")
    old_metadata_path = FROZEN_ROOT / "metadata_preflight.json"
    old_metadata = load_json(old_metadata_path)
    code_hashes: dict[str, str] = {}
    for filename, expected_hash in B1_CORE_SHA256.items():
        path = FROZEN_ROOT / filename
        observed = sha256_file(path)
        if observed != expected_hash or old_metadata.get("implementation_code_sha256", {}).get(filename) != expected_hash:
            raise CalibrationFailure(f"frozen B1 implementation source SHA mismatch: {filename}", "source_identity_mismatch")
        code_hashes[filename] = observed

    stimulus_base = ROOT.parent / "data_ladder" / "c_elegans_salt" / "stimulus"
    stimulus_receipts: dict[str, Any] = {}
    preflight_stimuli = preflight["source_identity_checks"]["stored_stimulus"]["records"]
    for record_id in ("4", "6"):
        design_item = protocol["shared_design"]["nominal_input"]["stored_nominal_input_source"]["by_record"][record_id]
        identity = next((row for row in preflight_stimuli if str(row["record_id"]) == record_id), None)
        old_record = old_metadata["record_preflights"][record_id]["source_identity"]["inputs"]["stimulus"]
        if identity is None:
            raise CalibrationFailure(f"stored stimulus preflight entry is missing for record {record_id}", "source_identity_mismatch")
        path = stimulus_base / f"{record_id}.npy"
        observed_hash = sha256_file(path)
        observed_bytes = path.stat().st_size
        header = _npy_header(path)
        expected_hash = str(design_item["sha256"])
        expected_bytes = int(design_item["bytes"])
        if (observed_hash != expected_hash or observed_bytes != expected_bytes
                or observed_hash != identity["expected_sha256"] or observed_hash != identity["observed_sha256"]
                or observed_hash != old_record["sha256"] or observed_bytes != int(old_record["bytes"])):
            raise CalibrationFailure(f"pinned stored stimulus source identity mismatch for record {record_id}", "source_identity_mismatch")
        if header != {"version": [1, 0], "shape": [1, N_FRAMES], "fortran_order": False, "dtype": "float32"}:
            raise CalibrationFailure(f"pinned stored stimulus NPY header mismatch for record {record_id}", "source_header_failure", header)
        if identity["npy_header"] != header | {"header_only_inspection": True}:
            raise CalibrationFailure(f"stored stimulus preflight header differs for record {record_id}", "source_header_failure")
        stimulus_receipts[record_id] = {
            "path": str(path), "metadata_path": str(identity["metadata_path"]),
            "sha256": observed_hash, "bytes": observed_bytes, "header": header,
            "payload_values_loaded": False,
        }

    return {
        "status": "passed",
        "design_protocol_sha256": protocol_hash,
        "authorization_sha256": auth_hash,
        "preflight_sha256": preflight_hash,
        "b1_model_protocol_sha256": model_protocol_hash,
        "frozen_code_sha256": code_hashes,
        "stimulus_headers_and_identities": stimulus_receipts,
        "neural_payload_decoded": False,
        "old_training_or_readiness_modified": False,
    }


def load_stored_stimuli(source_receipt: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if source_receipt.get("status") != "passed" or source_receipt.get("neural_payload_decoded") is not False:
        raise CalibrationFailure("stimulus load requires a passed source/auth/preflight guard", "release_contract_error")
    result: dict[str, np.ndarray] = {}
    for record_id, identity in source_receipt["stimulus_headers_and_identities"].items():
        path = Path(identity["path"])
        if sha256_file(path) != identity["sha256"]:
            raise CalibrationFailure(f"stimulus source changed immediately before load for record {record_id}", "source_identity_mismatch")
        stored = np.load(path, allow_pickle=False)
        if stored.shape != (1, N_FRAMES) or stored.dtype != np.dtype("float32"):
            raise CalibrationFailure(f"stored stimulus shape/dtype changed during load for record {record_id}", "source_header_failure")
        values = np.asarray(stored[0], dtype=np.float64)
        del stored
        if values.shape != (N_FRAMES,) or not np.isfinite(values).all():
            raise CalibrationFailure(f"stored stimulus values are invalid for record {record_id}", "nonfinite_input")
        result[record_id] = values
    return result


def record_spec(protocol: Mapping[str, Any], record_id: str) -> dict[str, Any]:
    source = protocol["shared_design"]["records"][record_id]
    return {
        "record_id": record_id,
        "channels": int(source["channels"]),
        "frames": int(protocol["shared_design"]["native_clock"]["frames_per_record"]),
        "cycle_edges_frame": np.asarray(source["cycle_edges_frame"], dtype=np.int64),
        "analysis_phase_first_frame_rounded": float(source["phase_first_frame_rounded"]),
        "analysis_phase_half_period_frames_rounded": float(source["phase_half_period_frames_rounded"]),
    }


def split_ranges(protocol: Mapping[str, Any], outer_fold: int, split: str) -> tuple[tuple[int, int], ...]:
    key = "fold_1" if int(outer_fold) == 1 else "fold_2"
    geometry = protocol["shared_design"]["split_geometry"][key]
    if split == "inner":
        keys = ("inner_fit_cycles", "inner_calibration_cycles", "inner_validation_cycles")
    elif split == "final":
        keys = ("final_fit_cycles", "final_calibration_cycles", "final_test_cycles")
    else:
        raise ValueError(f"unknown split {split!r}")
    return tuple(tuple(int(v) for v in geometry[k]) for k in keys)


def support_receipt(protocol: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    expected_all = protocol["shared_design"]["split_geometry"]["expected_common_origin_counts"]
    for record_id in ("6", "4"):
        record = record_spec(protocol, record_id)
        edges = record["cycle_edges_frame"]
        result[record_id] = {}
        for fold in (1, 2):
            row: dict[str, Any] = {}
            for kind, labels in (("inner", ("inner_fit", "inner_calibration", "inner_validation")), ("final", ("final_fit", "final_calibration", "test"))):
                counts = []
                for cycle_range in split_ranges(protocol, fold, kind):
                    origins = b1_pipeline.origins_for_cycle_range(edges, cycle_range)
                    counts.append(int(origins.size))
                expected = expected_all[record_id][f"outer_{fold}"]
                for label, count in zip(labels, counts, strict=True):
                    if count != int(expected[label]):
                        raise CalibrationFailure(f"common origin support differs for record {record_id}/fold {fold}/{label}", "support_mismatch", {"computed": count, "expected": expected[label]})
                row[kind] = dict(zip(labels, counts, strict=True))
            result[record_id][str(fold)] = row
    return {"status": "passed", "support_by_record_fold": result, "origins_stride": 1, "endpoint_order": ["x2", "x1"]}


def _phase_harmonics(times: np.ndarray, record: Mapping[str, Any]) -> np.ndarray:
    rows = np.asarray(times, dtype=np.int64)
    period = 2.0 * float(record["analysis_phase_half_period_frames_rounded"])
    phase = 2.0 * math.pi * np.mod((rows.astype(np.float64) - float(record["analysis_phase_first_frame_rounded"])) / period, 1.0)
    columns: list[np.ndarray] = []
    for harmonic in range(1, 5):
        columns.extend((np.sin(harmonic * phase), np.cos(harmonic * phase)))
    return np.column_stack(columns)


def cal2_mean_path(protocol: Mapping[str, Any], record_id: str) -> np.ndarray:
    spec = record_spec(protocol, record_id)
    harmonics = _phase_harmonics(np.arange(N_FRAMES, dtype=np.int64), spec)
    cards = [card for card in protocol["cards"] if card.get("id") == "B1-CAL-2"]
    if len(cards) != 1:
        raise CalibrationFailure("protocol must contain exactly one CAL-2 card", "protocol_contract_error")
    coefficients = np.asarray(cards[0]["mean_and_input"]["mean_coefficients_Cm"], dtype=np.float64)
    if coefficients.shape != CAL2_CM.shape or not np.isfinite(coefficients).all() or not np.array_equal(coefficients, CAL2_CM):
        raise CalibrationFailure("CAL-2 mean coefficients differ from the pinned analytic matrix", "protocol_contract_error")
    return harmonics @ coefficients.T


def _direct_covariance(template: Template) -> np.ndarray:
    Q = template.Q
    A = template.A
    return np.block([[Q + A @ Q @ A.T, A @ Q], [Q @ A.T, Q]])


def cal1_truth(template: Template, x0: Any, xminus: Any, d1: Any, d2: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    current = np.asarray(x0, dtype=np.float64)
    previous = np.asarray(xminus, dtype=np.float64)
    first_driver = np.asarray(d1, dtype=np.float64)
    later_driver = np.asarray(d2, dtype=np.float64)
    m1 = template.b + template.A @ current + template.B @ previous + template.G @ first_driver
    m2 = template.b + template.A @ m1 + template.B @ current + template.G @ later_driver
    return m1, m2, _direct_covariance(template)


def gaussian_logpdf(value: Any, mean: Any, covariance: Any) -> float:
    target = np.asarray(value, dtype=np.float64)
    center = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)
    if target.ndim != 1 or center.shape != target.shape or cov.shape != (target.size, target.size):
        raise CalibrationFailure("Gaussian log-density dimensions are inconsistent", "invalid_shape")
    lower = _require_spd(cov, "Gaussian log-density covariance")
    delta = target - center
    whitened = np.linalg.solve(lower, delta)
    result = -0.5 * (target.size * math.log(2.0 * math.pi) + 2.0 * float(np.sum(np.log(np.diag(lower)))) + float(whitened @ whitened))
    if not math.isfinite(result):
        raise CalibrationFailure("Gaussian log density is nonfinite", "nonfinite_score")
    return result


def cal1_composed_logpdf(template: Template, x0: Any, xminus: Any, x1: Any, x2: Any, d1: Any, d2: Any) -> float:
    m1, _m2, _cov = cal1_truth(template, x0, xminus, d1, d2)
    second_mean = template.b + template.A @ np.asarray(x1, dtype=np.float64) + template.B @ np.asarray(x0, dtype=np.float64) + template.G @ np.asarray(d2, dtype=np.float64)
    return gaussian_logpdf(x1, m1, template.Q) + gaussian_logpdf(x2, second_mean, template.Q)


def cal1_direct_logpdf(template: Template, x0: Any, xminus: Any, x1: Any, x2: Any, d1: Any, d2: Any) -> float:
    m1, m2, covariance = cal1_truth(template, x0, xminus, d1, d2)
    return gaussian_logpdf(np.concatenate((np.asarray(x2), np.asarray(x1))), np.concatenate((m2, m1)), covariance)


def _cal2_reduced_truth(
    lambda_value: float,
    m1: np.ndarray,
    m2: np.ndarray,
    mminus: np.ndarray,
    xminus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    variance = 1.0 - lambda_value * lambda_value
    direct_mean = np.concatenate((m2 + lambda_value * (xminus - mminus), m1))
    direct_covariance = np.zeros((6, 6), dtype=np.float64)
    direct_covariance[:3, :3] = variance * np.eye(3)
    direct_covariance[3:, 3:] = np.eye(3)
    return direct_mean, direct_covariance


def oracle_receipt(protocol: Mapping[str, Any], templates: Mapping[str, Template]) -> dict[str, Any]:
    cal1_rows: dict[str, Any] = {}
    for label, template in templates.items():
        check_rows = []
        for index in range(5):
            x0 = np.linspace(-0.31, 0.29, 3) + index * 0.07
            xminus = np.cos(np.arange(3, dtype=np.float64) + index * 0.13)
            d1 = np.linspace(-0.2, 0.3, 37) + index * 0.01
            d2 = np.sin(np.arange(37, dtype=np.float64) * 0.11 + index * 0.03)
            m1, m2, covariance = cal1_truth(template, x0, xminus, d1, d2)
            x1 = m1 + np.array([0.1, -0.2, 0.05])
            x2 = m2 + np.array([-0.03, 0.07, 0.11])
            composed = cal1_composed_logpdf(template, x0, xminus, x1, x2, d1, d2)
            direct = cal1_direct_logpdf(template, x0, xminus, x1, x2, d1, d2)
            diff = abs(composed - direct)
            if diff > 1e-10:
                raise CalibrationFailure("CAL-1 composed/direct oracle log densities differ", "oracle_identity_failure", {"template": label, "probe": index, "absolute_log_density_difference": diff})
            check_rows.append({"probe": index, "absolute_log_density_difference_nats": diff})
        if not np.allclose(covariance, _direct_covariance(template), rtol=0.0, atol=1e-14):
            raise CalibrationFailure("CAL-1 direct covariance block identity failed", "oracle_identity_failure", {"template": label})
        W = np.zeros((6, 6), dtype=np.float64)
        W[:3, :3] = template.Q
        cal1_rows[label] = {
            "spectral_radius": template.spectral_radius,
            "lyapunov_residual_max_abs": float(np.max(np.abs(template.F @ template.P @ template.F.T + W - template.P))),
            "observer_L_rank": int(np.linalg.matrix_rank(template.observer_L)),
            "probes": check_rows,
            "oracle_gate": "passed",
        }

    cal2_rows: dict[str, Any] = {}
    for record_id in ("6", "4"):
        m_path = cal2_mean_path(protocol, record_id)
        t = 149
        m1, m2, mminus = m_path[t + H], m_path[t + TWO_H], m_path[t - H]
        for lambda_value in (0.0, 0.5):
            scale = math.sqrt(1.0 - lambda_value * lambda_value)
            xminus = np.array([0.17, 0.08, -0.21]) + mminus
            r_old = np.array([-0.14, 0.32, 0.07])
            x1 = m1 + lambda_value * r_old + np.array([0.04, -0.03, 0.02])
            x2 = m2 + lambda_value * (xminus - mminus) + np.array([-0.02, 0.05, 0.01])
            first_mean = m1 + lambda_value * r_old
            second_mean = m2 + lambda_value * (xminus - mminus)
            first_cov = scale * scale * np.eye(3)
            second_cov = scale * scale * np.eye(3)
            augmented_composed = gaussian_logpdf(x1, first_mean, first_cov) + gaussian_logpdf(x2, second_mean, second_cov)
            augmented_cov = np.zeros((6, 6), dtype=np.float64)
            augmented_cov[:3, :3] = second_cov
            augmented_cov[3:, 3:] = first_cov
            augmented_mean = np.concatenate((second_mean, first_mean))
            augmented_direct = gaussian_logpdf(np.concatenate((x2, x1)), augmented_mean, augmented_cov)
            if abs(augmented_composed - augmented_direct) > 1e-10:
                raise CalibrationFailure("CAL-2 augmented hidden-lag composition identity failed", "oracle_identity_failure", {"record_id": record_id, "lambda": lambda_value})
            hidden_loading = np.zeros((6, 3), dtype=np.float64)
            hidden_loading[3:, :] = lambda_value * np.eye(3)
            marginalized_mean = np.concatenate((second_mean, m1))
            marginalized_cov = augmented_cov + hidden_loading @ hidden_loading.T
            one_h_marginal_cov = first_cov + lambda_value * lambda_value * np.eye(3)
            if not np.allclose(one_h_marginal_cov, np.eye(3), rtol=0.0, atol=1e-14):
                raise CalibrationFailure("CAL-2 marginalized one-h law differs across lambda arms", "oracle_identity_failure", {"record_id": record_id, "lambda": lambda_value})
            reduced_mean, reduced_cov = _cal2_reduced_truth(lambda_value, m1, m2, mminus, xminus)
            if (not np.allclose(reduced_mean, marginalized_mean, rtol=0.0, atol=1e-14)
                    or not np.allclose(reduced_cov, marginalized_cov, rtol=0.0, atol=1e-14)):
                raise CalibrationFailure("CAL-2 direct law does not recover by marginalizing the old residual", "oracle_identity_failure", {"record_id": record_id, "lambda": lambda_value})
            cal2_rows[f"{record_id}/lambda_{lambda_value:g}"] = {
                "same_one_h_marginal": True,
                "augmented_random_6d_density_difference_nats": abs(augmented_composed - augmented_direct),
                "reduced_direct_mean_and_covariance_recovered": True,
                "state_averaged_oracle_delta_nll_nats": -1.5 * math.log(1.0 - lambda_value * lambda_value),
            }
    expected_half_gap = 0.43152310867767135
    actual_half_gap = -1.5 * math.log(0.75)
    if abs(actual_half_gap - expected_half_gap) > 1e-14:
        raise CalibrationFailure("CAL-2 state-averaged oracle gap constant differs", "oracle_identity_failure")
    return {
        "status": "passed",
        "tolerance_nats": 1e-10,
        "cal1_closed_oracles": cal1_rows,
        "cal2_hidden_lag_oracles": cal2_rows,
        "cal2_lambda_half_state_averaged_gap_nats": actual_half_gap,
        "cal2_lambda_half_mean_kl_component_nats": 0.375,
        "cal2_lambda_half_covariance_kl_component_nats": actual_half_gap - 0.375,
        "note": "Mathematical implementation gates only; no scientific pass/fail or real-record inference.",
    }




def _phase_record(protocol: Mapping[str, Any], record_id: str) -> dict[str, float]:
    record = protocol["shared_design"]["records"][record_id]
    return {
        "analysis_phase_first_frame_rounded": float(record["phase_first_frame_rounded"]),
        "analysis_phase_half_period_frames_rounded": float(record["phase_half_period_frames_rounded"]),
    }


def _mean_path_cal1(template: Template, u_nom: np.ndarray, record: Mapping[str, Any]) -> np.ndarray:
    origins = np.arange(N_FRAMES - H + 1, dtype=np.int64)
    drivers = b1_pipeline.driver_features(
        u_nom, origins, H,
        float(record["analysis_phase_first_frame_rounded"]),
        float(record["analysis_phase_half_period_frames_rounded"]),
    )
    means = np.zeros((N_FRAMES, 3), dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    for t in range(N_FRAMES - H):
        previous = means[t - H] if t >= H else zero
        means[t + H] = template.b + template.A @ means[t] + template.B @ previous + template.G @ drivers[t]
    if not np.isfinite(means).all():
        raise CalibrationFailure("CAL-1 deterministic driven mean path is nonfinite", "nonfinite_prediction")
    return means


def population_chart(
    template: Template,
    mean_path: np.ndarray,
    fit_frame_start: int,
    fit_frame_stop: int,
) -> tuple[Any, np.ndarray, np.ndarray]:
    start, stop = int(fit_frame_start), int(fit_frame_stop)
    if not 0 <= start < stop <= N_FRAMES:
        raise CalibrationFailure("population PCA fit-prefix frame bounds are invalid", "support_failure", {"fit_frame_span": [start, stop]})
    y_means = template.source_mean[None, :] + mean_path[start:stop] @ template.observer_L.T
    mean_y = np.mean(y_means, axis=0)
    # The stationary macro-residue marginal covariance is P[:3,:3] at each frame.
    covariance_x = template.P[:3, :3]
    covariance_y = template.observer_L @ covariance_x @ template.observer_L.T
    centered_means = y_means - mean_y[None, :]
    total_covariance_y = covariance_y + centered_means.T @ centered_means / float(stop - start)
    raw_sd = np.sqrt(np.maximum(np.diag(total_covariance_y), 0.0))
    nonconstant = int(np.count_nonzero(raw_sd > 0.0))
    scale = np.where(raw_sd < 1e-6, 1.0, raw_sd)
    standardized_centered = centered_means / scale[None, :]
    covariance_standardized = covariance_y / scale[:, None] / scale[None, :] + standardized_centered.T @ standardized_centered / float(stop - start)
    covariance_standardized = (covariance_standardized + covariance_standardized.T) * 0.5
    try:
        eigenvalues_all, eigenvectors_all = np.linalg.eigh(covariance_standardized)
    except np.linalg.LinAlgError as error:
        raise CalibrationFailure("population PCA symmetric eigendecomposition failed", "pca_rank_failure") from error
    order = np.argsort(-eigenvalues_all, kind="stable")[:3]
    eigenvalues = eigenvalues_all[order]
    components = eigenvectors_all[:, order].copy()
    if eigenvalues.shape != (3,) or np.any(eigenvalues <= 1e-12) or not np.isfinite(eigenvalues).all():
        raise CalibrationFailure("population PCA top-three eigenvalues fail the frozen rank guard", "pca_rank_failure", {"eigenvalues": eigenvalues.tolist()})
    for column in range(3):
        pivot = int(np.argmax(np.abs(components[:, column])))
        if components[pivot, column] < 0.0:
            components[:, column] *= -1.0
    chart = b1_core.PCAChart(mean_y, scale, components, eigenvalues, nonconstant)
    matrix = (template.observer_L / scale[:, None]).T @ components / np.sqrt(eigenvalues)[None, :]
    offset = ((template.source_mean - mean_y) / scale) @ components / np.sqrt(eigenvalues)
    if matrix.shape != (3, 3) or np.linalg.matrix_rank(matrix) != 3:
        raise CalibrationFailure("population observer-to-stage chart map is not invertible", "observer_rank_failure")
    # Independently verify affine chart action against the unchanged frozen PCA transform.
    probe = np.asarray([[0.0, 0.0, 0.0], [0.3, -0.2, 0.1], [-0.1, 0.4, 0.23]], dtype=np.float64)
    actual = chart.transform(template.observer(probe))
    affine = probe @ matrix + offset[None, :]
    if not np.allclose(actual, affine, rtol=0.0, atol=2e-11):
        raise CalibrationFailure("population stage chart affine map differs from frozen PCA transform", "observer_chart_mismatch")
    return chart, matrix, offset


def _stationary_four_state_covariance(template: Template) -> np.ndarray:
    state_cov = np.empty((18, 18), dtype=np.float64)
    powers = (np.eye(6), template.F, template.F @ template.F)
    for i in range(3):
        for j in range(3):
            if i == j:
                block = template.P
            elif j > i:
                block = template.P @ powers[j - i].T
            else:
                block = powers[i - j] @ template.P
            state_cov[6 * i:6 * (i + 1), 6 * j:6 * (j + 1)] = block
    # (x_t, x_(t-h), x_(t+h), x_(t+2h)) from (xi_k, xi_(k+1), xi_(k+2)).
    indices = np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14], dtype=np.int64)
    result = state_cov[np.ix_(indices, indices)]
    return (result + result.T) * 0.5


@dataclass(frozen=True)
class PopulationRows:
    origins: np.ndarray
    cycle_ids: np.ndarray
    input_means: np.ndarray
    output_means: np.ndarray
    input_covariance: np.ndarray
    input_output_covariance: np.ndarray
    output_covariance: np.ndarray
    true_conditional_covariance: np.ndarray
    input_head: str


def _stage_mean_path(mean_path: np.ndarray, matrix: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return mean_path @ matrix + offset[None, :]


def _population_rows(
    protocol: Mapping[str, Any],
    template: Template,
    record_id: str,
    u_nom: np.ndarray,
    chart_matrix: np.ndarray,
    chart_offset: np.ndarray,
    mean_path: np.ndarray,
    ranges: Sequence[Sequence[int]],
    head_id: str,
) -> PopulationRows:
    record = _phase_record(protocol, record_id)
    edges = record_spec(protocol, record_id)["cycle_edges_frame"]
    pieces = [b1_pipeline.origins_for_cycle_range(edges, cycle_range) for cycle_range in ranges]
    counts = tuple(int(piece.size) for piece in pieces)
    if any(count == 0 for count in counts):
        raise CalibrationFailure("population stage has a planned cycle without common origins", "unsupported_no_origins", {"counts": list(counts)})
    origins = np.concatenate(pieces)
    cycles = np.searchsorted(edges, origins, side="right").astype(np.int64) - 1
    stage_means = _stage_mean_path(mean_path, chart_matrix, chart_offset)
    source_indices = np.column_stack((origins, origins - H, origins + H, origins + TWO_H))
    state_means = stage_means[source_indices]
    covariance_source = _stationary_four_state_covariance(template)
    transform = np.kron(np.eye(4), chart_matrix.T)
    covariance_stage = transform @ covariance_source @ transform.T
    covariance_stage = (covariance_stage + covariance_stage.T) * 0.5
    d1 = b1_pipeline.driver_features(u_nom, origins, H, record["analysis_phase_first_frame_rounded"], record["analysis_phase_half_period_frames_rounded"])
    d2 = b1_pipeline.driver_features(u_nom, origins + H, H, record["analysis_phase_first_frame_rounded"], record["analysis_phase_half_period_frames_rounded"])
    d_two = b1_pipeline.driver_features(u_nom, origins, TWO_H, record["analysis_phase_first_frame_rounded"], record["analysis_phase_half_period_frames_rounded"])

    if head_id == "state_h":
        state_indices = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
        output_indices = np.asarray([6, 7, 8], dtype=np.int64)
        inputs = np.column_stack((state_means[:, 0], state_means[:, 1], d1))
        outputs = state_means[:, 2]
        driver_dimension = d1.shape[1]
        sigma_truth = chart_matrix.T @ template.Q @ chart_matrix
    elif head_id == "state_h_later":
        state_indices = np.asarray([6, 7, 8, 0, 1, 2], dtype=np.int64)
        output_indices = np.asarray([9, 10, 11], dtype=np.int64)
        inputs = np.column_stack((state_means[:, 2], state_means[:, 0], d2))
        outputs = state_means[:, 3]
        driver_dimension = d2.shape[1]
        sigma_truth = chart_matrix.T @ template.Q @ chart_matrix
    elif head_id == "state_direct_2h":
        state_indices = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
        output_indices = np.asarray([9, 10, 11, 6, 7, 8], dtype=np.int64)
        inputs = np.column_stack((state_means[:, 0], state_means[:, 1], d_two))
        outputs = np.column_stack((state_means[:, 3], state_means[:, 2]))
        driver_dimension = d_two.shape[1]
        transform_two = np.kron(np.eye(2), chart_matrix.T)
        sigma_truth = transform_two @ _direct_covariance(template) @ transform_two.T
    else:
        raise ValueError(f"unknown population head {head_id!r}")
    indices = np.concatenate((state_indices, output_indices))
    joint_state_covariance = covariance_stage[np.ix_(indices, indices)]
    input_state_dimension = state_indices.size
    output_dimension = output_indices.size
    input_dimension = input_state_dimension + driver_dimension
    input_covariance = np.zeros((input_dimension, input_dimension), dtype=np.float64)
    input_covariance[:input_state_dimension, :input_state_dimension] = joint_state_covariance[:input_state_dimension, :input_state_dimension]
    input_output_covariance = np.zeros((input_dimension, output_dimension), dtype=np.float64)
    input_output_covariance[:input_state_dimension, :] = joint_state_covariance[:input_state_dimension, input_state_dimension:]
    output_covariance = joint_state_covariance[input_state_dimension:, input_state_dimension:]
    if not all(np.isfinite(value).all() for value in (inputs, outputs, input_covariance, input_output_covariance, output_covariance, sigma_truth)):
        raise CalibrationFailure("population moment rows contain nonfinite values", "nonfinite_data")
    return PopulationRows(origins, cycles, inputs, outputs, input_covariance, input_output_covariance, output_covariance, sigma_truth, head_id)


@dataclass(frozen=True)
class PopulationK1:
    eta: float
    input_mean: np.ndarray
    input_scale: np.ndarray
    input_beta_standardized: np.ndarray
    input_beta_raw: np.ndarray
    intercept: np.ndarray
    covariance: np.ndarray
    joint_mean: np.ndarray
    joint_covariance_unshrunk: np.ndarray
    joint_covariance_shrunk: np.ndarray
    fit_cycle_range: tuple[int, int]
    fit_origin_count: int

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "components": 1,
            "eta": float(self.eta),
            "input_mean": self.input_mean.tolist(),
            "input_scale": self.input_scale.tolist(),
            "input_beta_standardized": self.input_beta_standardized.tolist(),
            "input_beta_raw": self.input_beta_raw.tolist(),
            "intercept": self.intercept.tolist(),
            "conditional_covariance": self.covariance.tolist(),
            "joint_mean": self.joint_mean.tolist(),
            "joint_covariance_unshrunk": self.joint_covariance_unshrunk.tolist(),
            "joint_covariance_shrunk": self.joint_covariance_shrunk.tolist(),
            "fit_cycle_range": list(self.fit_cycle_range),
            "fit_origin_count": int(self.fit_origin_count),
            "scaler_mode": "variance",
            "shrinkage": "(1-eta)*C + eta*I on standardized full joint covariance",
        }


def fit_population_k1(rows: PopulationRows, fit_cycle_range: Sequence[int], eta: float = 0.05) -> PopulationK1:
    cycles = rows.cycle_ids
    fit_range = (int(fit_cycle_range[0]), int(fit_cycle_range[1]))
    fit_mask = (cycles >= fit_range[0]) & (cycles < fit_range[1])
    if not np.any(fit_mask):
        raise CalibrationFailure("population K1 fit has no common-support rows", "unsupported_no_origins")
    fit_cycles = cycles[fit_mask]
    weights = b1_pipeline.cycle_balanced_weights(fit_cycles, fit_range)
    X = rows.input_means[fit_mask]
    Y = rows.output_means[fit_mask]
    mean_x = np.sum(X * weights[:, None], axis=0)
    mean_y = np.sum(Y * weights[:, None], axis=0)
    centered_x = X - mean_x[None, :]
    centered_y = Y - mean_y[None, :]
    cov_x = rows.input_covariance + centered_x.T @ (centered_x * weights[:, None])
    cov_xy = rows.input_output_covariance + centered_x.T @ (centered_y * weights[:, None])
    cov_y = rows.output_covariance + centered_y.T @ (centered_y * weights[:, None])
    covariance_unshrunk = np.block([[cov_x, cov_xy], [cov_xy.T, cov_y]])
    covariance_unshrunk = (covariance_unshrunk + covariance_unshrunk.T) * 0.5
    variance = np.diag(cov_x)
    if np.any(variance < 0.0) or not np.isfinite(variance).all():
        raise CalibrationFailure("population input scaler variance is invalid", "nonfinite_source_mean_or_variance")
    scale = np.where(variance == 0.0, 1.0, np.sqrt(variance))
    standardizer = np.ones(mean_x.size + mean_y.size, dtype=np.float64)
    standardizer[:mean_x.size] = 1.0 / scale
    covariance_standardized = covariance_unshrunk * standardizer[:, None] * standardizer[None, :]
    covariance_shrunk = (1.0 - float(eta)) * covariance_standardized + float(eta) * np.eye(covariance_standardized.shape[0])
    dx = mean_x.size
    sigma_xx = covariance_shrunk[:dx, :dx]
    sigma_xy = covariance_shrunk[:dx, dx:]
    sigma_yx = covariance_shrunk[dx:, :dx]
    sigma_yy = covariance_shrunk[dx:, dx:]
    lower = _require_spd(sigma_xx, "population shrunk input covariance")
    beta_standardized = _chol_solve(lower, sigma_xy)
    covariance = sigma_yy - sigma_yx @ beta_standardized
    _require_spd(covariance, "population conditional K1 covariance")
    beta_raw = beta_standardized / scale[:, None]
    intercept = mean_y - (mean_x / scale) @ beta_standardized
    return PopulationK1(
        float(eta), mean_x, scale, beta_standardized, beta_raw, intercept, covariance,
        np.concatenate((np.zeros(dx), mean_y)), covariance_unshrunk, covariance_shrunk,
        fit_range, int(np.count_nonzero(fit_mask)),
    )


def _logdet_spd(covariance: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    lower = _require_spd(covariance, name)
    return lower, 2.0 * float(np.sum(np.log(np.diag(lower))))


def population_expected_scores(model: PopulationK1, rows: PopulationRows, temperature: float) -> dict[str, np.ndarray]:
    if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise CalibrationFailure("population temperature must be positive and finite", "invalid_temperature")
    lower_q, logdet_q = _logdet_spd(model.covariance, "population fitted covariance")
    beta = model.input_beta_raw
    cov_error = (
        rows.output_covariance
        + beta.T @ rows.input_covariance @ beta
        - rows.input_output_covariance.T @ beta
        - beta.T @ rows.input_output_covariance
    )
    cov_error = (cov_error + cov_error.T) * 0.5
    diff_means = rows.output_means - (model.intercept[None, :] + rows.input_means @ beta)
    solved_means = np.linalg.solve(lower_q, diff_means.T)
    mean_quadratic = np.sum(solved_means * solved_means, axis=0)
    solved_cov_error = np.linalg.solve(lower_q, cov_error)
    solved_cov_error = np.linalg.solve(lower_q, solved_cov_error.T).T
    trace_error = float(np.trace(solved_cov_error))
    trace_base = trace_error + mean_quadratic
    logdet_temperature = logdet_q + model.covariance.shape[0] * math.log(float(temperature))
    expected_nll = 0.5 * (
        model.covariance.shape[0] * math.log(2.0 * math.pi)
        + logdet_temperature
        + trace_base / float(temperature)
    )

    _lower_true, logdet_true = _logdet_spd(rows.true_conditional_covariance, "population analytic truth covariance")
    # The conditional mean misspecification second moment is cov_error - Sigma_true.
    mean_diff_cov = cov_error - rows.true_conditional_covariance
    solved_mean_diff = np.linalg.solve(lower_q, mean_diff_cov)
    solved_mean_diff = np.linalg.solve(lower_q, solved_mean_diff.T).T
    mean_diff_trace = float(np.trace(solved_mean_diff))
    mean_kl = 0.5 * (mean_diff_trace + mean_quadratic) / float(temperature)
    solved_true = np.linalg.solve(lower_q, rows.true_conditional_covariance)
    solved_true = np.linalg.solve(lower_q, solved_true.T).T
    covariance_kl = 0.5 * (
        float(np.trace(solved_true)) / float(temperature)
        - model.covariance.shape[0]
        + logdet_temperature
        - logdet_true
    )
    entropy = 0.5 * (model.covariance.shape[0] * (1.0 + math.log(2.0 * math.pi)) + logdet_true)
    excess = expected_nll - entropy
    n = rows.origins.size
    return {
        "expected_nll": np.asarray(expected_nll, dtype=np.float64).reshape(n),
        "excess_oracle_nll": np.asarray(excess, dtype=np.float64).reshape(n),
        "mean_kl_component": np.asarray(mean_kl, dtype=np.float64).reshape(n),
        "covariance_kl_component": np.full(n, float(covariance_kl), dtype=np.float64),
        "oracle_entropy": np.full(n, float(entropy), dtype=np.float64),
    }


def population_composed_joint_gaussian_kl(
    model: PopulationK1,
    first_rows: PopulationRows,
    later_rows: PopulationRows,
    direct_rows: PopulationRows,
    first_scores: Mapping[str, np.ndarray],
    later_scores: Mapping[str, np.ndarray],
    temperature: float,
) -> dict[str, Any]:
    """Decompose the exact composed state_h law against the direct 6D truth."""
    beta = model.input_beta_raw
    if beta.shape[0] < 6 or beta.shape[1] != 3:
        raise CalibrationFailure("composed population state_h beta must contain two 3D state blocks", "population_composition_shape")
    a_q = beta[:3, :].T
    b_q = beta[3:6, :].T
    q_covariance = float(temperature) * model.covariance
    h_q = np.block([[a_q @ a_q + b_q, a_q @ b_q], [a_q, b_q]])
    v_q = np.block([
        [q_covariance + a_q @ q_covariance @ a_q.T, a_q @ q_covariance],
        [q_covariance @ a_q.T, q_covariance],
    ])

    if direct_rows.input_covariance.shape[0] < 6 or direct_rows.output_means.shape[1] != 6:
        raise CalibrationFailure("population direct truth must expose six state inputs and outputs", "population_composition_shape")
    p_stage = direct_rows.input_covariance[:6, :6]
    c_state_output = direct_rows.input_output_covariance[:6, :]
    lower_stage = _require_spd(p_stage, "population direct 6D state covariance")
    h_p = _chol_solve(lower_stage, c_state_output).T
    v_p = direct_rows.true_conditional_covariance
    if v_p.shape != (6, 6):
        raise CalibrationFailure("population direct truth covariance must be 6D", "population_composition_shape")

    truth_mean = direct_rows.output_means
    first_mean = model.intercept[None, :] + first_rows.input_means @ beta
    later_q_inputs = np.array(later_rows.input_means, dtype=np.float64, copy=True)
    later_q_inputs[:, :3] = first_mean
    later_mean = model.intercept[None, :] + later_q_inputs @ beta
    q_mean = np.column_stack((later_mean, first_mean))
    delta_mean = truth_mean - q_mean

    h_error = h_p - h_q
    mean_error_covariance = h_error @ p_stage @ h_error.T
    lower_q, logdet_q = _logdet_spd(v_q, "composed population fitted 6D covariance")
    solved_delta = np.linalg.solve(lower_q, delta_mean.T)
    mean_quadratic = np.sum(solved_delta * solved_delta, axis=0)
    solved_mean_covariance = np.linalg.solve(lower_q, mean_error_covariance)
    solved_mean_covariance = np.linalg.solve(lower_q, solved_mean_covariance.T).T
    trace_mean_covariance = float(np.trace(solved_mean_covariance))
    mean_kl = 0.5 * (mean_quadratic + trace_mean_covariance)

    _lower_p, logdet_p = _logdet_spd(v_p, "composed population true 6D covariance")
    solved_v_p = np.linalg.solve(lower_q, v_p)
    solved_v_p = np.linalg.solve(lower_q, solved_v_p.T).T
    covariance_kl = 0.5 * (float(np.trace(solved_v_p)) - 6.0 + logdet_q - logdet_p)
    chain_nll = np.asarray(first_scores["expected_nll"]) + np.asarray(later_scores["expected_nll"])
    true_entropy = 0.5 * (6.0 * (1.0 + math.log(2.0 * math.pi)) + logdet_p)
    chain_excess = np.asarray(first_scores["excess_oracle_nll"]) + np.asarray(later_scores["excess_oracle_nll"])
    joint_excess = mean_kl + covariance_kl
    nll_identity_error = chain_nll - (true_entropy + joint_excess)
    excess_identity_error = chain_excess - joint_excess
    if (not np.isfinite(joint_excess).all()
            or not np.allclose(nll_identity_error, 0.0, atol=2e-8, rtol=0.0)
            or not np.allclose(excess_identity_error, 0.0, atol=2e-8, rtol=0.0)):
        raise CalibrationFailure(
            f"exact composed 6D Gaussian KL disagrees with chain-rule scores: "
            f"max_nll={float(np.max(np.abs(nll_identity_error))):.6g}, "
            f"max_excess={float(np.max(np.abs(excess_identity_error))):.6g}",
            "population_composed_kl_identity_failure",
            {
                "max_abs_nll_identity_error": float(np.max(np.abs(nll_identity_error))),
                "max_abs_excess_identity_error": float(np.max(np.abs(excess_identity_error))),
            },
        )
    return {
        "mean_kl_component": np.asarray(mean_kl, dtype=np.float64),
        "covariance_kl_component": np.full(chain_excess.size, float(covariance_kl), dtype=np.float64),
        "expected_nll": chain_nll,
        "excess_oracle_nll": chain_excess,
        "conditional_mean_map_q": h_q.tolist(),
        "conditional_mean_map_truth": h_p.tolist(),
        "conditional_covariance_q": v_q.tolist(),
        "conditional_covariance_truth": v_p.tolist(),
        "stage_state_covariance": p_stage.tolist(),
        "max_abs_nll_identity_error": float(np.max(np.abs(nll_identity_error))),
        "max_abs_excess_identity_error": float(np.max(np.abs(excess_identity_error))),
        "decomposition": "exact_composed_6D_joint_gaussian_mean_and_covariance_KL",
    }


def _cycle_equal_summary(values: np.ndarray, cycle_ids: np.ndarray, cycle_range: Sequence[int]) -> dict[str, Any]:
    by_cycle: dict[str, Any] = {}
    means: list[float] = []
    for cycle in range(int(cycle_range[0]), int(cycle_range[1])):
        selected = np.asarray(values)[np.asarray(cycle_ids) == cycle]
        if selected.size == 0:
            by_cycle[str(cycle)] = {"status": "unsupported_no_origins", "support": 0, "value": None}
            continue
        if not np.isfinite(selected).all():
            raise CalibrationFailure("population cycle score is nonfinite", "nonfinite_score", {"cycle": cycle})
        value = float(np.mean(selected))
        means.append(value)
        by_cycle[str(cycle)] = {"status": "ok", "support": int(selected.size), "value": value}
    complete = len(means) == int(cycle_range[1]) - int(cycle_range[0])
    return {
        "status": "ok" if complete else "comparison_not_estimable",
        "cycles": by_cycle,
        "cycle_equal_mean": float(np.mean(means)) if complete else None,
        "complete_planned_cycles": bool(complete),
        "planned_cycle_count": int(cycle_range[1]) - int(cycle_range[0]),
    }


def _select_population_temperature(model: PopulationK1, rows: PopulationRows, grid: Sequence[float], cycles: Sequence[int]) -> dict[str, Any]:
    scores: list[tuple[float, float]] = []
    diagnostics = []
    for temperature in grid:
        expected = population_expected_scores(model, rows, float(temperature))["expected_nll"]
        summary = _cycle_equal_summary(expected, rows.cycle_ids, cycles)
        if summary["status"] != "ok":
            raise CalibrationFailure("population expected temperature calibration lacks planned support", "unsupported_no_origins")
        score = float(summary["cycle_equal_mean"])
        scores.append((score, float(temperature)))
        diagnostics.append({"temperature": float(temperature), "expected_native_calibration_nll": score})
    best_score, selected = min(scores, key=lambda item: (item[0], abs(math.log(item[1])), item[1]))
    return {
        "selected_temperature": selected,
        "expected_native_calibration_nll": best_score,
        "temperature_at_grid_boundary": selected == float(grid[0]) or selected == float(grid[-1]),
        "candidates": diagnostics,
    }


def population_analysis(
    protocol: Mapping[str, Any],
    templates: Mapping[str, Template],
    stimuli: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    grid = TEMPERATURES
    for label, template in templates.items():
        record_id = template.record_id
        fold = template.outer_fold
        record = record_spec(protocol, record_id)
        phase_record = _phase_record(protocol, record_id)
        u_nom = stimuli[record_id]
        mean_path = _mean_path_cal1(template, u_nom, phase_record)
        final_ranges = split_ranges(protocol, fold, "final")
        edges = record["cycle_edges_frame"]
        fit_stop = int(edges[final_ranges[0][1]])
        chart, chart_matrix, chart_offset = population_chart(template, mean_path, int(edges[0]), fit_stop)
        fit_h = _population_rows(protocol, template, record_id, u_nom, chart_matrix, chart_offset, mean_path, final_ranges, "state_h")
        fit_direct = _population_rows(protocol, template, record_id, u_nom, chart_matrix, chart_offset, mean_path, final_ranges, "state_direct_2h")
        fit_later = _population_rows(protocol, template, record_id, u_nom, chart_matrix, chart_offset, mean_path, final_ranges, "state_h_later")
        fit_range, calibration_range, test_range = final_ranges
        model_h = fit_population_k1(fit_h, fit_range, eta=0.05)
        model_direct = fit_population_k1(fit_direct, fit_range, eta=0.05)
        calibration_slice = fit_h.cycle_ids
        cal_mask_h = (calibration_slice >= calibration_range[0]) & (calibration_slice < calibration_range[1])
        cal_mask_direct = (fit_direct.cycle_ids >= calibration_range[0]) & (fit_direct.cycle_ids < calibration_range[1])
        cal_h = PopulationRows(
            fit_h.origins[cal_mask_h], fit_h.cycle_ids[cal_mask_h], fit_h.input_means[cal_mask_h], fit_h.output_means[cal_mask_h],
            fit_h.input_covariance, fit_h.input_output_covariance, fit_h.output_covariance, fit_h.true_conditional_covariance, fit_h.input_head,
        )
        cal_direct = PopulationRows(
            fit_direct.origins[cal_mask_direct], fit_direct.cycle_ids[cal_mask_direct], fit_direct.input_means[cal_mask_direct], fit_direct.output_means[cal_mask_direct],
            fit_direct.input_covariance, fit_direct.input_output_covariance, fit_direct.output_covariance, fit_direct.true_conditional_covariance, fit_direct.input_head,
        )
        temperature_h = _select_population_temperature(model_h, cal_h, grid, calibration_range)
        temperature_direct = _select_population_temperature(model_direct, cal_direct, grid, calibration_range)
        test_mask = (fit_h.cycle_ids >= test_range[0]) & (fit_h.cycle_ids < test_range[1])
        test_direct_mask = (fit_direct.cycle_ids >= test_range[0]) & (fit_direct.cycle_ids < test_range[1])
        test_later_mask = (fit_later.cycle_ids >= test_range[0]) & (fit_later.cycle_ids < test_range[1])
        test_h = PopulationRows(
            fit_h.origins[test_mask], fit_h.cycle_ids[test_mask], fit_h.input_means[test_mask], fit_h.output_means[test_mask],
            fit_h.input_covariance, fit_h.input_output_covariance, fit_h.output_covariance, fit_h.true_conditional_covariance, fit_h.input_head,
        )
        test_direct = PopulationRows(
            fit_direct.origins[test_direct_mask], fit_direct.cycle_ids[test_direct_mask], fit_direct.input_means[test_direct_mask], fit_direct.output_means[test_direct_mask],
            fit_direct.input_covariance, fit_direct.input_output_covariance, fit_direct.output_covariance, fit_direct.true_conditional_covariance, fit_direct.input_head,
        )
        test_later = PopulationRows(
            fit_later.origins[test_later_mask], fit_later.cycle_ids[test_later_mask], fit_later.input_means[test_later_mask], fit_later.output_means[test_later_mask],
            fit_later.input_covariance, fit_later.input_output_covariance, fit_later.output_covariance, fit_later.true_conditional_covariance, fit_later.input_head,
        )
        if not (np.array_equal(test_h.origins, test_direct.origins) and np.array_equal(test_h.origins, test_later.origins)):
            raise CalibrationFailure("population direct/composed origin supports differ", "support_mismatch", {"template": label})

        test_layers: dict[str, Any] = {}
        for condition, temp_h, temp_direct in (
            ("population_K1_eta_005_T_grid", float(temperature_h["selected_temperature"]), float(temperature_direct["selected_temperature"])),
            ("population_K1_eta_005_T1", 1.0, 1.0),
        ):
            h_first_scores = population_expected_scores(model_h, test_h, temp_h)
            h_later_scores = population_expected_scores(model_h, test_later, temp_h)
            direct_scores = population_expected_scores(model_direct, test_direct, temp_direct)
            composed_joint = population_composed_joint_gaussian_kl(
                model_h, test_h, test_later, test_direct, h_first_scores, h_later_scores, temp_h,
            )
            comp_nll = composed_joint["expected_nll"]
            comp_excess = composed_joint["excess_oracle_nll"]
            comp_mean = composed_joint["mean_kl_component"]
            comp_cov = composed_joint["covariance_kl_component"]
            direct_nll = direct_scores["expected_nll"]
            delta = comp_nll - direct_nll
            joint_report = {
                key: value for key, value in composed_joint.items()
                if key not in {"mean_kl_component", "covariance_kl_component", "expected_nll", "excess_oracle_nll"}
            }
            joint_report["per_origin_mean_kl_component"] = comp_mean.tolist()
            joint_report["per_origin_covariance_kl_component"] = comp_cov.tolist()
            joint_report["per_origin_excess_oracle_nll"] = comp_excess.tolist()
            per_cycle: dict[str, Any] = {}
            for cycle in range(test_range[0], test_range[1]):
                selected = test_h.cycle_ids == cycle
                support = int(np.count_nonzero(selected))
                if support == 0:
                    per_cycle[str(cycle)] = {"status": "unsupported_no_origins", "support": 0}
                    continue
                per_cycle[str(cycle)] = {
                    "status": "ok", "support": support,
                    "delta_NLL_comp_minus_direct": float(np.mean(delta[selected])),
                    "excess_oracle_log_score_comp": float(np.mean(comp_excess[selected])),
                    "excess_oracle_log_score_direct": float(np.mean(direct_scores["excess_oracle_nll"][selected])),
                    "mean_KL_component_comp": float(np.mean(comp_mean[selected])),
                    "covariance_KL_component_comp": float(np.mean(comp_cov[selected])),
                    "mean_KL_component_direct": float(np.mean(direct_scores["mean_kl_component"][selected])),
                    "covariance_KL_component_direct": float(np.mean(direct_scores["covariance_kl_component"][selected])),
                    "expected_NLL_comp": float(np.mean(comp_nll[selected])),
                    "expected_NLL_direct": float(np.mean(direct_nll[selected])),
                }
            test_layers[condition] = {
                "status": "ok" if all(row.get("status") == "ok" for row in per_cycle.values()) else "comparison_not_estimable",
                "temperature_state_h": temp_h,
                "temperature_state_direct_2h": temp_direct,
                "composed_6D_joint_gaussian_KL_decomposition": joint_report,
                "test_cycle_results": per_cycle,
                "cycle_equal_summary": {
                    "delta_NLL_comp_minus_direct": _cycle_equal_summary(delta, test_h.cycle_ids, test_range),
                    "excess_oracle_log_score_comp": _cycle_equal_summary(comp_excess, test_h.cycle_ids, test_range),
                    "excess_oracle_log_score_direct": _cycle_equal_summary(direct_scores["excess_oracle_nll"], test_h.cycle_ids, test_range),
                    "mean_KL_component_comp": _cycle_equal_summary(comp_mean, test_h.cycle_ids, test_range),
                    "covariance_KL_component_comp": _cycle_equal_summary(comp_cov, test_h.cycle_ids, test_range),
                    "mean_KL_component_direct": _cycle_equal_summary(direct_scores["mean_kl_component"], test_h.cycle_ids, test_range),
                    "covariance_KL_component_direct": _cycle_equal_summary(direct_scores["covariance_kl_component"], test_h.cycle_ids, test_range),
                },
                "nonnegative_excess_gate": False,
            }
        results[label] = {
            "status": "ok",
            "scope": "deterministic_population_moment_analysis_not_finite_candidate_selection",
            "record_id": record_id,
            "outer_fold": fold,
            "fit_frame_span_half_open": [int(edges[0]), fit_stop],
            "fit_cycle_range": list(fit_range),
            "calibration_cycle_range": list(calibration_range),
            "test_cycle_range": list(test_range),
            "population_chart": chart.to_json_dict(),
            "latent_to_stage_matrix": chart_matrix.tolist(),
            "latent_to_stage_offset": chart_offset.tolist(),
            "observer_to_stage_rank": int(np.linalg.matrix_rank(chart_matrix)),
            "state_h_population_K1_eta_005": {
                "model": model_h.to_json_dict(), "expected_native_temperature_selection": temperature_h,
            },
            "state_direct_2h_population_K1_eta_005": {
                "model": model_direct.to_json_dict(), "expected_native_temperature_selection": temperature_direct,
            },
            "analyses": test_layers,
            "bias_boundary": "Fixed eta/temperature population excess may persist at infinite sample size; this is not an additive bias-variance decomposition or full K1/K2 selection analysis.",
        }
    return {
        "status": "passed",
        "population_analysis_label": "population_K1_eta_005_T_grid_and_T1",
        "template_count": len(results),
        "templates": results,
        "source_stimulus_values_loaded": True,
        "neural_payload_decoded": False,
    }


def rng_namespace(card_id: str, template: str, replicate: int, arm_id: str, stream: str) -> str:
    if stream == "trajectory":
        return f"card={card_id}|template={template}|replicate={int(replicate)}|arm={arm_id}|stream=trajectory"
    raise ValueError(f"unsupported DGM stream {stream!r}")


def forecast_namespace(
    card_id: str, template: str, replicate: int, arm_id: str, law_id: str,
    record_id: str, fold: int, origin: int, batch: int,
) -> str:
    return (
        f"card={card_id}|template={template}|replicate={int(replicate)}|arm={arm_id}"
        f"|forecast_id={law_id}|record={record_id}|fold={int(fold)}|stage=final_test"
        f"|origin={int(origin)}|batch={int(batch)}"
    )


def generate_cal1_latent(
    template: Template,
    u_nom: np.ndarray,
    record: Mapping[str, Any],
    K: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    init_cov = np.kron(K, template.P)
    init_factor = _require_spd(init_cov, "CAL-1 stacked initial covariance")
    innovation_cov = np.kron(K, template.Q)
    innovation_factor = _require_spd(innovation_cov, "CAL-1 stacked innovation covariance")
    # The mandated call order is one normal(174), followed by one normal(87) per
    # increasing macro-index block. Rows are residue-major, then state coordinate.
    initial = init_factor @ rng.standard_normal(H * 6)
    state = initial.reshape(H, 6)
    latent = np.empty((N_FRAMES, 3), dtype=np.float64)
    latent.fill(np.nan)
    for residue in range(H):
        latent[residue] = state[residue, :3]
    driver_origins = np.arange(N_FRAMES - H + 1, dtype=np.int64)
    driver = b1_pipeline.driver_features(
        u_nom, driver_origins, H,
        float(record["analysis_phase_first_frame_rounded"]),
        float(record["analysis_phase_half_period_frames_rounded"]),
    )
    for macro_index in range((N_FRAMES - 1) // H):
        innovation_block = innovation_factor @ rng.standard_normal(H * 3)
        innovations = innovation_block.reshape(H, 3)
        current_times = np.arange(H, dtype=np.int64) + H * macro_index
        active = current_times + H < N_FRAMES
        for residue in np.flatnonzero(active):
            t = int(current_times[residue])
            previous = state[residue, 3:]
            current = state[residue, :3]
            next_value = (
                template.b + template.A @ current + template.B @ previous
                + template.G @ driver[t] + innovations[residue]
            )
            latent[t + H] = next_value
            state[residue, 3:] = current
            state[residue, :3] = next_value
    if not np.isfinite(latent).all():
        missing = np.argwhere(~np.isfinite(latent))
        raise CalibrationFailure("CAL-1 macro-chain generation left ungenerated frames", "trajectory_generation_failure", {"first_missing": missing[:5].tolist()})
    return latent


def generate_cal2_latent(
    protocol: Mapping[str, Any],
    record_id: str,
    lambda_value: float,
    K: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if lambda_value not in (0.0, 0.5):
        raise ValueError("CAL-2 lambda must be one of the frozen arms 0 or .5")
    innovation_cov = np.kron(K, np.eye(3, dtype=np.float64))
    factor = _require_spd(innovation_cov, "CAL-2 stacked residual covariance")
    # Three independent initial macro blocks k=-2,-1,0, then one normal(87)
    # innovation vector per increasing k; arm namespaces are independent.
    old = (factor @ rng.standard_normal(H * 3)).reshape(H, 3)
    middle = (factor @ rng.standard_normal(H * 3)).reshape(H, 3)
    current = (factor @ rng.standard_normal(H * 3)).reshape(H, 3)
    mean_path = cal2_mean_path(protocol, record_id)
    latent = np.empty((N_FRAMES, 3), dtype=np.float64)
    latent.fill(np.nan)
    for residue in range(H):
        latent[residue] = mean_path[residue] + current[residue]
    innovation_scale = math.sqrt(1.0 - lambda_value * lambda_value)
    for macro_index in range((N_FRAMES - 1) // H):
        epsilon = (factor @ rng.standard_normal(H * 3)).reshape(H, 3)
        new = lambda_value * old + innovation_scale * epsilon
        current_times = np.arange(H, dtype=np.int64) + H * macro_index
        active = current_times + H < N_FRAMES
        for residue in np.flatnonzero(active):
            latent[int(current_times[residue]) + H] = mean_path[int(current_times[residue]) + H] + new[residue]
        old, middle, current = middle, current, new
    if not np.isfinite(latent).all():
        missing = np.argwhere(~np.isfinite(latent))
        raise CalibrationFailure("CAL-2 macro-chain generation left ungenerated frames", "trajectory_generation_failure", {"first_missing": missing[:5].tolist()})
    return latent


def trajectory_rng(card_id: str, template: str, replicate: int, arm_id: str) -> np.random.Generator:
    return namespaced_rng(rng_namespace(card_id, template, replicate, arm_id, "trajectory"))


def make_cal2_oracle_values(
    protocol: Mapping[str, Any], record_id: str, lambda_value: float,
    origins: np.ndarray, xminus: np.ndarray,
) -> dict[str, np.ndarray]:
    m = cal2_mean_path(protocol, record_id)
    t = np.asarray(origins, dtype=np.int64)
    m1 = m[t + H]
    m2 = m[t + TWO_H]
    mminus = m[t - H]
    rho = xminus - mminus
    direct_mean = np.column_stack((m2 + lambda_value * rho, m1))
    direct_covariance = np.zeros((6, 6), dtype=np.float64)
    direct_covariance[:3, :3] = (1.0 - lambda_value * lambda_value) * np.eye(3)
    direct_covariance[3:, 3:] = np.eye(3)
    composed_mean = np.column_stack((m2, m1))
    composed_covariance = np.eye(6, dtype=np.float64)
    conditional_kl = 0.5 * (lambda_value * lambda_value * (np.sum(rho * rho, axis=1) - 3.0) - 3.0 * math.log(1.0 - lambda_value * lambda_value))
    return {
        "m1": m1, "m2": m2, "mminus": mminus, "rho": rho,
        "direct_mean": direct_mean, "direct_covariance": direct_covariance,
        "composed_mean": composed_mean, "composed_covariance": composed_covariance,
        "conditional_oracle_kl": conditional_kl,
    }


def cal1_oracle_arrays(
    template: Template,
    origins: np.ndarray,
    latent: np.ndarray,
    driver_first: np.ndarray,
    driver_later: np.ndarray,
    chart_matrix: np.ndarray,
    chart_offset: np.ndarray,
) -> dict[str, np.ndarray]:
    t = np.asarray(origins, dtype=np.int64)
    x0 = latent[t]
    xminus = latent[t - H]
    x1 = latent[t + H]
    x2 = latent[t + TWO_H]
    m1 = template.b[None, :] + x0 @ template.A.T + xminus @ template.B.T + driver_first @ template.G.T
    m2 = template.b[None, :] + m1 @ template.A.T + x0 @ template.B.T + driver_later @ template.G.T
    mean_first_stage = m1 @ chart_matrix + chart_offset[None, :]
    observed_x1_stage = x1 @ chart_matrix + chart_offset[None, :]
    second_mean_stage = (template.b[None, :] + x1 @ template.A.T + x0 @ template.B.T + driver_later @ template.G.T) @ chart_matrix + chart_offset[None, :]
    mean_direct_stage = np.column_stack((m2 @ chart_matrix + chart_offset[None, :], mean_first_stage))
    target_stage = np.column_stack((x2 @ chart_matrix + chart_offset[None, :], observed_x1_stage))
    covariance_direct_source = _direct_covariance(template)
    transform = np.kron(np.eye(2), chart_matrix.T)
    covariance_direct_stage = transform @ covariance_direct_source @ transform.T
    covariance_h_stage = chart_matrix.T @ template.Q @ chart_matrix
    logdet_adjustment = 2.0 * float(np.linalg.slogdet(chart_matrix)[1])
    # The output map is x_stage=x_source@M+c, so six-dimensional NLL gains 2 log|det M|.
    direct_source = np.asarray([
        gaussian_logpdf(np.concatenate((x2[i], x1[i])), np.concatenate((m2[i], m1[i])), covariance_direct_source)
        for i in range(t.size)
    ])
    composed_source = np.asarray([
        gaussian_logpdf(x1[i], m1[i], template.Q)
        + gaussian_logpdf(x2[i], template.b + template.A @ x1[i] + template.B @ x0[i] + template.G @ driver_later[i], template.Q)
        for i in range(t.size)
    ])
    oracle_difference = np.abs(composed_source - direct_source)
    if not np.isfinite(oracle_difference).all() or np.any(oracle_difference > 1e-10):
        raise CalibrationFailure(
            "per-origin CAL-1 composed/direct oracle log densities differ beyond float64 tolerance",
            "oracle_identity_failure",
            {"max_absolute_log_density_difference_nats": float(np.max(oracle_difference))},
        )
    direct_nll_stage = -direct_source + logdet_adjustment
    composed_nll_stage = -composed_source + logdet_adjustment
    return {
        "x0_source": x0, "xminus_source": xminus, "x1_source": x1, "x2_source": x2,
        "mean_first_stage": mean_first_stage,
        "observed_x1_stage": observed_x1_stage,
        "second_mean_stage": second_mean_stage,
        "mean_direct_stage": mean_direct_stage,
        "target_stage": target_stage,
        "covariance_h_stage": covariance_h_stage,
        "covariance_direct_stage": covariance_direct_stage,
        "direct_oracle_nll_stage": direct_nll_stage,
        "composed_oracle_nll_stage": composed_nll_stage,
        "oracle_delta_nll_stage": composed_nll_stage - direct_nll_stage,
        "oracle_excess_direct": np.zeros(t.size, dtype=np.float64),
        "oracle_excess_composed": np.zeros(t.size, dtype=np.float64),
    }


def serialize_template(template: Template) -> dict[str, Any]:
    return {
        "record_id": template.record_id,
        "outer_fold": template.outer_fold,
        "source_path": template.source_path,
        "source_sha256": template.source_sha256,
        "source_temperature": template.source_temperature,
        "input_dimension": 43,
        "output_dimension": 3,
        "conditional_extraction": {
            "A": template.A.tolist(), "B": template.B.tolist(), "G": template.G.tolist(), "b": template.b.tolist(),
            "Q_calibrated": template.Q.tolist(),
        },
        "spectral_radius": template.spectral_radius,
        "stationary_companion_covariance": template.P.tolist(),
        "observer_L": template.observer_L.tolist(),
        "observer_L_rank": int(np.linalg.matrix_rank(template.observer_L)),
        "source_model": template.source_model.to_json_dict(),
    }
