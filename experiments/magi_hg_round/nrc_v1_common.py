"""Shared utilities for MAGI Numerical Reference Core v1 (new files only)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/nrc_v1_protocol.json"
DESIGN_DOC = "docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md"
SCHEMA = "magi_hg.nrc_v1"
DT = 0.25
LMAX = 500.0
COUNT_CACHE = "/tmp/magi_p0_counts_cache.npz"
PROBES = [12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8]

EXPECTED_FROZEN = {
    "docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md": "71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc",
    "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md": "ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6",
    "results/magi_hg/p0defg_protocol.json": "5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2",
    "experiments/magi_hg_round/m6_plds.py": "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e",
    "docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md": "fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c",
    "results/magi_hg/p0e_emission_ablation_sim.json": "968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4",
    "experiments/magi_hg_round/p0defg_common.py": "8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560",
    "experiments/magi_hg_round/p0e_emission_ablation.py": "c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708",
    "experiments/magi_hg_round/p0g_optimizer_audit.py": "9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa",
    "docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md": "9a0f0306bc15619539229fcd0ea0ea9188444c44569dc47850007b8ef5cf3695",
    "experiments/magi_hg_round/p0d_quadrature_tail_audit.py": "071a917cea56226d3b0f28a0898313dadd236da228cc7a2163c1dc8a48a18bcf",
    "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md": "b1bfb309de3825e5fa6d5646360e48ba786821dfb530b80d3aaa7025df234583",
    "results/magi_hg/p0hij_protocol.json": "40f404958a53d09865303a5922ec3702c35fe32f53f041d584230d2a2291bacb",
    "experiments/magi_hg_round/p0hij_common.py": "5ad1b085cf3a2f198a8d347737d9381545afe91558f28b3acac7a6bc01939212",
    "experiments/magi_hg_round/p0h_stationary_calibration.py": "38612a720818dbcd92bc430ee2e695b8e14310448b173c78dc2f4df83c0ee675",
    "experiments/magi_hg_round/p0i_laplace_direct.py": "4da5d0d3e166a53f52189e1c9a6950ae628ef528616bc776b857e4a31d86f161",
    "experiments/magi_hg_round/p0j_mismatch_decomposition.py": "0a6c90a7f15b56b48411bf778c3c681d028538b8878045dc543cbdf489ee25b3",
    "docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_RESULTS.zh-CN.md": "9afdd05de1ccc165c8222cab9802790fb6fb3958bc7c49d50bbb7122cc4d43da",
    "results/magi_hg/p0h_stationary_calibration_score.json": "799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628",
    "results/magi_hg/p0h_stationary_calibration_validation.json": "aeecaefddcc91acf118ea87a280e8ef07346808c987c458d181003fd3b9a234f",
    "results/magi_hg/p0i_laplace_direct_score.json": "805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3",
    "results/magi_hg/p0i_laplace_direct_validation.json": "3e3e0477ab6c565400ac6bfb62e0e8f7d9f1956ddf78dae0da6f57875eb4e53e",
    "results/magi_hg/p0j_mismatch_decomposition_score.json": "6b3503af48d140e20b1d8e27cabeefecc0255228f8775cd3379788ce4080b862",
    "results/magi_hg/p0j_mismatch_decomposition_validation.json": "efc3967677b43619fbb5f9a920002f92a824e5e8c95b8abee0d02095ca1a296f",
    "results/magi_hg/p0d_quadrature_tail_audit_score.json": "4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36",
    "results/magi_hg/p0d_quadrature_tail_audit_validation.json": "d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230",
    "scripts/magi_hg_p0hij_freeze_protocol.py": "0c93074e0d4328be616ec9ffce166fbc0a7b205430b4eb2bafa40a7058b8a6ed",
}
assert len(EXPECTED_FROZEN) == 27

OLD_READONLY = {
    "docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_RESULTS.zh-CN.md": "7c2c2ffd2b53a02066287a06278627e6505c41cbbd23b6efbdabcfc6078dceb0",
    "docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_DESIGN.zh-CN.md": "da6bbbe49ac781bcf1968e9035f882c417c65b4e4d6a03e83d2d7e4616ac3c20",
    "results/magi_hg/p0klmnop_protocol.json": "688c8b66dd0132a9f7576bbe760f79508e916a6660f6b250dc6c5eb31380a873",
    "results/magi_hg/p0k_nb_joint_r_score.json": "83f73aa2c9180d5e04b47e99cae5dd894b529837a96e288a70578939f9cfbf1b",
    "results/magi_hg/p0k_nb_joint_r_validation.json": "67ad4f74d8c812bdcd6239518f8c34d4fe331abcb4fca0e858cfe16b5122c0e5",
    "results/magi_hg/p0l_variance_decomposition_score.json": "d216fe9206d8534c032cc328ca181605e54bca7a3c2e0767c6623c54c2187c9f",
    "results/magi_hg/p0l_variance_decomposition_validation.json": "98abb6c0169e05583775ccb71461fe65fb91235c077431f580b762a35b662968",
    "results/magi_hg/p0m_stationary_generation_audit_score.json": "52226ff07b10eefb2c240a6685abd9aa18a66e19a55a0f488c46077ab63d5633",
    "results/magi_hg/p0m_stationary_generation_audit_validation.json": "11da648af2cad97f9f2a94199ae70c0b630ad151bcf41786aba9fad44fc9270a",
    "results/magi_hg/p0n_gauge_whitening_score.json": "c15aa507272f24298dfd6f8f1d9d1066d6fc67d100b71d78dbff0f3f712166e1",
    "results/magi_hg/p0n_gauge_whitening_validation.json": "60d372b1a31912a1b67fcd7d9c4aa679c86e64ef8e3ab0d8efdd27e05a3360b5",
    "results/magi_hg/p0o_gradient_mode_audit_score.json": "10854c10fde12bff3a57219a9b353ddd6b99f60a3e78b0e8df066afb59b874f0",
    "results/magi_hg/p0o_gradient_mode_audit_validation.json": "ff82798609b0e22617fdde242b4d2c877c09375d8620b928392b9eb6e065d198",
    "results/magi_hg/p0d_quadrature_tail_audit_score.json": "4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36",
    "results/magi_hg/p0d_quadrature_tail_audit_validation.json": "d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230",
    "results/magi_hg/p0h_stationary_calibration_cells/UCLA034_p0h_stationary_calibration_cell.json": "0ebd6d3984fb48fd98269c60c7ea3c1b48c8b5b6d61f1faa1c4c7c10fd7be09e",
    "results/magi_hg/p0n_gauge_whitening_cells/UCLA034_E3_frozen_p0n_gauge_whitening_cell.json": "b2458e17e954c6a9a21455d5055c8e44caa0e3d73b47d1b2ffc6e2aff9719594",
    "results/magi_hg/p0o_gradient_mode_audit_cells/sim_d2_p0o_gradient_mode_audit_cell.json": "4d18524b67434e83e2109ca43b925f3abc8aa365d5f52caf7e227b33b903a67b",
    "results/magi_hg/p0i_laplace_direct_cells/sim_d2_p0i_laplace_direct_cell.json": "04b9c7f9b7f009a889335635e63631fd713c43e38823ad673ad4c5315ecdf7fb",
    "results/magi_hg/p0hij_protocol.json": "40f404958a53d09865303a5922ec3702c35fe32f53f041d584230d2a2291bacb",
}


def sha_file(path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text())


def json_native(obj):
    if isinstance(obj, dict):
        return {str(k): json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_native(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float: {obj}")
        return obj
    return obj


def all_finite(obj) -> bool:
    if isinstance(obj, dict):
        return all(all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_finite(v) for v in obj)
    if isinstance(obj, (bool, str)) or obj is None:
        return True
    if isinstance(obj, (int, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        return math.isfinite(float(obj))
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    return True


def write_json(path, obj):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_native(obj), indent=1, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def require_top_level(doc: dict) -> None:
    for key, val in (
        ("scored", False),
        ("promotion", "none"),
        ("real_panel_joint_fit_authorized", False),
        ("real_panel_joint_fit_executed", False),
    ):
        if doc.get(key) != val:
            raise ValueError(f"top-level field {key!r} must equal {val!r}")


def frozen_checks() -> dict:
    frozen = {}
    for rel, exp in sorted(EXPECTED_FROZEN.items()):
        got = sha_file(rel)
        frozen[rel] = {"expected": exp, "got": got, "ok": got == exp}
    old = {}
    for rel, exp in sorted(OLD_READONLY.items()):
        got = sha_file(rel)
        old[rel] = {"expected": exp, "got": got, "ok": got == exp}
    return {
        "frozen": frozen,
        "old_readonly": old,
        "frozen_all_ok": all(v["ok"] for v in frozen.values()),
        "old_readonly_count": len(old),
        "old_all_ok": all(v["ok"] for v in old.values()),
        "frozen_count": len(frozen),
    }


def load_protocol(require_frozen_ok: bool = True):
    info = load_json(PROTOCOL_PATH)
    checks = frozen_checks()
    if require_frozen_ok and not (checks["frozen_all_ok"] and checks["old_all_ok"]):
        raise RuntimeError("frozen/read-only SHA check failed")
    return info, checks


def seed_for(prefix: str, *parts) -> int:
    text = "|".join([str(prefix)] + [str(p) for p in parts])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def pack_params(params: dict, model: str) -> np.ndarray:
    A = np.asarray(params["A"], dtype=np.float64)
    k, n = A.shape[0], np.asarray(params["C"]).shape[0]
    vals = []
    vals.extend(A.reshape(-1).tolist())
    for mat_name in ("Q", "V0"):
        m = np.asarray(params[mat_name], dtype=np.float64)
        for i in range(k):
            for j in range(i + 1):
                vals.append(float(m[i, j]))
    vals.extend(np.asarray(params["mu0"], dtype=np.float64).reshape(-1).tolist())
    vals.extend(np.asarray(params["C"], dtype=np.float64).reshape(-1).tolist())
    vals.extend(np.asarray(params["b"], dtype=np.float64).reshape(-1).tolist())
    if model == "E3":
        vals.extend(np.log(np.asarray(params["r"], dtype=np.float64)).reshape(-1).tolist())
    return np.asarray(vals, dtype=np.float64)


def unpack_params(flat, k: int, n: int, model: str) -> dict:
    is_torch = hasattr(flat, "detach")
    v = flat if is_torch else np.asarray(flat, dtype=np.float64)
    idx = 0
    A = v[idx:idx + k * k].reshape(k, k)
    idx += k * k

    def _sym(offset: int):
        rows = []
        for i in range(k):
            row = []
            for j in range(k):
                hi, lo = (i, j) if i >= j else (j, i)
                row.append(v[offset + hi * (hi + 1) // 2 + lo])
            rows.append(row)
        if is_torch:
            import torch
            return torch.stack([torch.stack(r) for r in rows])
        return np.asarray(rows, dtype=np.float64)

    Q = _sym(idx)
    idx += k * (k + 1) // 2
    V0 = _sym(idx)
    idx += k * (k + 1) // 2
    mu0 = v[idx:idx + k]
    idx += k
    C = v[idx:idx + n * k].reshape(n, k)
    idx += n * k
    b = v[idx:idx + n]
    idx += n
    out = {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": C, "b": b}
    if model == "E3":
        log_r = v[idx:idx + n]
        idx += n
        out["r"] = log_r.exp() if is_torch else np.exp(log_r)
    if idx != len(flat):
        raise ValueError(f"packed parameter length mismatch: used {idx} of {len(flat)}")
    return out


def params_to_np(params: dict) -> dict:
    return {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}


def gauss_legendre_softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
