"""P0-N: latent coordinate gauge-whitening falsification experiment (new files only).

Read-only P0-H 6-mouse H0/E3_frozen parameters are transformed to the
stationary whitened gauge z'=L^{-1}z, Pinf'=I, Q'=I-A'A'^T and audited for
equivalence, gauge flatness, Hessian conditioning and optimization behaviour.
No old archive is modified; scored=false, promotion=none.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time

import numpy as np
from scipy.optimize import minimize

from experiments.magi_hg_round import p0klmnop_common as K
from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0i_laplace_direct as I

SCHEMA_CELL_REAL = "magi_hg.p0n.real_cell.v1"
SCHEMA_CELL_SYNTH = "magi_hg.p0n.synth_cell.v1"
SCHEMA_SCORE = "magi_hg.p0n.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0n.validation.v1"
CELL_DIR = "results/magi_hg/p0n_gauge_whitening_cells"
SCORE_PATH = "results/magi_hg/p0n_gauge_whitening_score.json"
VALIDATION_PATH = "results/magi_hg/p0n_gauge_whitening_validation.json"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "Exploratory gauge-whitening falsification audit; scored=false, promotion=none. "
            "Same 6 animals, different endpoint/dimension comparison, not independent replication. "
            "No old archive modified; real 6-mouse joint drift fit remains on HOLD."
        ),
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
    }


def _cell_key(animal: str, arm: str) -> str:
    return f"{animal}_{arm}"


def _cell_path(key: str) -> str:
    return f"{CELL_DIR}/{key}_p0n_gauge_whitening_cell.json"


def _all_real_keys(proto: dict) -> list[str]:
    return [_cell_key(a, arm) for a in K.ANIMALS for arm in proto["p0n"]["real_arms"]]


def _all_keys(proto: dict) -> list[str]:
    return _all_real_keys(proto) + [str(proto["p0n"]["synthetic_key"])]


def _params_np(arm: dict) -> dict:
    p = {k: np.asarray(arm["params"][k], dtype=np.float64)
         for k in ("A", "Q", "mu0", "V0", "C", "b")}
    if arm["params"].get("r") is not None:
        p["r"] = np.asarray(arm["params"]["r"], dtype=np.float64)
    p["Q"] = 0.5 * (p["Q"] + p["Q"].T)
    p["V0"] = 0.5 * (p["V0"] + p["V0"].T)
    return p


def _sym(M) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    return 0.5 * (M + M.T)


def _transform_to_whiten(params: dict) -> dict:
    p = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
    A = p["A"]
    Q = _sym(p["Q"])
    Cmat = p["C"]
    b = p["b"]
    mu0 = p["mu0"]
    V0 = _sym(p["V0"])
    geom = K.stationary_geometry({"A": A, "Q": Q, "C": Cmat, "b": b,
                                  "mu0": mu0, "V0": V0})
    Pinf = _sym(geom["Pinf"])
    L = np.linalg.cholesky(Pinf)
    k = A.shape[0]
    I_k = np.eye(k)
    Linv = np.linalg.solve(L, I_k)
    A_w = Linv @ A @ L
    Q_w = _sym(Linv @ Q @ Linv.T)
    C_w = Cmat @ L
    mu0_w = Linv @ mu0
    V0_w = _sym(Linv @ V0 @ Linv.T)
    out = {
        "A": A_w, "Q": Q_w, "C": C_w, "b": b.copy(),
        "mu0": mu0_w, "V0": V0_w,
    }
    if "r" in p:
        out["r"] = p["r"].copy()
    meta = {
        "L": L, "Linv": Linv, "Pinf_orig": Pinf,
        "logdet_L": float(np.linalg.slogdet(L)[1]),
        "Pinf_trace": float(np.trace(Pinf)),
    }
    return out, meta


def _transform_general(params: dict, M: np.ndarray) -> dict:
    """Coordinate transform z' = M z (M invertible) for GL(d) orbit."""
    p = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
    A = p["A"]
    Q = _sym(p["Q"])
    Cmat = p["C"]
    b = p["b"]
    mu0 = p["mu0"]
    V0 = _sym(p["V0"])
    k = A.shape[0]
    Minv = np.linalg.solve(M, np.eye(k))
    out = {
        "A": M @ A @ Minv,
        "Q": _sym(M @ Q @ M.T),
        "C": Cmat @ Minv,
        "b": b.copy(),
        "mu0": M @ mu0,
        "V0": _sym(M @ V0 @ M.T),
    }
    if "r" in p:
        out["r"] = p["r"].copy()
    return out


def _z_reference(params: dict, T: int, seed: int) -> np.ndarray:
    geom = K.stationary_geometry(params)
    Pinf = _sym(geom["Pinf"])
    L = np.linalg.cholesky(Pinf)
    rng = np.random.default_rng(int(seed))
    k = params["A"].shape[0]
    return rng.standard_normal((T, k)) @ L.T


def _flat_gauge_test(params: dict, Y: np.ndarray, model: str,
                     z0: np.ndarray, z_mode: np.ndarray | None,
                     eps_list: tuple[float, float], tol: float) -> dict:
    k = params["A"].shape[0]
    z = np.asarray(z0, dtype=np.float64)
    if z_mode is None:
        z_mode = np.zeros_like(z)
    z_mode = np.asarray(z_mode, dtype=np.float64)
    base_lj = C.gyro_logjoint_general(Y, z, params, model, K.DT)
    if model in ("E0", "E1", "E2", "E4"):
        base_F = float(I.direct_obj_grad(Y, params, model, K.DT,
                                         z_init=z_mode, need_grad=False)["F"])
    else:
        base_est = C.laplace_estep_general(Y, params, model, K.DT,
                                           z_init=z_mode)
        base_F = float(base_est["loglik"])
    directions = []
    max_lj = 0.0
    max_F = 0.0
    for i in range(k):
        for j in range(k):
            E = np.zeros((k, k), dtype=np.float64)
            E[i, j] = 1.0
            rec = {"i": i, "j": j, "eps": {}}
            for eps in eps_list:
                M = np.eye(k) + float(eps) * E
                detM = float(np.linalg.det(M))
                # normalized gauge tangent: det M = 1
                M = M / (detM ** (1.0 / k)) if detM > 0 else M * 0.0 + np.eye(k)
                Mp = _transform_general(params, M)
                zp = z @ M.T
                lj = C.gyro_logjoint_general(Y, zp, Mp, model, K.DT)
                lj_diff = abs(lj - base_lj) / max(1.0, abs(base_lj))
                lj_abs = abs(lj - base_lj)
                if model in ("E0", "E1", "E2", "E4"):
                    Fp = float(I.direct_obj_grad(Y, Mp, model, K.DT,
                                                 z_init=z_mode @ M.T,
                                                 need_grad=False)["F"])
                else:
                    Fp = float(C.laplace_estep_general(
                        Y, Mp, model, K.DT, z_init=z_mode @ M.T)["loglik"])
                F_diff = abs(Fp - base_F) / max(1.0, abs(base_F))
                F_abs = abs(Fp - base_F)
                rec["eps"][f"{eps:.0e}"] = {
                    "detM_normalized": 1.0,
                    "logjoint_diff_abs": float(lj_abs),
                    "logjoint_diff_rel": float(lj_diff),
                    "F_diff_abs": float(F_abs),
                    "F_diff_rel": float(F_diff),
                }
                max_lj = max(max_lj, lj_diff)
                max_F = max(max_F, F_diff)
            directions.append(rec)
    flat_ok = bool(max_lj <= tol and max_F <= tol)
    return {
        "eps_list": [float(e) for e in eps_list],
        "directions": directions,
        "max_logjoint_rel_diff": float(max_lj),
        "max_F_rel_diff": float(max_F),
        "base_F": float(base_F),
        "base_logjoint": float(base_lj),
        "flat_ok": flat_ok,
        "tol": float(tol),
        "normalization": "M=(I+eps E_ij)/det(I+eps E_ij)^(1/d), det M=1",
    }


def _real_cell(proto: dict, animal: str, arm_name: str, p0h: dict | None = None) -> dict:
    p0n = proto["p0n"]
    tol_lj = float(p0n["equiv_abs_tol_logjoint"])
    tol_lap = float(p0n["equiv_abs_tol_laplace"])
    tol_obs = float(p0n["equiv_abs_tol_obs"])
    tol_pinf = float(p0n["equiv_abs_tol_pinf"])
    tol_qid = float(p0n["equiv_abs_tol_q_identity"])
    flat_tol = float(p0n["flat_tol"])
    proto_info = K.sha_check_protocol(proto)
    p0h_path = K.old_p0h_cell_path(animal)
    if not (K.ROOT / p0h_path).is_file():
        raise RuntimeError(f"missing P0-H cell {p0h_path}")
    if p0h is None:
        p0h = K.load_json(p0h_path)
    arm = p0h["arms"][arm_name]
    model = str(arm["model"])
    params = _params_np(arm)
    counts = K.load_animal_counts(animal)
    Yfit = counts["Yfit"]
    Yprobes = counts["Yprobes"]
    dc = p0h.get("data_checks", {})
    data_checks = {
        "p0h_cell_path": p0h_path,
        "p0h_cell_sha256": K.sha_file(p0h_path),
        "p0h_scored": p0h.get("scored"),
        "p0h_promotion": p0h.get("promotion"),
        "p0h_all_finite": K.all_finite(p0h),
        "yfit_sha256": K.array_sha_float64(Yfit),
        "yfit_sha_match_p0h": bool(K.array_sha_float64(Yfit) == dc.get("Yfit_sha256")),
        "yprobes_sha256": K.array_sha_float64(Yprobes),
        "yprobes_sha_match_p0h": bool(K.array_sha_float64(Yprobes) == dc.get("Yprobes_sha256")),
        "model": model,
        "arm_present": True,
        "protocol_ok": bool(proto_info["ok"]),
    }
    params_w, meta = _transform_to_whiten(params)
    L = meta["L"]
    Linv = meta["Linv"]
    k = params["A"].shape[0]
    Tfit = Yfit.shape[0]
    n = params["C"].shape[0]

    # deterministic z reference and transformed z' = L^{-1} z
    z_seed = K.seed_for(p0n["seed_prefix"], "z", animal, arm_name)
    z = _z_reference(params, Tfit, z_seed)
    z_w = z @ Linv.T

    # observation eta pointwise
    eta_orig = z @ params["C"].T + params["b"][None, :]
    eta_w = z_w @ params_w["C"].T + params_w["b"][None, :]
    eta_diff = float(np.max(np.abs(eta_orig - eta_w)))

    # fixed-z logjoint equivalence (Jacobian-adjusted and raw)
    lj_orig = float(C.gyro_logjoint_general(Yfit, z, params, model, K.DT))
    lj_w = float(C.gyro_logjoint_general(Yfit, z_w, params_w, model, K.DT))
    jac_term = float(Tfit * meta["logdet_L"])
    lj_inv_diff = float(abs((lj_w - lj_orig) - jac_term))
    lj_rel = float(lj_inv_diff / max(1.0, abs(lj_orig)))

    # Laplace F on same Yfit (no fitting)
    def _lap_F(p, z_init):
        if model in ("E0", "E1", "E2", "E4"):
            return float(I.direct_obj_grad(Yfit, p, model, K.DT,
                                           z_init=z_init, need_grad=False)["F"])
        return float(C.laplace_estep_general(Yfit, p, model, K.DT,
                                             z_init=z_init)["loglik"])

    base_est = C.laplace_estep_general(Yfit, params, model, K.DT, z_init=None)
    z_mode_orig = np.asarray(base_est["mode"], dtype=np.float64)
    F_orig = float(base_est["loglik"])
    F_w = _lap_F(params_w, z_mode_orig @ Linv.T)
    lap_diff = float(abs(F_w - F_orig))
    lap_rel = float(lap_diff / max(1.0, abs(F_orig)))

    # stationary moments stable GH order 128
    ord_eq = 128
    sm_orig = K.stationary_moments_stable(params, model, order=ord_eq)
    sm_w = K.stationary_moments_stable(params_w, model, order=ord_eq)
    mean_diff = float(np.max(np.abs(sm_orig["mean"] - sm_w["mean"])))
    var_diff = float(np.max(np.abs(sm_orig["var"] - sm_w["var"])))
    mean_rel = float(mean_diff / max(1.0, float(np.max(np.abs(sm_orig["mean"])))))
    var_rel = float(var_diff / max(1.0, float(np.max(np.abs(sm_orig["var"])))))

    # predictive NLL equivalence on Yfit (stationary mixture)
    r_vec = params.get("r") if model == "E3" else None
    b_rep = np.broadcast_to(params["b"][None, :], (Tfit, n))
    # latent projection variance at stationary state
    v_lat = np.broadcast_to(
        np.einsum("ui,ij,uj->u", params["C"], meta["Pinf_orig"], params["C"], optimize=True),
        (Tfit, n))
    pred_orig = K.mixture_predictive_stable(b_rep, v_lat, Yfit, model,
                                            order=ord_eq, r_vec=r_vec)["nll"]
    b_rep_w = np.broadcast_to(params_w["b"][None, :], (Tfit, n))
    v_lat_w = np.broadcast_to(
        np.einsum("ui,ij,uj->u", params_w["C"], K.stationary_geometry(params_w)["Pinf"],
                  params_w["C"], optimize=True),
        (Tfit, n))
    pred_w = K.mixture_predictive_stable(b_rep_w, v_lat_w, Yfit, model,
                                         order=ord_eq, r_vec=r_vec)["nll"]
    nll_diff = float(np.max(np.abs(pred_orig - pred_w)))
    nll_rel = float(nll_diff / max(1.0, float(np.max(np.abs(pred_orig)))))

    # Pinf' / Q' geometry
    Pinf_w = K.stationary_geometry(params_w)["Pinf"]
    pinf_diff = float(np.max(np.abs(Pinf_w - np.eye(k))))
    Q_ident = _sym(np.eye(k) - params_w["A"] @ params_w["A"].T)
    q_ident_diff = float(np.max(np.abs(params_w["Q"] - Q_ident)))
    min_eig_Qw = float(np.min(np.linalg.eigvalsh(params_w["Q"])))

    # flat gauge directions (det-normalized GL(d) algebra)
    flat = _flat_gauge_test(params, Yfit, model, z, z_mode_orig,
                            eps_list=(1e-5, 1e-6), tol=flat_tol)

    equiv_ok = bool(
        lj_rel <= tol_lj and lj_inv_diff <= tol_lj
        and lap_diff <= tol_lap and lap_rel <= tol_lap
        and eta_diff <= tol_obs
        and mean_rel <= 1e-8 and var_rel <= 1e-8
        and nll_diff <= 1e-8 and nll_rel <= 1e-8
        and mean_diff <= 1e-8 and var_diff <= 1e-8
        and pinf_diff <= tol_pinf and q_ident_diff <= tol_qid
    )
    data_ok = bool(
        proto_info["ok"]
        and data_checks["yfit_sha_match_p0h"] and data_checks["yprobes_sha_match_p0h"]
        and p0h.get("scored") is False and p0h.get("promotion") == "none"
        and p0h.get("all_finite") is True and data_checks["arm_present"])
    doc = _base_doc(SCHEMA_CELL_REAL)
    doc.update({
        "kind": "real",
        "animal": animal,
        "arm": arm_name,
        "key": _cell_key(animal, arm_name),
        "model": model,
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "data_checks": K.json_safe(data_checks),
        "reference": {
            "z_seed": int(z_seed),
            "T": int(Tfit),
            "n_units": int(n),
            "k": int(k),
            "Pinf_trace_orig": float(np.trace(meta["Pinf_orig"])),
            "logdet_L": float(meta["logdet_L"]),
            "L": K.json_safe(L.tolist()),
            "Pinf_whiten_max_abs_diff_from_I": pinf_diff,
            "Q_whiten_identity_max_abs_diff": q_ident_diff,
            "min_eig_Q_whiten": min_eig_Qw,
        },
        "equivalence": {
            "obs_eta_max_abs_diff": eta_diff,
            "logjoint_orig": lj_orig,
            "logjoint_whiten": lj_w,
            "logjoint_jacobian_term_T_logdet_L": jac_term,
            "logjoint_invariant_diff_abs": lj_inv_diff,
            "logjoint_invariant_rel_diff": lj_rel,
            "laplace_F_orig": F_orig,
            "laplace_F_whiten": F_w,
            "laplace_F_diff_abs": lap_diff,
            "laplace_F_diff_rel": lap_rel,
            "stationary_mean_abs_diff": mean_diff,
            "stationary_mean_rel_diff": mean_rel,
            "stationary_var_abs_diff": var_diff,
            "stationary_var_rel_diff": var_rel,
            "predictive_nll_mean_orig": float(np.mean(pred_orig)),
            "predictive_nll_mean_whiten": float(np.mean(pred_w)),
            "predictive_nll_per_unit_max_abs_diff": [
                float(x) for x in np.max(np.abs(pred_orig - pred_w), axis=0)],
            "predictive_nll_max_abs_diff": nll_diff,
            "predictive_nll_rel_diff": nll_rel,
            "thresholds": {
                "logjoint": tol_lj, "laplace": tol_lap,
                "obs": tol_obs, "pinf": tol_pinf,
                "q_identity": tol_qid, "moments": 1e-8,
                "predictive_nll": 1e-8,
            },
            "equivalence_ok": equiv_ok,
        },
        "flat": flat,
        "checks": {
            "data_ok": data_ok,
            "equivalence_ok": equiv_ok,
            "flat_ok": bool(flat["flat_ok"]),
        },
        "all_finite": bool(K.all_finite([lj_orig, lj_w, F_orig, F_w, sm_orig,
                                         sm_w, pred_orig, pred_w, flat])),
    })
    return doc


# ---------------------------------------------------------------------------
# Whitened parameterization (new, independent)
# ---------------------------------------------------------------------------

class WhitenParam:
    """Whitened coordinates: Pinf'=I, Q'=I-A'A'^T, A' Frob cap, V0' Cholesky."""

    def __init__(self, k: int, n: int, cap: float = 0.9,
                 floor: float = 1e-6,
                 raw_bounds: tuple[float, float] = (-40.0, 40.0),
                 diag_bounds: tuple[float, float] = (-20.0, 10.0)):
        self.k = int(k)
        self.n = int(n)
        self.cap = float(cap)
        self.floor = float(floor)
        self.off_pairs = [(i, j) for i in range(1, self.k) for j in range(i)]
        names = [
            ("A", self.k * self.k),
            ("LV0_diag", self.k),
            ("LV0_off", len(self.off_pairs)),
            ("mu0", self.k),
            ("C", self.n * self.k),
            ("b", self.n),
        ]
        self.slices = {}
        off = 0
        for name, size in names:
            self.slices[name] = slice(off, off + size)
            off += int(size)
        self.dim = off
        lo = np.full(self.dim, float(raw_bounds[0]))
        hi = np.full(self.dim, float(raw_bounds[1]))
        lo[self.slices["LV0_diag"]] = float(diag_bounds[0])
        hi[self.slices["LV0_diag"]] = float(diag_bounds[1])
        self.low = lo
        self.high = hi

    def _decode_A(self, rawA: np.ndarray):
        R = np.asarray(rawA, dtype=np.float64).reshape(self.k, self.k)
        r = float(np.linalg.norm(R))
        if r < 1e-15:
            return np.zeros((self.k, self.k))
        t = self.cap * math.tanh(r / self.cap)
        return t * (R / r)

    def _decode_chol(self, diag_raw, off_raw):
        k = self.k
        L = np.zeros((k, k))
        diag = self.floor + np.exp(diag_raw)
        L[np.diag_indices(k)] = diag
        for p, (i, j) in enumerate(self.off_pairs):
            L[i, j] = off_raw[p]
        M = _sym(L @ L.T)
        return M, L, diag

    def decode(self, x: np.ndarray) -> dict:
        x = np.asarray(x, dtype=np.float64)
        k, n = self.k, self.n
        A = self._decode_A(x[self.slices["A"]])
        Q = _sym(np.eye(k) - A @ A.T)
        V0, _, _ = self._decode_chol(x[self.slices["LV0_diag"]],
                                     x[self.slices["LV0_off"]])
        mu0 = x[self.slices["mu0"]].copy()
        Cmat = x[self.slices["C"]].reshape(n, k).copy()
        b = x[self.slices["b"]].copy()
        return {"A": A, "Q": Q, "V0": V0, "mu0": mu0, "C": Cmat, "b": b}

    def encode(self, params: dict) -> tuple[np.ndarray, dict]:
        pw, meta = _transform_to_whiten({k: v for k, v in params.items() if k != "r"})
        Aw = np.asarray(pw["A"], dtype=np.float64)
        x = np.zeros(self.dim, dtype=np.float64)
        nf = float(np.linalg.norm(Aw))
        representable = True
        adjust = 0.0
        target = nf
        if nf > 1e-15:
            if nf > self.cap * (1.0 + 1e-12):
                representable = False
                target = self.cap * (1.0 - 1e-12)
                adjust = target - nf
            elif nf >= self.cap * (1.0 - 1e-12):
                target = self.cap * (1.0 - 1e-12)
                adjust = target - nf
            r = self.cap * math.atanh(min(target / self.cap, 1.0 - 1e-15))
            rawA = Aw * (r / nf)
        else:
            rawA = np.zeros_like(Aw)
        x[self.slices["A"]] = rawA.reshape(-1)
        V0 = _sym(pw["V0"])
        V0 = K.sym_floor(V0, 1e-12)
        Lv = np.linalg.cholesky(V0)
        diag = np.diag(Lv)
        raw_diag = np.log(np.maximum(diag - self.floor, 1e-300))
        raw_diag = np.clip(raw_diag, self.low[self.slices["LV0_diag"]],
                           self.high[self.slices["LV0_diag"]])
        x[self.slices["LV0_diag"]] = raw_diag
        x[self.slices["LV0_off"]] = np.array([Lv[i, j] for i, j in self.off_pairs])
        x[self.slices["mu0"]] = pw["mu0"]
        x[self.slices["C"]] = pw["C"].reshape(-1)
        x[self.slices["b"]] = pw["b"]
        pre = x.copy()
        x = np.clip(x, self.low, self.high)
        info = {
            "whiten_A_frob": nf,
            "whiten_A_representable": bool(representable),
            "whiten_A_sigma_adjustment": float(adjust),
            "bounds_clipped": bool(np.any(pre != x)),
            "raw_norm": float(np.linalg.norm(x)),
            "logdet_L": float(meta["logdet_L"]),
            "Pinf_trace_orig": float(np.trace(meta["Pinf_orig"])),
            "L": meta["L"],
        }
        return x, info

    def chain_grad(self, x: np.ndarray, grads: dict) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        k, n = self.k, self.n
        gx = np.zeros(self.dim, dtype=np.float64)
        A = self._decode_A(x[self.slices["A"]])
        GA = np.asarray(grads["A"], dtype=np.float64).copy()
        GQ = np.asarray(grads["Q"], dtype=np.float64)
        # Q = I - A A^T => dF/dA += -(GQ + GQ^T) A
        GA_total = GA - (GQ + GQ.T) @ A
        rawA = x[self.slices["A"]].reshape(k, k)
        r = float(np.linalg.norm(rawA))
        if r > 1e-15:
            t = self.cap * math.tanh(r / self.cap)
            B = rawA / r
            G = GA_total
            dot = float(np.sum(G * B))
            # gradient wrt raw A: (t/r) G + (sech^2(r/cap) - t/r) dot * B
            gA = (t / r) * G + (1.0 / (math.cosh(r / self.cap) ** 2) - t / r) * dot * B
            gx[self.slices["A"]] = gA.reshape(-1)
        # V0 Cholesky
        G = np.asarray(grads["V0"], dtype=np.float64)
        diag_raw = x[self.slices["LV0_diag"]]
        off_raw = x[self.slices["LV0_off"]]
        L = np.zeros((k, k))
        exp_diag = np.exp(diag_raw)
        L[np.diag_indices(k)] = self.floor + exp_diag
        for p, (i, j) in enumerate(self.off_pairs):
            L[i, j] = off_raw[p]
        gdiag = np.zeros(k)
        for i in range(k):
            gdiag[i] = 2.0 * exp_diag[i] * float(L[:, i] @ G[:, i])
        goff = np.zeros(len(self.off_pairs))
        for p, (i, j) in enumerate(self.off_pairs):
            goff[p] = 2.0 * float(G[i, :] @ L[:, j])
        gx[self.slices["LV0_diag"]] = gdiag
        gx[self.slices["LV0_off"]] = goff
        gx[self.slices["mu0"]] = np.asarray(grads["mu0"], dtype=np.float64)
        gx[self.slices["b"]] = np.asarray(grads["b"], dtype=np.float64)
        gx[self.slices["C"]] = np.asarray(grads["C"], dtype=np.float64).reshape(-1)
        return gx


def _projected_grad_inf(x, g, low, high, tol=1e-8):
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    p = g.copy()
    at_low = x <= low + tol
    at_high = x >= high - tol
    p[at_low] = np.maximum(g[at_low], 0.0)
    p[at_high] = np.minimum(g[at_high], 0.0)
    p[at_low & at_high] = 0.0
    return float(np.max(np.abs(p))) if p.size else 0.0


def _make_synthetic(proto: dict) -> dict:
    p0n = proto["p0n"]
    k = int(p0n["synthetic_latent_dim"])
    n = int(p0n["synthetic_n_units"])
    T = int(p0n["synthetic_T"])
    model = str(p0n["synthetic_model"])
    prefix = str(p0n["seed_prefix"])
    rng_data = np.random.default_rng(int(K.seed_for(prefix, "synthetic_data")))
    A = np.array([[0.55, 0.15], [-0.12, 0.38]], dtype=np.float64)
    if k != 2:
        A = 0.45 * np.eye(k) + 0.05 * np.eye(k, 1)
    Q = np.array([[0.25, 0.06], [0.06, 0.20]], dtype=np.float64)
    if k != 2:
        Q = 0.2 * np.eye(k)
    Pinf = K.stationary_geometry({"A": A, "Q": Q, "C": np.zeros((1, k)),
                                  "b": np.zeros(1), "mu0": np.zeros(k),
                                  "V0": np.eye(k)})["Pinf"]
    Cmat = rng_data.normal(0.0, 0.45, size=(n, k))
    b = 3.0 + rng_data.normal(0.0, 0.25, size=n)
    mu0 = rng_data.normal(0.0, 0.2, size=k)
    V0 = _sym(K.sym_floor(Pinf, 1e-12))
    params = {"A": A, "Q": _sym(Q), "mu0": mu0, "V0": V0,
              "C": Cmat, "b": b}
    z = np.empty((T, k), dtype=np.float64)
    Lp = np.linalg.cholesky(V0)
    Lq = np.linalg.cholesky(_sym(Q))
    eps = rng_data.standard_normal((T, k))
    z[0] = mu0 + Lp @ eps[0]
    for t in range(1, T):
        z[t] = A @ z[t - 1] + Lq @ eps[t]
    link, family = C.model_link_family(model)
    eta = z @ Cmat.T + b[None, :]
    e = eta
    g, _, _, _ = C.link_eval(e, link, K.LMAX)
    lam = np.clip(K.DT * g, 0.0, 1e7)
    if family != "poisson":
        raise ValueError("synthetic P0-N expects poisson E1")
    Ysim = rng_data.poisson(lam).astype(np.float64)
    return {
        "params": params, "Y": Ysim, "seed": int(K.seed_for(prefix, "synthetic_data")),
        "k": k, "n": n, "T": T, "model": model,
        "data_mean": [float(x) for x in np.mean(Ysim, axis=0)],
        "data_var": [float(x) for x in np.var(Ysim, axis=0, ddof=0)],
    }


def _grad_of(dec, x, Y, model):
    p = dec.decode(x)
    out = I.direct_obj_grad(Y, p, model, K.DT, need_grad=True)
    gx = dec.chain_grad(x, out["grads"])
    return float(out["F"]), gx


def _numerical_hessian(dec, x, Y, model, eps: float = 1e-5) -> dict:
    x = np.asarray(x, dtype=np.float64)
    d = len(x)
    H = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        _, gp = _grad_of(dec, xp, Y, model)
        _, gm = _grad_of(dec, xm, Y, model)
        H[:, i] = (gp - gm) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    eig = np.linalg.eigvalsh(H)
    max_abs = float(np.max(np.abs(eig))) if eig.size else 0.0
    zero_tol = 1e-8 * max_abs
    zero = np.abs(eig) <= zero_tol
    nz = np.abs(eig)[~zero]
    cond = float(max_abs / float(np.min(nz))) if nz.size else float("inf")
    return {
        "dim": int(d),
        "eps": float(eps),
        "hessian_finite": bool(np.isfinite(H).all()),
        "eigenvalues": [float(e) for e in eig],
        "max_abs_eigenvalue": max_abs,
        "zero_tol_abs": float(zero_tol),
        "zero_modes": int(np.sum(zero)),
        "rank_numeric": int(d - int(np.sum(zero))),
        "min_nonzero_abs_eigenvalue": float(np.min(nz)) if nz.size else None,
        "effective_condition_number": cond,
        "cond_finite": bool(math.isfinite(cond)),
        "grad_symmetry_max": float(np.max(np.abs(H - H.T))) if d else 0.0,
    }


def _optimize(dec, x0, Y, model, maxiter: int, gtol: float,
              ftol: float = 1e-12) -> dict:
    x0 = np.asarray(x0, dtype=np.float64).copy()
    base = _grad_of(dec, x0, Y, model)
    F0 = float(base[0])
    errors = []

    def fg(x):
        x = np.asarray(x, dtype=np.float64)
        try:
            p = dec.decode(x)
            out = I.direct_obj_grad(Y, p, model, K.DT, need_grad=True)
            F = float(out["F"])
            gx = dec.chain_grad(x, out["grads"])
            if not (math.isfinite(F) and np.isfinite(gx).all()):
                errors.append("nonfinite")
                return 1e100, np.zeros_like(x)
            return -F, -gx
        except Exception as exc:
            errors.append(f"{type(exc).__name__}:{exc}")
            return 1e100, np.zeros_like(x)

    t0 = time.time()
    res = minimize(
        fg, x0, jac=True, method="L-BFGS-B",
        bounds=list(zip(dec.low.tolist(), dec.high.tolist())),
        options={"maxiter": int(maxiter), "gtol": float(gtol),
                 "ftol": float(ftol), "maxls": 30},
    )
    elapsed = time.time() - t0
    xf = np.asarray(res.x, dtype=np.float64)
    Ff, gxf = _grad_of(dec, xf, Y, model)
    proj = _projected_grad_inf(xf, gxf, dec.low, dec.high)
    return {
        "method": "L-BFGS-B",
        "success": bool(res.success),
        "message": str(res.message),
        "status": int(res.status),
        "nit": int(getattr(res, "nit", 0)),
        "nfev": int(getattr(res, "nfev", 0)),
        "njev": int(getattr(res, "njev", 0)),
        "maxiter": int(maxiter),
        "gtol": float(gtol),
        "ftol": float(ftol),
        "elapsed_s": float(elapsed),
        "errors": errors[:10],
        "n_errors": len(errors),
        "F_initial": F0,
        "F_final": float(Ff),
        "projected_grad_inf": float(proj),
        "grad_norm_final": float(np.linalg.norm(gxf)),
        "raw_x_norm_final": float(np.linalg.norm(xf)),
        "params_finite": bool(K.all_finite(dec.decode(xf))),
        "finite": bool(math.isfinite(F0) and math.isfinite(Ff)
                       and math.isfinite(proj) and np.isfinite(gxf).all()),
    }


def _synth_cell(proto: dict) -> dict:
    p0n = proto["p0n"]
    key = str(p0n["synthetic_key"])
    model = str(p0n["synthetic_model"])
    k = int(p0n["synthetic_latent_dim"])
    n = int(p0n["synthetic_n_units"])
    prefix = str(p0n["seed_prefix"])
    proto_info = K.sha_check_protocol(proto)
    synth = _make_synthetic(proto)
    Y = synth["Y"]
    synth_params = synth["params"]
    base_params, white_meta = _transform_to_whiten(synth_params)
    raw_dec = I.RawParam(k, n, c0=float(np.linalg.norm(base_params["C"])),
                         cap=float(p0n["cap_orig"]), floor=1e-6)
    white_dec = WhitenParam(k, n, cap=float(p0n["cap_white"]),
                            floor=float(p0n["chol_floor"]))
    x_raw, info_raw = raw_dec.encode(base_params)
    x_white, info_white = white_dec.encode(base_params)
    F_raw_init = float(I.direct_obj_grad(Y, raw_dec.decode(x_raw), model, K.DT,
                                         need_grad=False)["F"])
    F_white_init = float(I.direct_obj_grad(Y, white_dec.decode(x_white), model, K.DT,
                                           need_grad=False)["F"])
    h_raw = _numerical_hessian(raw_dec, x_raw, Y, model)
    h_white = _numerical_hessian(white_dec, x_white, Y, model)
    opt_raw = _optimize(raw_dec, x_raw, Y, model,
                        int(p0n["opt_maxiter"]), float(p0n["opt_gtol"]))
    opt_white = _optimize(white_dec, x_white, Y, model,
                          int(p0n["opt_maxiter"]), float(p0n["opt_gtol"]))
    # flat gauge test on synthetic at shared whitened base params
    z = _z_reference(base_params, Y.shape[0],
                     int(K.seed_for(prefix, "synthetic_z")))
    base_est = I.direct_obj_grad(Y, base_params, model, K.DT,
                                 z_init=None, need_grad=False)
    flat = _flat_gauge_test(base_params, Y, model, z, base_est["z"],
                            eps_list=(1e-5, 1e-6), tol=float(p0n["flat_tol"]))
    cond_raw = h_raw["effective_condition_number"]
    cond_white = h_white["effective_condition_number"]
    cond_ratio = float(cond_white / cond_raw) if (math.isfinite(cond_raw)
                                                  and cond_raw > 0) else float("inf")
    f_allow = float(p0n["opt_f_allow_drop"])
    opt_crit = bool(
        opt_white["F_final"] >= opt_raw["F_final"] - f_allow
        and opt_white["projected_grad_inf"] <= max(
            1e-4, 2.0 * opt_raw["projected_grad_inf"]))
    cond_ok = bool(math.isfinite(cond_ratio) and cond_ratio <= float(p0n["cond_ratio_max"]))
    data_ok = bool(proto_info["ok"] and K.all_finite(Y) and Y.shape == (int(p0n["synthetic_T"]), n)
                   and synth["k"] == k and synth["model"] == model)
    doc = _base_doc(SCHEMA_CELL_SYNTH)
    doc.update({
        "kind": "synthetic",
        "key": key,
        "model": model,
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "synthetic": {
            "k": k, "n": n, "T": int(p0n["synthetic_T"]),
            "seed": int(synth["seed"]),
            "data_mean": synth["data_mean"],
            "data_var": synth["data_var"],
            "params_initial_norm_C": float(np.linalg.norm(base_params["C"])),
            "params_initial_norm_C_generated": float(np.linalg.norm(synth_params["C"])),
            "whitened_logdet_L": float(white_meta["logdet_L"]),
            "whitened_Pinf_trace": float(white_meta["Pinf_trace"]),
        },
        "data_checks": {
            "synthetic_finite": bool(K.all_finite(Y)),
            "shape_ok": bool(Y.shape == (int(p0n["synthetic_T"]), n)),
            "protocol_ok": bool(proto_info["ok"]),
            "data_ok": data_ok,
        },
        "encodings": {
            "raw": {k2: (K.json_safe(v) if k2 != "L" else None)
                    for k2, v in info_raw.items()},
            "white": {k2: (K.json_safe(v) if k2 != "L" else None)
                      for k2, v in info_white.items()},
            "F_raw_init": F_raw_init,
            "F_white_init": F_white_init,
            "F_init_abs_diff": float(abs(F_raw_init - F_white_init)),
        },
        "hessian": {
            "zero_tol_rel": float(p0n["hessian_zero_tol_rel"]),
            "raw": h_raw,
            "white": h_white,
            "cond_ratio_white_over_raw": cond_ratio,
            "cond_ratio_max": float(p0n["cond_ratio_max"]),
            "cond_ok": cond_ok,
        },
        "optimization": {
            "raw": opt_raw,
            "white": opt_white,
            "F_final_white_minus_raw": float(opt_white["F_final"] - opt_raw["F_final"]),
            "F_allow_drop": f_allow,
            "projgrad_white": float(opt_white["projected_grad_inf"]),
            "projgrad_raw": float(opt_raw["projected_grad_inf"]),
            "opt_criterion_ok": opt_crit,
        },
        "flat": flat,
        "gauge_dims": {
            "gl_dim": int(k * k),
            "whitened_orth_dim": int(k * (k - 1) // 2),
            "raw_Cnorm_fixed_remaining_dim": int(k * k - 1),
            "raw_hessian_zero_modes": h_raw["zero_modes"],
            "raw_hessian_rank": h_raw["rank_numeric"],
            "white_hessian_zero_modes": h_white["zero_modes"],
            "white_hessian_rank": h_white["rank_numeric"],
            "flat_max_logjoint_rel": flat["max_logjoint_rel_diff"],
            "flat_max_F_rel": flat["max_F_rel_diff"],
        },
        "checks": {
            "data_ok": data_ok,
            "hessian_ok": bool(h_raw["hessian_finite"] and h_white["hessian_finite"]
                               and h_raw["cond_finite"] and h_white["cond_finite"]),
            "flat_ok": bool(flat["flat_ok"]),
            "cond_ok": cond_ok,
            "opt_ok": opt_crit,
            "whiten_gain_ok": bool(flat["flat_ok"] and cond_ok and opt_crit),
        },
        "all_finite": bool(K.all_finite([synth, h_raw, h_white, opt_raw, opt_white, flat])),
    })
    return doc


def _validate_real(doc: dict, proto: dict) -> dict:
    p0n = proto["p0n"]
    checks = {}
    checks["kind"] = doc.get("kind") == "real"
    checks["schema"] = doc.get("schema") == SCHEMA_CELL_REAL
    checks["scored_false"] = doc.get("scored") is False
    checks["promotion_none"] = doc.get("promotion") == "none"
    checks["hold"] = bool(doc.get("real_panel_joint_fit_authorized") is False
                          and doc.get("real_panel_joint_fit_executed") is False)
    checks["all_finite"] = bool(K.all_finite(doc))
    checks["arm"] = doc.get("arm") in p0n["real_arms"]
    animal = doc.get("animal")
    p0h_path = K.old_p0h_cell_path(animal) if animal in K.ANIMALS else None
    data_ok = bool(p0h_path is not None and (K.ROOT / p0h_path).is_file()
                   and doc.get("data_checks", {}).get("yfit_sha_match_p0h") is True
                   and doc.get("data_checks", {}).get("yprobes_sha_match_p0h") is True
                   and doc.get("data_checks", {}).get("p0h_scored") is False
                   and doc.get("data_checks", {}).get("p0h_promotion") == "none"
                   and doc.get("data_checks", {}).get("p0h_all_finite") is True)
    eq = doc.get("equivalence", {})
    thr = eq.get("thresholds", {})
    eq_ok = bool(
        float(eq.get("logjoint_invariant_rel_diff", float("inf"))) <= float(p0n["equiv_abs_tol_logjoint"])
        and float(eq.get("logjoint_invariant_diff_abs", float("inf"))) <= float(p0n["equiv_abs_tol_logjoint"])
        and float(eq.get("laplace_F_diff_abs", float("inf"))) <= float(p0n["equiv_abs_tol_laplace"])
        and float(eq.get("laplace_F_diff_rel", float("inf"))) <= float(p0n["equiv_abs_tol_laplace"])
        and float(eq.get("obs_eta_max_abs_diff", float("inf"))) <= float(p0n["equiv_abs_tol_obs"])
        and float(eq.get("stationary_mean_abs_diff", float("inf"))) <= 1e-8
        and float(eq.get("stationary_mean_rel_diff", float("inf"))) <= 1e-8
        and float(eq.get("stationary_var_abs_diff", float("inf"))) <= 1e-8
        and float(eq.get("stationary_var_rel_diff", float("inf"))) <= 1e-8
        and float(eq.get("predictive_nll_max_abs_diff", float("inf"))) <= 1e-8
        and float(eq.get("predictive_nll_rel_diff", float("inf"))) <= 1e-8
        and float(doc.get("reference", {}).get("Pinf_whiten_max_abs_diff_from_I", float("inf")))
        <= float(p0n["equiv_abs_tol_pinf"])
        and float(doc.get("reference", {}).get("Q_whiten_identity_max_abs_diff", float("inf")))
        <= float(p0n["equiv_abs_tol_q_identity"]))
    flat = doc.get("flat", {})
    flat_ok = bool(float(flat.get("max_logjoint_rel_diff", float("inf")))
                   <= float(p0n["flat_tol"])
                   and float(flat.get("max_F_rel_diff", float("inf")))
                   <= float(p0n["flat_tol"]))
    checks["data_ok"] = data_ok
    checks["declared_match"] = bool(
        doc.get("checks", {}).get("data_ok") == data_ok
        and doc.get("checks", {}).get("equivalence_ok") == eq_ok
        and doc.get("checks", {}).get("flat_ok") == flat_ok)
    return {"checks": checks, "all_checks_pass": bool(all(checks.values())),
            "recomputed": {"data_ok": data_ok, "equivalence_ok": eq_ok,
                           "flat_ok": flat_ok}}


def _validate_synth(doc: dict, proto: dict) -> dict:
    p0n = proto["p0n"]
    checks = {}
    checks["kind"] = doc.get("kind") == "synthetic"
    checks["schema"] = doc.get("schema") == SCHEMA_CELL_SYNTH
    checks["scored_false"] = doc.get("scored") is False
    checks["promotion_none"] = doc.get("promotion") == "none"
    checks["hold"] = bool(doc.get("real_panel_joint_fit_authorized") is False
                          and doc.get("real_panel_joint_fit_executed") is False)
    checks["all_finite"] = bool(K.all_finite(doc))
    checks["data_ok"] = bool(doc.get("data_checks", {}).get("data_ok") is True)
    h = doc.get("hessian", {})
    h_raw = h.get("raw", {})
    h_w = h.get("white", {})
    hess_ok = bool(h_raw.get("hessian_finite") is True and h_w.get("hessian_finite") is True
                   and h_raw.get("cond_finite") is True and h_w.get("cond_finite") is True)
    cond_raw = float(h_raw.get("effective_condition_number", float("inf")))
    cond_w = float(h_w.get("effective_condition_number", float("inf")))
    cond_ratio = float(cond_w / cond_raw) if cond_raw > 0 and math.isfinite(cond_raw) else float("inf")
    cond_ok = bool(math.isfinite(cond_ratio) and cond_ratio <= float(p0n["cond_ratio_max"]))
    opt = doc.get("optimization", {})
    oraw = opt.get("raw", {})
    owhite = opt.get("white", {})
    opt_ok = bool(
        float(owhite.get("F_final", -float("inf")))
        >= float(oraw.get("F_final", float("inf"))) - float(p0n["opt_f_allow_drop"])
        and float(owhite.get("projected_grad_inf", float("inf")))
        <= max(1e-4, 2.0 * float(oraw.get("projected_grad_inf", float("inf")))))
    flat = doc.get("flat", {})
    flat_ok = bool(float(flat.get("max_logjoint_rel_diff", float("inf"))) <= float(p0n["flat_tol"])
                   and float(flat.get("max_F_rel_diff", float("inf"))) <= float(p0n["flat_tol"]))
    whiten_gain_ok = bool(flat_ok and cond_ok and opt_ok)
    checks["declared_match"] = bool(
        doc.get("checks", {}).get("data_ok") == bool(doc.get("data_checks", {}).get("data_ok"))
        and doc.get("checks", {}).get("hessian_ok") == hess_ok
        and doc.get("checks", {}).get("flat_ok") == flat_ok
        and doc.get("checks", {}).get("cond_ok") == cond_ok
        and doc.get("checks", {}).get("opt_ok") == opt_ok
        and doc.get("checks", {}).get("whiten_gain_ok") == whiten_gain_ok)
    return {"checks": checks, "all_checks_pass": bool(all(checks.values())),
            "recomputed": {"hessian_ok": hess_ok, "flat_ok": flat_ok,
                           "cond_ok": cond_ok, "opt_ok": opt_ok,
                           "whiten_gain_ok": whiten_gain_ok}}


def cmd_check(proto: dict) -> None:
    info = K.sha_check_protocol(proto)
    missing = [a for a in K.ANIMALS if not (K.ROOT / K.old_p0h_cell_path(a)).is_file()]
    print(json.dumps({"protocol_ok": info["ok"], "missing_p0h": missing,
                      "failed_checks": [k for k, v in info["checks"].items() if not v]},
                     indent=2))


def cmd_cell(proto: dict, key: str) -> None:
    p0n = proto["p0n"]
    if key == p0n["synthetic_key"]:
        doc = _synth_cell(proto)
        val = _validate_synth(doc, proto)
    else:
        arms = list(p0n["real_arms"])
        found = None
        for arm in arms:
            suf = "_" + arm
            if key.endswith(suf):
                found = (key[:-len(suf)], arm)
                break
        if found is None:
            raise SystemExit(f"invalid key {key}")
        doc = _real_cell(proto, found[0], found[1])
        val = _validate_real(doc, proto)
    K.write_json(K.ROOT / _cell_path(key), doc)
    print(json.dumps({"key": key, "path": _cell_path(key),
                      "checks": doc.get("checks"), "all_finite": doc.get("all_finite"),
                      "validation": val["all_checks_pass"]}, indent=2))


def cmd_cells(proto: dict) -> None:
    for key in _all_keys(proto):
        cmd_cell(proto, key)


def _aggregate_vals(proto: dict) -> dict:
    proto_info = K.sha_check_protocol(proto)
    p0n = proto["p0n"]
    keys = _all_keys(proto)
    cells = {}
    for key in keys:
        p = _cell_path(key)
        if not (K.ROOT / p).is_file():
            raise RuntimeError(f"missing cell {p}")
        doc = K.load_json(p)
        cells[key] = {
            "path": p, "sha256": K.sha_file(p),
            "kind": doc.get("kind"),
            "checks": doc.get("checks"),
            "all_finite": doc.get("all_finite"),
        }
    real_cells = {k: v for k, v in cells.items() if v["kind"] == "real"}
    synth_key = str(p0n["synthetic_key"])
    synth = K.load_json(_cell_path(synth_key)) if (K.ROOT / _cell_path(synth_key)).is_file() else None
    all_equiv_ok = bool(len(real_cells) == len(_all_real_keys(proto))
                        and all(v["checks"].get("equivalence_ok") is True
                                for v in real_cells.values()))
    flat_all_ok = bool(all(v["checks"].get("flat_ok") is True for v in cells.values()))
    data_ok = bool(all(v["checks"].get("data_ok") is True for v in cells.values()))
    if synth is not None:
        sh = synth.get("hessian", {})
        cond_raw = float(sh.get("raw", {}).get("effective_condition_number", float("inf")))
        cond_w = float(sh.get("white", {}).get("effective_condition_number", float("inf")))
        cond_ratio = cond_w / cond_raw if cond_raw > 0 and math.isfinite(cond_raw) else float("inf")
        cond_ok = bool(math.isfinite(cond_ratio)
                       and cond_ratio <= float(p0n["cond_ratio_max"]))
        opt = synth.get("optimization", {})
        oraw = opt.get("raw", {})
        ow = opt.get("white", {})
        opt_ok = bool(
            float(ow.get("F_final", -float("inf")))
            >= float(oraw.get("F_final", float("inf"))) - float(p0n["opt_f_allow_drop"])
            and float(ow.get("projected_grad_inf", float("inf")))
            <= max(1e-4, 2.0 * float(oraw.get("projected_grad_inf", float("inf")))))
        hess_ok = bool(sh.get("raw", {}).get("hessian_finite") is True
                       and sh.get("white", {}).get("hessian_finite") is True
                       and sh.get("raw", {}).get("cond_finite") is True
                       and sh.get("white", {}).get("cond_finite") is True)
    else:
        cond_ratio = None
        cond_ok = False
        opt_ok = False
        hess_ok = False
    gates = {
        "N-PROTO": bool(proto_info["ok"]),
        "N-DATA": data_ok,
        "N-FINITE": bool(all(v.get("all_finite") is True for v in cells.values())
                         and all(v["checks"] is not None for v in cells.values())),
        "N-EQUIV": all_equiv_ok,
        "N-HESSIAN": hess_ok,
        "N-WHITEN-GAIN": bool(all_equiv_ok and flat_all_ok and cond_ok and opt_ok),
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"
    doc = _base_doc(SCHEMA_SCORE)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "cells": cells,
        "gates": gates,
        "gate_details": {
            "all_equiv_ok": all_equiv_ok,
            "flat_all_ok": flat_all_ok,
            "cond_ratio": cond_ratio,
            "cond_ok": cond_ok,
            "opt_criterion_ok": opt_ok,
            "hessian_ok": hess_ok,
        },
        "verdict": verdict,
        "all_finite": bool(all(v.get("all_finite") is True for v in cells.values())),
        "old_archives_unchanged": True,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "note": "If N-WHITEN-GAIN is false, the whitening candidate is falsified/no advantage; correctness gates still apply.",
    })
    return doc


def cmd_aggregate(proto: dict) -> None:
    doc = _aggregate_vals(proto)
    K.write_json(K.ROOT / SCORE_PATH, doc)
    print(json.dumps({"path": SCORE_PATH, "verdict": doc["verdict"],
                      "gates": doc["gates"], "details": doc["gate_details"]}, indent=2))


def cmd_validate(proto: dict) -> None:
    proto_info = K.sha_check_protocol(proto)
    keys = _all_keys(proto)
    fails = []
    cell_results = {}
    for key in keys:
        p = _cell_path(key)
        if not (K.ROOT / p).is_file():
            fails.append(f"missing cell {p}")
            continue
        doc = K.load_json(p)
        val = _validate_synth(doc, proto) if doc.get("kind") == "synthetic" else _validate_real(doc, proto)
        cell_results[key] = val
        if not val["all_checks_pass"]:
            fails.append(f"cell {key} validation failed")
    score = K.load_json(K.ROOT / SCORE_PATH)
    recomputed = _aggregate_vals(proto)
    score_checks = {
        "schema": score.get("schema") == SCHEMA_SCORE,
        "scored_false": score.get("scored") is False,
        "promotion_none": score.get("promotion") == "none",
        "hold": bool(score.get("real_panel_joint_fit_authorized") is False
                     and score.get("real_panel_joint_fit_executed") is False),
        "all_finite": bool(K.all_finite(score)),
        "protocol_ok": bool(proto_info["ok"] and score.get("protocol_checks", {}).get("ok") is True),
        "gates_match": bool(score.get("gates") == recomputed["gates"]),
        "verdict_match": bool(score.get("verdict") == recomputed["verdict"]),
        "cell_sha_match": bool(all(
            score.get("cells", {}).get(k, {}).get("sha256") == K.sha_file(_cell_path(k))
            for k in keys if (K.ROOT / _cell_path(k)).is_file())),
        "cells_complete": bool(len(cell_results) == len(keys)
                               and all(v["all_checks_pass"] for v in cell_results.values())),
    }
    all_ok = bool(proto_info["ok"] and not fails and all(score_checks.values()))
    doc = _base_doc(SCHEMA_VALIDATION)
    doc.update({
        "protocol_path": str(K.PROTOCOL_PATH),
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_sha256": proto_info["design_sha256"],
        "protocol_checks": proto_info,
        "cell_results": cell_results,
        "score_checks": score_checks,
        "recomputed_score_gates": recomputed["gates"],
        "recomputed_score_verdict": recomputed["verdict"],
        "fails": fails,
        "all_checks_pass": all_ok,
        "all_finite": True,
    })
    K.write_json(K.ROOT / VALIDATION_PATH, doc)
    print(json.dumps({"path": VALIDATION_PATH, "all_checks_pass": all_ok,
                      "fails": fails, "score_checks": score_checks}, indent=2))
    if not all_ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cell", "cells", "aggregate", "validate"])
    ap.add_argument("--key", default=None)
    args = ap.parse_args()
    proto = K.require_protocol()
    if args.cmd == "check":
        cmd_check(proto)
    elif args.cmd == "cell":
        if not args.key:
            raise SystemExit("--key required")
        cmd_cell(proto, args.key)
    elif args.cmd == "cells":
        cmd_cells(proto)
    elif args.cmd == "aggregate":
        cmd_aggregate(proto)
    else:
        cmd_validate(proto)


if __name__ == "__main__":
    main()
