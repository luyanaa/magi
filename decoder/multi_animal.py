"""MAGI-D D7.1 / D7.2: Multi-animal O(d)-equivariant manifold alignment & hierarchical dynamics transfer."""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional, Sequence, Tuple
import numpy as np

from .autonomous_realization import (
    StochasticSlowFastMacro,
    _norm_es,
    _safe_cholesky_cov,
    _stabilize_var2,
)
from .macro_dynamics import SlowFastLinearMacro


def canonical_neuron_label(raw: str) -> str:
    """Canonicalize neuron identifier; returns '' for blank/unknown tokens."""
    s = str(raw).strip().upper()
    if not s or s in {"NAN", "NONE", "UNKNOWN", "UNLABELED", "-"}:
        return ""
    if s.startswith("UNK") or s.startswith("UNID"):
        return ""
    return s


def align_loadings_procrustes(
    V_src: np.ndarray,
    V_ref: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Exact orthogonal Procrustes R* = argmin_{R in O(d)} ||V_src @ R - V_ref||_F."""
    A = np.asarray(V_src, dtype=np.float64)
    B = np.asarray(V_ref, dtype=np.float64)
    if A.ndim != 2 or A.shape != B.shape:
        raise ValueError(f"Expected matched 2D shapes, got {A.shape} and {B.shape}")
    d = A.shape[1]
    if A.shape[0] < d:
        R = np.eye(d, dtype=np.float64)
    else:
        M = A.T @ B
        U, _, Vt = np.linalg.svd(M, full_matrices=True)
        R = U @ Vt
    aligned = A @ R
    na = np.linalg.norm(aligned, axis=1)
    nb = np.linalg.norm(B, axis=1)
    valid = (na > 1e-12) & (nb > 1e-12)
    if np.any(valid):
        cos = float(np.mean(np.sum(aligned[valid] * B[valid], axis=1) / (na[valid] * nb[valid])))
    else:
        cos = 0.0
    rel_frob = float(np.linalg.norm(aligned - B) / max(float(np.linalg.norm(B)), 1e-12))
    return R, cos, rel_frob


def _unique_label_positions(labels: Sequence[str]) -> dict[str, int]:
    """Map canonical non-duplicate neuron labels to their channel index."""
    canon = [canonical_neuron_label(lbl) for lbl in labels]
    counts = Counter(c for c in canon if c)
    return {c: i for i, c in enumerate(canon) if c and counts[c] == 1}


def _scale_loadings(V: np.ndarray) -> np.ndarray:
    """Scale orthonormal PCA3 loadings by sqrt(C) so per-neuron magnitudes stay O(1)."""
    V_arr = np.asarray(V, dtype=np.float64)
    return V_arr * float(np.sqrt(max(V_arr.shape[0], 1)))


class MultiAnimalChartAtlas:
    """Generalized Procrustes Analysis (GPA) canonical multi-animal PCA loading atlas."""

    def __init__(self, dim: int = 3, n_gpa_iters: int = 6):
        self.dim = int(dim)
        self.n_gpa_iters = int(n_gpa_iters)
        self.V_atlas_: dict[str, np.ndarray] = {}
        self.mean_train_cos_: float = 0.0

    def fit(self, records: Sequence[Mapping[str, Any]]) -> "MultiAnimalChartAtlas":
        if not records:
            raise ValueError("MultiAnimalChartAtlas.fit requires at least one training record")

        items = []
        for rec in records:
            V_sc = _scale_loadings(rec["V"])
            if V_sc.shape[1] != self.dim:
                raise ValueError(f"Expected dim={self.dim}, got {V_sc.shape[1]}")
            lmap = _unique_label_positions(rec["labels"])
            items.append((V_sc, lmap))

        # Initialize atlas from the highest unique-label coverage training record
        anchor_idx = max(range(len(items)), key=lambda i: len(items[i][1]))
        V0, lmap0 = items[anchor_idx]
        atlas: dict[str, np.ndarray] = {lbl: V0[pos].copy() for lbl, pos in lmap0.items()}

        last_cos = []
        for _ in range(max(self.n_gpa_iters, 1)):
            accum: dict[str, list[np.ndarray]] = {}
            cos_iter = []
            for V_sc, lmap in items:
                shared = sorted(lbl for lbl in lmap if lbl in atlas)
                if len(shared) >= self.dim:
                    V_src = np.stack([V_sc[lmap[lbl]] for lbl in shared], axis=0)
                    V_ref = np.stack([atlas[lbl] for lbl in shared], axis=0)
                    R, cos, _ = align_loadings_procrustes(V_src, V_ref)
                    cos_iter.append(cos)
                else:
                    R = np.eye(self.dim, dtype=np.float64)
                V_rot = V_sc @ R
                for lbl, pos in lmap.items():
                    accum.setdefault(lbl, []).append(V_rot[pos])

            new_atlas = {lbl: np.mean(vecs, axis=0) for lbl, vecs in accum.items()}
            # Center & re-orthogonalize consensus frame across atlas labels for numerical stability
            all_lbls = sorted(new_atlas.keys())
            M_at = np.stack([new_atlas[lbl] for lbl in all_lbls], axis=0)
            cov_at = M_at.T @ M_at
            evals, evecs = np.linalg.eigh(cov_at)
            order = np.argsort(evals)[::-1]
            U_orth = evecs[:, order]
            M_orth = M_at @ U_orth
            for idx_l, lbl in enumerate(all_lbls):
                atlas[lbl] = M_orth[idx_l].copy()
            last_cos = cos_iter

        self.V_atlas_ = atlas
        self.mean_train_cos_ = float(np.mean(last_cos)) if last_cos else 0.0
        return self

    def align_animal(
        self,
        V_i: np.ndarray,
        labels_i: Sequence[str],
        mode: str = "label_procrustes",
        x_fit: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Compute alignment rotation R in O(d) and evaluate true shared-label alignment quality."""
        if not self.V_atlas_:
            raise RuntimeError("MultiAnimalChartAtlas must be fitted before align_animal")
        V_sc = _scale_loadings(V_i)
        d = self.dim
        lmap = _unique_label_positions(labels_i)
        shared = sorted(lbl for lbl in lmap if lbl in self.V_atlas_)

        if mode == "label_procrustes":
            if len(shared) >= d:
                V_src = np.stack([V_sc[lmap[lbl]] for lbl in shared], axis=0)
                V_ref = np.stack([self.V_atlas_[lbl] for lbl in shared], axis=0)
                R, _, _ = align_loadings_procrustes(V_src, V_ref)
            else:
                R = np.eye(d, dtype=np.float64)
        elif mode == "identity":
            R = np.eye(d, dtype=np.float64)
        elif mode == "shuffled":
            if len(shared) >= d:
                rng = np.random.default_rng(int(seed))
                perm = rng.permutation(len(shared))
                shuf_shared = [shared[idx] for idx in perm]
                V_src = np.stack([V_sc[lmap[lbl]] for lbl in shared], axis=0)
                V_ref = np.stack([self.V_atlas_[lbl] for lbl in shuf_shared], axis=0)
                R, _, _ = align_loadings_procrustes(V_src, V_ref)
            else:
                R = np.eye(d, dtype=np.float64)
        elif mode == "label_free_dyn":
            # Canonical covariance eigenframe + skewness sign convention (zero label access)
            if x_fit is not None and x_fit.shape[0] > 4:
                xc = np.asarray(x_fit, dtype=np.float64) - np.mean(x_fit, axis=0, keepdims=True)
                evals, evecs = np.linalg.eigh((xc.T @ xc) / float(max(xc.shape[0] - 1, 1)))
                U = evecs[:, np.argsort(evals)[::-1]]
                proj = xc @ U
                skew = np.mean(proj ** 3, axis=0)
                signs = np.where(skew >= 0.0, 1.0, -1.0)
                R = U * signs[None, :]
            else:
                R = np.eye(d, dtype=np.float64)
        else:
            raise ValueError(f"Unknown alignment mode {mode!r}")

        if len(shared) > 0:
            V_src_true = np.stack([V_sc[lmap[lbl]] for lbl in shared], axis=0)
            V_ref_true = np.stack([self.V_atlas_[lbl] for lbl in shared], axis=0)
            aligned = V_src_true @ R
            na = np.linalg.norm(aligned, axis=1)
            nb = np.linalg.norm(V_ref_true, axis=1)
            valid = (na > 1e-12) & (nb > 1e-12)
            cos = float(np.mean(np.sum(aligned[valid] * V_ref_true[valid], axis=1) / (na[valid] * nb[valid]))) if np.any(valid) else 0.0
            rel_frob = float(np.linalg.norm(aligned - V_ref_true) / max(float(np.linalg.norm(V_ref_true)), 1e-12))
        else:
            cos, rel_frob = 0.0, 1.0

        return {
            "R": R,
            "cosine_sim": cos,
            "rel_frob_error": rel_frob,
            "n_shared_labels": len(shared),
        }

    @staticmethod
    def rotate_macro_sequence(x: np.ndarray, R: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ np.asarray(R, dtype=np.float64)


def _var2_normal_equations(
    z_seq: np.ndarray,
    H: int,
    max_end: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    T, d = z_seq.shape
    hi = T - H if max_end is None else min(int(max_end), T - H)
    if hi <= H:
        p = 2 * d + 1
        return np.zeros((p, p), dtype=np.float64), np.zeros((p, d), dtype=np.float64), 0
    idx = np.arange(H, hi, dtype=np.int64)
    X = np.concatenate([z_seq[idx], z_seq[idx - H], np.ones((idx.size, 1), dtype=np.float64)], axis=1)
    Y = z_seq[idx + H]
    return X.T @ X, X.T @ Y, int(idx.size)


def _unpack_var2_coef(W: np.ndarray, d: int, max_radius: float = 0.985) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A1, A2 = _stabilize_var2(W[:d, :].T, W[d : 2 * d, :].T, max_radius=max_radius)
    b = W[-1, :].copy()
    return A1, A2, b


def _pack_var2_coef(A1: np.ndarray, A2: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.vstack([A1.T, A2.T, b[None, :]])


class SharedMacroDynamicsPrior:
    """Pooled O(d)-aligned cross-animal macro dynamics prior + empirical-Bayes shrinkage."""

    def __init__(self, max_spectral_radius: float = 0.985):
        self.max_spectral_radius = float(max_spectral_radius)
        self.dim_: int = 0
        self.step_frames_: int = 10
        self.W_raw_: Optional[np.ndarray] = None
        self.W_fast_: Optional[np.ndarray] = None
        self.raw_params_: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.fast_params_: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.alpha_blend_: float = 0.5
        self.mu_o_: Optional[np.ndarray] = None
        self.phi_o_base_: Optional[np.ndarray] = None
        self.Sig_blend_: Optional[np.ndarray] = None
        self.Sig_o_: Optional[np.ndarray] = None
        self.bridge_std_: Optional[np.ndarray] = None
        self.n_animals_: int = 0

    def fit_from_aligned_trajectories(
        self,
        aligned_records: Sequence[Mapping[str, Any]],
        step_frames: int,
    ) -> "SharedMacroDynamicsPrior":
        """Pool canonical-frame VAR(2)/AR(1) dynamics with equal per-animal weighting."""
        if not aligned_records:
            raise ValueError("SharedMacroDynamicsPrior requires at least one aligned training record")
        H = int(step_frames)
        self.step_frames_ = H
        d = int(np.asarray(aligned_records[0]["z_x_fit"]).shape[1])
        self.dim_ = d
        p = 2 * d + 1

        # Group by animal_id so animals with multiple recordings receive equal weight
        by_animal: dict[str, list[Mapping[str, Any]]] = {}
        for idx_r, rec in enumerate(aligned_records):
            aid = str(rec.get("animal_id", f"rec_{idx_r}"))
            by_animal.setdefault(aid, []).append(rec)
        self.n_animals_ = len(by_animal)

        Gx_pool = np.zeros((p, p), dtype=np.float64)
        Cx_pool = np.zeros((p, d), dtype=np.float64)
        Gs_pool = np.zeros((p, p), dtype=np.float64)
        Cs_pool = np.zeros((p, d), dtype=np.float64)

        phi_o_list = []
        mu_o_list = []
        sig_o_list = []
        sig_b_list = []
        bridge_list = []

        for _, arecs in by_animal.items():
            w_rec = 1.0 / float(len(arecs))
            for r in arecs:
                zx = np.asarray(r["z_x_fit"], dtype=np.float64)
                zs = np.asarray(r["z_s_fit"], dtype=np.float64)
                zo = np.asarray(r["z_o_fit"], dtype=np.float64)

                Gx, Cx, nx = _var2_normal_equations(zx, H)
                Gs, Cs, ns = _var2_normal_equations(zs, H)
                if nx > 0:
                    Gx_pool += w_rec * (Gx / float(nx))
                    Cx_pool += w_rec * (Cx / float(nx))
                if ns > 0:
                    Gs_pool += w_rec * (Gs / float(ns))
                    Cs_pool += w_rec * (Cs / float(ns))

                mu_o_i = np.mean(zo, axis=0)
                mu_o_list.append(w_rec * mu_o_i)
                if zo.shape[0] > H + 3:
                    oc = zo - mu_o_i[None, :]
                    # Isotropic-compatible scalar/matrix AR(1) pooling -> diagonal phi_o
                    num = np.sum(oc[H:] * oc[:-H], axis=0)
                    den = np.sum(oc[:-H] * oc[:-H], axis=0) + 1e-8
                    phi_i = np.clip(num / den, 0.0, 0.995)
                    err_o = oc[H:] - phi_i[None, :] * oc[:-H]
                    cov_o = (err_o.T @ err_o) / float(max(err_o.shape[0] - 1, 1))
                else:
                    phi_i = np.full(d, 0.9, dtype=np.float64)
                    cov_o = np.eye(d, dtype=np.float64) * 1e-3
                phi_o_list.append(w_rec * phi_i)
                sig_o_list.append(w_rec * cov_o)

                if H > 1 and zs.shape[0] >= 2 * H:
                    diffs = []
                    for st in range(0, zs.shape[0] - H, H):
                        s0, s1 = zs[st], zs[st + H]
                        for j in range(1, H):
                            fr = float(j) / float(H)
                            ch = s0 + fr * (s1 - s0)
                            df = zs[st + j] - ch
                            diffs.append((df * df) / max(float(j) * (1.0 - fr), 1e-6))
                    if diffs:
                        bridge_list.append(np.sqrt(np.maximum(np.mean(diffs, axis=0), 1e-8)))

        reg = np.eye(p, dtype=np.float64) * 1e-2
        reg[-1, -1] = 0.0
        n_an = max(float(len(by_animal)), 1.0)
        W_raw = np.linalg.solve(Gx_pool + reg / n_an, Cx_pool)
        W_fast = np.linalg.solve(Gs_pool + reg / n_an, Cs_pool)
        A1_r, A2_r, b_r = _unpack_var2_coef(W_raw, d, self.max_spectral_radius)
        A1_f, A2_f, b_f = _unpack_var2_coef(W_fast, d, self.max_spectral_radius)
        self.raw_params_ = (A1_r, A2_r, b_r)
        self.fast_params_ = (A1_f, A2_f, b_f)
        self.W_raw_ = _pack_var2_coef(A1_r, A2_r, b_r)
        self.W_fast_ = _pack_var2_coef(A1_f, A2_f, b_f)

        self.mu_o_ = np.sum(mu_o_list, axis=0) / n_an
        self.phi_o_base_ = np.clip(np.sum(phi_o_list, axis=0) / n_an, 0.0, 0.995)
        self.Sig_o_ = 0.5 * ((np.sum(sig_o_list, axis=0) / n_an) + (np.sum(sig_o_list, axis=0) / n_an).T)
        self.Sig_o_ += np.eye(d, dtype=np.float64) * 1e-6

        # Pooled blended 1-step innovation covariance in canonical coordinates
        self.alpha_blend_ = 0.5
        for _, arecs in by_animal.items():
            w_rec = 1.0 / float(len(arecs))
            for r in arecs:
                zx = np.asarray(r["z_x_fit"], dtype=np.float64)
                zs = np.asarray(r["z_s_fit"], dtype=np.float64)
                zo = np.asarray(r["z_o_fit"], dtype=np.float64)
                if zx.shape[0] > 2 * H + 4:
                    idx = np.arange(H, zx.shape[0] - H, dtype=np.int64)
                    xr = zx[idx] @ A1_r.T + zx[idx - H] @ A2_r.T + b_r[None, :]
                    sf = zs[idx] @ A1_f.T + zs[idx - H] @ A2_f.T + b_f[None, :]
                    op = self.mu_o_[None, :] + self.phi_o_base_[None, :] * (zo[idx] - self.mu_o_[None, :])
                    xp = 0.5 * xr + 0.5 * (sf + op)
                    res = zx[idx + H] - xp
                    sig_b_list.append(w_rec * ((res.T @ res) / float(max(res.shape[0] - 1, 1))))
        if sig_b_list:
            Sb = np.sum(sig_b_list, axis=0) / n_an
            self.Sig_blend_ = 0.5 * (Sb + Sb.T) + np.eye(d, dtype=np.float64) * 1e-6
        else:
            self.Sig_blend_ = np.eye(d, dtype=np.float64) * 1e-2

        self.bridge_std_ = np.mean(bridge_list, axis=0) if bridge_list else np.full(d, 0.05, dtype=np.float64)
        return self

    def build_hierarchical_macro(
        self,
        local_x_fit: np.ndarray,
        local_s_fit: np.ndarray,
        local_o_fit: np.ndarray,
        local_x_cal: np.ndarray,
        local_s_cal: np.ndarray,
        local_o_cal: np.ndarray,
        R_align: np.ndarray,
        step_frames: Optional[int] = None,
        mode: str = "hierarchical",
        prior_weight_grid: Sequence[float] = (0.0, 2.0, 8.0, 25.0, 80.0, 300.0, float("inf")),
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> StochasticSlowFastMacro:
        """Construct StochasticSlowFastMacro mapped back to target's native PCA3 chart."""
        assert self.W_raw_ is not None and self.W_fast_ is not None
        assert self.Sig_blend_ is not None and self.Sig_o_ is not None
        assert self.mu_o_ is not None and self.phi_o_base_ is not None and self.bridge_std_ is not None

        H = self.step_frames_ if step_frames is None else int(step_frames)
        R = np.asarray(R_align, dtype=np.float64)
        d = self.dim_

        if mode == "local_only":
            # Exact local single-animal StochasticSlowFastMacro (no cross-animal prior)
            x_fc = np.concatenate([local_x_fit, local_x_cal], axis=0)
            s_fc = np.concatenate([local_s_fit, local_s_cal], axis=0)
            o_fc = np.concatenate([local_o_fit, local_o_cal], axis=0)
            return StochasticSlowFastMacro(step_frames=H).fit(
                x_fc, s_fc, o_fc, fit_end=local_x_fit.shape[0], cal_end=x_fc.shape[0], eval_steps=eval_steps, seed=seed
            )

        zx_fit = np.asarray(local_x_fit, dtype=np.float64) @ R
        zs_fit = np.asarray(local_s_fit, dtype=np.float64) @ R
        zo_fit = np.asarray(local_o_fit, dtype=np.float64) @ R
        zx_cal = np.asarray(local_x_cal, dtype=np.float64) @ R
        zs_cal = np.asarray(local_s_cal, dtype=np.float64) @ R
        zo_cal = np.asarray(local_o_cal, dtype=np.float64) @ R

        Gx, Cx, nx = _var2_normal_equations(zx_fit, H)
        Gs, Cs, ns = _var2_normal_equations(zs_fit, H)
        eye_p = np.eye(2 * d + 1, dtype=np.float64)
        eye_tiny = np.eye(2 * d + 1, dtype=np.float64) * 1e-2
        eye_tiny[-1, -1] = 0.0

        def _make_native_macro(lam_p: float) -> StochasticSlowFastMacro:
            if not np.isfinite(lam_p) or nx == 0 or ns == 0:
                W_r_c = self.W_raw_.copy()
                W_f_c = self.W_fast_.copy()
                mu_o_c = self.mu_o_.copy()
                phi_o_c = self.phi_o_base_.copy()
                Sb_c = self.Sig_blend_.copy()
                So_c = self.Sig_o_.copy()
                br_c = self.bridge_std_.copy()
            else:
                lp = float(lam_p)
                W_r_c = np.linalg.solve(Gx + eye_tiny + lp * eye_p, Cx + lp * self.W_raw_)
                W_f_c = np.linalg.solve(Gs + eye_tiny + lp * eye_p, Cs + lp * self.W_fast_)
                A1r_c, A2r_c, br_r_c = _unpack_var2_coef(W_r_c, d, self.max_spectral_radius)
                A1f_c, A2f_c, bf_f_c = _unpack_var2_coef(W_f_c, d, self.max_spectral_radius)
                W_r_c = _pack_var2_coef(A1r_c, A2r_c, br_r_c)
                W_f_c = _pack_var2_coef(A1f_c, A2f_c, bf_f_c)

                w_cov = float(nx) / float(nx + lp)
                mu_o_loc = np.mean(zo_fit, axis=0)
                mu_o_c = w_cov * mu_o_loc + (1.0 - w_cov) * self.mu_o_
                if zo_fit.shape[0] > H + 3:
                    oc = zo_fit - mu_o_loc[None, :]
                    phi_loc = np.clip(np.sum(oc[H:] * oc[:-H], axis=0) / (np.sum(oc[:-H] * oc[:-H], axis=0) + 1e-8), 0.0, 0.995)
                    err_o = oc[H:] - phi_loc[None, :] * oc[:-H]
                    So_loc = (err_o.T @ err_o) / float(max(err_o.shape[0] - 1, 1))
                else:
                    phi_loc = self.phi_o_base_.copy()
                    So_loc = self.Sig_o_.copy()
                phi_o_c = w_cov * phi_loc + (1.0 - w_cov) * self.phi_o_base_
                So_c = w_cov * So_loc + (1.0 - w_cov) * self.Sig_o_

                if nx > 4:
                    idx = np.arange(H, zx_fit.shape[0] - H, dtype=np.int64)
                    xr = zx_fit[idx] @ A1r_c.T + zx_fit[idx - H] @ A2r_c.T + br_r_c[None, :]
                    sf = zs_fit[idx] @ A1f_c.T + zs_fit[idx - H] @ A2f_c.T + bf_f_c[None, :]
                    op = mu_o_c[None, :] + phi_o_c[None, :] * (zo_fit[idx] - mu_o_c[None, :])
                    xp = self.alpha_blend_ * (sf + op) + (1.0 - self.alpha_blend_) * xr
                    res = zx_fit[idx + H] - xp
                    Sb_loc = (res.T @ res) / float(max(res.shape[0] - 1, 1))
                else:
                    Sb_loc = self.Sig_blend_.copy()
                Sb_c = w_cov * Sb_loc + (1.0 - w_cov) * self.Sig_blend_
                br_c = self.bridge_std_.copy()

            A1r_c, A2r_c, br_r_c = _unpack_var2_coef(W_r_c, d, self.max_spectral_radius)
            A1f_c, A2f_c, bf_f_c = _unpack_var2_coef(W_f_c, d, self.max_spectral_radius)

            # Map exact similarity transformation back to target animal's native PCA3 frame:
            # z_k = R^T x_k => x_{k+1} = (R A R^T) x_k + R b, Sigma_x = R Sigma_z R^T
            A1r_n, A2r_n, b_r_n = R @ A1r_c @ R.T, R @ A2r_c @ R.T, R @ br_r_c
            A1f_n, A2f_n, b_f_n = R @ A1f_c @ R.T, R @ A2f_c @ R.T, R @ bf_f_c
            Sb_n = R @ Sb_c @ R.T
            So_n = R @ So_c @ R.T

            mac = StochasticSlowFastMacro(step_frames=H)
            mac.base = SlowFastLinearMacro(step_frames=H)
            mac.raw_params_ = (A1r_n, A2r_n, b_r_n)
            mac.fast_params_ = (A1f_n, A2f_n, b_f_n)
            mac.alpha_blend_ = float(self.alpha_blend_)
            mac.mu_o_ = R @ mu_o_c
            mac.phi_o_base_ = phi_o_c.copy()
            mac.phi_o_ = phi_o_c.copy()
            mac.o_shrink_ = 0.0
            mac.L_blend_ = _safe_cholesky_cov(Sb_n, min_var=1e-6)
            mac.L_o_ = _safe_cholesky_cov(So_n, min_var=1e-6)
            mac.bridge_std_ = np.maximum(np.sqrt(np.maximum(np.diag(R @ np.diag(br_c ** 2) @ R.T), 1e-8)), 1e-4)
            mac.noise_temp_ = 1.0
            return mac

        x_fc = np.concatenate([local_x_fit, local_x_cal], axis=0)
        s_fc = np.concatenate([local_s_fit, local_s_cal], axis=0)
        o_fc = np.concatenate([local_o_fit, local_o_cal], axis=0)
        fit_end = local_x_fit.shape[0]
        cal_end = x_fc.shape[0]
        n_roll = max(eval_steps)
        step_idx = np.asarray([k - 1 for k in eval_steps], dtype=np.int64)
        cal_origins = np.arange(max(fit_end, H), cal_end - n_roll * H, H, dtype=np.int64)

        if mode == "zero_shot":
            best_mac = _make_native_macro(float("inf"))
        elif mode == "hierarchical":
            if cal_origins.size == 0:
                best_mac = _make_native_macro(25.0)
            else:
                targets = np.concatenate([x_fc[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0)
                best_mse = float("inf")
                best_mac = _make_native_macro(25.0)
                for lam_p in prior_weight_grid:
                    cand = _make_native_macro(float(lam_p))
                    preds = []
                    for u in cal_origins:
                        xm, _, _, _ = cand.rollout_macro_substepped(
                            x_fc[u], x_fc[u - H], s_fc[u], s_fc[u - H], o_fc[u],
                            n_steps=n_roll, num_samples=1, stochastic=False, substep_bridge=False,
                        )
                        preds.append(xm[0, step_idx, :])
                    mse = float(np.mean((np.concatenate(preds, axis=0) - targets) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_mac = cand
        else:
            raise ValueError(f"Unknown SharedMacroDynamicsPrior mode {mode!r}")

        # Standard causal noise_temp_ calibration on cal (for both zero_shot and hierarchical)
        if cal_origins.size > 0:
            targets = np.concatenate([x_fc[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0)
            cal_std = np.maximum(np.std(targets, axis=0), 1e-4)
            best_score = float("inf")
            best_temp = 1.0
            for temp in best_mac.noise_temp_grid:
                best_mac.noise_temp_ = float(temp)
                rng = np.random.default_rng(int(seed))
                ens = []
                for u in cal_origins:
                    xm, _, _, _ = best_mac.rollout_macro_substepped(
                        x_fc[u], x_fc[u - H], s_fc[u], s_fc[u - H], o_fc[u],
                        n_steps=n_roll, num_samples=8, rng=rng, stochastic=True, substep_bridge=False,
                    )
                    ens.append(xm[:, step_idx, :])
                samples = np.concatenate(ens, axis=1)
                es = _norm_es(samples, targets)
                sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
                score = es + 0.10 * abs(float(np.log(np.clip(sr, 0.05, 20.0))))
                if score < best_score:
                    best_score = score
                    best_temp = float(temp)
            best_mac.noise_temp_ = best_temp

        return best_mac
