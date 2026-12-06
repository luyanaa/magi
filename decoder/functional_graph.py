"""MAGI-D D3: Identifiable functional graph operators for optogenetic drive and 1-hop propagation.

Strict boundary rules:
  * Connectome loading reads ONLY anatomical topology (`wicks_src/dst`, `gap_src/dst`,
    `neuron_names`) and NEVER reads inferred SVI weights/Jacobians (`J_rest_mean`,
    `predicted_kernel_auc_mean`, `E_rev_mean`, `g_max_mean`).
  * Chemical synaptic polarities are NEVER hardcoded; all functional edges are
    estimated from observed calcium responses with closed-form ridge regression.
  * Recording channels with blank, unmatched, or duplicate neuron labels receive
    zero anatomical edges (`A_intact[i, :] = A_intact[:, i] = False`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from .dynamical_decoder import _filter_features_first_order

DEFAULT_CONNECTOME_PACK_PATH = (
    Path(__file__).resolve().parents[2]
    / "glowing-journey"
    / "report"
    / "data"
    / "phase11"
    / "functional_connectome_pack.npz"
)


@dataclass
class AnatomicalConnectome:
    """Pure anatomical adjacency matrices for the 300-neuron C. elegans atlas."""

    neuron_names: Tuple[str, ...]
    name_to_idx: Dict[str, int]
    A_chem: np.ndarray  # (N, N) bool, A_chem[dst, src] = True
    A_gap: np.ndarray   # (N, N) bool, symmetric
    A_union: np.ndarray # (N, N) bool, A_chem | A_gap


def load_anatomical_connectome(
    pack_path: Path = DEFAULT_CONNECTOME_PACK_PATH,
) -> AnatomicalConnectome:
    """Load ONLY anatomical graph topology and neuron names (zero SVI weights)."""
    data = np.load(Path(pack_path), allow_pickle=False)
    names = tuple(str(n).strip().upper() for n in data["neuron_names"])
    N = len(names)
    name_to_idx = {n: i for i, n in enumerate(names)}
    A_chem = np.zeros((N, N), dtype=bool)
    A_gap = np.zeros((N, N), dtype=bool)
    w_src = np.asarray(data["wicks_src"], dtype=np.int64)
    w_dst = np.asarray(data["wicks_dst"], dtype=np.int64)
    g_src = np.asarray(data["gap_src"], dtype=np.int64)
    g_dst = np.asarray(data["gap_dst"], dtype=np.int64)
    A_chem[w_dst, w_src] = True
    A_gap[g_dst, g_src] = True
    A_gap[g_src, g_dst] = True
    np.fill_diagonal(A_chem, False)
    np.fill_diagonal(A_gap, False)
    A_union = A_chem | A_gap
    np.fill_diagonal(A_union, False)
    return AnatomicalConnectome(
        neuron_names=names,
        name_to_idx=name_to_idx,
        A_chem=A_chem,
        A_gap=A_gap,
        A_union=A_union,
    )


def map_recording_connectome(
    raw_labels: Sequence[str],
    kept_mask: np.ndarray,
    connectome: AnatomicalConnectome,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map uniquely-labeled kept channels onto the anatomical connectome.

    Blank, unmatched, or duplicate labels within the kept channels receive zero
    anatomical edges in ``A_gap_rec``, ``A_chem_rec``, and ``A_intact_rec``.
    Returns ``(A_gap_rec, A_chem_rec, A_intact_rec, uniq_mapped_mask)``.
    """
    kept_idx = np.flatnonzero(np.asarray(kept_mask, dtype=bool))
    C = int(kept_idx.size)
    kept_labels = [
        str(raw_labels[r]).strip().upper() if int(r) < len(raw_labels) else ""
        for r in kept_idx
    ]
    counts = Counter(lbl for lbl in kept_labels if lbl)
    uniq_mask = np.zeros(C, dtype=bool)
    canon_ids: list[int] = []
    uniq_pos: list[int] = []
    for k, lbl in enumerate(kept_labels):
        if lbl and counts[lbl] == 1 and lbl in connectome.name_to_idx:
            uniq_mask[k] = True
            uniq_pos.append(k)
            canon_ids.append(connectome.name_to_idx[lbl])

    A_gap_rec = np.zeros((C, C), dtype=bool)
    A_chem_rec = np.zeros((C, C), dtype=bool)
    if uniq_pos:
        pos_arr = np.asarray(uniq_pos, dtype=np.int64)
        cid_arr = np.asarray(canon_ids, dtype=np.int64)
        A_gap_rec[np.ix_(pos_arr, pos_arr)] = connectome.A_gap[np.ix_(cid_arr, cid_arr)]
        A_chem_rec[np.ix_(pos_arr, pos_arr)] = connectome.A_chem[np.ix_(cid_arr, cid_arr)]
    np.fill_diagonal(A_gap_rec, False)
    np.fill_diagonal(A_chem_rec, False)
    A_intact = A_gap_rec | A_chem_rec
    np.fill_diagonal(A_intact, False)
    return A_gap_rec, A_chem_rec, A_intact, uniq_mask


def _degree_matched_rewire(
    A: np.ndarray,
    rng: np.random.Generator,
    swaps_per_edge: int = 12,
) -> np.ndarray:
    """Maslov-Sneppen directed edge swap preserving exact in- and out-degrees."""
    A = np.asarray(A, dtype=bool).copy()
    np.fill_diagonal(A, False)
    rows, cols = np.nonzero(A)
    E = int(rows.size)
    if E < 2:
        return A
    edges = list(zip(rows.tolist(), cols.tolist()))
    edge_set = set(edges)
    out = np.zeros_like(A, dtype=bool)
    for _ in range(int(swaps_per_edge) * E):
        i = int(rng.integers(0, E))
        j = int(rng.integers(0, E))
        if i == j:
            continue
        u, v = edges[i]  # edge u <- v (dst=u, src=v)
        x, y = edges[j]  # edge x <- y (dst=x, src=y)
        if u == x or v == y or u == y or x == v:
            continue
        if (u, y) in edge_set or (x, v) in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add((u, y))
        edge_set.add((x, v))
        edges[i] = (u, y)
        edges[j] = (x, v)
    for dst, src in edge_set:
        out[dst, src] = True
    return out


def build_graph_controls(
    A_intact: np.ndarray,
    valid_node_mask: Optional[np.ndarray] = None,
    seed: int = 20261206,
) -> Dict[str, np.ndarray]:
    """Construct ZeroGraph, Intact, Disjoint, and DegreeMatched controls."""
    A = np.asarray(A_intact, dtype=bool).copy()
    np.fill_diagonal(A, False)
    C = A.shape[0]
    if valid_node_mask is None:
        valid = np.ones(C, dtype=bool)
    else:
        valid = np.asarray(valid_node_mask, dtype=bool)
    rng = np.random.default_rng(seed)

    # Disjoint: equal edge count E sampled strictly from off-diagonal non-edges among valid nodes.
    E = int(np.count_nonzero(A))
    disjoint = np.zeros((C, C), dtype=bool)
    if E > 0:
        valid_pair = np.outer(valid, valid)
        np.fill_diagonal(valid_pair, False)
        cand_dst, cand_src = np.nonzero(valid_pair & (~A))
        if cand_dst.size > 0:
            take = min(E, int(cand_dst.size))
            pick = rng.choice(int(cand_dst.size), size=take, replace=False)
            disjoint[cand_dst[pick], cand_src[pick]] = True

    deg_matched = _degree_matched_rewire(A, rng=np.random.default_rng(seed + 1))
    return {
        "ZeroGraph": np.zeros((C, C), dtype=bool),
        "Intact": A,
        "Disjoint": disjoint,
        "DegreeMatched": deg_matched,
    }


def causal_lag_basis(
    u_seq: np.ndarray,
    dt: float,
    tau_bins_s: Sequence[float] = (0.5, 1.5, 3.5, 7.5),
    psi0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute causal exponential lag basis psi of shape (T, C, B)."""
    u = np.asarray(u_seq, dtype=np.float64)
    T, C = u.shape
    B = len(tau_bins_s)
    psi = np.empty((T, C, B), dtype=np.float64)
    if T == 0:
        return psi
    decays = np.asarray([np.exp(-float(dt) / max(float(tau), 1e-6)) for tau in tau_bins_s], dtype=np.float64)
    one_minus = 1.0 - decays
    if psi0 is None:
        psi[0] = u[0][:, None] * one_minus[None, :]
    else:
        psi[0] = np.asarray(psi0, dtype=np.float64) * decays[None, :] + u[0][:, None] * one_minus[None, :]
    for t in range(1, T):
        psi[t] = psi[t - 1] * decays[None, :] + u[t][:, None] * one_minus[None, :]
    return psi


def _reporter_filter_basis(
    psi: np.ndarray,
    decay: float,
    r0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Filter (T, N_src, B) stimulus basis through a single channel's GCaMP decay."""
    if decay <= 0.0:
        return psi
    T, N_src, B = psi.shape
    flat = psi.reshape(T, N_src * B)
    r0_flat = None if r0 is None else np.asarray(r0, dtype=np.float64).reshape(N_src * B)
    if r0_flat is None:
        # Start from zero before pre-pulse drive so silent pre-stimulus baseline stays 0.
        out = np.empty_like(flat)
        one_minus = 1.0 - decay
        out[0] = one_minus * flat[0]
        for t in range(1, T):
            out[t] = decay * out[t - 1] + one_minus * flat[t]
        return out.reshape(T, N_src, B)
    out = _filter_features_first_order(flat, decay, r0=r0_flat)
    return out.reshape(T, N_src, B)


def _solve_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    P = X.shape[1]
    if P == 0:
        return np.zeros(0, dtype=np.float64)
    XtX = X.T @ X + float(lam) * np.eye(P, dtype=np.float64)
    return np.linalg.solve(XtX, X.T @ y)


def _normalize_adj_by_out_deg(A: np.ndarray) -> np.ndarray:
    """Column-normalize adjacency matrix A[dst, src] by out-degree(src)."""
    Af = np.asarray(A, dtype=np.float64)
    out_deg = np.maximum(np.sum(Af, axis=0, keepdims=True), 1.0)
    return Af / out_deg


class FunctionalGraphDecoder:
    """Identifiable L2 mesoscale functional graph operator injected before L3 reporter r_t.

    Modes:
      * ``no_opto`` (D3-0): returns zero delta drive.
      * ``zero_graph`` (D3-A): shared zero-shot 0-hop kernel + per-channel ridge delta.
      * ``shared_graph`` (D3-B): D3-A + shared scalar kernels on normalized A_gap & A_chem.
      * ``signed_graph`` (D3-C1): D3-A + signed 1-hop edge weights on sparse mask A_mask.
      * ``state_dependent_graph`` (D3-C2): D3-C1 + bilinear z_t=(s_t,o_t) edge modulation.
      * ``data_driven_graph`` (D3-D): builds equal-edge data mask A_data on fit, then signed_graph.
    """

    VALID_MODES = (
        "no_opto",
        "zero_graph",
        "shared_graph",
        "signed_graph",
        "state_dependent_graph",
        "data_driven_graph",
    )

    def __init__(
        self,
        mode: str = "signed_graph",
        tau_bins_s: Sequence[float] = (0.5, 1.5, 3.5, 7.5),
        lam_self_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
        lam_edge_grid: Sequence[float] = (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0),
        lam_mod_grid: Sequence[float] = (10.0, 100.0, 1000.0, 10000.0, float("inf")),
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown FunctionalGraphDecoder mode {mode!r}")
        self.mode = str(mode)
        self.tau_bins_s = tuple(float(t) for t in tau_bins_s)
        self.lam_self_grid = tuple(float(v) for v in lam_self_grid)
        self.lam_edge_grid = tuple(float(v) for v in lam_edge_grid)
        self.lam_mod_grid = tuple(float(v) for v in lam_mod_grid)

        self.B = len(self.tau_bins_s)
        self.C_: int = 0
        self.theta_self_shared_: Optional[np.ndarray] = None  # (B,)
        self.W_self_delta_: Optional[np.ndarray] = None       # (C, B)
        self.theta_shared_graph_: Optional[np.ndarray] = None # (2*B,)
        self.A_gap_norm_: Optional[np.ndarray] = None         # (C, C)
        self.A_chem_norm_: Optional[np.ndarray] = None        # (C, C)
        self.A_mask_: Optional[np.ndarray] = None             # (C, C) bool
        self.nbrs_by_ch_: list[np.ndarray] = []
        self.W_edge_: list[np.ndarray] = []                   # per-ch (n_nbrs * B,)
        self.W_mod_: list[np.ndarray] = []                    # per-ch (n_nbrs * state_dim,)
        self.lam_edge_: float = float("inf")
        self.lam_mod_: float = float("inf")

    def _reporter_psi_per_ch(
        self,
        psi: np.ndarray,
        decay_vec: np.ndarray,
        channels: Sequence[int],
        r_psi0: Optional[np.ndarray] = None,
    ) -> dict[int, np.ndarray]:
        """Filter basis for requested channels, caching identical decay constants."""
        cache: dict[float, np.ndarray] = {}
        out: dict[int, np.ndarray] = {}
        for c in channels:
            d = round(float(decay_vec[c]), 8)
            if d not in cache:
                r0_c = None if r_psi0 is None else r_psi0[c]
                cache[d] = _reporter_filter_basis(psi, float(decay_vec[c]), r0=r0_c)
            out[int(c)] = cache[d]
        return out

    def _eval_zero_graph(
        self,
        psi: np.ndarray,
        decay_vec: np.ndarray,
    ) -> np.ndarray:
        """Compute (T, C) direct-channel delta prediction using theta_self_shared + delta."""
        assert self.theta_self_shared_ is not None and self.W_self_delta_ is not None
        T, C, B = psi.shape
        out = np.zeros((T, C), dtype=np.float64)
        # Only filter channels with nonzero stimulus in psi for speed, exact equivalence!
        active_ch = np.flatnonzero(np.any(psi != 0.0, axis=(0, 2)))
        for c in active_ch:
            r_c = _reporter_filter_basis(psi[:, c : c + 1, :], float(decay_vec[c]))[:, 0, :]
            w = self.theta_self_shared_ + self.W_self_delta_[c]
            out[:, c] = r_c @ w
        return out

    def _build_shared_graph_features(
        self,
        psi: np.ndarray,
        decay_vec: np.ndarray,
    ) -> np.ndarray:
        """Return (T, C, 2*B) reporter-filtered normalized gap & chem neighbor drives."""
        assert self.A_gap_norm_ is not None and self.A_chem_norm_ is not None
        T, C, B = psi.shape
        gap_drive = np.einsum("ij,tjb->tib", self.A_gap_norm_, psi)
        chem_drive = np.einsum("ij,tjb->tib", self.A_chem_norm_, psi)
        comb = np.concatenate([gap_drive, chem_drive], axis=2)  # (T, C, 2B)
        # Filter channel c with its own decay_vec[c], vectorizing over c!
        out = np.empty_like(comb)
        dec = decay_vec[:, None]  # (C, 1)
        one_minus = 1.0 - dec
        out[0] = one_minus * comb[0]
        for t in range(1, T):
            out[t] = dec * out[t - 1] + one_minus * comb[t]
        return out

    def _build_data_driven_mask(
        self,
        psi_fit: np.ndarray,
        res_fit: np.ndarray,
        decay_vec: np.ndarray,
        valid_node_mask: Optional[np.ndarray],
        target_edges: int,
    ) -> np.ndarray:
        C = self.C_
        if target_edges <= 0 or C <= 1:
            return np.zeros((C, C), dtype=bool)
        valid = np.ones(C, dtype=bool) if valid_node_mask is None else np.asarray(valid_node_mask, dtype=bool)
        stim_cols = np.flatnonzero(valid & np.any(psi_fit != 0.0, axis=(0, 2)))
        if stim_cols.size == 0:
            return np.zeros((C, C), dtype=bool)
        res_c = res_fit - np.mean(res_fit, axis=0, keepdims=True)
        res_std = np.sqrt(np.sum(res_c * res_c, axis=0)) + 1e-8
        scores = np.full((C, C), -1.0, dtype=np.float64)
        # Score each target i against stimulated source j using max lag-basis abs corr.
        psi_act = psi_fit[:, stim_cols, :]  # (T, K, B)
        unique_dec = {}
        for i in np.flatnonzero(valid):
            d = round(float(decay_vec[i]), 8)
            if d not in unique_dec:
                unique_dec[d] = _reporter_filter_basis(psi_act, float(decay_vec[i]))
            rp = unique_dec[d]  # (T, K, B)
            rp_c = rp - np.mean(rp, axis=0, keepdims=True)
            rp_norm = np.sqrt(np.sum(rp_c * rp_c, axis=0)) + 1e-8  # (K, B)
            corr = np.abs(np.einsum("t,tkb->kb", res_c[:, i], rp_c)) / (res_std[i] * rp_norm)
            max_c = np.max(corr, axis=1)  # (K,)
            scores[i, stim_cols] = max_c
            scores[i, i] = -1.0
        np.fill_diagonal(scores, -1.0)
        flat = scores.reshape(-1)
        pos_idx = np.flatnonzero(flat > 0.0)
        take = min(int(target_edges), int(pos_idx.size))
        mask = np.zeros(C * C, dtype=bool)
        if take > 0:
            top = pos_idx[np.argsort(flat[pos_idx])[::-1][:take]]
            mask[top] = True
        return mask.reshape(C, C)

    def fit(
        self,
        u_fit: np.ndarray,
        res_fit: np.ndarray,
        u_cal: np.ndarray,
        res_cal: np.ndarray,
        dt: float,
        decay_per_channel: Optional[np.ndarray] = None,
        A_mask: Optional[np.ndarray] = None,
        A_gap: Optional[np.ndarray] = None,
        A_chem: Optional[np.ndarray] = None,
        s_fit: Optional[np.ndarray] = None,
        o_fit: Optional[np.ndarray] = None,
        s_cal: Optional[np.ndarray] = None,
        o_cal: Optional[np.ndarray] = None,
        valid_node_mask: Optional[np.ndarray] = None,
        target_edge_budget: Optional[int] = None,
    ) -> "FunctionalGraphDecoder":
        T_fit, C = res_fit.shape
        self.C_ = int(C)
        decay_vec = (
            np.zeros(C, dtype=np.float64)
            if decay_per_channel is None
            else np.asarray(decay_per_channel, dtype=np.float64)
        )
        self.theta_self_shared_ = np.zeros(self.B, dtype=np.float64)
        self.W_self_delta_ = np.zeros((C, self.B), dtype=np.float64)
        self.theta_shared_graph_ = np.zeros(2 * self.B, dtype=np.float64)
        self.nbrs_by_ch_ = [np.empty(0, dtype=np.int64) for _ in range(C)]
        self.W_edge_ = [np.zeros(0, dtype=np.float64) for _ in range(C)]
        self.W_mod_ = [np.zeros(0, dtype=np.float64) for _ in range(C)]

        if self.mode == "no_opto":
            return self

        psi_fit = causal_lag_basis(u_fit, dt=dt, tau_bins_s=self.tau_bins_s)
        psi_cal = causal_lag_basis(u_cal, dt=dt, tau_bins_s=self.tau_bins_s, psi0=psi_fit[-1] if T_fit > 0 else None)

        # 1) Shared 0-hop self kernel (enables zero-shot generalization to unseen targets) + per-ch ridge delta.
        stim_fit_ch = np.flatnonzero(np.any(u_fit != 0.0, axis=0))
        if stim_fit_ch.size > 0:
            Xs = []
            ys = []
            for c in stim_fit_ch:
                r_c = _reporter_filter_basis(psi_fit[:, c : c + 1, :], float(decay_vec[c]))[:, 0, :]
                Xs.append(r_c)
                ys.append(res_fit[:, c])
            X_pool = np.concatenate(Xs, axis=0)
            y_pool = np.concatenate(ys, axis=0)
            self.theta_self_shared_ = _solve_ridge(X_pool, y_pool, lam=1.0)

            # Per-channel shrinkage around theta_self_shared selected on cal stimulated channels.
            stim_cal_ch = np.flatnonzero(np.any(u_cal != 0.0, axis=0))
            best_self_mse = float("inf")
            best_deltas = np.zeros((C, self.B), dtype=np.float64)
            r_fit_cache = {c: _reporter_filter_basis(psi_fit[:, c : c + 1, :], float(decay_vec[c]))[:, 0, :] for c in stim_fit_ch}
            r_cal_cache = {c: _reporter_filter_basis(psi_cal[:, c : c + 1, :], float(decay_vec[c]))[:, 0, :] for c in stim_cal_ch}
            for lam in list(self.lam_self_grid) + [float("inf")]:
                deltas = np.zeros((C, self.B), dtype=np.float64)
                if np.isfinite(lam):
                    for c in stim_fit_ch:
                        rc = r_fit_cache[c]
                        target_delta = res_fit[:, c] - rc @ self.theta_self_shared_
                        deltas[c] = _solve_ridge(rc, target_delta, lam=lam)
                if stim_cal_ch.size > 0:
                    errs = []
                    for c in stim_cal_ch:
                        pred_c = r_cal_cache[c] @ (self.theta_self_shared_ + deltas[c])
                        errs.append(float(np.mean((res_cal[:, c] - pred_c) ** 2)))
                    mse = float(np.mean(errs))
                else:
                    mse = 0.0
                if mse < best_self_mse:
                    best_self_mse = mse
                    best_deltas = deltas
            self.W_self_delta_ = best_deltas

        if self.mode == "zero_graph":
            return self

        pred_self_fit = self._eval_zero_graph(psi_fit, decay_vec)
        pred_self_cal = self._eval_zero_graph(psi_cal, decay_vec)
        rem_fit = res_fit - pred_self_fit
        rem_cal = res_cal - pred_self_cal

        # 2) Shared normalized gap + chem graph mode (D3-B).
        if self.mode == "shared_graph":
            gap_m = np.zeros((C, C), dtype=bool) if A_gap is None else np.asarray(A_gap, dtype=bool).copy()
            chem_m = np.zeros((C, C), dtype=bool) if A_chem is None else np.asarray(A_chem, dtype=bool).copy()
            if A_gap is None and A_chem is None and A_mask is not None:
                chem_m = np.asarray(A_mask, dtype=bool).copy()
            np.fill_diagonal(gap_m, False)
            np.fill_diagonal(chem_m, False)
            self.A_gap_norm_ = _normalize_adj_by_out_deg(gap_m)
            self.A_chem_norm_ = _normalize_adj_by_out_deg(chem_m)
            F_fit = self._build_shared_graph_features(psi_fit, decay_vec).reshape(-1, 2 * self.B)
            F_cal = self._build_shared_graph_features(psi_cal, decay_vec)
            y_flat = rem_fit.reshape(-1)
            best_mse = float("inf")
            best_w = np.zeros(2 * self.B, dtype=np.float64)
            for lam in list(self.lam_edge_grid) + [float("inf")]:
                w = np.zeros(2 * self.B, dtype=np.float64) if not np.isfinite(lam) else _solve_ridge(F_fit, y_flat, lam=lam)
                pred_c = np.einsum("tck,k->tc", F_cal, w)
                mse = float(np.mean((rem_cal - pred_c) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_w = w
            self.theta_shared_graph_ = best_w
            return self

        # 3) Signed 1-hop edge graph (D3-C1 / D3-C2 / D3-D).
        if self.mode == "data_driven_graph":
            budget = int(target_edge_budget) if target_edge_budget is not None else (int(np.count_nonzero(A_mask)) if A_mask is not None else C * 4)
            mask = self._build_data_driven_mask(psi_fit, rem_fit, decay_vec, valid_node_mask, budget)
        else:
            mask = np.zeros((C, C), dtype=bool) if A_mask is None else np.asarray(A_mask, dtype=bool).copy()
            np.fill_diagonal(mask, False)
        self.A_mask_ = mask
        self.nbrs_by_ch_ = [np.flatnonzero(mask[i]) for i in range(C)]

        # Precompute channel-filtered neighbor features only for channels with >= 1 incoming edge.
        edge_channels = [i for i in range(C) if self.nbrs_by_ch_[i].size > 0]
        if not edge_channels:
            return self

        r_fit_by_ch = self._reporter_psi_per_ch(psi_fit, decay_vec, edge_channels)
        r_cal_by_ch = self._reporter_psi_per_ch(psi_cal, decay_vec, edge_channels)

        # Solve 1-hop signed ridge across global lam_edge_grid selected on cal.
        X_fit_e = {i: r_fit_by_ch[i][:, self.nbrs_by_ch_[i], :].reshape(T_fit, -1) for i in edge_channels}
        X_cal_e = {i: r_cal_by_ch[i][:, self.nbrs_by_ch_[i], :].reshape(u_cal.shape[0], -1) for i in edge_channels}

        best_e_mse = float("inf")
        best_lam_e = float("inf")
        best_W_e = [np.zeros(self.nbrs_by_ch_[i].size * self.B, dtype=np.float64) for i in range(C)]
        for lam in list(self.lam_edge_grid) + [float("inf")]:
            cand_W = [np.zeros(self.nbrs_by_ch_[i].size * self.B, dtype=np.float64) for i in range(C)]
            errs = []
            for i in edge_channels:
                if np.isfinite(lam):
                    cand_W[i] = _solve_ridge(X_fit_e[i], rem_fit[:, i], lam=lam)
                pred_i = X_cal_e[i] @ cand_W[i]
                errs.append(float(np.mean((rem_cal[:, i] - pred_i) ** 2)))
            mse = float(np.mean(errs))
            if mse < best_e_mse:
                best_e_mse = mse
                best_lam_e = float(lam)
                best_W_e = cand_W
        self.lam_edge_ = best_lam_e
        self.W_edge_ = best_W_e

        # 4) Optional bilinear macro-state modulation (D3-C2).
        if self.mode == "state_dependent_graph" and s_fit is not None and o_fit is not None and s_cal is not None and o_cal is not None:
            z_fit = np.concatenate([s_fit, o_fit], axis=1)  # (T_fit, 2d)
            z_cal = np.concatenate([s_cal, o_cal], axis=1)  # (T_cal, 2d)
            # Standardize z using fit stats only.
            z_mu = np.mean(z_fit, axis=0, keepdims=True)
            z_sd = np.maximum(np.std(z_fit, axis=0, keepdims=True), 1e-6)
            zf = (z_fit - z_mu) / z_sd
            zc = (z_cal - z_mu) / z_sd
            self._z_mu_ = z_mu[0]
            self._z_sd_ = z_sd[0]

            # Modulate pooled lag activity (sum across first 2 fast/medium bins, index 0:2) by z_t.
            X_fit_m = {}
            X_cal_m = {}
            rem2_fit = rem_fit.copy()
            rem2_cal = rem_cal.copy()
            for i in edge_channels:
                rem2_fit[:, i] -= X_fit_e[i] @ self.W_edge_[i]
                rem2_cal[:, i] -= X_cal_e[i] @ self.W_edge_[i]
                # (T, n_nbrs) pooled neighbor basis
                p_f = np.sum(r_fit_by_ch[i][:, self.nbrs_by_ch_[i], : min(2, self.B)], axis=2)
                p_c = np.sum(r_cal_by_ch[i][:, self.nbrs_by_ch_[i], : min(2, self.B)], axis=2)
                X_fit_m[i] = (p_f[:, :, None] * zf[:, None, :]).reshape(T_fit, -1)
                X_cal_m[i] = (p_c[:, :, None] * zc[:, None, :]).reshape(u_cal.shape[0], -1)

            best_m_mse = float("inf")
            best_lam_m = float("inf")
            state_dim = zf.shape[1]
            best_W_m = [np.zeros(self.nbrs_by_ch_[i].size * state_dim, dtype=np.float64) for i in range(C)]
            for lam in self.lam_mod_grid:
                cand_M = [np.zeros(self.nbrs_by_ch_[i].size * state_dim, dtype=np.float64) for i in range(C)]
                errs = []
                for i in edge_channels:
                    if np.isfinite(lam):
                        cand_M[i] = _solve_ridge(X_fit_m[i], rem2_fit[:, i], lam=lam)
                    pred_i = X_cal_m[i] @ cand_M[i]
                    errs.append(float(np.mean((rem2_cal[:, i] - pred_i) ** 2)))
                mse = float(np.mean(errs))
                if mse < best_m_mse:
                    best_m_mse = mse
                    best_lam_m = float(lam)
                    best_W_m = cand_M
            self.lam_mod_ = best_lam_m
            self.W_mod_ = best_W_m

        return self

    def predict_delta(
        self,
        u_seq: np.ndarray,
        dt: float,
        decay_per_channel: Optional[np.ndarray] = None,
        s_seq: Optional[np.ndarray] = None,
        o_seq: Optional[np.ndarray] = None,
        psi0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict strictly causal delta channel response (T, C) from external drive u_seq."""
        T, C = u_seq.shape
        out = np.zeros((T, C), dtype=np.float64)
        if self.mode == "no_opto" or T == 0:
            return out

        decay_vec = (
            np.zeros(C, dtype=np.float64)
            if decay_per_channel is None
            else np.asarray(decay_per_channel, dtype=np.float64)
        )
        psi = causal_lag_basis(u_seq, dt=dt, tau_bins_s=self.tau_bins_s, psi0=psi0)
        out += self._eval_zero_graph(psi, decay_vec)
        if self.mode == "zero_graph":
            return out

        if self.mode == "shared_graph":
            assert self.theta_shared_graph_ is not None
            F = self._build_shared_graph_features(psi, decay_vec)
            out += np.einsum("tck,k->tc", F, self.theta_shared_graph_)
            return out

        edge_channels = [i for i in range(C) if self.nbrs_by_ch_[i].size > 0 and (np.any(self.W_edge_[i] != 0.0) or np.any(self.W_mod_[i] != 0.0))]
        if not edge_channels:
            return out

        r_by_ch = self._reporter_psi_per_ch(psi, decay_vec, edge_channels)
        for i in edge_channels:
            X_e = r_by_ch[i][:, self.nbrs_by_ch_[i], :].reshape(T, -1)
            if np.any(self.W_edge_[i] != 0.0):
                out[:, i] += X_e @ self.W_edge_[i]
            if self.mode == "state_dependent_graph" and np.any(self.W_mod_[i] != 0.0) and s_seq is not None and o_seq is not None:
                z = (np.concatenate([s_seq, o_seq], axis=1) - self._z_mu_[None, :]) / self._z_sd_[None, :]
                p_f = np.sum(r_by_ch[i][:, self.nbrs_by_ch_[i], : min(2, self.B)], axis=2)
                X_m = (p_f[:, :, None] * z[:, None, :]).reshape(T, -1)
                out[:, i] += X_m @ self.W_mod_[i]
        return out
