"""MAGI-D D4: Functional-only Bayesian distillation & trajectory-frozen ensemble.

Strict contracts:
  * Functional-only distillation: learns strictly from teacher stimulus-response
    calcium trajectories (u, delta_y) and anatomical topology (A_union), NEVER
    reading microscopic SVI parameters/Jacobians (E_rev, g_max, J_rest, J_high,
    predicted_kernel_auc).
  * Trajectory-frozen sampling: each ensemble member m keeps its weight vector
    fixed over the full horizon 0..T (unless per_step_resample_rng is passed
    explicitly to construct the anti-pattern control).
  * Strictly positive self-scale g_scale > 0 shared across Intact / Disjoint /
    Shuffled / SignFlip so polarity controls cannot self-invert.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .functional_graph import (
    FunctionalGraphDecoder,
    _normalize_adj_by_out_deg,
    _reporter_filter_basis,
    _solve_ridge,
    causal_lag_basis,
)


@dataclass
class DistilledFunctionalEnsemble:
    """Distilled 300-neuron functional graph posterior ensemble (M members + median)."""

    neuron_names: Tuple[str, ...]
    tau_bins_s: Tuple[float, ...]
    dt_distill: float
    tau_ca_canon: float
    edge_dst: np.ndarray              # (E,) int64
    edge_src: np.ndarray              # (E,) int64
    W_self_members: np.ndarray        # (M, N, B) float64
    W_edge_members: np.ndarray        # (M, E, B) float64
    W_self_median: np.ndarray         # (N, B) float64
    W_edge_median: np.ndarray         # (E, B) float64
    disjoint_dst: np.ndarray          # (E,) int64
    disjoint_src: np.ndarray          # (E,) int64
    W_edge_disjoint_members: np.ndarray  # (M, E, B) float64
    G_coupling_members: np.ndarray       # (M, N, N) float64
    G_coupling_disjoint_members: np.ndarray  # (M, N, N) float64
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_members(self) -> int:
        return int(self.W_self_members.shape[0])

    @property
    def n_neurons(self) -> int:
        return len(self.neuron_names)

    @property
    def name_to_idx(self) -> Dict[str, int]:
        return {name: idx for idx, name in enumerate(self.neuron_names)}

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            Path(path),
            neuron_names=np.asarray(self.neuron_names, dtype="U16"),
            tau_bins_s=np.asarray(self.tau_bins_s, dtype=np.float64),
            dt_distill=np.asarray([self.dt_distill], dtype=np.float64),
            tau_ca_canon=np.asarray([self.tau_ca_canon], dtype=np.float64),
            edge_dst=np.asarray(self.edge_dst, dtype=np.int64),
            edge_src=np.asarray(self.edge_src, dtype=np.int64),
            W_self_members=np.asarray(self.W_self_members, dtype=np.float64),
            W_edge_members=np.asarray(self.W_edge_members, dtype=np.float64),
            W_self_median=np.asarray(self.W_self_median, dtype=np.float64),
            W_edge_median=np.asarray(self.W_edge_median, dtype=np.float64),
            disjoint_dst=np.asarray(self.disjoint_dst, dtype=np.int64),
            disjoint_src=np.asarray(self.disjoint_src, dtype=np.int64),
            W_edge_disjoint_members=np.asarray(self.W_edge_disjoint_members, dtype=np.float64),
            G_coupling_members=np.asarray(self.G_coupling_members, dtype=np.float64),
            G_coupling_disjoint_members=np.asarray(self.G_coupling_disjoint_members, dtype=np.float64),
            metadata_json=np.asarray([json.dumps(self.metadata)]),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "DistilledFunctionalEnsemble":
        data = np.load(Path(path), allow_pickle=False)
        return cls(
            neuron_names=tuple(str(x).strip().upper() for x in data["neuron_names"]),
            tau_bins_s=tuple(float(x) for x in data["tau_bins_s"]),
            dt_distill=float(data["dt_distill"][0]),
            tau_ca_canon=float(data["tau_ca_canon"][0]),
            edge_dst=np.asarray(data["edge_dst"], dtype=np.int64),
            edge_src=np.asarray(data["edge_src"], dtype=np.int64),
            W_self_members=np.asarray(data["W_self_members"], dtype=np.float64),
            W_edge_members=np.asarray(data["W_edge_members"], dtype=np.float64),
            W_self_median=np.asarray(data["W_self_median"], dtype=np.float64),
            W_edge_median=np.asarray(data["W_edge_median"], dtype=np.float64),
            disjoint_dst=np.asarray(data["disjoint_dst"], dtype=np.int64),
            disjoint_src=np.asarray(data["disjoint_src"], dtype=np.int64),
            W_edge_disjoint_members=np.asarray(data["W_edge_disjoint_members"], dtype=np.float64),
            G_coupling_members=np.asarray(data["G_coupling_members"], dtype=np.float64),
            G_coupling_disjoint_members=np.asarray(data["G_coupling_disjoint_members"], dtype=np.float64),
            metadata=json.loads(str(data["metadata_json"][0])),
        )


def distill_member_from_impulse_responses(
    delta_y_all: np.ndarray,
    u_pulse: np.ndarray,
    dt: float,
    A_union: np.ndarray,
    A_disjoint: np.ndarray,
    tau_bins_s: Sequence[float] = (0.5, 1.5, 3.5, 7.5),
    tau_ca_canon: float = 1.0,
    lam_distill: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distill one teacher posterior member strictly from (N, T_win, N) calcium impulse responses.

    ``delta_y_all[j, t, i]`` is baseline-subtracted calcium response of neuron ``i``
    at step ``t`` to stimulating neuron ``j`` with scalar pulse ``u_pulse[t]``.
    Returns ``(W_self, W_edge, W_edge_disjoint, G_coup, G_coup_disjoint)``.
    """
    dy = np.asarray(delta_y_all, dtype=np.float64)
    u = np.asarray(u_pulse, dtype=np.float64)
    N, T_win, N2 = dy.shape
    if N != N2 or u.shape[0] != T_win:
        raise ValueError(f"Shape mismatch: delta_y_all={dy.shape}, u_pulse={u.shape}")

    psi_1 = causal_lag_basis(u[:, None], dt=float(dt), tau_bins_s=tau_bins_s)
    decay_canon = float(np.exp(-float(dt) / max(float(tau_ca_canon), 1e-6)))
    R = _reporter_filter_basis(psi_1, decay_canon)[:, 0, :]  # (T_win, B)
    B = R.shape[1]
    P_proj = np.linalg.solve(R.T @ R + float(lam_distill) * np.eye(B, dtype=np.float64), R.T)  # (B, T_win)

    idx_n = np.arange(N)
    diag_dy = dy[idx_n, :, idx_n]  # (N, T_win)
    W_self = diag_dy @ P_proj.T    # (N, B)

    def _extract_edges(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = np.asarray(mask, dtype=bool).copy()
        np.fill_diagonal(m, False)
        e_dst, e_src = np.nonzero(m)
        if e_dst.size == 0:
            return e_dst, e_src, np.zeros((0, B), dtype=np.float64)
        edge_dy = dy[e_src, :, e_dst]  # (E, T_win)
        W_e = edge_dy @ P_proj.T       # (E, B)
        return e_dst, e_src, W_e

    e_dst, e_src, W_edge = _extract_edges(A_union)
    d_dst, d_src, W_edge_disjoint = _extract_edges(A_disjoint)

    t_lo = min(2, max(T_win - 1, 0))
    t_hi = min(14, T_win)
    if t_hi <= t_lo:
        t_lo, t_hi = 0, T_win

    def _build_coupling(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
        G = np.zeros((N, N), dtype=np.float64)
        if dst.size > 0:
            G[dst, src] = np.mean(dy[src, t_lo:t_hi, dst], axis=1)
        np.fill_diagonal(G, 0.0)
        fnorm = float(np.linalg.norm(G))
        if fnorm > 1e-12:
            G /= fnorm
        return G

    G_coup = _build_coupling(e_dst, e_src)
    G_coup_disjoint = _build_coupling(d_dst, d_src)
    return W_self, W_edge, W_edge_disjoint, G_coup, G_coup_disjoint


@dataclass
class RecordingDistilledPrior:
    """Distilled 300-neuron ensemble projected onto one recording's channels."""

    control_mode: str
    C: int
    uniq_mask: np.ndarray                 # (C,) bool
    A_mask: np.ndarray                    # (C, C) bool
    W_self_members: np.ndarray            # (C, B, M) float64
    W_self_median: np.ndarray             # (C, B) float64
    W_edge_members_by_ch: list[np.ndarray]  # per-ch (n_nbrs * B, M) float64
    W_edge_median_by_ch: list[np.ndarray]   # per-ch (n_nbrs * B,) float64
    G_coupling_members: np.ndarray        # (M, C, C) float64
    G_coupling_mean: np.ndarray           # (C, C) float64
    n_prior_edges: int


def map_recording_distilled_prior(
    raw_labels: Sequence[str],
    kept_mask: np.ndarray,
    ensemble: DistilledFunctionalEnsemble,
    control_mode: str = "Intact",
    seed: int = 20261206,
) -> RecordingDistilledPrior:
    """Map canonical 300-neuron distilled ensemble onto uniquely-labeled recording channels.

    ``control_mode`` in ``("Intact", "Disjoint", "Shuffled", "SignFlip")``:
      * ``Intact``: exact anatomical directed edges and SVI-distilled functional weights.
      * ``Disjoint``: teacher-distilled weights over non-edges ``disjoint_dst/src`` mapped onto
        matching channels (or equal-edge recording disjoint topology if canonical pairs are sparse).
      * ``Shuffled``: randomly permutes canonical neuron identity assignment across matched channels
        before indexing ``W_edge_members`` and ``G_coupling_members``.
      * ``SignFlip``: keeps exact ``Intact`` topology & magnitudes while negating 1-hop weights
        (keeps 0-hop ``W_self_members`` positive!).
    """
    valid_modes = ("Intact", "Disjoint", "Shuffled", "SignFlip")
    if control_mode not in valid_modes:
        raise ValueError(f"Unknown control_mode {control_mode!r}; expected {valid_modes}")

    kept_idx = np.flatnonzero(np.asarray(kept_mask, dtype=bool))
    C = int(kept_idx.size)
    M = ensemble.n_members
    B = len(ensemble.tau_bins_s)
    name_to_idx = ensemble.name_to_idx

    kept_labels = [
        str(raw_labels[r]).strip().upper() if int(r) < len(raw_labels) else ""
        for r in kept_idx
    ]
    counts = Counter(lbl for lbl in kept_labels if lbl)
    uniq_mask = np.zeros(C, dtype=bool)
    uniq_pos: list[int] = []
    canon_ids: list[int] = []
    for k, lbl in enumerate(kept_labels):
        if lbl and counts[lbl] == 1 and lbl in name_to_idx:
            uniq_mask[k] = True
            uniq_pos.append(k)
            canon_ids.append(name_to_idx[lbl])

    pos_arr = np.asarray(uniq_pos, dtype=np.int64)
    cid_arr = np.asarray(canon_ids, dtype=np.int64)
    if control_mode == "Shuffled" and cid_arr.size > 1:
        rng = np.random.default_rng(int(seed))
        cid_arr = cid_arr[rng.permutation(cid_arr.size)]

    N = ensemble.n_neurons
    W_self_ch = np.zeros((C, B, M), dtype=np.float64)
    W_self_med_ch = np.zeros((C, B), dtype=np.float64)
    if pos_arr.size > 0:
        W_self_ch[pos_arr] = np.transpose(ensemble.W_self_members[:, cid_arr, :], (1, 2, 0))
        W_self_med_ch[pos_arr] = ensemble.W_self_median[cid_arr]

    canon_to_rec: Dict[int, int] = {int(cid): int(pos) for pos, cid in zip(pos_arr.tolist(), cid_arr.tolist())}

    A_mask = np.zeros((C, C), dtype=bool)
    edge_dict: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    G_rec = np.zeros((M, C, C), dtype=np.float64)

    use_disjoint = control_mode == "Disjoint"
    sign = -1.0 if control_mode == "SignFlip" else 1.0

    src_arr = ensemble.disjoint_src if use_disjoint else ensemble.edge_src
    dst_arr = ensemble.disjoint_dst if use_disjoint else ensemble.edge_dst
    W_e_arr = ensemble.W_edge_disjoint_members if use_disjoint else ensemble.W_edge_members
    W_e_med_arr = np.median(W_e_arr, axis=0) if use_disjoint else ensemble.W_edge_median

    for e_idx in range(dst_arr.size):
        d_c = int(dst_arr[e_idx])
        s_c = int(src_arr[e_idx])
        if d_c in canon_to_rec and s_c in canon_to_rec:
            di = canon_to_rec[d_c]
            si = canon_to_rec[s_c]
            if di == si:
                continue
            A_mask[di, si] = True
            # (B, M) and (B,)
            edge_dict[(di, si)] = (sign * W_e_arr[:, e_idx, :].T, sign * W_e_med_arr[e_idx])

    if pos_arr.size > 0:
        G_src = ensemble.G_coupling_disjoint_members if use_disjoint else ensemble.G_coupling_members
        G_sub = sign * G_src[:, cid_arr, :][:, :, cid_arr]
        G_rec[:, pos_arr[:, None], pos_arr[None, :]] = G_sub
        for m in range(M):
            np.fill_diagonal(G_rec[m], 0.0)

    # Fallback if Disjoint mapped edges are much sparser than Intact on a small subset of nodes:
    # sample remaining disjoint edges on uniq_mask and assign distilled edge weights from A_disjoint.
    if use_disjoint:
        intact_count = 0
        # Count intact edges over unpermuted canon_ids
        intact_A = np.zeros((C, C), dtype=bool)
        c2r_orig = {int(cid): int(pos) for pos, cid in zip(uniq_pos, canon_ids)}
        for d_c, s_c in zip(ensemble.edge_dst.tolist(), ensemble.edge_src.tolist()):
            if d_c in c2r_orig and s_c in c2r_orig and d_c != s_c:
                intact_A[c2r_orig[d_c], c2r_orig[s_c]] = True
        intact_count = int(np.count_nonzero(intact_A))
        cur_count = int(np.count_nonzero(A_mask))
        if cur_count < intact_count and W_e_arr.shape[0] > 0:
            rng_fb = np.random.default_rng(int(seed) + 77)
            valid_pair = np.outer(uniq_mask, uniq_mask)
            np.fill_diagonal(valid_pair, False)
            cand_d, cand_s = np.nonzero(valid_pair & (~A_mask) & (~intact_A))
            need = min(intact_count - cur_count, int(cand_d.size))
            if need > 0 and W_e_arr.shape[1] > 0:
                pick_p = rng_fb.choice(int(cand_d.size), size=need, replace=False)
                pick_w = rng_fb.integers(0, W_e_arr.shape[1], size=need)
                for p_i, w_i in zip(pick_p.tolist(), pick_w.tolist()):
                    di, si = int(cand_d[p_i]), int(cand_s[p_i])
                    A_mask[di, si] = True
                    edge_dict[(di, si)] = (W_e_arr[:, w_i, :].T, W_e_med_arr[w_i])

    np.fill_diagonal(A_mask, False)
    W_edge_members_by_ch: list[np.ndarray] = []
    W_edge_median_by_ch: list[np.ndarray] = []
    for i in range(C):
        nbrs = np.flatnonzero(A_mask[i])
        if nbrs.size == 0:
            W_edge_members_by_ch.append(np.zeros((0, M), dtype=np.float64))
            W_edge_median_by_ch.append(np.zeros(0, dtype=np.float64))
        else:
            blocks_m = [edge_dict[(i, int(j))][0] for j in nbrs]
            blocks_med = [edge_dict[(i, int(j))][1] for j in nbrs]
            W_edge_members_by_ch.append(np.concatenate(blocks_m, axis=0))
            W_edge_median_by_ch.append(np.concatenate(blocks_med, axis=0))

    return RecordingDistilledPrior(
        control_mode=control_mode,
        C=C,
        uniq_mask=uniq_mask,
        A_mask=A_mask,
        W_self_members=W_self_ch,
        W_self_median=W_self_med_ch,
        W_edge_members_by_ch=W_edge_members_by_ch,
        W_edge_median_by_ch=W_edge_median_by_ch,
        G_coupling_members=G_rec,
        G_coupling_mean=np.mean(G_rec, axis=0),
        n_prior_edges=int(np.count_nonzero(A_mask)),
    )


def estimate_positive_self_scale(
    W_self_real: np.ndarray,
    W_self_prior_mean: np.ndarray,
    active_mask: np.ndarray,
    clip: Tuple[float, float] = (0.05, 20.0),
) -> float:
    """Estimate a strictly positive recording-level amplitude conversion scalar g_scale > 0.

    Computed ONLY from 0-hop direct optogenetic kernel norms on uniquely mapped fit
    channels. Identical across Intact / Disjoint / Shuffled / SignFlip controls so
    SignFlip genuinely tests synaptic polarity without self-inverting.
    """
    mask = np.asarray(active_mask, dtype=bool)
    if not np.any(mask):
        return 1.0
    real_norm = float(np.linalg.norm(W_self_real[mask]))
    prior_norm = float(np.linalg.norm(W_self_prior_mean[mask]))
    if prior_norm <= 1e-8 or real_norm <= 1e-8:
        return 1.0
    g = real_norm / prior_norm
    return float(np.clip(g, float(clip[0]), float(clip[1])))


class BayesianFunctionalGraphDecoder:
    """D4 Bayesian MAP functional graph decoder with trajectory-frozen SVI posterior prior."""

    def __init__(
        self,
        tau_bins_s: Sequence[float] = (0.5, 1.5, 3.5, 7.5),
        self_prior_mode: str = "d3_ridge",
        lam_ridge_grid: Sequence[float] = (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0),
        lam_svi_grid: Sequence[float] = (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf")),
        include_shared_base: bool = False,
        var_floor: float = 1e-4,
    ):
        if self_prior_mode not in ("d3_ridge", "svi_ensemble"):
            raise ValueError(f"Unknown self_prior_mode {self_prior_mode!r}")
        self.tau_bins_s = tuple(float(t) for t in tau_bins_s)
        self.self_prior_mode = str(self_prior_mode)
        self.lam_ridge_grid = tuple(float(v) for v in lam_ridge_grid)
        self.lam_svi_grid = tuple(float(v) for v in lam_svi_grid)
        self.include_shared_base = bool(include_shared_base)
        self.var_floor = float(var_floor)
        self.B = len(self.tau_bins_s)

        self.C_: int = 0
        self.M_: int = 1
        self.g_scale_: float = 1.0
        self.lam_ridge_: float = float("inf")
        self.lam_svi_: float = 0.0
        self.self_decoder_: Optional[FunctionalGraphDecoder] = None
        self.shared_decoder_: Optional[FunctionalGraphDecoder] = None
        self.W_self_members_scaled_: Optional[np.ndarray] = None  # (C, B, M)
        self.nbrs_by_ch_: list[np.ndarray] = []
        self.W_members_: list[np.ndarray] = []  # per-ch (P_i, M)
        self.W_mean_: list[np.ndarray] = []     # per-ch (P_i,)

    def _reporter_psi_per_ch(
        self,
        psi: np.ndarray,
        decay_vec: np.ndarray,
        channels: Sequence[int],
    ) -> Dict[int, np.ndarray]:
        cache: Dict[float, np.ndarray] = {}
        out: Dict[int, np.ndarray] = {}
        for c in channels:
            d = round(float(decay_vec[c]), 8)
            if d not in cache:
                cache[d] = _reporter_filter_basis(psi, float(decay_vec[c]))
            out[int(c)] = cache[d]
        return out

    def fit(
        self,
        u_fit: np.ndarray,
        res_fit: np.ndarray,
        u_cal: np.ndarray,
        res_cal: np.ndarray,
        dt: float,
        prior: RecordingDistilledPrior,
        decay_per_channel: Optional[np.ndarray] = None,
        channel_scales: Optional[np.ndarray] = None,
        A_gap: Optional[np.ndarray] = None,
        A_chem: Optional[np.ndarray] = None,
        g_scale_override: Optional[float] = None,
    ) -> "BayesianFunctionalGraphDecoder":
        T_fit, C = res_fit.shape
        self.C_ = int(C)
        self.M_ = int(prior.W_self_members.shape[2]) if prior.W_self_members.ndim == 3 else 1
        decay_vec = (
            np.zeros(C, dtype=np.float64)
            if decay_per_channel is None
            else np.asarray(decay_per_channel, dtype=np.float64)
        )
        psi_fit = causal_lag_basis(u_fit, dt=dt, tau_bins_s=self.tau_bins_s)
        psi_cal = causal_lag_basis(
            u_cal, dt=dt, tau_bins_s=self.tau_bins_s, psi0=psi_fit[-1] if T_fit > 0 else None
        )

        # Scaling of prior weights from raw teacher DeltaY units into target standardized coordinates.
        if channel_scales is not None:
            ch_sc = np.maximum(np.asarray(channel_scales, dtype=np.float64), 1e-8)
            self.g_scale_ = 1.0
            self_scale_vec = 1.0 / ch_sc[:, None, None]
        else:
            # Estimate strictly positive scalar g_scale from 0-hop D3-A fit vs teacher prior mean.
            d3_zero = FunctionalGraphDecoder(mode="zero_graph", tau_bins_s=self.tau_bins_s).fit(
                u_fit, res_fit, u_cal, res_cal, dt=dt, decay_per_channel=decay_vec
            )
            if g_scale_override is not None:
                self.g_scale_ = float(max(g_scale_override, 1e-6))
            else:
                W_self_real = d3_zero.theta_self_shared_[None, :] + d3_zero.W_self_delta_
                stim_fit = np.any(u_fit != 0.0, axis=0)
                active_matched = stim_fit & prior.uniq_mask
                W_self_prior_mean = np.mean(prior.W_self_members, axis=2)
                self.g_scale_ = estimate_positive_self_scale(W_self_real, W_self_prior_mean, active_matched)
            self_scale_vec = self.g_scale_

        self.W_self_members_scaled_ = prior.W_self_members * self_scale_vec

        # Stage 1: 0-hop direct term
        if self.self_prior_mode == "d3_ridge":
            self.self_decoder_ = FunctionalGraphDecoder(mode="zero_graph", tau_bins_s=self.tau_bins_s).fit(
                u_fit, res_fit, u_cal, res_cal, dt=dt, decay_per_channel=decay_vec
            )
            pred_self_fit = self.self_decoder_._eval_zero_graph(psi_fit, decay_vec)
            pred_self_cal = self.self_decoder_._eval_zero_graph(psi_cal, decay_vec)
        else:
            self.self_decoder_ = None
            pred_self_fit = self._eval_svi_self_mean(psi_fit, decay_vec)
            pred_self_cal = self._eval_svi_self_mean(psi_cal, decay_vec)

        rem_fit = res_fit - pred_self_fit
        rem_cal = res_cal - pred_self_cal

        # Optional Stage 1b: shared connectome low-dim base (D4-R3)
        if self.include_shared_base:
            sh = FunctionalGraphDecoder(
                mode="shared_graph", tau_bins_s=self.tau_bins_s, lam_edge_grid=self.lam_ridge_grid
            )
            sh.C_ = C
            sh.theta_self_shared_ = np.zeros(self.B, dtype=np.float64)
            sh.W_self_delta_ = np.zeros((C, self.B), dtype=np.float64)
            gap_m = np.zeros((C, C), dtype=bool) if A_gap is None else np.asarray(A_gap, dtype=bool).copy()
            chem_m = np.zeros((C, C), dtype=bool) if A_chem is None else np.asarray(A_chem, dtype=bool).copy()
            if A_gap is None and A_chem is None:
                chem_m = prior.A_mask.copy()
            np.fill_diagonal(gap_m, False)
            np.fill_diagonal(chem_m, False)
            sh.A_gap_norm_ = _normalize_adj_by_out_deg(gap_m)
            sh.A_chem_norm_ = _normalize_adj_by_out_deg(chem_m)
            F_fit = sh._build_shared_graph_features(psi_fit, decay_vec).reshape(-1, 2 * self.B)
            F_cal = sh._build_shared_graph_features(psi_cal, decay_vec)
            y_flat = rem_fit.reshape(-1)
            best_s_mse = float("inf")
            best_s_w = np.zeros(2 * self.B, dtype=np.float64)
            for lam in list(self.lam_ridge_grid) + [float("inf")]:
                w = np.zeros(2 * self.B, dtype=np.float64) if not np.isfinite(lam) else _solve_ridge(F_fit, y_flat, lam=lam)
                pred_c = np.einsum("tck,k->tc", F_cal, w)
                mse = float(np.mean((rem_cal - pred_c) ** 2)) if rem_cal.size > 0 else 0.0
                if mse < best_s_mse:
                    best_s_mse = mse
                    best_s_w = w
            sh.theta_shared_graph_ = best_s_w
            self.shared_decoder_ = sh
            F_fit_3d = F_fit.reshape(T_fit, C, 2 * self.B)
            rem_fit = rem_fit - np.einsum("tck,k->tc", F_fit_3d, best_s_w)
            rem_cal = rem_cal - np.einsum("tck,k->tc", F_cal, best_s_w)
        else:
            self.shared_decoder_ = None

        # Stage 2: 1-hop signed Bayesian MAP edge ensemble
        mask = np.asarray(prior.A_mask, dtype=bool).copy()
        np.fill_diagonal(mask, False)
        self.nbrs_by_ch_ = [np.flatnonzero(mask[i]) for i in range(C)]
        edge_channels = [i for i in range(C) if self.nbrs_by_ch_[i].size > 0]
        if not edge_channels:
            self.W_members_ = [np.zeros((0, self.M_), dtype=np.float64) for _ in range(C)]
            self.W_mean_ = [np.zeros(0, dtype=np.float64) for _ in range(C)]
            return self

        # Scale prior 1-hop members consistently
        W_prior_scaled: list[np.ndarray] = []
        prec_by_ch: Dict[int, np.ndarray] = {}
        mu_by_ch: Dict[int, np.ndarray] = {}
        for i in range(C):
            sc_i = (1.0 / max(float(channel_scales[i]), 1e-8)) if channel_scales is not None else self.g_scale_
            Wp = prior.W_edge_members_by_ch[i] * sc_i
            W_prior_scaled.append(Wp)
            if i in edge_channels:
                mu_i = np.mean(Wp, axis=1)
                var_i = np.var(Wp, axis=1)
                raw_prec = 1.0 / (var_i + self.var_floor)
                # Normalize precision per channel to unit mean so lam_svi has comparable scale
                raw_prec = raw_prec / max(float(np.mean(raw_prec)), 1e-12)
                mu_by_ch[i] = mu_i
                prec_by_ch[i] = raw_prec

        r_fit_by_ch = self._reporter_psi_per_ch(psi_fit, decay_vec, edge_channels)
        r_cal_by_ch = self._reporter_psi_per_ch(psi_cal, decay_vec, edge_channels)

        X_fit_e: Dict[int, np.ndarray] = {}
        X_cal_e: Dict[int, np.ndarray] = {}
        XtX_e: Dict[int, np.ndarray] = {}
        Xty_e: Dict[int, np.ndarray] = {}
        for i in edge_channels:
            Xf = r_fit_by_ch[i][:, self.nbrs_by_ch_[i], :].reshape(T_fit, -1)
            Xc = r_cal_by_ch[i][:, self.nbrs_by_ch_[i], :].reshape(u_cal.shape[0], -1)
            X_fit_e[i] = Xf
            X_cal_e[i] = Xc
            XtX_e[i] = Xf.T @ Xf
            Xty_e[i] = Xf.T @ rem_fit[:, i]

        best_mse = float("inf")
        best_lam_r = float("inf")
        best_lam_s = float(self.lam_svi_grid[0])
        best_W_mem = [np.zeros((self.nbrs_by_ch_[i].size * self.B, self.M_), dtype=np.float64) for i in range(C)]

        # Evaluate hyperparameter pairs on calibration MSE
        candidates: list[Tuple[float, float]] = []
        for ls in self.lam_svi_grid:
            if np.isinf(ls):
                candidates.append((0.0, float("inf")))
            elif ls == 0.0:
                for lr in list(self.lam_ridge_grid) + [float("inf")]:
                    candidates.append((float(lr), 0.0))
            else:
                for lr in self.lam_ridge_grid:
                    candidates.append((float(lr), float(ls)))

        for lr, ls in candidates:
            cand_mem = [np.zeros((self.nbrs_by_ch_[i].size * self.B, self.M_), dtype=np.float64) for i in range(C)]
            errs = []
            for i in edge_channels:
                P_i = self.nbrs_by_ch_[i].size * self.B
                if np.isinf(ls):
                    W_m = W_prior_scaled[i]
                elif ls == 0.0:
                    if np.isinf(lr):
                        w0 = np.zeros(P_i, dtype=np.float64)
                    else:
                        A = XtX_e[i] + lr * np.eye(P_i, dtype=np.float64)
                        w0 = np.linalg.solve(A, Xty_e[i])
                    W_m = np.repeat(w0[:, None], self.M_, axis=1)
                else:
                    dp = prec_by_ch[i]
                    A = XtX_e[i] + lr * np.eye(P_i, dtype=np.float64) + ls * np.diag(dp)
                    RHS = Xty_e[i][:, None] + (ls * dp)[:, None] * W_prior_scaled[i]
                    W_m = np.linalg.solve(A, RHS)
                cand_mem[i] = W_m
                w_bar = np.mean(W_m, axis=1)
                if X_cal_e[i].shape[0] > 0:
                    pred_i = X_cal_e[i] @ w_bar
                    errs.append(float(np.mean((rem_cal[:, i] - pred_i) ** 2)))
            mse = float(np.mean(errs)) if errs else 0.0
            if mse < best_mse:
                best_mse = mse
                best_lam_r = lr
                best_lam_s = ls
                best_W_mem = cand_mem

        self.lam_ridge_ = best_lam_r
        self.lam_svi_ = best_lam_s
        self.W_members_ = best_W_mem
        self.W_mean_ = [np.mean(W_m, axis=1) if W_m.size > 0 else np.zeros(0, dtype=np.float64) for W_m in best_W_mem]
        return self

    def _eval_svi_self_mean(self, psi: np.ndarray, decay_vec: np.ndarray) -> np.ndarray:
        assert self.W_self_members_scaled_ is not None
        T, C, B = psi.shape
        out = np.zeros((T, C), dtype=np.float64)
        w_mean = np.mean(self.W_self_members_scaled_, axis=2)  # (C, B)
        active_ch = np.flatnonzero(np.any(psi != 0.0, axis=(0, 2)))
        for c in active_ch:
            r_c = _reporter_filter_basis(psi[:, c : c + 1, :], float(decay_vec[c]))[:, 0, :]
            out[:, c] = r_c @ w_mean[c]
        return out

    def _eval_svi_self_ensemble(
        self,
        psi: np.ndarray,
        decay_vec: np.ndarray,
        per_step_resample_rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        assert self.W_self_members_scaled_ is not None
        T, C, B = psi.shape
        M = self.M_
        out = np.zeros((M, T, C), dtype=np.float64)
        active_ch = np.flatnonzero(np.any(psi != 0.0, axis=(0, 2)))
        for c in active_ch:
            r_c = _reporter_filter_basis(psi[:, c : c + 1, :], float(decay_vec[c]))[:, 0, :]  # (T, B)
            # (T, M)
            contrib = r_c @ self.W_self_members_scaled_[c]
            if per_step_resample_rng is None:
                out[:, :, c] = contrib.T
            else:
                idx_tm = per_step_resample_rng.integers(0, M, size=(M, T))
                t_idx = np.arange(T)[None, :]
                out[:, :, c] = contrib[t_idx, idx_tm]
        return out

    def predict_delta_mean(
        self,
        u_seq: np.ndarray,
        dt: float,
        decay_per_channel: Optional[np.ndarray] = None,
        psi0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict posterior mean causal response delta of shape (T, C)."""
        return np.mean(
            self.predict_delta_ensemble(
                u_seq=u_seq,
                dt=dt,
                decay_per_channel=decay_per_channel,
                psi0=psi0,
                per_step_resample_rng=None,
            ),
            axis=0,
        )

    def predict_delta_ensemble(
        self,
        u_seq: np.ndarray,
        dt: float,
        decay_per_channel: Optional[np.ndarray] = None,
        psi0: Optional[np.ndarray] = None,
        per_step_resample_rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Predict trajectory-frozen posterior ensemble of shape (M, T, C).

        If ``per_step_resample_rng`` is passed, constructs the anti-pattern baseline that
        resamples member index m_t independently at every frame t.
        """
        T, C = u_seq.shape
        M = self.M_
        out = np.zeros((M, T, C), dtype=np.float64)
        if T == 0:
            return out

        decay_vec = (
            np.zeros(C, dtype=np.float64)
            if decay_per_channel is None
            else np.asarray(decay_per_channel, dtype=np.float64)
        )
        psi = causal_lag_basis(u_seq, dt=dt, tau_bins_s=self.tau_bins_s, psi0=psi0)

        if self.self_prior_mode == "d3_ridge":
            assert self.self_decoder_ is not None
            out += self.self_decoder_._eval_zero_graph(psi, decay_vec)[None, :, :]
        else:
            out += self._eval_svi_self_ensemble(psi, decay_vec, per_step_resample_rng=per_step_resample_rng)

        if self.shared_decoder_ is not None and self.shared_decoder_.theta_shared_graph_ is not None:
            F = self.shared_decoder_._build_shared_graph_features(psi, decay_vec)
            out += np.einsum("tck,k->tc", F, self.shared_decoder_.theta_shared_graph_)[None, :, :]

        edge_channels = [i for i in range(C) if self.nbrs_by_ch_[i].size > 0 and np.any(self.W_members_[i] != 0.0)]
        if not edge_channels:
            return out

        r_by_ch = self._reporter_psi_per_ch(psi, decay_vec, edge_channels)
        for i in edge_channels:
            X_e = r_by_ch[i][:, self.nbrs_by_ch_[i], :].reshape(T, -1)
            contrib = X_e @ self.W_members_[i]  # (T, M)
            if per_step_resample_rng is None:
                out[:, :, i] += contrib.T
            else:
                idx_tm = per_step_resample_rng.integers(0, M, size=(M, T))
                t_idx = np.arange(T)[None, :]
                out[:, :, i] += contrib[t_idx, idx_tm]
        return out


class CrossProtocolCouplingAdapter:
    """Strictly causal 1-hop SVI distilled coupling adapter for cross-protocol D4-X0/X1/X2.

    Predicts residual delta at step t using ONLY lagged state residual at t-1:
        delta[t] = alpha * (G_rec @ res[t - 1])
    where alpha >= 0 preserves SVI synaptic signs (so SignFlip tests polarity cleanly).
    """

    def __init__(
        self,
        mode: str = "gated",
        alpha_grid: Sequence[float] = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35),
    ):
        if mode not in ("zero", "forced", "gated"):
            raise ValueError(f"Unknown CrossProtocolCouplingAdapter mode {mode!r}")
        self.mode = str(mode)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.alpha_: float = 0.0
        self.G_mean_: Optional[np.ndarray] = None
        self.G_members_: Optional[np.ndarray] = None

    def fit(
        self,
        res_fit: np.ndarray,
        res_cal: np.ndarray,
        prior: RecordingDistilledPrior,
    ) -> "CrossProtocolCouplingAdapter":
        C = res_fit.shape[1]
        self.G_mean_ = np.asarray(prior.G_coupling_mean, dtype=np.float64)
        self.G_members_ = np.asarray(prior.G_coupling_members, dtype=np.float64)
        if self.mode == "zero" or prior.n_prior_edges == 0 or np.allclose(self.G_mean_, 0.0):
            self.alpha_ = 0.0
            return self

        if self.mode == "forced":
            # Fit unconstrained scalar on fit lag-1, clamped strictly positive [0.02, 0.5]
            if res_fit.shape[0] >= 3:
                feat = res_fit[:-1] @ self.G_mean_.T
                targ = res_fit[1:]
                denom = float(np.sum(feat * feat))
                raw = float(np.sum(feat * targ) / max(denom, 1e-12)) if denom > 1e-12 else 0.05
                self.alpha_ = float(np.clip(raw, 0.02, 0.50))
            else:
                self.alpha_ = 0.05
            return self

        # Gated mode: select alpha strictly on cal MSE (0.0 allowed -> refuses negative transfer!)
        if res_cal.shape[0] < 3:
            self.alpha_ = 0.0
            return self
        feat_cal = res_cal[:-1] @ self.G_mean_.T
        targ_cal = res_cal[1:]
        best_mse = float("inf")
        best_a = 0.0
        for a in self.alpha_grid:
            mse = float(np.mean((targ_cal - a * feat_cal) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_a = float(a)
        self.alpha_ = best_a
        return self

    def predict_one_step_delta(self, res_seq: np.ndarray) -> np.ndarray:
        """Strictly causal 1-step correction delta[t] using res_seq[t - 1] (zero at t=0)."""
        T, C = res_seq.shape
        out = np.zeros((T, C), dtype=np.float64)
        if self.alpha_ <= 0.0 or self.G_mean_ is None or T <= 1:
            return out
        out[1:] = self.alpha_ * (res_seq[:-1] @ self.G_mean_.T)
        return out

    def predict_open_loop_rollout_delta(
        self,
        res_u_minus_1: np.ndarray,
        H: int,
    ) -> np.ndarray:
        """Autonomous H-step coupled delta with zero future observations beyond origin u-1."""
        C = res_u_minus_1.shape[0]
        out = np.zeros((H, C), dtype=np.float64)
        if self.alpha_ <= 0.0 or self.G_mean_ is None or H <= 0:
            return out
        cur = np.asarray(res_u_minus_1, dtype=np.float64)
        for h in range(H):
            nxt = self.alpha_ * (self.G_mean_ @ cur)
            out[h] = nxt
            cur = nxt
        return out


def epistemic_dynamical_observation_anova(y_nested: np.ndarray) -> Dict[str, float]:
    """3-way ANOVA decomposition on nested rollouts of shape (M_theta, K_eps, T, C).

    Satisfies exact identity: epistemic_var + dynamical_var == total_across_mc_var
    (before independent observation noise sigma_obs^2).
    """
    arr = np.asarray(y_nested, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D array (M_theta, K_eps, T, C), got {arr.shape}")
    theta_means = np.mean(arr, axis=1)  # (M_theta, T, C)
    epistemic_var = float(np.mean(np.var(theta_means, axis=0)))
    dynamical_var = float(np.mean(np.var(arr, axis=1)))
    total_mc_var = float(np.mean(np.var(arr, axis=(0, 1))))
    return {
        "epistemic_var": epistemic_var,
        "dynamical_var": dynamical_var,
        "total_mc_var": total_mc_var,
        "anova_residual_abs": float(abs(total_mc_var - (epistemic_var + dynamical_var))),
    }


class LowRankDynamicalResidual:
    """Spatially coupled, channel-heteroscedastic AR(1) dynamical noise model (D4.1).

    Replaces isotropic global scalar AR(1) residuals by fitting per-channel lag-1
    autoregression plus rank-r spatial innovation factor + diagonal innovation std.
    """

    def __init__(self, rank: int = 16, max_phi: float = 0.98):
        self.rank = int(rank)
        self.max_phi = float(max_phi)
        self.C_: int = 0
        self.phi_ch_: Optional[np.ndarray] = None    # (C,)
        self.diag_std_: Optional[np.ndarray] = None  # (C,)
        self.B_lr_: Optional[np.ndarray] = None      # (C, r_eff)
        self.dyn_scale_: float = 1.0

    def fit(self, dyn_res: np.ndarray) -> "LowRankDynamicalResidual":
        """Fit strictly on training dynamical residuals ``y_stoch - y_det`` of shape (..., T, C)."""
        arr = np.asarray(dyn_res, dtype=np.float64)
        if arr.ndim < 3:
            raise ValueError(f"Expected >=3D array (..., T, C), got {arr.shape}")
        T, C = arr.shape[-2], arr.shape[-1]
        self.C_ = int(C)
        flat = arr.reshape(-1, T, C)
        x0 = flat[:, :-1, :]
        x1 = flat[:, 1:, :]
        num = np.sum(x0 * x1, axis=(0, 1))
        den = np.sum(x0 * x0, axis=(0, 1)) + 1e-10
        phi = np.clip(num / den, 0.0, self.max_phi)
        self.phi_ch_ = phi

        innov = (x1 - phi[None, None, :] * x0).reshape(-1, C)  # (N_s, C)
        N_s = max(innov.shape[0] - 1, 1)
        inn_c = innov - np.mean(innov, axis=0, keepdims=True)
        cov_diag = np.var(inn_c, axis=0)

        r_eff = min(self.rank, C - 1 if C > 1 else 0, inn_c.shape[0])
        if r_eff > 0:
            _, svals, vt = np.linalg.svd(inn_c, full_matrices=False)
            evals = (svals * svals) / float(N_s)
            floor = float(np.median(evals[r_eff:])) if evals.size > r_eff else 0.0
            lr_evals = np.maximum(evals[:r_eff] - floor, 0.0)
            B_lr = vt[:r_eff].T * np.sqrt(lr_evals)[None, :]  # (C, r_eff)
            lr_diag = np.sum(B_lr * B_lr, axis=1)
            # Ensure per-channel low-rank variance never exceeds marginal empirical variance.
            shrink = np.where(lr_diag > cov_diag, np.sqrt(np.maximum(cov_diag, 0.0) / np.maximum(lr_diag, 1e-12)), 1.0)
            B_lr = B_lr * shrink[:, None]
            d_var = np.maximum(cov_diag - np.sum(B_lr * B_lr, axis=1), 1e-12)
            self.B_lr_ = B_lr
            self.diag_std_ = np.sqrt(d_var)
        else:
            self.B_lr_ = np.zeros((C, 0), dtype=np.float64)
            self.diag_std_ = np.sqrt(np.maximum(cov_diag, 1e-12))

        # Calibrate global scale so stationary AR(1) variance matches empirical training residual variance
        # even when slow non-stationary modes hit max_phi clipping.
        stat_var_ch = (self.diag_std_ ** 2 + np.sum(self.B_lr_ ** 2, axis=1)) / np.maximum(1.0 - phi ** 2, 1e-4)
        emp_var_ch = np.var(flat, axis=(0, 1))
        self.dyn_scale_ = float(np.clip(np.sqrt(float(np.mean(emp_var_ch)) / max(float(np.mean(stat_var_ch)), 1e-12)), 0.5, 5.0))
        return self

    def sample(
        self,
        M: int,
        K: int,
        T: int,
        rng: Optional[np.random.Generator] = None,
        burn_in: int = 80,
    ) -> np.ndarray:
        """Generate (M, K, T, C) trajectory residuals with matched AR(1) & spatial structure."""
        assert self.phi_ch_ is not None and self.diag_std_ is not None and self.B_lr_ is not None
        if rng is None:
            rng = np.random.default_rng(0)
        C = self.C_
        r = self.B_lr_.shape[1]
        phi = self.phi_ch_[None, None, :]
        d_std = self.diag_std_[None, None, :] * float(self.dyn_scale_)
        B_sc = self.B_lr_ * float(self.dyn_scale_)
        cur = np.zeros((M, K, C), dtype=np.float64)
        for _ in range(int(burn_in)):
            inn = rng.standard_normal((M, K, C)) * d_std
            if r > 0:
                inn = inn + np.einsum("mkr,cr->mkc", rng.standard_normal((M, K, r)), B_sc)
            cur = phi * cur + inn

        out = np.empty((M, K, T, C), dtype=np.float64)
        out[:, :, 0, :] = cur
        for t in range(1, int(T)):
            inn = rng.standard_normal((M, K, C)) * d_std
            if r > 0:
                inn = inn + np.einsum("mkr,cr->mkc", rng.standard_normal((M, K, r)), B_sc)
            cur = phi * cur + inn
            out[:, :, t, :] = cur
        return out


class FunctionalVarianceCalibrator:
    """Functional-only epistemic spread & off-1-hop residual calibrator (D4.1).

    Operates strictly on teacher stimulus-response calcium trajectories without ever
    inspecting microscopic SVI weights. Scales 1-hop epistemic spread via ``c_epi_``
    and restores off-1-hop (multi-hop / extrasynaptic) epistemic uncertainty as a
    trajectory-frozen low-rank pattern driven strictly by causal stimulus envelope.
    """

    def __init__(self, tau_env_s: float = 2.0, c_bounds: Tuple[float, float] = (0.5, 4.0)):
        self.tau_env_s = float(tau_env_s)
        self.c_bounds = (float(c_bounds[0]), float(c_bounds[1]))
        self.c_epi_: float = 1.0
        self.off_member_patterns_: Optional[np.ndarray] = None  # (M_ref, C)

    def _causal_stim_envelope(self, stim_seq: np.ndarray, dt: float) -> np.ndarray:
        """Strictly causal stimulus drive envelope (T,) normalized by amplitude scale."""
        u_abs = np.sum(np.abs(np.asarray(stim_seq, dtype=np.float64)), axis=1)
        decay = float(np.exp(-float(dt) / max(self.tau_env_s, 1e-6)))
        env = np.empty_like(u_abs)
        if u_abs.size == 0:
            return env
        env[0] = (1.0 - decay) * u_abs[0]
        for t in range(1, u_abs.size):
            env[t] = decay * env[t - 1] + (1.0 - decay) * u_abs[t]
        return env

    def fit(
        self,
        pred_student_train: np.ndarray,  # (M_s, T, C)
        dy_teacher_train: np.ndarray,    # (M_t, T, C)
        stim_train: np.ndarray,          # (T, C)
        active_1hop_mask: np.ndarray,    # (T, C) bool
        dt: float = 0.5,
        direct_mask: Optional[np.ndarray] = None,
    ) -> "FunctionalVarianceCalibrator":
        ps = np.asarray(pred_student_train, dtype=np.float64)
        yt = np.asarray(dy_teacher_train, dtype=np.float64)
        m1 = np.asarray(active_1hop_mask, dtype=bool)
        if np.any(m1):
            v_stu = float(np.mean(np.var(ps, axis=0)[m1]))
            v_tea = float(np.mean(np.var(yt, axis=0)[m1]))
            self.c_epi_ = float(
                np.clip(np.sqrt(max(v_tea, 0.0) / max(v_stu, 1e-12)), self.c_bounds[0], self.c_bounds[1])
            )
        else:
            self.c_epi_ = 1.0

        # Estimate off-1-hop trajectory-frozen spatial epistemic patterns per unit envelope
        env = self._causal_stim_envelope(stim_train, dt=dt)
        valid_t = env > np.maximum(0.15 * float(np.max(env)), 1e-6)
        C = yt.shape[2]
        M_t = yt.shape[0]
        if np.any(valid_t):
            # Anomaly around teacher mean, zeroed on direct & active_1hop entries at each t
            dev = yt - np.mean(yt, axis=0, keepdims=True)  # (M_t, T, C)
            suppress = m1.copy()
            if direct_mask is not None:
                suppress = suppress | np.asarray(direct_mask, dtype=bool)
            dev = np.where(suppress[None, :, :], 0.0, dev)
            # Average normalized signed anomaly over evoked frames -> trajectory-frozen (M_t, C)
            w_env = env[valid_t]
            raw_pat = np.sum(dev[:, valid_t, :], axis=1) / max(float(np.sum(w_env)), 1e-6)  # (M_t, C)
            # Calibrate overall variance magnitude to match mean evoked off-1-hop epistemic var across valid_t
            target_off_var = float(np.mean(np.var(dev[:, valid_t, :], axis=0)))
            env_mean_sq = float(np.mean(w_env ** 2))
            cur_off_var = float(np.mean(np.var(raw_pat, axis=0))) * env_mean_sq
            scale = float(np.sqrt(max(target_off_var, 0.0) / max(cur_off_var, 1e-12))) if cur_off_var > 1e-12 else 0.0
            self.off_member_patterns_ = raw_pat * scale
        else:
            self.off_member_patterns_ = np.zeros((M_t, C), dtype=np.float64)
        return self

    def apply_ensemble(
        self,
        pred_student_ens: np.ndarray,  # (M, T, C)
        stim_seq: np.ndarray,          # (T, C)
        dt: float = 0.5,
        direct_and_1hop_mask: Optional[np.ndarray] = None,  # (T, C) bool where 1-hop handles uncertainty
    ) -> np.ndarray:
        """Apply calibrated epistemic inflation + trajectory-frozen off-1-hop residual."""
        ps = np.asarray(pred_student_ens, dtype=np.float64)
        M, T, C = ps.shape
        mu = np.mean(ps, axis=0, keepdims=True)
        out = mu + float(self.c_epi_) * (ps - mu)
        if self.off_member_patterns_ is not None and T > 0:
            env = self._causal_stim_envelope(stim_seq, dt=dt)  # (T,)
            M_ref = self.off_member_patterns_.shape[0]
            pat = self.off_member_patterns_[np.arange(M) % M_ref]  # (M, C)
            delta_off = env[None, :, None] * pat[:, None, :]
            if direct_and_1hop_mask is not None:
                delta_off = np.where(np.asarray(direct_and_1hop_mask, dtype=bool)[None, :, :], 0.0, delta_off)
            out = out + delta_off
        return out

