"""Unit tests for MAGI-D D3 identifiable functional graph decoders."""
from __future__ import annotations

import numpy as np

from brain_moe_pinn.decoder import (
    AnatomicalConnectome,
    FunctionalGraphDecoder,
    build_graph_controls,
    causal_lag_basis,
    map_recording_connectome,
)


def test_causal_lag_basis_strict_causality():
    rng = np.random.default_rng(4)
    u = rng.standard_normal((120, 6))
    u_mut = u.copy()
    u_mut[75:] += 20.0
    p1 = causal_lag_basis(u, dt=0.5, tau_bins_s=(0.5, 1.5, 3.5, 7.5))
    p2 = causal_lag_basis(u_mut, dt=0.5, tau_bins_s=(0.5, 1.5, 3.5, 7.5))
    assert np.array_equal(p1[:75], p2[:75])
    assert np.isfinite(p1).all()


def test_degree_matched_preserves_degrees_and_disjoint_has_zero_overlap():
    rng = np.random.default_rng(12)
    C = 16
    valid = np.zeros(C, dtype=bool)
    valid[:12] = True
    A = np.zeros((C, C), dtype=bool)
    for dst in range(12):
        for src in range(12):
            if dst != src and rng.random() < 0.25:
                A[dst, src] = True
    ctrls = build_graph_controls(A, valid_node_mask=valid, seed=99)

    assert np.count_nonzero(ctrls["ZeroGraph"]) == 0
    assert np.count_nonzero(ctrls["Disjoint"]) == np.count_nonzero(A)
    assert np.count_nonzero(ctrls["Disjoint"] & A) == 0
    # Unmapped nodes must have zero disjoint edges too.
    assert not np.any(ctrls["Disjoint"][12:, :]) and not np.any(ctrls["Disjoint"][:, 12:])

    deg_m = ctrls["DegreeMatched"]
    assert np.count_nonzero(deg_m) == np.count_nonzero(A)
    assert np.array_equal(np.sum(deg_m, axis=1), np.sum(A, axis=1))
    assert np.array_equal(np.sum(deg_m, axis=0), np.sum(A, axis=0))
    assert not np.array_equal(deg_m, A)


def test_duplicate_and_blank_labels_get_zero_anatomical_edges():
    names = ("A", "B", "C", "D")
    A_chem = np.zeros((4, 4), dtype=bool)
    A_gap = np.zeros((4, 4), dtype=bool)
    A_chem[1, 0] = True  # B <- A
    A_chem[2, 1] = True  # C <- B
    A_gap[0, 3] = A_gap[3, 0] = True
    conn = AnatomicalConnectome(
        neuron_names=names,
        name_to_idx={n: i for i, n in enumerate(names)},
        A_chem=A_chem,
        A_gap=A_gap,
        A_union=(A_chem | A_gap),
    )
    # Kept channels: 0->A (unique), 1->B (duplicate!), 2->B (duplicate!), 3->"" (blank), 4->D (unique)
    raw_labels = ["A", "B", "b", "", "D", "C"]
    kept_mask = np.array([True, True, True, True, True, False], dtype=bool)
    ag, ac, ai, uniq = map_recording_connectome(raw_labels, kept_mask, conn)
    assert np.array_equal(uniq, np.array([True, False, False, False, True]))
    # Only channel 0 (A) and kept channel 4 (D) are uniquely mapped -> gap edge (0,4) preserved; 1,2,3 have 0 edges.
    assert ag[0, 4] and ag[4, 0]
    assert not np.any(ai[1:4, :]) and not np.any(ai[:, 1:4])


def test_signed_graph_recovers_1hop_and_beats_controls_on_synthetic():
    rng = np.random.default_rng(77)
    T, C = 720, 12
    dt = 0.5
    A_intact = np.zeros((C, C), dtype=bool)
    W_true_edge = np.zeros((C, C), dtype=np.float64)
    for dst in range(C):
        for src in range(C):
            if dst != src and rng.random() < 0.25:
                A_intact[dst, src] = True
                W_true_edge[dst, src] = rng.choice([-1.2, 1.5])

    u = np.zeros((T, C), dtype=np.float64)
    for k in range(36):
        t0 = 15 + k * 19
        tgt = k % C
        u[t0 : t0 + 4, tgt] = 2.0

    psi = causal_lag_basis(u, dt=dt, tau_bins_s=(0.5, 1.5, 3.5, 7.5))
    # True response: 3.0 direct self + signed 1-hop edge coupling (mixed signs!).
    y_clean = 3.0 * psi[:, :, 0] + (psi[:, :, 1] @ W_true_edge.T)
    y = y_clean + 0.08 * rng.standard_normal((T, C))

    fit_end, cal_end = 360, 520
    ctrls = build_graph_controls(A_intact, valid_node_mask=np.ones(C, dtype=bool), seed=19)
    hop1_mse = {}
    target_over_off = {}

    for label, mask in ctrls.items():
        mode = "zero_graph" if label == "ZeroGraph" else "signed_graph"
        dec = FunctionalGraphDecoder(mode=mode).fit(
            u[:fit_end], y[:fit_end], u[fit_end:cal_end], y[fit_end:cal_end], dt=dt, A_mask=mask
        )
        pred_test = dec.predict_delta(u[cal_end:], dt=dt)
        u_test = u[cal_end:]
        y_test = y_clean[cal_end:]

        # Evaluate stratified on test pulses: direct vs 1-hop intact neighbors.
        dir_errs, hop1_errs, direct_vals, off_vals = [], [], [], []
        for t in range(u_test.shape[0]):
            active = np.flatnonzero(u_test[t] > 0.0)
            if active.size == 0:
                continue
            j = int(active[0])
            nbrs = np.flatnonzero(A_intact[:, j])
            win = slice(t, min(t + 6, u_test.shape[0]))
            dir_errs.append(float(np.mean((pred_test[win, j] - y_test[win, j]) ** 2)))
            direct_vals.append(float(np.mean(np.abs(pred_test[win, j]))))
            off_m = np.ones(C, dtype=bool)
            off_m[j] = False
            off_vals.append(float(np.mean(np.abs(pred_test[win][:, off_m]))))
            if nbrs.size > 0:
                hop1_errs.append(float(np.mean((pred_test[win][:, nbrs] - y_test[win][:, nbrs]) ** 2)))
        hop1_mse[label] = float(np.mean(hop1_errs))
        target_over_off[label] = float(np.mean(direct_vals) / max(np.mean(off_vals), 1e-12))

    assert target_over_off["Intact"] > 3.0
    assert hop1_mse["Intact"] < 0.5 * hop1_mse["ZeroGraph"]
    assert hop1_mse["Intact"] < hop1_mse["Disjoint"]
    assert hop1_mse["Intact"] < hop1_mse["DegreeMatched"]
