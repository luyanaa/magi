"""Unit tests for Phase C Batch C2 (D7.1 shared macro dynamics & D7.2 O(d) manifold alignment)."""
from __future__ import annotations

import numpy as np

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    MultiAnimalChartAtlas,
    SharedMacroDynamicsPrior,
    align_loadings_procrustes,
    canonical_neuron_label,
)


def _random_orth(d: int, seed: int) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return Q


def _simulate_canonical_latent(T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.82, -0.18, 0.0], [0.22, 0.78, 0.05], [0.0, -0.05, 0.90]], dtype=np.float64)
    A2 = np.array([[-0.12, 0.0, 0.0], [0.0, -0.10, 0.0], [0.0, 0.0, -0.05]], dtype=np.float64)
    z = np.zeros((T, 3), dtype=np.float64)
    for t in range(2, T):
        z[t] = z[t - 1] @ A1.T + z[t - 2] @ A2.T + rng.standard_normal(3) * 0.25
    return z


def test_canonical_label_and_exact_od_equivariance():
    assert canonical_neuron_label("  aval ") == "AVAL"
    assert canonical_neuron_label("unk_12") == ""
    assert canonical_neuron_label("nan") == ""

    rng = np.random.default_rng(5)
    V_ref = np.linalg.qr(rng.standard_normal((24, 3)))[0]
    R_true = _random_orth(3, seed=9)
    Q_gauge = _random_orth(3, seed=19)
    V_src = V_ref @ R_true.T
    V_src_rot = V_src @ Q_gauge

    R1, cos1, err1 = align_loadings_procrustes(V_src, V_ref)
    R2, cos2, err2 = align_loadings_procrustes(V_src_rot, V_ref)
    assert cos1 > 0.999999 and err1 < 1e-12
    assert cos2 > 0.999999 and err2 < 1e-12

    x = rng.standard_normal((40, 3))
    x_rot = x @ Q_gauge
    assert np.allclose(x @ R1, x_rot @ R2, atol=1e-11)


def test_atlas_gpa_and_hierarchical_dynamics_short_prefix_and_equivariance():
    rng = np.random.default_rng(101)
    master_names = [f"N{i:03d}" for i in range(60)]
    V_canon, _ = np.linalg.qr(rng.standard_normal((60, 3)))
    H = 4

    train_atlas = []
    train_dyn = []
    for k in range(8):
        idx = sorted(rng.choice(60, size=36, replace=False).tolist())
        lbls = [master_names[i] for i in idx]
        Q_k = _random_orth(3, seed=200 + k)
        V_k = V_canon[idx] @ Q_k
        # Orthonormalize sub-chart columns like real PCA
        V_k, _ = np.linalg.qr(V_k)
        # Keep noisy 60-frame sampled trajectory in true latent frame rotated into native chart
        z_true = _simulate_canonical_latent(200 * H, seed=300 + k)[::H]
        x_k = np.repeat(z_true, H, axis=0)[: 120 * H] @ Q_k
        hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_k, cycle_frames=H)
        s_k, o_k = hub.transform(x_k)
        train_atlas.append({"V": V_k, "labels": lbls})
        train_dyn.append({"V": V_k, "labels": lbls, "x": x_k, "s": s_k, "o": o_k, "animal_id": f"A{k}"})

    atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit(train_atlas)
    aligned_dyn = []
    for td in train_dyn:
        al = atlas.align_animal(td["V"], td["labels"], mode="label_procrustes")
        R_k = al["R"]
        aligned_dyn.append({
            "animal_id": td["animal_id"],
            "z_x_fit": atlas.rotate_macro_sequence(td["x"], R_k),
            "z_s_fit": atlas.rotate_macro_sequence(td["s"], R_k),
            "z_o_fit": atlas.rotate_macro_sequence(td["o"], R_k),
        })

    prior = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_dyn, step_frames=H)

    # Held-out test animal rotated by arbitrary Q_test, evaluated on 12H short fit prefix + 14H cal
    idx_te = sorted(rng.choice(60, size=36, replace=False).tolist())
    lbl_te = [master_names[i] for i in idx_te]
    V_te, _ = np.linalg.qr(V_canon[idx_te] @ _random_orth(3, seed=999))
    al_proc = atlas.align_animal(V_te, lbl_te, mode="label_procrustes")
    al_id = atlas.align_animal(V_te, lbl_te, mode="identity")
    al_shuf = atlas.align_animal(V_te, lbl_te, mode="shuffled", seed=17)
    assert al_proc["cosine_sim"] > al_id["cosine_sim"]
    assert al_proc["cosine_sim"] > al_shuf["cosine_sim"]

    z_te = np.repeat(_simulate_canonical_latent(90 * H, seed=888)[::H], H, axis=0)
    # Transform canonical dynamics to V_te's coordinate via true R_te -> use al_proc["R"]
    R_te = al_proc["R"]
    x_te = z_te @ R_te.T
    hub_te = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_te[: 12 * H], cycle_frames=H)
    s_te, o_te = hub_te.transform(x_te)

    fs, fe, cs, ce = 0, 12 * H, 12 * H, 26 * H
    mac_loc = prior.build_hierarchical_macro(x_te[fs:fe], s_te[fs:fe], o_te[fs:fe], x_te[cs:ce], s_te[cs:ce], o_te[cs:ce], R_te, step_frames=H, mode="local_only")
    mac_zs = prior.build_hierarchical_macro(x_te[fs:fe], s_te[fs:fe], o_te[fs:fe], x_te[cs:ce], s_te[cs:ce], o_te[cs:ce], R_te, step_frames=H, mode="zero_shot")
    mac_hi = prior.build_hierarchical_macro(x_te[fs:fe], s_te[fs:fe], o_te[fs:fe], x_te[cs:ce], s_te[cs:ce], o_te[cs:ce], R_te, step_frames=H, mode="hierarchical")

    # Check exact O(3) gauge covariance when rotating held-out chart by Q_g
    Q_g = _random_orth(3, seed=555)
    al_rot = atlas.align_animal(V_te @ Q_g, lbl_te, mode="label_procrustes")
    mac_zs_rot = prior.build_hierarchical_macro(
        x_te[fs:fe] @ Q_g, s_te[fs:fe] @ Q_g, o_te[fs:fe] @ Q_g,
        x_te[cs:ce] @ Q_g, s_te[cs:ce] @ Q_g, o_te[cs:ce] @ Q_g,
        al_rot["R"], step_frames=H, mode="zero_shot",
    )
    assert np.allclose(Q_g.T @ mac_zs.raw_params_[0] @ Q_g, mac_zs_rot.raw_params_[0], atol=1e-10)

    # Check hierarchical / zero-shot macro beats local_only on held-out short-prefix W46 MSE
    def _eval_w46_mse(mac) -> float:
        errs = []
        for u in range(ce + H, x_te.shape[0] - 6 * H, 2 * H):
            xm, _, _, _ = mac.rollout_macro_substepped(x_te[u], x_te[u - H], s_te[u], s_te[u - H], o_te[u], n_steps=6, num_samples=1, stochastic=False, substep_bridge=False)
            tgt = np.stack([x_te[u + 4 * H], x_te[u + 5 * H], x_te[u + 6 * H]], axis=0)
            errs.append(float(np.mean((xm[0, [3, 4, 5], :] - tgt) ** 2)))
        return float(np.mean(errs))

    assert _eval_w46_mse(mac_hi) < _eval_w46_mse(mac_loc)
    assert _eval_w46_mse(mac_zs) < _eval_w46_mse(mac_loc)
