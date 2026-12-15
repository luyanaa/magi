"""Z-P0-C4 pre-freeze fit: panel-level (rho, alpha) + C4-2 loadings W per slice.

Per pre-registration docs/MAGI_HG_Z_P0_C4_COLORED_RESIDUAL.zh-CN.md section 3/5:
- innovations from C3-2 config (T5-VB x r_d1*I, k=38) continuous filter over t in [0,420),
  scored over [120,420) — disjoint from evaluation window [420,600], zero leakage;
- per-channel mean-centered standardized ACF, panel-averaged across 22 fish;
- grid least squares for (rho, alpha) on target rho^tau * alpha with weights 1/tau;
- C4-2: symmetrized lag-1 cross-covariance N1 top-4 eigenvectors as W; per-mode rho_j
  closed-form from projected innovations; q_u,j inherits the SAME alpha share.
Writes results/magi_hg/z_p0_c4_innov_acf_evidence_v1.json.
"""
import sys, json
sys.path.insert(0, '.')
import numpy as np
from experiments.magi_hg_round import z_param_store as zps
from experiments.magi_hg_round import z_robust_t5_model as rt5m

SLICES = ('primary_b180_m16', 'sensitivity_b120_m16')
T_FIT0, T_FIT1 = 120, 420
LAGS = 8
proto = json.loads(open('results/magi_hg/z_p0_c3_unified_prob_v1_protocol.json').read())
rc = proto['model']['robust_params']

def fish_innovations(fi, skey):
    b = zps.load_fish_bundle('results/magi_hg/z_p0_c2_param_store_v1', fi, verify=True)
    g = lambda k: b['arrays'][f'fit__{skey}__{k}']
    name = str(b['meta']['name'])
    obs = g('obs_anc_spon')  # (601, 38) — covers t in [0, 600]
    a_m, q_m, c_all = g('a_c2'), g('q_c2_opt'), g('c_all_anc')
    r_d1 = float(b['arrays'][f'scalar__{skey}__r_d1'])
    r_use = r_d1 * np.eye(obs.shape[1])
    p5 = proto['pinned_inputs']['t5_params_pinned'][name][skey]
    f = rt5m.run_t5_vb_filter(obs[:T_FIT1], a_m, q_m, c_all, r_use,
                              a0=float(p5['a0_t5']), nu_obs=float(p5['nu_t5']),
                              vb_max_iter=int(rc['vb_max_iter']), vb_tol=float(rc['vb_tol']))
    m = f['m']
    innov = np.asarray([obs[t] - c_all @ (a_m @ m[t - 1]) for t in range(max(T_FIT0, 1), T_FIT1)])
    return innov

def acf_panel(z):  # z: (T, ch) mean-centered standardized
    T = z.shape[0]
    v = z.var(axis=0, ddof=0)
    return np.asarray([(z[:-l] * z[l:]).mean(axis=0) / v for l in range(1, LAGS + 1)])  # (LAGS, ch)

out = {'schema': 'magi_hg_z_p0_c4_innov_acf_evidence/v1', 'fit_window_s': [T_FIT0, T_FIT1],
       'n_fish': 22, 'slices': {}}
for skey in SLICES:
    z_all, innov_all = [], []
    per_fish = {}
    for fi in range(22):
        innov = fish_innovations(fi, skey)
        z = (innov - innov.mean(0)) / innov.std(0)
        z_all.append(z); innov_all.append(innov)
        per_fish[str(fi + 1)] = {'acf1_mean_rawcentered': float(acf_panel(z)[0].mean())}
    Z = np.concatenate(z_all, axis=0)  # panel concatenation (T*22, 38)
    cbar = acf_panel(Z).mean(axis=1)  # (LAGS,) panel channel-mean
    # grid LSQ
    grid = np.arange(0.05, 1.0, 0.05)
    best = None
    w = 1.0 / np.arange(1, LAGS + 1)
    for rho in grid:
        for alpha in grid:
            model = alpha * rho ** np.arange(1, LAGS + 1)
            sse = float(np.sum(w * (cbar - model) ** 2))
            if best is None or sse < best[0]:
                best = (sse, float(rho), float(alpha), model.tolist())
    sse, rho, alpha, model_acf = best
    # C4-2: N1 across panel
    N1s = []
    for z in z_all:
        T = z.shape[0]
        C0 = z[1:].T @ z[1:] / (T - 1)
        C1 = z[:-1].T @ z[1:] / (T - 2)
        D = np.sqrt(np.diag(C0))
        N1s.append(C1 / np.outer(D, D))
    N1m = np.mean(N1s, axis=0)
    N1sym = 0.5 * (N1m + N1m.T)
    ev, evec = np.linalg.eigh(N1sym)
    idx = np.argsort(ev)[::-1][:4]
    W = evec[:, idx].T  # (4, 38) rows = loadings
    # per-mode rho_j: closed-form lag-1 of projected innovations
    rhos, qus = [], []
    for j in range(4):
        projs = [z @ W[j] for z in z_all]
        num = sum(float((p[:-1] * p[1:]).mean()) for p in projs) / len(projs)
        den = sum(float((p ** 2).mean()) for p in projs) / len(projs)
        rhos.append(float(np.clip(num / max(den, 1e-12), 0.05, 0.95)))
    # row-normalize W rows and record; q_u,j set so total colored share matches alpha (per-mode variance in obs units)
    for j in range(4):
        nrm = float(np.sqrt(np.sum(W[j] ** 2)))
        W[j] /= max(nrm, 1e-12)
        qus.append(None)  # resolved at protocol build: variance share allocation
    out['slices'][skey] = {
        'acf_panel_mean': cbar.tolist(), 'rho': rho, 'alpha': alpha,
        'fit_sse_weighted': sse, 'model_acf': model_acf,
        'fit_residual_l2': float(np.sqrt(np.sum((cbar - np.asarray(model_acf)) ** 2))),
        'acf_target_shape_mismatch_note': 'AR(1) shape cannot reproduce rising/flat ACF; residual reported as evidence not failure',
        'n1_top_eigs': ev[np.argsort(ev)[::-1][:6]].tolist(),
        'n1_offdiag_mean': float((N1m - np.diag(np.diag(N1m))).mean()),
        'c4_2_W': W.tolist(), 'c4_2_rho_modes': rhos,
        'per_fish': per_fish,
    }
    print(skey, 'rho=', rho, 'alpha=', alpha, 'fit_res_l2=', round(out['slices'][skey]['fit_residual_l2'], 4),
          'cbar1..3=', [round(v, 3) for v in cbar[:3]], 'modes rho=', [round(r, 3) for r in rhos])
json.dump(out, open('results/magi_hg/z_p0_c4_innov_acf_evidence_v1.json', 'w'), indent=1)
print('evidence archived')
