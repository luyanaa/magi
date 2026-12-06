"""D8.7: Partial Observation Channel Selection Strategies & Dynamical KF vs Static Matched Filter (Dev-41).

Firewall Guarantee:
  Evaluates ONLY the 41 development records via `d2._load_cohort_records()`.
  Never touches batch3_data, the 136 external records, or the 93 virgin b3=0 HF cohorts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    AnisotropicMacroCalibrator,
    DecoupledFilterAssimilator,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    compute_observability_diagnostics,
    select_channels_by_strategy,
    static_matched_filter_predict,
)
import d2_orthogonal_coupled_residual as d2  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_7_partial_obs_results.json"
OBS_FRACS = (0.10, 0.25, 0.50)


def _eval_mask_kf(
    eng: DecoupledFilterAssimilator,
    twin_ref: MAGIDDigitalTwin,
    p: dict[str, Any],
    H: int,
    mask: np.ndarray,
    y_open: np.ndarray,
    y_true: np.ndarray,
    x_true: np.ndarray,
    open_macro_rmse: float,
    u0: int,
    n_blocks: int,
) -> dict[str, float]:
    y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
    an_obs = compute_observability_diagnostics(twin_ref, obs_channel_mask=mask, horizon_blocks=6)
    eng.reset()
    b_cur = twin_ref.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    y_pred_l = []
    for k in range(n_blocks):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        b_cur, mom = eng.predict_block(b_cur)
        y_pred_l.append(mom["y_mean"])
        b_cur, _ = eng.assimilate_block(b_cur, y_std[sl], obs_channel_mask=mask)
    y_pred = np.concatenate(y_pred_l, axis=0)
    x_pred = p["chart"].project_std(y_pred)

    obs_rmse = float(np.sqrt(np.mean((y_pred[:, mask] - y_true[:, mask]) ** 2)))
    if np.any(~mask):
        hid_rmse = float(np.sqrt(np.mean((y_pred[:, ~mask] - y_true[:, ~mask]) ** 2)))
        open_hid_rmse = float(np.sqrt(np.mean((y_open[:, ~mask] - y_true[:, ~mask]) ** 2)))
    else:
        hid_rmse = 0.0
        open_hid_rmse = 0.0

    macro_rmse = float(np.sqrt(np.mean((x_pred - x_true) ** 2)))
    m_tot = max(float(np.mean((x_true - np.mean(x_true, axis=0, keepdims=True)) ** 2)), 1e-12)
    macro_r2 = float(1.0 - np.mean((x_pred - x_true) ** 2) / m_tot)
    return {
        "logdet_Wo_x": float(an_obs["logdet_Wo_x"]),
        "steady_riccati_trace_x": float(an_obs["steady_riccati_trace_x"]),
        "obs_rmse": obs_rmse,
        "hidden_rmse": hid_rmse,
        "open_loop_hidden_rmse": open_hid_rmse,
        "macro_rmse": macro_rmse,
        "open_loop_macro_rmse": open_macro_rmse,
        "macro_r2": macro_r2,
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 dev records, got {total_recs}")

    strategies = ("random", "pca_loading", "gramian_greedy", "matched_filter_static")
    by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}
    max_hidden_leak = 0.0

    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            p = d2._prepare_record(rec, item["fold_spec"])
            fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
            H = int(rec.get("H_step", d2.h6_core.H))
            rec_seed = seed + idx

            integ_base = IntegratedMAGIDGenerator().fit(
                p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
                p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
                dt=float(p["dt"]), step_frames=H, seed=rec_seed,
            )
            integ_an = AnisotropicMacroCalibrator().calibrate_clone(
                integ_base, p["y_std"], p["x"], p["s"], p["o"], fit_end=fe, cal_end=ce, seed=rec_seed,
            )
            t_base = MAGIDDigitalTwin(integ_base)
            t_aniso = MAGIDDigitalTwin(integ_an)
            eng = DecoupledFilterAssimilator(t_aniso, filter_base_twin=t_base)

            y_std, x, s, o = p["y_std"], p["x"], p["s"], p["o"]
            u0 = max(ts, H)
            n_blocks = min(12, (te - (u0 + 1)) // H)
            C = t_aniso.C

            # Open-loop baseline on exact window
            b_open = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            y_open_l, y_true_l = [], []
            for k in range(n_blocks):
                sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
                b_open, mom_o = t_aniso.predict_block(b_open)
                y_open_l.append(mom_o["y_mean"])
                y_true_l.append(y_std[sl])
            y_open = np.concatenate(y_open_l, axis=0)
            y_true = np.concatenate(y_true_l, axis=0)
            x_true = p["chart"].project_std(y_true)
            open_macro_rmse = float(np.sqrt(np.mean((p["chart"].project_std(y_open) - x_true) ** 2)))

            rec_res: dict[str, Any] = {}
            for frac in OBS_FRACS:
                fkey = f"frac_{frac:.2f}"
                k_sel = max(min(int(round(frac * C)), C), 1)
                rec_res[fkey] = {}

                # 1. Random (3-seed average)
                rand_rows = []
                for rs in range(3):
                    m_r = select_channels_by_strategy(t_aniso, k_sel, "random", seed=rec_seed * 13 + rs + int(frac * 100))
                    rand_rows.append(_eval_mask_kf(eng, t_aniso, p, H, m_r, y_open, y_true, x_true, open_macro_rmse, u0, n_blocks))
                rec_res[fkey]["random"] = {mk: float(np.mean([rr[mk] for rr in rand_rows])) for mk in rand_rows[0]}

                # 2. PCA loading
                m_pca = select_channels_by_strategy(t_aniso, k_sel, "pca_loading")
                rec_res[fkey]["pca_loading"] = _eval_mask_kf(eng, t_aniso, p, H, m_pca, y_open, y_true, x_true, open_macro_rmse, u0, n_blocks)

                # 3. Gramian greedy
                m_gram = select_channels_by_strategy(t_aniso, k_sel, "gramian_greedy", horizon_blocks=6)
                res_gram = _eval_mask_kf(eng, t_aniso, p, H, m_gram, y_open, y_true, x_true, open_macro_rmse, u0, n_blocks)
                rec_res[fkey]["gramian_greedy"] = res_gram

                # Zero-leakage check on first record
                if idx == 0 and frac == 0.25 and np.any(~m_gram):
                    y_cor = y_std[: u0 + 1 + n_blocks * H].copy()
                    y_cor[u0 + 1 :, ~m_gram] += 1e6
                    eng.reset()
                    b1 = t_aniso.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
                    eng.reset()
                    b2 = b1.copy()
                    b1, _ = eng.assimilate_block(b1, y_std[u0 + 1 : u0 + 1 + H], obs_channel_mask=m_gram)
                    eng.reset()
                    b2, _ = eng.assimilate_block(b2, y_cor[u0 + 1 : u0 + 1 + H], obs_channel_mask=m_gram)
                    max_hidden_leak = max(max_hidden_leak, float(np.max(np.abs(b1.macro_mean - b2.macro_mean))))

                # 4. Static matched filter baseline on identical gramian_greedy mask (1-block lagged prediction y_{t-H} -> obs filter, matching KF causal 1-block predict horizon)
                # Static instantaneous projection at block t predicts y_t from masked y_t (static upper-bound baseline) or lagged y_{t-H}
                # We evaluate causal block-lagged y_true_shifted (predict block k from block k-1 endpoint observation) for fair causal forecast comparison!
                y_lag_src = y_std[u0 + 1 - H : u0 + 1 + (n_blocks - 1) * H]
                y_mf, _ = static_matched_filter_predict(p["chart"].components_, y_lag_src, m_gram)
                x_mf = p["chart"].project_std(y_mf)
                mf_obs_rmse = float(np.sqrt(np.mean((y_mf[:, m_gram] - y_true[:, m_gram]) ** 2)))
                mf_hid_rmse = float(np.sqrt(np.mean((y_mf[:, ~m_gram] - y_true[:, ~m_gram]) ** 2))) if np.any(~m_gram) else 0.0
                mf_mac_rmse = float(np.sqrt(np.mean((x_mf - x_true) ** 2)))
                m_tot = max(float(np.mean((x_true - np.mean(x_true, axis=0, keepdims=True)) ** 2)), 1e-12)
                rec_res[fkey]["matched_filter_static"] = {
                    "logdet_Wo_x": res_gram["logdet_Wo_x"],
                    "steady_riccati_trace_x": res_gram["steady_riccati_trace_x"],
                    "obs_rmse": mf_obs_rmse,
                    "hidden_rmse": mf_hid_rmse,
                    "open_loop_hidden_rmse": res_gram["open_loop_hidden_rmse"],
                    "macro_rmse": mf_mac_rmse,
                    "open_loop_macro_rmse": open_macro_rmse,
                    "macro_r2": float(1.0 - np.mean((x_mf - x_true) ** 2) / m_tot),
                }

            by_cohort[cname].append(rec_res)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out = {}
        for frac in OBS_FRACS:
            fkey = f"frac_{frac:.2f}"
            out[fkey] = {}
            for st in strategies:
                keys = list(rows[0][fkey][st].keys())
                out[fkey][st] = {mk: float(np.mean([r[fkey][st][mk] for r in rows])) for mk in keys}
        return out

    all_rows = [r for v in by_cohort.values() for r in v]
    summary = {**{c: _agg(v) for c, v in by_cohort.items()}, "ALL_41": _agg(all_rows)}
    a = summary["ALL_41"]

    for frac in OBS_FRACS:
        f = f"frac_{frac:.2f}"
        print(
            f"[D8.7] {f} | logdet R={a[f]['random']['logdet_Wo_x']:.2f} P={a[f]['pca_loading']['logdet_Wo_x']:.2f} G={a[f]['gramian_greedy']['logdet_Wo_x']:.2f} | "
            f"macro_rmse R={a[f]['random']['macro_rmse']:.3f} P={a[f]['pca_loading']['macro_rmse']:.3f} G={a[f]['gramian_greedy']['macro_rmse']:.3f} MF={a[f]['matched_filter_static']['macro_rmse']:.3f}",
            flush=True,
        )

    gates = {
        "zero_hidden_leakage_verified": bool(max_hidden_leak == 0.0),
        "gramian_achieves_highest_logdet_wo_all_fracs": bool(
            all(
                a[f"frac_{fr:.2f}"]["gramian_greedy"]["logdet_Wo_x"]
                >= a[f"frac_{fr:.2f}"]["pca_loading"]["logdet_Wo_x"] - 1e-9
                and a[f"frac_{fr:.2f}"]["pca_loading"]["logdet_Wo_x"]
                > a[f"frac_{fr:.2f}"]["random"]["logdet_Wo_x"]
                for fr in OBS_FRACS
            )
        ),
        "gramian_and_pca_beat_random_macro_rmse_all_fracs": bool(
            all(
                a[f"frac_{fr:.2f}"]["gramian_greedy"]["macro_rmse"] < a[f"frac_{fr:.2f}"]["random"]["macro_rmse"]
                and a[f"frac_{fr:.2f}"]["pca_loading"]["macro_rmse"] < a[f"frac_{fr:.2f}"]["random"]["macro_rmse"]
                for fr in OBS_FRACS
            )
        ),
        "gramian_competitive_or_better_than_pca_low_budget": bool(
            all(
                a[f"frac_{fr:.2f}"]["gramian_greedy"]["macro_rmse"]
                <= 1.02 * a[f"frac_{fr:.2f}"]["pca_loading"]["macro_rmse"]
                for fr in (0.10, 0.25)
            )
        ),
        "dynamical_kf_beats_static_matched_filter_macro_and_hidden": bool(
            all(
                a[f"frac_{fr:.2f}"]["gramian_greedy"]["macro_rmse"]
                < a[f"frac_{fr:.2f}"]["matched_filter_static"]["macro_rmse"]
                and a[f"frac_{fr:.2f}"]["gramian_greedy"]["hidden_rmse"]
                < a[f"frac_{fr:.2f}"]["matched_filter_static"]["hidden_rmse"]
                for fr in OBS_FRACS
            )
        ),
        "hidden_recovery_beats_open_loop_at_50pct": bool(
            a["frac_0.50"]["gramian_greedy"]["hidden_rmse"]
            < a["frac_0.50"]["gramian_greedy"]["open_loop_hidden_rmse"]
        ),
    }

    payload = {
        "schema": "magi_d.d8_7_partial_observation_recovery.v1",
        "firewall": "strict_dev_41_only",
        "elapsed_s": float(time.perf_counter() - t0),
        "max_hidden_leak": float(max_hidden_leak),
        "summary": summary,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted D8.7 in {payload['elapsed_s']:.1f}s | Gates ({sum(gates.values())}/{len(gates)}): {json.dumps(gates, indent=1)}")
    return payload


if __name__ == "__main__":
    run_benchmark()
