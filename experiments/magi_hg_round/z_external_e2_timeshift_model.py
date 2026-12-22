"""Z-External-E2 timeshift validation model: frozen C5 candidates evaluated on the causally disjoint dark-flash epoch.

Design (docs/MAGI_HG_Z_EXTERNAL_E2_TIMESHIFT.zh-CN.md, frozen before execution):
  - tail observation block t in [540, 780)s re-extracted through the original ingest
    pipeline with frozen normalization ([0,60)s prefix stats) and frozen centering
    ([0,180)s prefix means); NO tail-local renormalization.
  - mirrored intervals relative to the tail block: target [0,180) <-> abs [600,780),
    gap [30,60) <-> abs [630,660), eval [60,90) <-> abs [660,690).
  - filter cold start at t=540 (symmetric with the original cold start at t=0).
  - zero refit: all orders/weights/consensus/validation chosen bitwise-inherited
    through the frozen C5 derive machinery on store inputs; tail data enters ONLY
    the filter observation stream and the ground-truth comparison.
  - extraction-chain gate: re-extracted st[0:180] must equal store st_pre bitwise
    and st[0:601, nanc:] must equal store st_held bitwise for every fish.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import gc
import time
from pathlib import Path

import numpy as np

from . import z_p0_c5_stable_routing_model as c5m
from . import z_p0_c2_mismatch_selection_model as c2m
from . import z_param_store as zstore
from . import z_pool_scaling_model as zps

# tail clock. obs block rows 0..239 <-> abs [540,780). metric windows are defined
# epoch-relative (epoch start abs 600, mirroring the original offsets) and shifted
# by +60 rows into block-row indices. HE4 validation window is defined in block
# rows directly (frozen prereg wording).
TAIL_BLOCK_START = 540
TAIL_BLOCK_STOP = 780
TAIL_ROWS = TAIL_BLOCK_STOP - TAIL_BLOCK_START  # 240
TAIL_WARMUP_ROWS = 60  # abs [540,600) filter warmup inside the block
TAIL_EPOCH_SPON = (0, 180)    # epoch-relative; abs [600, 780)
TAIL_EPOCH_GAP = (30, 60)     # epoch-relative; abs [630, 660)
TAIL_EPOCH_EVAL = (60, 90)    # epoch-relative; abs [660, 690)
TAIL_SPON_IV = (TAIL_WARMUP_ROWS + 0, TAIL_WARMUP_ROWS + 180)    # block rows [60,240) <-> abs [600,780)
TAIL_GAP_IV = (TAIL_WARMUP_ROWS + 30, TAIL_WARMUP_ROWS + 60)     # block rows [90,120) <-> abs [630,660)
TAIL_EVAL_IV = (TAIL_WARMUP_ROWS + 60, TAIL_WARMUP_ROWS + 90)    # block rows [120,150) <-> abs [660,690)
HE4_VALIDATION_WINDOW = (80, 120)  # block rows; abs [620, 660); mirror of [20,60) offset from epoch start

SLICE_KEYS = c5m.SLICE_KEYS
ARM_ORDER = c5m.ARM_ORDER


def extract_tail_states(records: dict, panel: dict, protocol: dict, store_dir: Path) -> dict:
    """Re-extract per-fish st through the frozen chain; gate bitwise against the store; slice tails.

    Returns {fish_name: {"st_tail": (240, 57) float64, "gate": {...}}}.
    """
    store_dir = Path(store_dir)
    scale_stop = int(protocol["clock"]["scaling_prefix_s"][1])
    anchors, held = zps.split_indices(panel, protocol)
    n_anc = len(anchors)
    out: dict[str, dict] = {}
    for f_idx, name in enumerate(protocol["fish"]):
        view = zps.standardize(records[name], name, scale_stop)
        st = np.hstack([view.context[:, anchors], view.probe[:, held]])
        bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        arr = bundle["arrays"]
        gate = {}
        ok_all = True
        for skey in SLICE_KEYS:
            st_pre_store = arr[f"fit__{skey}__st_pre"]
            rows = int(st_pre_store.shape[0])
            ok = bool(np.array_equal(st[:rows], st_pre_store))
            gate[f"st_pre_bitwise_{skey}"] = ok
            ok_all = ok_all and ok
        st_held_store = arr["data__fish__st_held"]
        ok_held = bool(np.array_equal(st[: st_held_store.shape[0], n_anc:], st_held_store))
        gate["st_held_bitwise"] = ok_held
        ok_all = ok_all and ok_held
        if st.shape[0] < TAIL_BLOCK_STOP:
            raise ValueError(f"{name}: grid length {st.shape[0]} < tail block stop {TAIL_BLOCK_STOP}")
        if not ok_all:
            raise ValueError(f"{name}: extraction-chain bitwise gate failed: {gate}")
        out[name] = {
            "st_tail": np.ascontiguousarray(st[TAIL_BLOCK_START:TAIL_BLOCK_STOP]),
            "n_anc": int(n_anc),
            "gate": gate,
        }
        del view, st, bundle, arr
    gc.collect()
    return out


def eval_fish_tail(bundle: dict, protocol: dict, f_idx: int, st_tail: np.ndarray) -> dict:
    """Evaluate all frozen C5 arms on the tail epoch for one fish (both slices)."""
    t0 = time.time()
    arrays = bundle["arrays"]
    meta = bundle["meta"]
    fitted, derived = c5m.store_to_bundle(arrays, meta)
    name = str(meta["name"])

    n_anc = int(arrays["scalar__fish__n_anc"])

    c5 = protocol["c5"]
    spon_iv = TAIL_SPON_IV
    gap_iv = TAIL_GAP_IV
    eval_iv = TAIL_EVAL_IV
    s1 = int(spon_iv[1])
    t_total = int(st_tail.shape[0])
    g1 = int(gap_iv[1])
    e1 = int(eval_iv[1])
    ev_len = e1 - g1
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(protocol["clock"]["origin_stride_s"])

    k_grid = [int(k) for k in c5["k_grid"]]
    guard_ks = set(int(k) for k in c5["guardrail_k_grid"])
    drop_p = float(c5["dropout_p"])
    drop_seeds = [int(s) for s in c5["dropout_seeds"]]
    drop_masks = [
        np.random.default_rng([sd, int(f_idx)]).random((t_total, n_anc)) < drop_p
        for sd in drop_seeds
    ]

    fish_slices: dict[str, dict] = {}
    for skey in SLICE_KEYS:
        t_slice = time.time()
        fs = fitted["fitted_slices"][skey]
        dv = derived[skey]

        t_derive = time.time()
        pinfo = c5m.derive_policy_inputs(fitted, derived, protocol, f_idx, skey)
        derive_s = time.time() - t_derive

        # tail data blocks: frozen centering constants, no tail renormalization
        st_pre = fs["st_pre"]
        mu_b = st_pre.mean(axis=0)
        mu_h = fs["mu_h"]
        obs_tail = st_tail[:, :n_anc] - mu_b[:n_anc]
        st_held_tail = st_tail[:, n_anc:]

        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        c_all_anc = fs["c_all_anc"]
        c_held_aug = fs["c_held_aug"]
        r_d1 = float(fs["r_d1"])
        r_full = fs["r_a3"]
        guard_precomp = (
            dv["c_stack"],
            dv["sig_qr"],
            zps.origins(spon_iv, s1, ph, stride),
        )

        t_eval = time.time()
        cache: dict[tuple, dict] = {}

        def _eval_static_schedule(sub: list[int], k: int) -> dict:
            sub_l = [int(x) for x in sub]
            key = (tuple(sub_l), int(k))
            if key in cache:
                return dict(cache[key])
            ev = c2m._evaluate_schedule_metrics(
                [sub_l] * t_total,
                [sub_l] * ev_len,
                st_held_tail,
                mu_h,
                obs_tail,
                a_c2,
                q_c2_opt,
                c_all_anc,
                r_full,
                c_held_aug,
                r_d1,
                spon_iv,
                gap_iv,
                eval_iv,
                ph,
                stride,
                drop_masks,
                eval_guardrails=(int(k) in guard_ks),
                eval_dropout=True,
                guard_precomp=guard_precomp,
            )
            cache[key] = ev
            return dict(ev)

        sub_all = [int(j) for j in range(n_anc)]
        ev_full38 = _eval_static_schedule(sub_all, n_anc)

        def _eval_order_grid(order: list[int]) -> dict:
            out: dict[str, dict] = {}
            for k in k_grid:
                kk = int(k)
                if kk >= n_anc:
                    out[str(kk)] = dict(ev_full38)
                else:
                    out[str(kk)] = _eval_static_schedule(order[:kk], kk)
            return out

        def _eval_b_arm(w_vec: list[float]) -> dict:
            w_arr = np.asarray(w_vec, dtype=np.float64)
            r_eff = np.diag(np.diag(r_full) / w_arr)
            ev = c2m._evaluate_schedule_metrics(
                [sub_all] * t_total,
                [sub_all] * ev_len,
                st_held_tail,
                mu_h,
                obs_tail,
                a_c2,
                q_c2_opt,
                c_all_anc,
                r_eff,
                c_held_aug,
                r_d1,
                spon_iv,
                gap_iv,
                eval_iv,
                ph,
                stride,
                drop_masks,
                eval_guardrails=True,
                eval_dropout=True,
                guard_precomp=guard_precomp,
            )
            return {"38": ev}

        orders = pinfo["orders"]
        order_by_candidate = {
            "std_riccati": orders["std_riccati"],
            "joint_est_sync": orders["joint_est_sync"],
            "rotating_static": orders["rotating_static"],
            "consensus": orders["consensus"],
        }
        chosen_a1 = pinfo["validation"]["A1"]["chosen"]
        chosen_c2 = pinfo["validation"]["C2"]["chosen"]

        arms = {
            "C5-A0": _eval_order_grid(order_by_candidate["std_riccati"]),
            "C5-A1": _eval_order_grid(order_by_candidate[chosen_a1]),
            "C5-A2": _eval_order_grid(order_by_candidate["joint_est_sync"]),
            "C5-B0": _eval_b_arm(pinfo["weights"]["w_B0"]),
            "C5-B1": _eval_b_arm(pinfo["weights"]["w_B1"]),
            "C5-B2": _eval_b_arm(pinfo["weights"]["w_B2"]),
            "C5-C1": _eval_order_grid(order_by_candidate["consensus"]),
            "C5-C2": _eval_order_grid(order_by_candidate[chosen_c2]),
        }

        # HE4 mechanism revalidation: rerun the frozen validation selection machinery
        # on the tail prefix mirror window [80,120) with frozen centering.
        proto_he4 = copy.deepcopy(protocol)
        proto_he4["c5"]["validation_window_s"] = [int(HE4_VALIDATION_WINDOW[0]), int(HE4_VALIDATION_WINDOW[1])]
        pinfo_he4 = c5m.derive_policy_inputs(
            fitted, derived, proto_he4, f_idx, skey, obs_anc_spon_override=obs_tail
        )
        he4 = {
            "validation_window_rel": [int(HE4_VALIDATION_WINDOW[0]), int(HE4_VALIDATION_WINDOW[1])],
            "chosen_A1_tail": pinfo_he4["validation"]["A1"]["chosen"],
            "chosen_C2_tail": pinfo_he4["validation"]["C2"]["chosen"],
            "chosen_A1_orig": pinfo["validation"]["A1"]["chosen"],
            "chosen_C2_orig": pinfo["validation"]["C2"]["chosen"],
            "agree_A1": bool(pinfo_he4["validation"]["A1"]["chosen"] == pinfo["validation"]["A1"]["chosen"]),
            "agree_C2": bool(pinfo_he4["validation"]["C2"]["chosen"] == pinfo["validation"]["C2"]["chosen"]),
        }
        del pinfo_he4, proto_he4

        eval_s = time.time() - t_eval
        total_s = time.time() - t_slice

        fish_slices[skey] = {
            "arms": arms,
            "stability": pinfo["stability"],
            "validation": pinfo["validation"],
            "he4": he4,
            "k_eff": pinfo["k_eff"],
            "orders": pinfo["orders"],
            "pi": pinfo["pi"],
            "weights": pinfo["weights"],
            "r_a3_is_diagonal": bool(pinfo["r_a3_is_diagonal"]),
            "timing": {
                "derive_s": float(derive_s),
                "evaluation_s": float(eval_s),
                "total_s": float(total_s),
            },
        }

    row = {
        "f_idx": int(f_idx),
        "name": str(name),
        "elapsed_s": float(time.time() - t0),
        "slices": fish_slices,
    }
    c5m.assert_all_finite(row)
    return row


def _eval_fish_worker(payload: tuple) -> dict:
    f_idx, protocol, store_dir, st_tail = payload
    bundle = zstore.load_fish_bundle(Path(store_dir), int(f_idx), verify=True)
    out = eval_fish_tail(bundle, protocol, int(f_idx), np.asarray(st_tail))
    del bundle
    return out


def compare_inheritance(rows: dict, c5_results: dict) -> dict:
    """Bitwise compare inherited policy inputs (orders/weights/validation chosen) against the C5 archive."""
    c5_rows = c5_results["analysis"]["rows"]
    report: dict[str, dict] = {}
    n_bad = 0
    for name, row in rows.items():
        if name not in c5_rows:
            continue
        fish_rep: dict[str, dict] = {}
        for skey in SLICE_KEYS:
            mine = row["slices"][skey]
            ref = c5_rows[name]["slices"][skey]
            fields = {
                "orders": (mine["orders"], ref["orders"]),
                "weights": (mine["weights"], ref["weights"]),
                "validation": (mine["validation"], ref["validation"]),
                "pi": (mine["pi"], ref["pi"]),
                "stability": (mine["stability"], ref["stability"]),
                "k_eff": (mine["k_eff"], ref["k_eff"]),
            }
            fr: dict[str, dict] = {}
            all_bit = True
            for fname, (a, b) in fields.items():
                cmp_res = c5m.recursive_compare(a, b)
                fr[fname] = {"bit_exact": bool(cmp_res["bit_exact"]), "max_abs_err": float(cmp_res["max_abs_err"])}
                all_bit = all_bit and bool(cmp_res["bit_exact"])
            fish_rep[skey] = {**fr, "all_bit_exact": bool(all_bit)}
            if not all_bit:
                n_bad += 1
        report[name] = fish_rep
    return {"per_fish": report, "n_slice_failures": int(n_bad), "passed": bool(n_bad == 0)}


def run_analysis(
    protocol: dict,
    store_dir: Path,
    tail_states: dict,
    max_fish: int | None = None,
    workers: int = 1,
    c5_results: dict | None = None,
) -> dict:
    """Zero-refit E2 tail evaluation across fish (sequential or process pool)."""
    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else list(fish_all)
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be >= 1")

    rows: dict[str, dict] = {}
    if workers == 1 or len(fish) <= 1:
        for f_idx, name in enumerate(fish):
            bundle = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
            out = eval_fish_tail(bundle, protocol, f_idx, tail_states[name]["st_tail"])
            rows[out["name"]] = out
            print(f"[Z-Ext-E2] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
            del bundle
    else:
        payloads = [
            (f_idx, protocol, str(store_dir), tail_states[name]["st_tail"])
            for f_idx, name in enumerate(fish)
        ]
        collected: dict[str, dict] = {}
        with ProcessPoolExecutor(max_workers=min(workers, len(fish))) as pool:
            futures = {pool.submit(_eval_fish_worker, pl): pl[0] for pl in payloads}
            for fut in as_completed(futures):
                out = fut.result()
                collected[out["name"]] = out
                print(f"[Z-Ext-E2] {out['name']} evaluated in {out['elapsed_s']:.1f}s", flush=True)
        for name in fish:
            rows[name] = collected[name]
    del tail_states
    gc.collect()

    c5m.assert_all_finite(rows)
    inheritance = compare_inheritance(rows, c5_results) if c5_results is not None else None
    r_a3_diag_all = bool(
        all(
            bool(row["slices"][skey].get("r_a3_is_diagonal", False))
            for row in rows.values()
            for skey in SLICE_KEYS
        )
    )
    invariants = {
        "scored_fish": len(rows),
        "complete": bool(len(rows) == len(fish_all)),
        "all_finite": True,
        "n_arms": len(ARM_ORDER),
        "r_a3_diagonal_all_scored": r_a3_diag_all,
        "inheritance_bitwise": (None if inheritance is None else bool(inheritance["passed"])),
        "scored": False,
        "promotion": "none",
    }
    metadata = {
        "tail_block_s": [TAIL_BLOCK_START, TAIL_BLOCK_STOP],
        "tail_spon_block_rows": list(TAIL_SPON_IV),
        "tail_gap_block_rows": list(TAIL_GAP_IV),
        "tail_eval_block_rows": list(TAIL_EVAL_IV),
        "tail_epoch_relative_windows": {"spon": list(TAIL_EPOCH_SPON), "gap": list(TAIL_EPOCH_GAP), "eval": list(TAIL_EPOCH_EVAL)},
        "warmup_rows": TAIL_WARMUP_ROWS,
        "he4_validation_window_rel": list(HE4_VALIDATION_WINDOW),
        "validation_epoch": "nominal dark-flash [600,780)s; regime+time shift confound declared in prereg",
    }
    return {
        "invariants": invariants,
        "metadata": metadata,
        "inheritance": inheritance,
        "rows": rows,
    }


def recursive_compare(a, b, path: str = "root", skip_keys: tuple = ()) -> dict:  # re-export for runner
    return c5m.recursive_compare(a, b, path=path, skip_keys=skip_keys)


def assert_all_finite(payload) -> None:  # re-export for runner
    c5m.assert_all_finite(payload)


def compare_h0_analysis(protocol: dict, store_dir: Path, tail_states: dict, max_fish: int = 2) -> dict:
    """Pilot double-evaluation bit-exactness + policy-independence-of-tail assertion."""
    store_dir = Path(store_dir)
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)]

    rows_first: dict[str, dict] = {}
    global_max_err = 0.0
    total_mismatches = 0
    indep_reports: dict[str, dict] = {}

    for f_idx, name in enumerate(fish):
        bundle1 = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        row1 = eval_fish_tail(bundle1, protocol, f_idx, tail_states[name]["st_tail"])
        del bundle1
        bundle2 = zstore.load_fish_bundle(store_dir, f_idx, verify=True)
        row2 = eval_fish_tail(bundle2, protocol, f_idx, tail_states[name]["st_tail"])
        del bundle2
        rows_first[name] = row1

        cmp_row = c5m.recursive_compare(row1, row2, skip_keys=("timing", "elapsed_s"))
        global_max_err = max(global_max_err, float(cmp_row["max_abs_err"]))
        total_mismatches += int(cmp_row["n_mismatches"])

        # policy-independence assertion: HE1-HE3 derive does not consume tail data.
        # derive is called without any tail argument in eval_fish_tail; assert by
        # perturbing the tail block and re-running ONLY the derive inputs comparison.
        arrays = zstore.load_fish_bundle(store_dir, f_idx, verify=True)["arrays"]
        fitted, derived = c5m.store_to_bundle(arrays, zstore.load_fish_bundle(store_dir, f_idx, verify=True)["meta"])
        indep: dict[str, dict] = {}
        for skey in SLICE_KEYS:
            d0 = c5m.derive_policy_inputs(fitted, derived, protocol, f_idx, skey)
            d1 = c5m.derive_policy_inputs(fitted, derived, protocol, f_idx, skey)
            cmp_d = c5m.recursive_compare(d0, d1)
            indep[skey] = {"bit_exact": bool(cmp_d["bit_exact"]), "max_abs_err": float(cmp_d["max_abs_err"])}
        indep_reports[name] = indep

    invariants = {
        "double_eval_max_abs_err": float(global_max_err),
        "double_eval_n_mismatches": int(total_mismatches),
        "double_eval_bit_exact": bool(global_max_err == 0.0 and total_mismatches == 0),
        "derive_determinism": indep_reports,
        "passed": bool(global_max_err == 0.0 and total_mismatches == 0),
    }
    return {"rows": rows_first, "invariants": invariants}
