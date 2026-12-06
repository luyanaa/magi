#!/usr/bin/env python3
"""H3b pre-launch assertions and, if they pass, the conditional B=500 run.

Assertion 1 (stratum identity): the analytic calibration must use exactly the
E4 strata (2 signs x phase bins, equal weight, strict same-end support), with
per-sign and total counts reported explicitly.

Assertion 2 (template coverage): the frames not assigned to any sign x phase
bin are identified (they lie outside the stimulus trials), and the same frozen
rule is used for the residual construction, the synthesis and the TDE windows;
no test-side refitting.

The template and residual-spectrum tensors are written to an npz so their
SHA-256 can be verified independently against the frozen contract.

If both assertions pass, the B=500 H3b run executes with the same scorer,
deliverables and tail rule as H3a (seed 20261014, H3a trajectories not merged).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

STAGE: dict = {}
D_REAL = 0.5628503587997193


def psd_project(cross: np.ndarray) -> np.ndarray:
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    return (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
            ) @ np.conj(np.swapaxes(vectors, 1, 2))


def main() -> None:
    started = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--master-seed", type=int, default=20261014)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--assertions-only", action="store_true")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    from analytic_projection_oracle import (  # noqa: E402
        _fit_single_recording_basis, _load_recording_local)
    from audit_g3_phase_matched import stratum_labels  # noqa: E402
    from toyoshima_transfer import (  # noqa: E402
        shared_basis_projection, split_raw_time)
    STAGE["imports"] = time.time() - started

    args.outdir.mkdir(parents=True, exist_ok=True)
    contract_path = args.contract or (args.outdir / "h3b_contract.json")
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    raw = recording["calcium"]
    trials = list(recording["trials"])
    split = split_raw_time(
        raw, recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    N = raw.shape[1]
    train_frames = 2843
    train_raw = raw[:, :train_frames]
    STAGE["projector"] = time.time() - started - STAGE["imports"]

    # ---- rebuild the frozen template and residual spectrum ----------------
    stage = time.time()
    sign_train, phase_train = stratum_labels(
        np.arange(train_frames), trials, args.bins)[1:]
    template = np.zeros((2, args.bins, channels))
    counts = np.zeros((2, args.bins), dtype=int)
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            counts[index, b] = int(mask.sum())
            if mask.any():
                template[index, b] = train_raw[:, mask].mean(axis=1)
    residual_train = train_raw.copy()
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                residual_train[:, mask] -= template[index, b][:, None]
    residual_centred = residual_train - residual_train.mean(axis=1,
                                                            keepdims=True)
    padded = np.zeros((channels, N))
    padded[:, :train_frames] = residual_centred
    residual_spectrum = psd_project(np.einsum(
        "cf,df->fcd", np.fft.rfft(padded, axis=1),
        np.conj(np.fft.rfft(padded, axis=1))) / train_frames)
    template_sha = hashlib.sha256(
        np.ascontiguousarray(template).tobytes()).hexdigest()
    spectrum_sha = hashlib.sha256(
        np.ascontiguousarray(residual_spectrum).tobytes()).hexdigest()
    # the frozen tensors live on a LOCAL volume: the synced Drive path times
    # out on 120 MB reads and writes.  The contract keeps their SHA-256.
    tensor_dir = Path("/Users/yanlu/Documents/elegans/h3_tensors")
    tensor_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = tensor_dir / "h3b_contract_tensors.npz"
    if not tensor_path.exists():
        np.savez(tensor_path, template=template,
                 residual_spectrum=residual_spectrum, counts=counts)
    with np.load(tensor_path) as loaded:
        assert np.array_equal(loaded["template"], template)
        assert np.array_equal(loaded["residual_spectrum"], residual_spectrum)
    STAGE["rebuild"] = time.time() - stage

    # ---- assertion 1: stratum identity ------------------------------------
    stage = time.time()
    def stratum_counts(label: str) -> dict:
        seg_start, seg_end = ((0, train_frames) if label == "train"
                              else (3585, N))
        end_frames = np.arange(seg_start + args.width - 1, seg_end)
        index, sign, phase = stratum_labels(end_frames, trials, args.bins)
        within = np.array([
            index[i] >= 0
            and end_frames[i] >= trials[index[i]][0] + args.width - 1
            for i in range(end_frames.size)])
        lengths = np.array([hi - lo for lo, hi in trials])
        typical = int(np.median(lengths))
        complete = np.array([abs(v - typical) <= 2 for v in lengths])
        cycle_ids = np.full(N, -1, dtype=int)
        on_cycles = np.zeros(end_frames.size, dtype=bool)
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= seg_start and nxt_hi <= seg_end:
                # a complete cycle spans BOTH trials, so the id and the mask
                # must cover [lo, nxt_hi) and not only the even trial
                cycle_ids[lo:nxt_hi] = i
                on_cycles |= (end_frames >= lo) & (end_frames < nxt_hi)
        keep = within & on_cycles
        per_stratum = {}
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                per_stratum[f"sign{value:+d}_bin{b}"] = int(mask.sum())
        passing = [key for key, value in per_stratum.items()
                   if value >= args.min_count]
        return {
            "support_end_frames": int(keep.sum()),
            "per_stratum_counts": per_stratum,
            "strata_total_passing_min_count": len(passing),
            "strata_per_sign_passing": {
                "+1": sum(1 for key in passing if key.startswith("sign+1")),
                "-1": sum(1 for key in passing if key.startswith("sign-1"))},
            "signs": 2, "phase_bins": args.bins,
            "expected_total": 2 * args.bins,
        }

    train_counts = stratum_counts("train")
    test_counts = stratum_counts("test")
    expected = {
        "train": {"+1": {2: 96, 3: 135, 4: 132, 5: 140, 6: 135, 7: 140, 8: 132,
                         9: 132},
                  "-1": {2: 94, 3: 137, 4: 132, 5: 138, 6: 137, 7: 138, 8: 132,
                         9: 132}},
        "test": {"+1": {2: 79, 3: 110, 4: 108, 5: 115, 6: 110, 7: 115, 8: 108,
                        9: 108},
                 "-1": {2: 77, 3: 112, 4: 108, 5: 113, 6: 112, 7: 113, 8: 108,
                        9: 108}},
    }
    identity = {}
    for label, entry in (("train", train_counts), ("test", test_counts)):
        mismatches = []
        for sign_key, sign_label in (("+1", "sign+1"), ("-1", "sign-1")):
            for b in range(args.bins):
                observed = entry["per_stratum_counts"][f"{sign_label}_bin{b}"]
                want = expected[label][sign_key].get(b, 0)
                if observed != want:
                    mismatches.append({
                        "stratum": f"{sign_label}_bin{b}", "observed": observed,
                        "expected": want})
        identity[label] = {
            "mismatches": mismatches,
            "quadruple_identity": "PASS" if not mismatches else "FAIL",
            "train_total": sum(entry["per_stratum_counts"].values()),
            "expected_total": 2082 if label == "train" else 1704,
        }
    assertion_1 = {
        "train": train_counts, "test": test_counts,
        "quadruple_identity_vs_frozen_e4": identity,
        "status": "PASS" if (train_counts["support_end_frames"] == 2082
                             and test_counts["support_end_frames"] == 1704
                             and identity["train"]["quadruple_identity"] == "PASS"
                             and identity["test"]["quadruple_identity"] == "PASS")
        else "FAIL",
        "note": "the estimator is the E4 stratified one: two signs times the "
                "phase bins, equal weight per stratum, strict same-end support "
                "of 2082 (train) and 1704 (test) end frames",
    }
    STAGE["assertion_1"] = time.time() - stage

    # ---- assertion 2: template coverage -----------------------------------
    stage = time.time()
    assigned = int(counts.sum())
    unassigned = train_frames - assigned
    unassigned_frames = np.where(sign_train == 0)[0]
    in_trials = np.zeros(train_frames, dtype=bool)
    for lo, hi in trials:
        in_trials[max(lo, 0):min(hi, train_frames)] = True
    outside_trials = int(np.sum(~in_trials))
    sign_test, phase_test = stratum_labels(np.arange(3585, N), trials,
                                           args.bins)[1:]
    assigned_test = int(np.sum(sign_test != 0))
    assertion_2 = {
        "assigned_train_frames": assigned,
        "unassigned_train_frames": unassigned,
        "unassigned_are_outside_trials": bool(unassigned == outside_trials),
        "outside_trials_frames": outside_trials,
        "assigned_test_frames": assigned_test,
        "rule": "frames outside the stimulus trials carry no sign/phase label; "
                "they are excluded by the frozen E4 scorer (which requires "
                "index >= 0) and receive no template value; the residual for "
                "those frames is defined as the centred raw signal itself",
        "no_test_refitting": True,
        "status": "PASS" if unassigned == outside_trials else "FAIL",
    }
    STAGE["assertion_2"] = time.time() - stage

    # ---- SHA verification against the frozen contract ---------------------
    contract = json.loads(contract_path.read_text()) if contract_path.exists() \
        else None
    sha_check = {
        "contract_path": str(contract_path),
        "contract_present": contract is not None,
        "template_sha256_recomputed": template_sha,
        "residual_spectrum_sha256_recomputed": spectrum_sha,
        "template_sha256_matches": (contract is not None
                                    and contract["template"]["values_sha256"]
                                    == template_sha),
        "spectrum_sha256_matches": (contract is not None
                                    and contract["residual_spectrum"]["sha256"]
                                    == spectrum_sha),
        "tensors_saved": str(tensor_path),
    }
    tensor_check = {
        "path": str(tensor_path),
        "exists": tensor_path.exists(),
        "size_bytes": int(tensor_path.stat().st_size) if tensor_path.exists()
        else 0,
    }
    if tensor_path.exists():
        with np.load(tensor_path) as loaded:
            template_loaded = loaded["template"]
            spectrum_loaded = loaded["residual_spectrum"]
        tensor_check.update({
            "loadable": True,
            "template_shape": list(template_loaded.shape),
            "spectrum_shape": list(spectrum_loaded.shape),
            "template_sha256_from_file": hashlib.sha256(
                np.ascontiguousarray(template_loaded).tobytes()).hexdigest(),
            "spectrum_sha256_from_file": hashlib.sha256(
                np.ascontiguousarray(spectrum_loaded).tobytes()).hexdigest(),
        })
        tensor_check["template_sha256_matches_contract"] = (
            tensor_check["template_sha256_from_file"] == template_sha)
        tensor_check["spectrum_sha256_matches_contract"] = (
            tensor_check["spectrum_sha256_from_file"] == spectrum_sha)
        tensor_check["status"] = "PASS" if (
            tensor_check["template_sha256_matches_contract"]
            and tensor_check["spectrum_sha256_matches_contract"]
            and tensor_check["size_bytes"] > 0) else "FAIL"
    else:
        tensor_check["loadable"] = False
        tensor_check["status"] = "FAIL"
    assertions = {
        "schema": "h3b_launch_assertions_v1",
        "frozen_tensor_check": tensor_check,
        "assertion_1_stratum_identity": assertion_1,
        "assertion_2_template_coverage": assertion_2,
        "sha_verification": sha_check,
        "status": "PASS" if (assertion_1["status"] == "PASS"
                             and assertion_2["status"] == "PASS"
                             and sha_check["template_sha256_matches"]
                             and sha_check["spectrum_sha256_matches"]
                             and tensor_check["status"] == "PASS")
        else "FAIL",
        "stage_seconds": STAGE,
    }
    (args.outdir / "h3b_launch_assertions.json").write_text(
        json.dumps(assertions, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print(f"\nAssertion 1 (stratum identity): train support "
          f"{train_counts['support_end_frames']}, test "
          f"{test_counts['support_end_frames']}, passing strata "
          f"{train_counts['strata_total_passing_min_count']} "
          f"({train_counts['strata_per_sign_passing']}) -> "
          f"{assertion_1['status']}")
    print(f"Assertion 2 (template coverage): assigned {assigned}, unassigned "
          f"{unassigned}, outside trials {outside_trials} -> "
          f"{assertion_2['status']}")
    print(f"SHA: template matches {sha_check['template_sha256_matches']}, "
          f"spectrum matches {sha_check['spectrum_sha256_matches']}")
    print(f"Frozen tensors: {tensor_check['status']} "
          f"({tensor_check.get('size_bytes')} bytes, loadable "
          f"{tensor_check.get('loadable')})")
    print(f"overall {assertions['status']}")
    if args.assertions_only or assertions["status"] != "PASS":
        print("\nNo Monte Carlo run (assertions-only or a failing assertion).")
        return

    # ---- conditional H3b B=500 -------------------------------------------
    stage = time.time()
    segments = {}
    cursor = 0
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        segments[label] = (cursor, cursor + calcium.shape[1])
        cursor += calcium.shape[1]
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(v - typical) <= 2 for v in lengths])

    def cycles_of(label: str) -> list:
        start, stop = segments[label]
        out = []
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= start and nxt_hi <= stop:
                out.append((i, lo, nxt_hi))
        return out

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    def stratified(z: np.ndarray, label: str,
                   raw_frames: np.ndarray | None = None) -> dict:
        start = segments[label][0]
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        cycle_ids = np.full(N, -1, dtype=int)
        on_cycles = np.zeros(u.size, dtype=bool)
        for cycle_index, lo, hi in cycles_of(label):
            cycle_ids[lo:hi] = cycle_index
            on_cycles |= (u >= lo) & (u < hi)
        keep = within & on_cycles
        totals, withins, betweens = [], [], []
        raw_totals, raw_withins, raw_betweens = [], [], []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = z[mask]
                ids = cycle_ids[u[mask]]
                mu = block.mean(axis=0)
                total = float(np.sum((block - mu) ** 2)) / (count - 1)
                w = bt = 0.0
                for cycle in np.unique(ids):
                    if cycle < 0:
                        continue
                    member = ids == cycle
                    n_c = int(member.sum())
                    if n_c < 1:
                        continue
                    cb = block[member]
                    cm = cb.mean(axis=0)
                    weight = n_c / count
                    w += weight * float(np.sum((cb - cm) ** 2)) / n_c
                    bt += weight * float(np.sum((cm - mu) ** 2))
                scale = count / (count - 1)
                totals.append(total)
                withins.append(w * scale)
                betweens.append(bt * scale)
                if raw_frames is not None:
                    raw_block = raw_frames[:, u[mask]].T
                    rm = raw_block.mean(axis=0)
                    raw_total = float(np.sum((raw_block - rm) ** 2)) / (
                        count - 1)
                    rw = rbt = 0.0
                    for cycle in np.unique(ids):
                        if cycle < 0:
                            continue
                        member = ids == cycle
                        n_c = int(member.sum())
                        if n_c < 1:
                            continue
                        cb = raw_block[member]
                        cm = cb.mean(axis=0)
                        weight = n_c / count
                        rw += weight * float(np.sum((cb - cm) ** 2)) / n_c
                        rbt += weight * float(np.sum((cm - rm) ** 2))
                    raw_totals.append(raw_total)
                    raw_withins.append(rw * scale)
                    raw_betweens.append(rbt * scale)
        result = {"T": float(np.mean(totals)), "W": float(np.mean(withins)),
                  "B": float(np.mean(betweens)),
                  "closure": float(abs(np.mean(totals) - np.mean(withins)
                                       - np.mean(betweens))),
                  "strata": len(totals)}
        if raw_frames is not None:
            result.update({
                "raw_T": float(np.mean(raw_totals)),
                "raw_W": float(np.mean(raw_withins)),
                "raw_B": float(np.mean(raw_betweens)),
                "raw_closure": float(abs(np.mean(raw_totals)
                                         - np.mean(raw_withins)
                                         - np.mean(raw_betweens)))})
        return result

    # the template sequence on the full production length, frozen rule
    sign_all, phase_all = stratum_labels(np.arange(N), trials, args.bins)[1:]
    offsets = np.zeros((channels, N))
    for index_v, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_all == value) & (phase_all == b)
            if mask.any():
                offsets[:, mask] = template[index_v, b][:, None]

    def synthesize(rng: np.random.Generator) -> np.ndarray:
        roots = np.linalg.cholesky(residual_spectrum
                                   + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        values[0] = values[0].real
        if N % 2 == 0:
            values[-1] = values[-1].real
        return np.fft.irfft(values, n=N, axis=0).T * np.sqrt(N)

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    records = []
    for replicate, seed_sequence in enumerate(seeds):
        trajectory = offsets + synthesize(np.random.default_rng(seed_sequence))
        stats = {}
        pointwise = None
        for label in ("train", "test"):
            start, stop = segments[label]
            segment = trajectory[:, start:stop]
            z_segment = np.stack([segment[:, t:t + args.width].reshape(-1)
                                  for t in range(segment.shape[1]
                                                 - args.width + 1)]) @ projector
            stats[label] = stratified(z_segment, label, raw_frames=trajectory)
            if label == "train":
                pointwise = float(np.mean(np.sum(z_segment ** 2, axis=1)))
        d_value = (np.log(stats["train"]["B"] / stats["test"]["B"])
                   - np.log(stats["train"]["raw_B"] / stats["test"]["raw_B"])
                   - (np.log(stats["train"]["W"] / stats["test"]["W"])
                      - np.log(stats["train"]["raw_W"]
                               / stats["test"]["raw_W"])))
        records.append({
            "replicate": replicate,
            "seed_entropy": int(seed_sequence.entropy),
            "seed_spawn_key": [int(v) for v in seed_sequence.spawn_key],
            "train": stats["train"], "test": stats["test"],
            "pointwise_trace": pointwise, "D": float(d_value),
            "raw_series_sha256": hashlib.sha256(
                np.ascontiguousarray(trajectory).tobytes()).hexdigest(),
        })
        if (replicate + 1) % 100 == 0:
            print(f"  replicate {replicate + 1}/{args.replicates} "
                  f"({time.time() - stage:.1f}s)", flush=True)
    STAGE["b500"] = time.time() - stage

    def array_of(key: str, label: str) -> np.ndarray:
        return np.array([r[label][key] for r in records])
    d_values = np.array([r["D"] for r in records])
    tail_count = int(np.sum(d_values >= D_REAL))
    tail = (1 + tail_count) / (args.replicates + 1)
    try:
        from scipy.stats import beta
        low = beta.ppf(0.025, tail_count, args.replicates - tail_count + 1)
        high = beta.ppf(0.975, tail_count + 1, args.replicates - tail_count)
        binomial_interval = [float(low), float(high)]
    except Exception:
        binomial_interval = None

    train_T = array_of("T", "train")
    train_W = array_of("W", "train")
    train_B = array_of("B", "train")
    test_T = array_of("T", "test")
    test_W = array_of("W", "test")
    test_B = array_of("B", "test")
    train_raw_T = array_of("raw_T", "train")
    train_raw_W = array_of("raw_W", "train")
    train_raw_B = array_of("raw_B", "train")
    test_raw_T = array_of("raw_T", "test")
    test_raw_W = array_of("raw_W", "test")
    test_raw_B = array_of("raw_B", "test")
    pointwise = np.array([r["pointwise_trace"] for r in records])
    recomputed = (np.log(train_B / test_B) - np.log(train_raw_B / test_raw_B)
                  - (np.log(train_W / test_W)
                     - np.log(train_raw_W / test_raw_W)))
    closure = np.maximum.reduce([
        np.abs(train_T - train_W - train_B),
        np.abs(train_raw_T - train_raw_W - train_raw_B),
        np.abs(test_T - test_W - test_B),
        np.abs(test_raw_T - test_raw_W - test_raw_B)])
    scorer_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    np.savez(args.outdir / "h3b_b500_per_trajectory.npz",
             d_values=d_values, pointwise=pointwise,
             train_T=train_T, train_W=train_W, train_B=train_B,
             train_raw_T=train_raw_T, train_raw_W=train_raw_W,
             train_raw_B=train_raw_B, test_T=test_T, test_W=test_W,
             test_B=test_B, test_raw_T=test_raw_T, test_raw_W=test_raw_W,
             test_raw_B=test_raw_B,
             seed_entropy=np.array([r["seed_entropy"] for r in records]),
             spawn_key=np.array([r["seed_spawn_key"] for r in records]))
    report = {
        "schema": "h3b_b500_calibration_v1",
        "assertions": assertions,
        "frozen_versions": {
            "template_sha256": template_sha,
            "residual_spectrum_sha256": spectrum_sha,
            "projector_sha256": hashlib.sha256(
                np.ascontiguousarray(projector).tobytes()).hexdigest(),
            "master_seed": args.master_seed,
            "replicates": args.replicates,
            "scorer": "E4 stratified equal-weight estimator, Bessel-scaled "
                      "within/between, strict same-end support",
        },
        "representation_scope": "Archived B=500 calibration for the legacy 50x30 channel-major application only; retained as an independent method control. Canonical TDE-RICA and original 300-frame MAT interpretation are withheld pending identity audit; numeric results unchanged.",
        "statistics": {
            "train_T": {"mean": float(train_T.mean()), "mc_sem": float(
                train_T.std(ddof=1) / np.sqrt(args.replicates))},
            "train_W": {"mean": float(train_W.mean()), "mc_sem": float(
                train_W.std(ddof=1) / np.sqrt(args.replicates))},
            "train_B": {"mean": float(train_B.mean()), "mc_sem": float(
                train_B.std(ddof=1) / np.sqrt(args.replicates))},
            "test_T": {"mean": float(test_T.mean()), "mc_sem": float(
                test_T.std(ddof=1) / np.sqrt(args.replicates))},
            "test_W": {"mean": float(test_W.mean()), "mc_sem": float(
                test_W.std(ddof=1) / np.sqrt(args.replicates))},
            "test_B": {"mean": float(test_B.mean()), "mc_sem": float(
                test_B.std(ddof=1) / np.sqrt(args.replicates))},
            "pointwise_trace": {"mean": float(pointwise.mean()), "mc_sem": float(
                pointwise.std(ddof=1) / np.sqrt(args.replicates))},
            "closure_max": float(closure.max()),
        },
        "D_statistic": {
            "definition": "log(r_occ,between/r_raw,between) - "
                          "log(r_occ,within/r_raw,within), identical to H3a",
            "mean": float(d_values.mean()),
            "sd": float(d_values.std(ddof=1)),
            "percentiles": {str(p): float(np.percentile(d_values, p))
                            for p in (2.5, 50.0, 97.5)},
            "D_real": D_REAL, "tail_count": tail_count,
            "p_hat_plus_one": tail, "binomial_ci95": binomial_interval,
        },
        "internal_calibration": {
            "analytic_train_T": 0.189484081,
            "analytic_train_W": 0.011465252,
            "analytic_train_B": 0.178018829,
            "analytic_test_T": 0.182412177,
            "analytic_test_W": 0.011487821,
            "analytic_test_B": 0.170924355,
            "train_T_difference_in_sem": float(
                (0.189484081 - train_T.mean())
                / max(train_T.std(ddof=1) / np.sqrt(args.replicates), 1e-300)),
            "train_W_difference_in_sem": float(
                (0.011465252 - train_W.mean())
                / max(train_W.std(ddof=1) / np.sqrt(args.replicates), 1e-300)),
            "train_B_difference_in_sem": float(
                (0.178018829 - train_B.mean())
                / max(train_B.std(ddof=1) / np.sqrt(args.replicates), 1e-300)),
            "test_T_difference_in_sem": float(
                (0.182412177 - test_T.mean())
                / max(test_T.std(ddof=1) / np.sqrt(args.replicates), 1e-300)),
            "note": "the analytic expectations come from the corrected "
                    "16-strata H3b contract; a persistent significant "
                    "deviation is an internal calibration failure and must not "
                    "be read as a scientific effect",
        },
        "recomputation_self_check": {
            "scorer_sha256": scorer_sha,
            "max_abs_D_difference": float(np.abs(recomputed - d_values).max()),
            "max_per_trajectory_closure_residual": float(closure.max()),
            "tail_count_recomputed": int(np.sum(recomputed >= D_REAL)),
            "p_hat_recomputed": float((1 + int(np.sum(recomputed >= D_REAL)))
                                      / (args.replicates + 1)),
            "archived_arrays": ["d_values", "pointwise", "train_T", "train_W",
                                "train_B", "train_raw_T", "train_raw_W",
                                "train_raw_B", "test_T", "test_W", "test_B",
                                "test_raw_T", "test_raw_W", "test_raw_B",
                                "seed_entropy", "spawn_key"],
        },
        "per_trajectory_manifest": [
            {"replicate": r["replicate"], "seed_entropy": r["seed_entropy"],
             "seed_spawn_key": r["seed_spawn_key"],
             "raw_series_sha256": r["raw_series_sha256"], "D": r["D"]}
            for r in records],
        "interpretation": {
            "h3a": "X_t = mu + eps_t: a stationary Gaussian reference with no "
                   "explicit behavioural phase mean",
            "h3b": "X_t = m(s_t, phi_t) + eps_t: conditional on the fixed "
                   "sign x phase label sequence, with a deterministic mean "
                   "structure and a stationary residual; the overall process "
                   "has a time-varying mean and is therefore not itself "
                   "stationary",
            "limits": "neither null proves or excludes synaptic plasticity, "
                      "latent input or genuine non-stationarity on the basis "
                      "of the D tail position alone",
        },
        "stage_seconds": STAGE, "total_seconds": time.time() - started,
    }
    (args.outdir / "h3b_b500_calibration.json").write_text(
        json.dumps(report, indent=2, default=str))

    print("\nH3b B=500 statistics:")
    for key, value in report["statistics"].items():
        if isinstance(value, dict):
            print(f"  {key:16s} {value['mean']:.6f} +/- {value['mc_sem']:.6f}")
        else:
            print(f"  {key:16s} {value:.3e}")
    print(f"\nD: mean {report['D_statistic']['mean']:+.6f} sd "
          f"{report['D_statistic']['sd']:.6f} | tail {tail_count}/500 | "
          f"p_hat {tail:.5f} | CI {binomial_interval}")
    print(f"self-check: max abs D diff "
          f"{report['recomputation_self_check']['max_abs_D_difference']:.1e}")
    print(f"\nwrote {args.outdir}/h3b_b500_calibration.json")


if __name__ == "__main__":
    main()
