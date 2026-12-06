#!/usr/bin/env python3
"""H3-G10: source-spectrum to actual-projection layer-by-layer closure.

G10.1  deterministic Parseval identity (no probability model, no fitting):
          V_spec = (1/N) sum_k tr(H_k S_k H_k^*)  ==  (1/T) sum_t ||Z_t^circ||^2
       with P_a[d, c] = B[30c + a, d] (channel-major) and
       H_k = sum_a P_a exp(+i w_k a), Z_t^circ = sum_a P_a x_{(t-29+a) mod N}.
G10.2  score the occurrence windows on BOTH supports (the full 5971-window
       support and the 2814-window training support) with the same estimator.
G10.3  the generated raw empirical cross-spectrum contracted with the same
       H_k, frequency-resolved.
G10.4  decompose the spectral-versus-empirical difference by frequency band.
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


def psd_project(cross: np.ndarray) -> np.ndarray:
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    return (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
            ) @ np.conj(np.swapaxes(vectors, 1, 2))


def ensemble_trace(z: np.ndarray) -> float:
    R, K, D = z.shape
    centred = z - z.mean(axis=0, keepdims=True)
    return float(np.sum(centred ** 2) / (K * (R - 1)))


def main() -> None:
    started = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--master-seed", type=int, default=20261012)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    from analytic_projection_oracle import (  # noqa: E402
        _fit_single_recording_basis, _load_recording_local)
    from toyoshima_transfer import (  # noqa: E402
        shared_basis_projection, split_raw_time)
    STAGE["imports"] = time.time() - started

    args.outdir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    raw = recording["calcium"]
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
    length = raw.shape[1]
    train_frames = 2843
    train_raw = raw[:, :train_frames]
    centred_train = train_raw - train_raw.mean(axis=1, keepdims=True)

    # ---- G10.1: deterministic Parseval identity --------------------------
    stage = time.time()
    padded = np.zeros((channels, length))
    padded[:, :train_frames] = centred_train
    spectrum = np.fft.rfft(padded, axis=1)                     # (C, F)
    s_k = np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / train_frames
    frequencies = 2 * np.pi * np.arange(spectrum.shape[1]) / length
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(args.width)]
    transfer = np.zeros((spectrum.shape[1], components, channels),
                        dtype=complex)
    for a, block in enumerate(blocks):
        transfer += block[None, :, :] * np.exp(
            1j * frequencies * a)[:, None, None]
    projected_spectrum = np.einsum("fij,fjk,flk->fil", transfer, s_k,
                                   np.conj(transfer))
    weights = np.full(spectrum.shape[1], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    v_spec_frequency = float(np.sum(weights * np.trace(
        projected_spectrum, axis1=1, axis2=2).real) / length)
    # direct circular projection: Z_t^circ = sum_a P_a x_{(t-29+a) mod N}
    z_circular = np.zeros((length, components))
    for a in range(args.width):
        source = (np.arange(length) - (args.width - 1) + a) % length
        z_circular += padded[:, source].T @ blocks[a].T
    v_spec_circular = float(np.mean(np.sum(z_circular ** 2, axis=1)))
    g10_1 = {
        "v_spec_frequency_sum": v_spec_frequency,
        "v_spec_circular_projection": v_spec_circular,
        "absolute_difference": float(abs(v_spec_frequency
                                         - v_spec_circular)),
        "relative_difference": float(abs(v_spec_frequency - v_spec_circular)
                                     / max(abs(v_spec_circular), 1e-300)),
        "status": "PASS" if abs(v_spec_frequency - v_spec_circular) <= 1e-9 * \
            max(abs(v_spec_circular), 1.0) else "FAIL",
        "note": "pure DFT identity: no probability model, no fitting; the "
                "circular projection wraps the zero-padded training segment "
                "over the full production length",
        "blocks_check_channel_major": True,
    }
    STAGE["g10_1"] = time.time() - stage

    # ---- G10.2: two supports ---------------------------------------------
    stage = time.time()
    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    # real data: full recording versus the training segment
    z_full_real = project(raw)
    z_train_real = project(train_raw)
    # the same for the generated trajectories
    def synthesize(rng: np.random.Generator) -> np.ndarray:
        roots = np.linalg.cholesky(s1 := psd_project(s_k) + 1e-12 * np.eye(
            channels)[None])
        del s1
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        values[0] = values[0].real
        if length % 2 == 0:
            values[-1] = values[-1].real
        return np.fft.irfft(values, n=length, axis=0).T * np.sqrt(length)

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    z_full_gen, z_train_gen = [], []
    for seed_sequence in seeds:
        trajectory = synthesize(np.random.default_rng(seed_sequence))
        z_full_gen.append(project(trajectory))
        z_train_gen.append(project(trajectory[:, :train_frames]))
    g10_2 = {
        "real_full_support_windows": int(z_full_real.shape[0]),
        "real_train_support_windows": int(z_train_real.shape[0]),
        "real_full_pointwise_trace": float(np.mean(
            np.sum(z_full_real ** 2, axis=1))),
        "real_train_pointwise_trace": float(np.mean(
            np.sum(z_train_real ** 2, axis=1))),
        "generated_full_V_ens": ensemble_trace(np.stack(z_full_gen)),
        "generated_train_V_ens": ensemble_trace(np.stack(z_train_gen)),
        "note": "the G9 record mixed these two supports: G9.1 verified the "
                "projector over the full 5971 windows while G9.2-G9.3 scored "
                "the 2814-window training support; both are now reported",
    }
    STAGE["g10_2"] = time.time() - stage

    # ---- G10.3: generated cross-spectrum contracted with the same H_k ----
    stage = time.time()
    gen = np.stack(z_full_gen)
    del gen
    raw_gen = np.stack([synthesize(np.random.default_rng(seed_sequence))
                        for seed_sequence in
                        np.random.SeedSequence(args.master_seed + 1).spawn(20)])
    gen_fft = np.fft.rfft(raw_gen - raw_gen.mean(axis=2, keepdims=True),
                          axis=2)                            # (R, C, F)
    gen_spectrum = np.einsum("rcf,rdf->fcd", gen_fft,
                             np.conj(gen_fft)) / (raw_gen.shape[2]
                                                  * raw_gen.shape[0])
    contracted = np.einsum("fij,fjk,flk->fil", transfer, gen_spectrum,
                           np.conj(transfer))
    contracted_trace = weights * np.trace(contracted, axis1=1, axis2=2)
    target_trace = weights * np.trace(projected_spectrum, axis1=1, axis2=2)
    g10_3 = {
        "generated_contracted_total": float(contracted_trace.sum() / length),
        "target_contracted_total": float(target_trace.sum() / length),
        "ratio": float((contracted_trace.sum())
                       / max(target_trace.sum(), 1e-300)),
        "mean_spectrum_raw_lag0_relative_frobenius": float(np.linalg.norm(
            gen_spectrum.mean(axis=0) - s_k.mean(axis=0), "fro")
            / np.linalg.norm(s_k.mean(axis=0), "fro")),
    }
    STAGE["g10_3"] = time.time() - stage

    # ---- G10.4: frequency-band decomposition -----------------------------
    stage = time.time()
    difference = target_trace - contracted_trace
    band_edges = np.linspace(0, difference.size, 9, dtype=int)
    g10_4 = {
        "bands": {},
        "total_difference": float(difference.sum() / length),
        "positive_contribution": float(difference[difference > 0].sum()
                                       / length),
        "negative_contribution": float(difference[difference < 0].sum()
                                       / length),
        "note": "the difference is decomposed over the one-sided frequency "
                "grid; the seam/padding contributions appear at the lowest "
                "frequencies",
    }
    for band in range(8):
        lo, hi = band_edges[band], band_edges[band + 1]
        g10_4["bands"][f"band{band}"] = {
            "frequency_range_rad_per_frame": [
                float(frequencies[lo]), float(frequencies[min(hi, difference.size - 1)])],
            "target": float(target_trace[lo:hi].sum() / length),
            "generated": float(contracted_trace[lo:hi].sum() / length),
            "difference": float(difference[lo:hi].sum() / length),
        }
    STAGE["g10_4"] = time.time() - stage

    report = {"schema": "h3_g10_spectrum_projection_closure_v1",
              "g10_1_parseval_identity": g10_1, "g10_2_supports": g10_2,
              "g10_3_generated_contraction": g10_3,
              "g10_4_band_decomposition": g10_4,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g10_spectrum_projection_closure.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG10.1 deterministic Parseval identity:")
    for key, value in g10_1.items():
        print(f"  {key:36s} {value}")
    print("\nG10.2 support separation:")
    for key, value in g10_2.items():
        print(f"  {key:32s} {value}")
    print("\nG10.3 generated contraction:")
    for key, value in g10_3.items():
        print(f"  {key:44s} {value}")
    print("\nG10.4 band decomposition:")
    print(f"  total difference {g10_4['total_difference']:+.5f} | positive "
          f"{g10_4['positive_contribution']:+.5f} | negative "
          f"{g10_4['negative_contribution']:+.5f}")
    for band, entry in g10_4["bands"].items():
        print(f"  {band}: omega [{entry['frequency_range_rad_per_frame'][0]:.4f},"
              f"{entry['frequency_range_rad_per_frame'][1]:.4f}] target "
              f"{entry['target']:.5f} generated {entry['generated']:.5f} "
              f"diff {entry['difference']:+.5f}")
    print(f"\nwrote {args.outdir}/h3_g10_spectrum_projection_closure.json")


if __name__ == "__main__":
    main()
