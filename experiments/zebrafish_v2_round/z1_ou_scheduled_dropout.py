"""Stress a frozen ZAPBench recovery schedule with unknown frame delivery failures."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import z1_ou_active_recovery as active
else:
    import z1_ou_active_recovery as active

previous, z1, sweep, data = active.previous, active.z1, active.sweep, active.data
EARLY, FRAMES, GAPS = active.EARLY, active.FRAMES, active.GAPS
GAP = max(GAPS)
SCHEDULE_SHA = "49280f41392be5349f0d1a4d5ef4d761fbd64c6090412141523f93fe10de7e6b"
CHOICES = ("scheduled_riccati", "scheduled_ack_cursor", "online_riccati", "rotating_random", "fixed_random_256")
PROFILES = ((), *combinations(range(EARLY + z1.RECOVERY_STREAK - 1), 2))


def _locked_masks(archive, eligible_ids):
    saved = archive["schedules"]
    if (archive["schema"] != "magi_v2.z1_ou_active_recovery.v1" or archive["schedule_sha256"] != SCHEDULE_SHA
            or active._sha(saved, sort_keys=True) != SCHEDULE_SHA or archive["gaps"] != list(GAPS)
            or archive["source_protocol_sha256"] != active.FROZEN_PROTOCOL
            or archive["source_layout_sha256"] != active.FROZEN_LAYOUTS):
        raise ValueError("Not the locked active-recovery schedule artifact")
    indices = {int(t): i for i, t in enumerate(eligible_ids)}
    frozen = {}
    for name in CHOICES:
        key = "scheduled_riccati" if name == "scheduled_ack_cursor" else name
        bank = np.array([[indices[t] for t in ids] for ids in saved[key]["mask_trace_ids"]])
        frozen[name] = bank[np.asarray(saved[key]["mask_by_layout_gap_frame"])[:, GAPS.index(GAP)]]
    return frozen


def _summary(trials):
    stress = trials[1:]
    return {"no_extra_drop": trials[0],
            "stress_pooled_early_rmse": float(np.sqrt(np.mean([r["early_rmse"]**2 for r in stress]))),
            "stress_pooled_full_rmse": float(np.sqrt(np.mean([r["full_rmse"]**2 for r in stress]))),
            "stress_mean_failure_rate": float(np.mean([r["long_failure"] for r in stress])),
            "stress_mean_switch_rate": float(np.mean([r["switch_rate"] for r in stress])),
            "worst_profiles": {key: max(({"slots": r["lost_slots_1_based"], "value": r[key]} for r in stress),
                                         key=lambda r: r["value"])
                               for key in ("early_rmse", "full_rmse", "long_failure", "long_p90")}}


def _stress_margins(trials, reference):
    effects = []
    for row, ref in zip(trials[1:], reference[1:], strict=True):
        assert row["lost_slots_1_based"] == ref["lost_slots_1_based"]
        effects.append({"slots": row["lost_slots_1_based"],
                        "early_rmse_relative": row["early_rmse"] / ref["early_rmse"] - 1,
                        "full_rmse_relative": row["full_rmse"] / ref["full_rmse"] - 1,
                        "long_recovery_loss": row["long_failure"] - ref["long_failure"],
                        "long_failure": row["long_failure"], "long_p90_relative": row["long_p90"] / ref["long_p90"] - 1})
    return {"worst_matched_points": {k: max(({"slots": r["slots"], "value": r[k]} for r in effects),
                                             key=lambda r: r["value"]) for k in active.stats.MARGINS},
            "point_threshold_pass_counts": {k: sum(r[k] <= v for r in effects) for k, v in active.stats.MARGINS.items()},
            "n_joint_point_passes": sum(all(row[k] <= v for k, v in active.stats.MARGINS.items()) for row in effects),
            "by_profile": effects}


def run(root: Path, segmentation: Path, probe_cache: Path, active_archive: Path) -> dict:
    archive = json.loads(active_archive.read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    records = data.load_development(root)
    contract = manifest["contract"]
    ids = np.asarray(contract["channel_ids"])
    _, _, probe = z1._masks(z1._soma_x(segmentation, ids))
    eligible = ~probe
    masks = _locked_masks(archive, ids[eligible])
    probes, probe_manifest = active.panel.load(probe_cache)
    if (archive["target_probe_ids"] != ids[probe].tolist() or archive["independent_panel"] != probe_manifest
            or archive["reserved_conditions"] != contract["reserved_conditions"]
            or np.intersect1d(ids, probe_manifest["contract"]["trace_ids"]).size):
        raise ValueError("Probe or holdout contract differs from the frozen study")

    center, scale, V, noise, z_train = z1._fit_chart(records)
    model = previous.fit_direct_ou(z_train, np.square(V).T @ noise, data.DT_S)
    H, r, readout = V[eligible], noise[eligible], V[probe]
    white = H / np.sqrt(r[:, None])
    decay = model.transition.diagonal()
    design = active.schedule.RecoveryDesign(decay, model.innovation, white, readout.T @ readout / len(readout))
    spans = contract["development_conditions"]
    events = previous._events(records, spans, center, scale, probe, z1._projection(V, noise, eligible), model)
    windows = [[e.condition, e.first_frame] for e in events]
    if archive["windows"] != windows:
        raise ValueError("Development windows changed since the frozen schedule study")
    _, block_weight = active.stats.window_weights([e.condition for e in events])
    probe_readout, truth = active._readout(probes, spans, events, z_train)
    y = np.stack([e.restored_y[:, eligible] for e in events])
    actual, ref = [e.after_gap[GAP] for e in events], [e.no_gap for e in events]
    means = np.array([[m for m, _ in branch] for branch in (actual, ref)])
    P = np.array([actual[0][1], ref[0][1]])
    for j, branch in enumerate((actual, ref)):
        np.testing.assert_allclose(np.stack([cov for _, cov in branch]), np.broadcast_to(P[j], (len(events), *P[j].shape)), atol=2e-10)
    state = means, P
    kernel = design, decay, H, 1 / r
    report, audit = {}, {}
    for name, layouts in masks.items():
        trials, remembered = [], [{} for _ in layouts]
        archive_name = "scheduled_riccati" if name == "scheduled_ack_cursor" else name
        old = archive["strategies"][archive_name]["panels"]["independent"]
        for lost in PROFILES:
            arrived = np.ones(FRAMES, dtype=bool)
            arrived[list(lost)] = False
            commands, mse, onsets = [], [], []
            for i, layout in enumerate(layouts):
                plan = None if name == "online_riccati" else layout
                ack = name == "scheduled_ack_cursor"
                path, cov, used = active._walk(*kernel, y, state, plan, arrivals=arrived, advance_on_ack=ack)
                commands.append(used)
                if not lost:
                    np.testing.assert_array_equal(used, layout)
                # Identical observed delivery histories imply identical commands before the next ACK.
                for t, command in enumerate(used):
                    prefix = arrived[:t].tobytes()
                    np.testing.assert_array_equal(remembered[i].setdefault(prefix, command), command)
                if lost:
                    before = np.concatenate((means[0, :, None], path[0, :, :-1]), axis=1)
                    np.testing.assert_array_equal(path[0][:, ~arrived], before[:, ~arrived] * decay)
                    if i == 0 and lost == PROFILES[1]:
                        bad = y.copy()
                        bad[:, ~arrived] = np.nan
                        masked, masked_cov, masked_commands = active._walk(*kernel, bad, state, plan, arrivals=arrived,
                                                                           advance_on_ack=ack)
                        np.testing.assert_array_equal(path[0], masked[0])
                        np.testing.assert_array_equal(cov[0], masked_cov[0])
                        np.testing.assert_array_equal(used, masked_commands)
                error = np.mean((path[0] @ probe_readout.T - truth)**2, axis=-1)
                mse.append(np.stack((error[:, :EARLY].mean(axis=-1), error.mean(axis=-1)), axis=-1))
                delta = (path[0] - path[1]) @ probe_readout.T
                first = [z1._recover(trace) for trace in np.sqrt(np.mean(delta**2, axis=-1))]
                onsets.append([-1 if k is None else k for k in first])
            if not lost:
                expected = np.array(old["event_mse"])[:, -1]
                np.testing.assert_allclose(mse, expected, atol=2e-10, rtol=0)
                np.testing.assert_array_equal(onsets, np.asarray(old["event_recovery_frame"])[:, -1])
                audit[name] = float(np.max(np.abs(np.asarray(mse) - expected)))
            metrics = active.stats.summarize(np.asarray(mse)[:, None], np.asarray(onsets)[:, None], block_weight, EARLY)
            trials.append({"lost_slots_1_based": [t + 1 for t in lost],
                           "delivered_per_trial": int(arrived.sum() * layouts.shape[-1]),
                           "switch_rate": float(np.mean([active.schedule.switch_rate(c) for c in commands])),
                           **metrics, "event_mse": np.asarray(mse).tolist(), "recovery_onset": onsets})
        report[name] = {"budget": layouts.shape[-1], "n_layouts": len(layouts), **_summary(trials), "trials": trials}
    reference = report["fixed_random_256"]["trials"]
    diagnostics = {name: _stress_margins(report[name]["trials"], reference) for name in CHOICES[:-1]}
    return {"schema": "magi_v2.z1_ou_scheduled_dropout.v1", "development_only": True, "n_animals": 1,
            "windows": windows, "reserved_conditions": contract["reserved_conditions"],
            "source_schedule_sha256": SCHEDULE_SHA, "gap_frames": GAP, "n_two_drop_profiles": len(PROFILES) - 1,
            "max_nominal_mse_replay_error": audit, "same_ack_prefix_mask_check": True, "dropped_nan_check": True,
            "strategies": report, "point_sensitivity_not_noninferiority": diagnostics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "segmentation", "probe-cache", "active-archive", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.root, args.segmentation, args.probe_cache, args.active_archive)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    for key, row in result["strategies"].items():
        print(f"[Z1 dropout] {key}: pooled RMSE {row['stress_pooled_early_rmse']:.4f}/{row['stress_pooled_full_rmse']:.4f}; "
              f"worst failure {row['worst_profiles']['long_failure']['value']:.1%}", flush=True)


if __name__ == "__main__":
    main()
