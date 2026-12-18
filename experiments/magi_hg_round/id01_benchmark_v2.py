"""Run the separately locked, all-synthetic ID0/ID1 v2 benchmark."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import platform

import numpy as np

from . import id01_information as info, id01_launch as legacy, launch_contract as contract

PROTOCOL = {"path": "results/magi_hg/id01_benchmark_v2_protocol.json",
            "sha256": "32e7260896f0eb23f34feb8c9c4932b5e04d89699e3004cad639eb9a79a379e8",
            "commit": "0b1bed73c32043e1cf2cf69dc3113d56f4aff9a5"}


def digest(path):
    with path.open("rb") as reader:
        return file_digest(reader, "sha256").hexdigest()


def locked_inputs(protocol):
    sources = protocol["sources"]
    for p, h in sources["code_sha256"].items():
        info.need(digest(contract.ROOT / p) == h, f"A legacy synthetic implementation changed: {p}")
    v1 = contract.pinned_json(sources["legacy_protocol"])
    prior = contract.pinned_json(sources["legacy_synthetic_result"])
    lock = protocol["legacy_repeat"]
    seeds = (v1["id"]["seed"], lock["independent_seed"], protocol["id0_fisher"]["input_seed"],
             protocol["id1_oracle_diagnostic"]["seed"])
    info.need(len(set(seeds)) == 4 and prior["provenance"]["seed"] == seeds[0]
              and prior["provenance"]["code_sha256"] == sources["code_sha256"]
              and prior["protocol_sha256"] == sources["legacy_protocol"]["sha256"],
              "A Monte Carlo stream or legacy receipt does not match the seal")
    replacement = {**v1, "id": {**v1["id"], "seed": lock["independent_seed"]}}
    cfg = legacy.Id1Config.from_protocol(replacement)
    info.need([cfg.train_trials, cfg.unused_trials, cfg.test_trials] == lock["train_unused_test_pairs"]
              and cfg.replicates == lock["replicates_per_cell"] and cfg.bin_ms == lock["bins_ms"]
              and len(legacy.id1_grid(cfg)) == lock["expected_cells"], "Synthetic repeat geometry changed")
    return replacement, prior["id1"]["thresholds"], cfg


def legacy_id0(replacement, protocol):
    lock = protocol["legacy_repeat"]
    result = legacy.run_id0(replacement, steps=lock["id0_steps"], test_steps=lock["id0_test_steps"],
                            short_path=lock["id0_short_path"])
    err = max(result["exact_recovery"]["recovery"].values())
    orbit = result["similarity_transform"]
    tol = protocol["id0_fisher"]["legacy_exact_atol"]
    info.need(result["system"]["stable"] and result["exact_recovery"]["exact"] and err <= tol
              and orbit["output_equivalent"] and not orbit["parameters_equal"] and orbit["max_output_difference"] <= tol,
              "Legacy exact-recovery/equivalence witness failed under the new seed")
    return result


def main():
    protocol = contract.pinned_json(PROTOCOL)
    out = contract.ROOT / protocol["artifacts"]["result"]
    info.need(not out.exists() and not out.is_symlink(), "A frozen ID0/ID1 artifact cannot be overwritten")
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    info.need(all(v == protocol["runtime"][k] for k, v in runtime.items()), "The ID0/ID1 runtime is not frozen")
    started = datetime.now(timezone.utc).isoformat()
    replacement, prior, cfg = locked_inputs(protocol)
    id0 = legacy_id0(replacement, protocol)
    fisher = info.fisher_benchmark(protocol["id0_fisher"])
    print("[ID01] ID0 exact recovery, stochastic equivalence and Fisher witnesses passed", flush=True)
    oracle = info.oracle_benchmark(protocol["id1_oracle_diagnostic"], cfg)
    print("[ID01] Oracle population risks passed all independent trial checks", flush=True)
    id1 = legacy.simulate_id1(replacement, cfg)
    observed = id1["thresholds"]
    report = {"schema": "magi_hg.id01.synthetic_benchmark.result.v2", "protocol": PROTOCOL,
              "started_at_utc": started, "runtime": runtime, "data_class": "synthetic_only",
              "source_pins": protocol["sources"],
              "runner_sha256": {str(p.relative_to(contract.ROOT)): digest(p) for p in
                                 (Path(__file__).resolve(), Path(info.__file__).resolve())},
              "id0": {"legacy_independent_seed": id0, "stochastic_fisher": fisher},
              "id1": {"legacy_independent_seed": id1, "population_oracle_diagnostic": oracle,
                      "legacy_comparison": {"prior_status": prior["status"],
                                            "prior_first_registered_threshold": prior["first_registered_threshold"],
                                            "prior_best_observed": prior["best_observed"],
                                            "new_status": observed["status"],
                                            "new_first_registered_threshold": observed["first_registered_threshold"],
                                            "new_best_observed": observed["best_observed"]}},
              "policy": {"short_250_ms_C0_candidate": "unchanged", "5_to_30_s_1s_C0_default": "unchanged",
                         "empirical_intervention_unlock": "none", "automatic_model_promotion": "none"}}
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    threshold = observed["first_registered_threshold"]
    print(f'[ID01] {out.name}: joint threshold={None if threshold is None else threshold["snr_power"]}', flush=True)


if __name__ == "__main__":
    main()
