"""Complete only the frozen M3 panel missed by the initial TLS interruption.

The original result stays immutable. Only the remaining global request/byte
budget is available, and the original scorer, source hashes, and gates apply.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from . import launch_contract as contract
from . import m0_ibl_sources as src
from . import m3_ibl_launch as runner
from . import m3_ibl_launch_intake as intake

PARENT = {
    "path": "results/magi_hg/m3_ibl_launch_v1_results.json",
    "sha256": "864d0a2ee68a55e229edeecbff2716f8c1b5cd87628ba328606c93fc85412ae0",
    "commit": "ac07fcc34f5d6e8f2b0637cc502d571351f35c7a",
}
OUTPUT = "results/magi_hg/m3_ibl_launch_v1_transport_continuation.json"
SUBJECT = "CSH_ZAD_019"


def _remaining(parent: dict, protocol: dict) -> dict:
    failed = [a for a in parent["animals"] if not a["engineering_pass"]]
    if (parent["protocol_sha256"] != contract.PROTOCOL_SHA256
            or len(failed) != 1 or failed[0]["subject"] != SUBJECT
            or "[SSL: UNEXPECTED_EOF_WHILE_READING]" not in failed[0]["issue"]):
        raise ValueError("Continuation is only for the pinned pre-scoring CSH TLS miss")
    used, limits = parent["transport"], protocol["m3"]["transport"]
    gets = limits["max_remote_gets"] - used["http_gets"]
    received = limits["max_remote_bytes"] - used["bytes_received"]
    if gets <= 0 or received <= 0:
        raise ValueError("No transport budget remains under the original M3 lock")
    return {"max_http_gets": gets, "max_total_bytes": received,
            "http_timeout_s": limits["socket_timeout_s"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cache = Path.home() / "Library/Caches/magi-hg"
    parser.add_argument("--m0-cache", type=Path, default=cache / "ibl-m0-v1")
    parser.add_argument("--v3-cache", type=Path, default=cache / "ibl-m2-loao-v3")
    args = parser.parse_args()
    if (contract.ROOT / OUTPUT).exists() or (contract.ROOT / OUTPUT).is_symlink():
        raise FileExistsError(f"Refusing to overwrite the frozen continuation: {OUTPUT}")
    protocol = contract.load_protocol()
    parent = contract.pinned_json(PARENT)
    budget = _remaining(parent, protocol)
    for path, sha in parent["runner_sha256"].items():
        if intake._sha_file(contract.ROOT / path) != sha:
            raise ValueError(f"Initial M3 runner changed: {path}")
    materials = intake._load_materials(args.m0_cache, args.v3_cache)
    spec, = [a for a in intake.build_specs(materials) if a["subject"] == SUBJECT]
    if spec["kind"] != "range_csh":
        raise ValueError("CSH no longer resolves to the original bounded source")
    bucket = materials["m0_protocol"]["sources"]["bucket"]
    client = src.PublicSources(materials["m0_cache"], bucket, budget)
    offline = src.PublicSources(materials["m0_cache"], bucket,
                                {**budget, "max_http_gets": 0, "max_total_bytes": 0})
    started = datetime.now(timezone.utc).isoformat()
    received = intake.admit(spec, materials, client, {"m0": offline})
    if received["ok"]:
        animal = intake.summarize(spec, received)
        try:
            animal.update(runner._evaluate_animal(spec, received, protocol))
        except (src.IntakeError, runner.np.linalg.LinAlgError) as exc:
            animal.update(engineering_pass=False, issue=str(exc))
    else:
        animal = {"subject": SUBJECT, "identity": spec["identity"], "windows_s_half_open": spec["windows"],
                  "panel_cluster_ids_by_region": spec["panel"], "engineering_pass": False, "issue": received["issue"],
                  "transport": {"http_gets": client.request_count, "bytes": client.bytes_received,
                                "ranges": client.ledger}}
    used = parent["transport"]
    success = animal["engineering_pass"]
    runner._require(offline.request_count == 0 and client.request_count <= budget["max_http_gets"]
                    and client.bytes_received <= budget["max_total_bytes"], "Continuation exceeded transport budget")
    runner._require(not success or all(r.get("matches_prior_receipt") for r in client.ledger),
                    "Continuation returned a range without a pinned receipt")
    payload = {"schema": "magi_hg.m3_ibl.transport_continuation.v1", "started_at_utc": started,
               "parent_result": PARENT, "runner_sha256": parent["runner_sha256"], "animal": animal,
               "status": "development_complete" if success else "incomplete", "promotion": "none",
               "transport": {"remaining_before_attempt": budget,
                             "cumulative_http_gets": used["http_gets"] + client.request_count,
                             "cumulative_bytes_received": used["bytes_received"] + client.bytes_received,
                             "offline_http_gets": offline.request_count}}
    path = contract.write_artifact({"artifacts": {"continuation": OUTPUT}}, "continuation", payload)
    print(f"[M3 IBL] {payload['status']}; {path.relative_to(contract.ROOT)}")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
