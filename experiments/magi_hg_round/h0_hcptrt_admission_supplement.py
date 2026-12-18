"""Finish the frozen H0 EPI metadata roster and distinguish date fields from times of day."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

from . import h0_hcptrt_admission_evidence as audit
from .launch_contract import ROOT, pinned_json

PROTOCOL = {"path": "results/magi_hg/h0_hcptrt_admission_evidence_v1_supplement_protocol.json",
            "sha256": "e7e5028195e1a35ab34c0c21229bd423e1611189363e789d7b791fb140b142d8",
            "commit": "420054ca542c4205374c55def8f65f758a6a3382"}


def date_field_classes(meta):
    acquisition = meta.get("AcquisitionTime")
    combined = meta.get("AcquisitionDateTime")
    return {"acquisition_time_field_present": "AcquisitionTime" in meta,
            "acquisition_time_is_time_of_day": isinstance(acquisition, str) and re.fullmatch(
                r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?", acquisition) is not None,
            "acquisition_date_field_present": "AcquisitionDate" in meta,
            "acquisition_datetime_field_present": "AcquisitionDateTime" in meta,
            "complete_iso_datetime_present": any(isinstance(v, str) and audit.prior.DATE.fullmatch(v)
                                                  for v in (acquisition, combined))}


class SidecarReader(audit.MetadataReader):
    def __init__(self, limits, previous_receipts, expected_sidecars):
        super().__init__(limits, {"transport": {"receipts": previous_receipts}})
        self.expected_sidecars = expected_sidecars
        self.field_classes = {}

    def git(self, source, path, *, blob=None):
        content = super().git(source, path, blob=blob)
        if path in self.expected_sidecars:
            audit._need(sha256(content).hexdigest() == self.expected_sidecars[path], "Nominated BOLD sidecar changed")
            self.field_classes[path] = date_field_classes(json.loads(content))
        return content


def execute(protocol):
    parent = pinned_json(protocol["parent_protocol"])
    base = pinned_json(protocol["parent_result"])
    frozen = pinned_json(parent["parents"]["raw_result"])
    raw = pinned_json(parent["parents"]["nomination"])["sources"]["raw"]
    evaluator = protocol["unchanged_evaluator"]
    audit._need(sha256((ROOT / evaluator["path"]).read_bytes()).hexdigest() == evaluator["sha256"], "Primary evaluator changed")
    pair = pinned_json(parent["parents"]["raw_protocol"])["pair"]
    cfg, limits = protocol["fmap_catalog"], protocol["limits"]
    n = cfg["expected_paired_sidecars"]
    audit._need(base["runs"][1]["session"] == pair[1]["session"] == cfg["session"]
                and base["runs"][1]["fieldmap_sidecar_count"] == n and not base["runs"][1]["fieldmaps"],
                "Supplement does not match the initially incomplete EPI roster")
    catalog = audit.Catalog({"max_gets": limits["catalog_max_gets"], "total_bytes": limits["catalog_max_total_bytes"],
                             "per_http_response_bytes": limits["max_metadata_bytes"],
                             "socket_timeout_s": limits["socket_timeout_s"]})
    tree = catalog.get(audit.GITHUB, f'/repos/{raw["repo"]}/git/trees/{cfg["git_tree"]}')
    names = {x["path"] for x in tree["tree"] if x["type"] == "blob"}
    paired = {name for name in names if name.endswith("_epi.json") and name.removesuffix(".json") + ".nii.gz" in names}
    audit._need(tree["sha"] == cfg["git_tree"] and not tree["truncated"] and len(paired) == n,
                "The exact EPI tree or paired sidecar ceiling differs")
    sidecars = {p["path"].removesuffix(".nii.gz") + ".json": digest
                for p, digest in zip(pair, protocol["bold_sidecars_sha256_in_pair_order"], strict=True)}
    reader = SidecarReader(limits, frozen["transport"]["receipts"] + base["transport"]["metadata_receipts"], sidecars)
    reader.git(raw, next(iter(sidecars)))
    second = audit.run_manifest(catalog, reader, raw, pair[1], frozen["runs"][1]["volume_clock"], n)
    audit._need(set(reader.field_classes) == set(sidecars) and {f["name"] for f in second["fieldmaps"]} == paired
                and all("issue" not in f for f in second["fieldmaps"]), "The supplement did not verify the entire set of exact sidecars")
    return {"schema": "magi_hg.h0_hcptrt.admission_evidence.supplement.result.v1", "protocol": PROTOCOL,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "parent_result": protocol["parent_result"],
            "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "fieldmap_catalog": cfg,
            "second_run": second, "sidecar_format_classes": reader.field_classes, "gates_unchanged": base["gates"],
            "new_transport": {"gets": reader.gets, "bytes": reader.bytes, "receipts": reader.ledger,
                              "catalog_gets": catalog.requests, "catalog_bytes": catalog.bytes,
                              "catalog_receipts": catalog.ledger, "image_voxel_bytes": 0}}


def main():
    lock = pinned_json(PROTOCOL)
    output = ROOT / lock["artifact"]
    audit._need(not output.exists() and not output.is_symlink(), "The supplemental result is immutable")
    result = execute(lock)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f'{output.relative_to(ROOT)}: {len(result["second_run"]["fieldmaps"])} verified EPI metadata sidecars')


if __name__ == "__main__":
    main()
