"""Phase 2.1 HNU1-R S3 manifest pre-scan (lists public CORR/HNU_1 keys with zero image downloads)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
FCP_HOST = "https://fcp-indi.s3.amazonaws.com"
DEV_SUBJECTS = ("sub-0025427", "sub-0025428", "sub-0025429", "sub-0025430")
EXPECTED_SESSIONS = tuple(f"ses-{i}" for i in range(1, 11))
DEFAULT_OUTPUT = ROOT / "results/magi_hg/hnu1_r_v1_manifest.json"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _list_s3_prefix(prefix: str) -> list[dict]:
    """List all objects under an S3 prefix using standard list-type=2 XML API."""
    keys: list[dict] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{FCP_HOST}/?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for node in root.findall("s3:Contents", S3_NS):
            k_el = node.find("s3:Key", S3_NS)
            sz_el = node.find("s3:Size", S3_NS)
            et_el = node.find("s3:ETag", S3_NS)
            if k_el is None or k_el.text is None:
                continue
            keys.append(
                {
                    "key": k_el.text,
                    "size": int(sz_el.text) if (sz_el is not None and sz_el.text) else 0,
                    "etag": (et_el.text or "").strip('"') if et_el is not None else "",
                }
            )
        trunc = root.find("s3:IsTruncated", S3_NS)
        if trunc is not None and trunc.text == "true":
            nxt = root.find("s3:NextContinuationToken", S3_NS)
            token = nxt.text if nxt is not None else None
            if not token:
                break
        else:
            break
    return keys


def build_hnu1_manifest(subject_list: list[str] | None = None) -> dict:
    """Discover all HNU1 subjects and verify 10-session completeness of required BIDS/fMRIPrep/MRIQC files."""
    if subject_list is None:
        raw_top = _list_s3_prefix("data/Projects/CORR/RawDataBIDS/HNU_1/sub-")
        # Also detect top-level sub-00254xx from full RawDataBIDS listing if delimiter isn't used
        subs = sorted({m.group(1) for row in raw_top for m in [re.search(r"/(sub-\d+)/", row["key"])] if m})
    else:
        subs = sorted(subject_list)

    subjects_meta: dict[str, dict] = {}
    complete_all: list[str] = []
    unseen_primary: list[str] = []
    dev_subset: list[str] = []

    for sub in subs:
        raw_objs = {o["key"]: o for o in _list_s3_prefix(f"data/Projects/CORR/RawDataBIDS/HNU_1/{sub}/")}
        fmri_objs = {o["key"]: o for o in _list_s3_prefix(f"data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/")}
        mriqc_objs = {o["key"]: o for o in _list_s3_prefix(f"data/Projects/CORR/Outputs/mriqc/mriqc/{sub}/")}

        h5_key = f"data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/anat/{sub}_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5"
        mask_key = f"data/Projects/CORR/Outputs/fmriprep/fmriprep/{sub}/anat/{sub}_desc-brain_mask.nii.gz"
        has_anat = (h5_key in fmri_objs) and (mask_key in fmri_objs)

        sessions_ok: dict[str, dict] = {}
        missing: list[str] = []
        if h5_key not in fmri_objs:
            missing.append("xfm_h5")
        if mask_key not in fmri_objs:
            missing.append("t1_mask")

        total_bytes = (fmri_objs[h5_key]["size"] if h5_key in fmri_objs else 0) + (
            fmri_objs[mask_key]["size"] if mask_key in fmri_objs else 0
        )

        for ses in EXPECTED_SESSIONS:
            b_key = f"data/Projects/CORR/RawDataBIDS/HNU_1/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_bold.nii.gz"
            q_key = f"data/Projects/CORR/Outputs/mriqc/mriqc/{sub}/{ses}/func/{sub}_{ses}_task-rest_run-1_bold.json"
            if (b_key in raw_objs) and (q_key in mriqc_objs):
                sessions_ok[ses] = {
                    "bold_key": b_key,
                    "bold_size": raw_objs[b_key]["size"],
                    "bold_etag": raw_objs[b_key]["etag"],
                    "mriqc_key": q_key,
                    "mriqc_size": mriqc_objs[q_key]["size"],
                }
                total_bytes += raw_objs[b_key]["size"] + mriqc_objs[q_key]["size"]
            else:
                missing.append(ses)

        is_complete = has_anat and (len(sessions_ok) == len(EXPECTED_SESSIONS))
        is_dev = sub in DEV_SUBJECTS
        if is_complete:
            complete_all.append(sub)
            if is_dev:
                dev_subset.append(sub)
            else:
                unseen_primary.append(sub)

        subjects_meta[sub] = {
            "is_dev": is_dev,
            "complete_10_sessions": is_complete,
            "n_sessions_available": len(sessions_ok),
            "missing": missing,
            "total_stream_bytes": int(total_bytes),
            "xfm_h5": {"key": h5_key, "size": fmri_objs[h5_key]["size"]} if h5_key in fmri_objs else None,
            "t1_mask": {"key": mask_key, "size": fmri_objs[mask_key]["size"]} if mask_key in fmri_objs else None,
            "sessions": sessions_ok,
        }

    return {
        "schema": "magi_hg.hnu1_r.manifest.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": FCP_HOST,
        "dev_excluded_subjects": list(DEV_SUBJECTS),
        "expected_sessions": list(EXPECTED_SESSIONS),
        "n_discovered_subjects": len(subs),
        "n_complete_subjects": len(complete_all),
        "n_unseen_primary_subjects": len(unseen_primary),
        "n_dev_subjects": len(dev_subset),
        "unseen_primary_subjects": unseen_primary,
        "dev_subjects": dev_subset,
        "total_stream_bytes_unseen": int(sum(subjects_meta[s]["total_stream_bytes"] for s in unseen_primary)),
        "total_stream_bytes_all": int(sum(subjects_meta[s]["total_stream_bytes"] for s in complete_all)),
        "subjects": subjects_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = build_hnu1_manifest()
    encoded = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    dig = sha256(encoded.encode("utf-8")).hexdigest()
    print(
        f"[HNU1-R Manifest] discovered={manifest['n_discovered_subjects']}, complete={manifest['n_complete_subjects']}, "
        f"unseen_primary={manifest['n_unseen_primary_subjects']}, dev={manifest['n_dev_subjects']}, "
        f"unseen_GB={manifest['total_stream_bytes_unseen'] / 1e9:.2f}, sha256={dig}",
        flush=True,
    )


if __name__ == "__main__":
    main()
