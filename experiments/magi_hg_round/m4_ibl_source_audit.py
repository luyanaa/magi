"""Read-only M4 source-partition & AP metadata corroboration audit on frozen ranks 31-36.

Never fetches spike rows, Parquet data pages, page indexes, `.npy` sync arrays,
or AP/LF waveforms. Separately records the partition audit registry and AP
metadata/sync stem corroboration registry.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryFile
from urllib.parse import parse_qs, quote, unquote, urlsplit

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_loao_v2 as layout_api
from . import m2_ibl_v3_screen as screening, m3_ibl_short_replication as ingress
from . import m4_ibl_fit_first as fit_first

PROTOCOL = {
    "path": "results/magi_hg/m4_ibl_source_audit_v1_protocol.json",
    "sha256": "a9f8f74c10efee112b205c0b4824065033a53d7dae8dc8d0832736151cab2c29",
    "commit": "f97e069cd20dde8fc9cf17b167dae3519517317f",
}
RESULT = "magi_hg.m4_ibl.source_audit.v1"

RECOGNIZED_EXTS = (
    ".pqt",
    ".parquet",
    ".npy",
    ".npz",
    ".csv",
    ".tsv",
    ".json",
    ".idx",
    ".index",
    ".cbin",
    ".ch",
    ".bin",
    ".h5",
    ".hdf5",
    ".meta",
    ".txt",
)
FORBIDDEN_PATH_TOKENS = (
    ".ap.bin",
    ".lf.bin",
    ".bin",
    ".cbin",
    ".ch",
    ".npy",
    ".npz",
    ".csv",
    ".tsv",
    ".h5",
    ".hdf5",
    "behavior",
    "trials",
    "wheel",
    "aprms",
)
META_TEXT_SENSITIVE = ("filename", "imrofile", "file")
SOURCE_PAIRING_NOTE = (
    "source_pairing_evidence_only_not_spike_to_session_proof_and_not_all_file_uniqueness_override"
)


def require(check: bool, reason: str) -> None:
    if not check:
        raise src.IntakeError(reason)


class SourceAuditClient(ingress.IBLClient):
    """Strict metadata + AP-.meta-only read-only S3 client."""

    def __init__(
        self,
        root: Path,
        base: dict,
        limits: dict,
        prefix: str,
        *,
        allow_footer_probe: bool,
        ap_meta_limit_bytes: int,
        max_meta_candidates: int,
    ):
        super().__init__(
            root,
            base,
            limits,
            limits["max_gets_per_mouse"],
            limits["max_bytes_per_mouse"],
            prefixes=(prefix,),
            allowed=None,
        )
        self.session_prefix = prefix
        self.allow_footer_probe = bool(allow_footer_probe)
        self.ap_meta_limit_bytes = int(ap_meta_limit_bytes)
        self.max_meta_candidates = int(max_meta_candidates)
        self.allowed_ap_meta_keys: set[str] = set()

    def _open(self, request):
        link = request if isinstance(request, str) else request.full_url
        location = urlsplit(link)
        require(
            location.scheme == "https"
            and location.netloc == urlsplit(self.bucket).netloc
            and not location.fragment,
            "Non-official IBL endpoint",
        )
        headers = {} if isinstance(request, str) else {k.lower(): v for k, v in request.header_items()}
        byte_range = headers.get("range")
        if location.query:
            q = parse_qs(location.query)
            require(
                location.path == "/"
                and q.get("prefix") == [self.session_prefix]
                and byte_range is None,
                "Only exact-prefix S3 listing queries are permitted",
            )
        else:
            path = unquote(location.path).lstrip("/")
            require(path.startswith(self.session_prefix), "Object outside locked session prefix")
            lower = path.lower()
            require(
                not any(tok in lower for tok in FORBIDDEN_PATH_TOKENS),
                f"Forbidden object type in source audit: {path}",
            )
            if "passingSpikes.table" in path and path.endswith(".pqt"):
                require(
                    self.allow_footer_probe and byte_range is not None,
                    "Footer probe disallowed or missing byte range",
                )
            elif path in self.allowed_ap_meta_keys:
                require(byte_range is None, "AP .meta must be read in a single bounded GET")
            else:
                raise src.IntakeError(f"Unpermitted object path in source audit: {path}")
        return super()._open(request)

    def fetch_meta_bytes(self, asset: src.Asset) -> tuple[bytes, dict]:
        """Read bounded SpikeGLX AP .meta bytes in memory without saving provider text."""
        require(
            len(self.allowed_ap_meta_keys) <= self.max_meta_candidates,
            "Exceeded max_meta_candidates_per_mouse",
        )
        require(asset.key in self.allowed_ap_meta_keys, f"Unlisted AP .meta key: {asset.key}")
        require(
            0 < asset.size <= self.ap_meta_limit_bytes,
            f"AP .meta size {asset.size} exceeds cap {self.ap_meta_limit_bytes}",
        )
        url = self.bucket + quote(asset.key, safe="/")
        with self._open(url) as response:
            etag = response.headers.get("ETag")
            require(etag == asset.etag, f"AP .meta ETag mismatch for {asset.key}")
            content_len = response.headers.get("Content-Length")
            if content_len is not None:
                require(int(content_len) == asset.size, f"AP .meta Content-Length mismatch: {content_len}")
            body = b"".join(self._read(response, self.ap_meta_limit_bytes))
        require(len(body) == asset.size, f"Truncated AP .meta body: {len(body)} != {asset.size}")
        digest = sha256(body).hexdigest()
        receipt = {
            "url": url,
            "key": asset.key,
            "listed_etag": asset.etag,
            "object_bytes": asset.size,
            "bytes": len(body),
            "purpose": "ap_meta",
            "sha256": digest,
        }
        self.ledger.append(receipt)
        return body, dict(receipt)


def _is_relevant_candidate_key(name: str) -> bool:
    low = name.lower()
    return bool(re.search(r"(spike|sort|shard|partition)", low)) and low.endswith(RECOGNIZED_EXTS)


def _asset_summary(asset: src.Asset, *, category: str | None = None) -> dict:
    item = {"key": asset.key, "bytes": asset.size, "etag": asset.etag}
    if category is not None:
        item["category"] = category
    return item


def audit_listing(
    prefix: str,
    probe_name: str,
    sorter_rel: str,
    assets: dict[str, src.Asset],
    listing_receipt: dict,
    prior_listing: dict,
) -> dict:
    """Verify session listing snapshot and inventory candidate partition/index assets."""
    snapshot_verification = {
        "matches_prior_receipt": (
            listing_receipt.get("url") == prior_listing.get("url")
            and listing_receipt.get("bytes") == prior_listing.get("bytes")
            and listing_receipt.get("sha256") == prior_listing.get("sha256")
            and listing_receipt.get("key_count") == prior_listing.get("key_count")
        ),
        "url_match": listing_receipt.get("url") == prior_listing.get("url"),
        "bytes_match": listing_receipt.get("bytes") == prior_listing.get("bytes"),
        "sha256_match": listing_receipt.get("sha256") == prior_listing.get("sha256"),
        "key_count_match": listing_receipt.get("key_count") == prior_listing.get("key_count"),
        "live_listing": {
            "url": listing_receipt.get("url"),
            "bytes": listing_receipt.get("bytes"),
            "sha256": listing_receipt.get("sha256"),
            "key_count": listing_receipt.get("key_count"),
        },
        "prior_listing": prior_listing,
    }

    sorter_dir = prefix + sorter_rel.format(probe=probe_name) + "/"
    selected_alf_dir = prefix + f"alf/{probe_name}/"
    selected_raw_dir = prefix + f"raw_ephys_data/{probe_name}/"
    other_alf_probe_re = re.compile(re.escape(prefix + "alf/") + r"(probe\d+)/")
    other_raw_probe_re = re.compile(re.escape(prefix + "raw_ephys_data/") + r"(probe\d+)/")

    frozen_sorter_objects: list[dict] = []
    selected_probe_other_alf_candidates: list[dict] = []
    session_level_partition_or_index_candidates: list[dict] = []
    raw_ephys_companions_not_time_shards: list[dict] = []
    other_probe_ignored_count = 0

    for key in sorted(assets):
        asset = assets[key]
        if key.startswith(sorter_dir):
            frozen_sorter_objects.append(_asset_summary(asset))
            continue

        m_alf = other_alf_probe_re.match(key)
        if m_alf and m_alf.group(1) != probe_name:
            other_probe_ignored_count += 1
            continue
        m_raw = other_raw_probe_re.match(key)
        if m_raw and m_raw.group(1) != probe_name:
            other_probe_ignored_count += 1
            continue

        name = key.rsplit("/", 1)[-1]
        if key.startswith(selected_raw_dir):
            if _is_relevant_candidate_key(name) or name.endswith((".cbin", ".ch", ".meta", ".sync")):
                raw_ephys_companions_not_time_shards.append(
                    _asset_summary(asset, category="raw_ephys_companion_not_time_shard")
                )
            continue

        if _is_relevant_candidate_key(name):
            if key.startswith(selected_alf_dir):
                selected_probe_other_alf_candidates.append(
                    _asset_summary(asset, category="other_alf_event_or_index_descriptor")
                )
            else:
                session_level_partition_or_index_candidates.append(
                    _asset_summary(asset, category="session_level_descriptor")
                )

    return {
        "snapshot_verification": snapshot_verification,
        "frozen_sorter_directory": sorter_dir,
        "frozen_sorter_object_count": len(frozen_sorter_objects),
        "frozen_sorter_objects": frozen_sorter_objects,
        "selected_probe_other_alf_candidates": selected_probe_other_alf_candidates,
        "session_level_partition_or_index_candidates": session_level_partition_or_index_candidates,
        "raw_ephys_companions_not_time_shards": raw_ephys_companions_not_time_shards,
        "other_probe_ignored_count": other_probe_ignored_count,
        "certified_source_side_time_partition_found": False,
        "verdict": "no_certified_source_side_time_partition",
    }


def audit_footer(
    rank: int,
    prefix: str,
    probe_name: str,
    sorter_rel: str,
    assets: dict[str, src.Asset],
    fit_row: dict,
    client: SourceAuditClient,
    enroll: dict,
    limits: dict,
    spool_dir: Path,
) -> dict:
    """Reuse ranks 31-35 footer evidence if unchanged; probe rank 36 metadata-only."""
    sorter_dir = prefix + sorter_rel.format(probe=probe_name) + "/"
    pattern = re.compile(re.escape(sorter_dir) + r"passingSpikes\.table\.[a-f0-9-]{36}\.pqt")
    matches = [assets[k] for k in sorted(assets) if pattern.fullmatch(k)]
    require(len(matches) == 1, f"Expected 1 passingSpikes.table in {sorter_dir}, got {len(matches)}")
    passing = matches[0]

    if rank in (31, 32, 33, 34, 35):
        require(
            asdict(passing) == fit_row.get("sorted_asset"),
            f"Rank {rank} passingSpikes.table differs from prior fit-first receipt",
        )
        rg_rows = fit_row["row_groups"]
        any_idx = any(
            flags["column_index"] or flags["offset_index"]
            for rg in rg_rows
            for flags in rg["page_index_flags"].values()
        )
        return {
            "footer_source": "reused_from_fit_first_receipt",
            "sorted_asset": asdict(passing),
            "footer": fit_row["footer"],
            "row_group_count": len(rg_rows),
            "row_groups": rg_rows,
            "physical_screen": fit_row["physical_screen"],
            "any_page_index_advertised": any_idx,
            "isolated_fit_admitted": fit_row["physical_screen"]["isolated_complete_fit_plans"] > 0,
        }

    require(rank == 36, f"Unexpected candidate rank: {rank}")
    policy = {
        "max_sorted_range_bytes": limits["max_sort_logical_object_bytes"],
        "max_footer_bytes": limits["max_footer_bytes"],
    }
    with TemporaryFile(dir=spool_dir) as spool:
        view = fit_first.FooterProbe(client, passing, spool, policy)
        layout = layout_api._layout(view.metadata, view.received)
        viable, audit = fit_first.projections(layout, screening.candidate_windows(enroll), limits)
        rg_rows = fit_first._metadata_view(view, layout)
        footer_info = {
            "sha256": view.footer_sha256,
            "upper_bytes": view.upper_bytes,
            "metadata_bytes": view.metadata_bytes,
        }
    any_idx = any(
        flags["column_index"] or flags["offset_index"]
        for rg in rg_rows
        for flags in rg["page_index_flags"].values()
    )
    return {
        "footer_source": "fresh_metadata_only_probe",
        "sorted_asset": asdict(passing),
        "footer": footer_info,
        "row_group_count": len(rg_rows),
        "row_groups": rg_rows,
        "physical_screen": audit,
        "any_page_index_advertised": any_idx,
        "isolated_fit_admitted": len(viable) > 0,
    }


def parse_ap_meta_fields(text: str) -> dict:
    """Extract only non-sensitive numeric/structural SpikeGLX AP .meta fields."""
    kv: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.lstrip("~").strip()
        v = v.strip()
        if any(tok in k.lower() for tok in META_TEXT_SENSITIVE) and k not in ("fileTimeSecs", "fileSizeBytes"):
            continue
        kv[k] = v

    samp_rate = None
    if "imSampRate" in kv:
        val = float(kv["imSampRate"])
        if math.isfinite(val) and val > 0:
            samp_rate = val

    saved_chans = None
    if "nSavedChans" in kv:
        val_i = int(kv["nSavedChans"])
        if val_i > 0:
            saved_chans = val_i

    file_time_s = None
    if "fileTimeSecs" in kv:
        val_t = float(kv["fileTimeSecs"])
        if math.isfinite(val_t) and val_t >= 0:
            file_time_s = val_t

    file_size_b = int(kv["fileSizeBytes"]) if kv.get("fileSizeBytes", "").isdigit() else None
    probe_type = kv.get("imDatPrb_type")
    if probe_type is not None and not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", probe_type):
        probe_type = None
    type_this = kv.get("typeThis")
    if type_this is not None and not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", type_this):
        type_this = None

    return {
        "imSampRate": samp_rate,
        "nSavedChans": saved_chans,
        "fileTimeSecs": file_time_s,
        "fileSizeBytes": file_size_b,
        "imDatPrb_type": probe_type,
        "typeThis": type_this,
        "valid_numeric_header": samp_rate is not None and saved_chans is not None,
    }


def audit_ap(
    prefix: str,
    probe_name: str,
    assets: dict[str, src.Asset],
    client: SourceAuditClient,
    max_meta_candidates: int,
) -> dict:
    """Inventory AP/sync companions by key and corroborate unique acquisition-stem joins."""
    raw_dir = prefix + f"raw_ephys_data/{probe_name}/"
    ap_meta_re = re.compile(re.escape(raw_dir) + r"_spikeglx_([^/]+\.imec\d*)\.ap\.[a-f0-9-]{36}\.meta")
    sync_npy_re = re.compile(re.escape(raw_dir) + r"_spikeglx_([^/]+\.imec\d*)\.sync\.[a-f0-9-]{36}\.npy")

    ap_candidates: list[tuple[str, src.Asset]] = []
    sync_objects: list[dict] = []
    other_companions: list[dict] = []

    for key in sorted(assets):
        if not key.startswith(raw_dir):
            continue
        asset = assets[key]
        m_ap = ap_meta_re.fullmatch(key)
        if m_ap:
            ap_candidates.append((m_ap.group(1), asset))
            continue
        m_sy = sync_npy_re.fullmatch(key)
        if m_sy:
            sync_objects.append({"key": key, "bytes": asset.size, "etag": asset.etag, "acquisition_stem": m_sy.group(1)})
            continue
        other_companions.append({"key": key, "bytes": asset.size, "etag": asset.etag})

    require(len(ap_candidates) <= max_meta_candidates, f"Too many AP .meta candidates: {len(ap_candidates)}")
    client.allowed_ap_meta_keys = {asset.key for _, asset in ap_candidates}

    parsed_ap: list[dict] = []
    for stem, asset in ap_candidates:
        body, receipt = client.fetch_meta_bytes(asset)
        fields = parse_ap_meta_fields(body.decode("utf-8", errors="replace"))
        parsed_ap.append(
            {
                "key": asset.key,
                "bytes": asset.size,
                "etag": asset.etag,
                "sha256": receipt["sha256"],
                "acquisition_stem": stem,
                **fields,
            }
        )

    digests = [item["sha256"] for item in parsed_ap]
    distinct_digests = len(set(digests))
    all_digests_equal = bool(len(digests) > 1 and distinct_digests == 1)

    sync_stem = sync_objects[0]["acquisition_stem"] if len(sync_objects) == 1 else None
    matched_ap = (
        [item for item in parsed_ap if item["acquisition_stem"] == sync_stem]
        if sync_stem is not None
        else []
    )
    corroborated = bool(
        len(sync_objects) == 1
        and len(matched_ap) == 1
        and matched_ap[0]["valid_numeric_header"]
    )
    matched_key = matched_ap[0]["key"] if corroborated else None

    if len(parsed_ap) == 1 and corroborated:
        status = "unique_ap_and_sync_stem_match"
    elif len(parsed_ap) > 1 and corroborated:
        status = "stem_join_corroborated_despite_multiple_ap_meta"
    elif all_digests_equal:
        status = "content_equivalent_ap_meta_without_unique_stem_join"
    else:
        status = "ambiguous_no_unique_stem_join"

    return {
        "raw_ephys_directory": raw_dir,
        "ap_meta_count": len(parsed_ap),
        "sync_npy_count": len(sync_objects),
        "distinct_ap_meta_digests": distinct_digests,
        "all_ap_meta_digests_equal": all_digests_equal,
        "ap_meta_candidates": parsed_ap,
        "sync_objects": sync_objects,
        "recording_companions_by_key": other_companions,
        "exact_stem_join_corroborated": corroborated,
        "corroborated_ap_meta_key": matched_key,
        "corroborated_acquisition_stem": sync_stem if corroborated else None,
        "corroboration_status": status,
        "scope_note": SOURCE_PAIRING_NOTE,
    }


def _check_frozen_inputs() -> tuple[dict, dict, dict, dict, dict]:
    audit_proto = contract.pinned_json(PROTOCOL)
    parents = audit_proto["parents"]
    fit_proto = contract.pinned_json(parents["fit_first_protocol"])
    fit_receipt = contract.pinned_json(parents["fit_first_receipt"])
    base = contract.pinned_json(parents["public_source"])
    multiscale_proto = contract.pinned_json(fit_proto["inputs"]["parent"])

    for rel_path, expected_sha in audit_proto["source_code_sha256"].items():
        require(temporal._sha(contract.ROOT / rel_path) == expected_sha, f"Source hash mismatch: {rel_path}")
    return audit_proto, fit_proto, fit_receipt, base, multiscale_proto


def audit_candidate(
    candidate: dict,
    fit_row: dict,
    base: dict,
    enroll: dict,
    limits: dict,
    ap_cfg: dict,
    cache_dir: Path,
) -> tuple[dict, dict, dict]:
    """Run strictly read-only source-partition & AP corroboration audit for one frozen candidate."""
    rank = int(candidate["rank"])
    for k in ingress.ID_FIELDS:
        require(fit_row.get(k) == candidate.get(k), f"Candidate identity mismatch for rank {rank} field {k}")

    prior_listing = fit_row["metadata_transport"]["objects"][0]
    prefix_vals = parse_qs(urlsplit(prior_listing["url"]).query).get("prefix", [])
    require(len(prefix_vals) == 1, f"Missing exact session prefix in prior receipt for rank {rank}")
    prefix = prefix_vals[0]
    require(
        prefix.startswith(f"data/{candidate['lab']}/Subjects/{candidate['subject']}/"),
        f"Prior listing prefix does not match candidate identity for rank {rank}",
    )
    client = SourceAuditClient(
        cache_dir,
        base,
        limits,
        prefix,
        allow_footer_probe=(rank == 36),
        ap_meta_limit_bytes=ap_cfg["ap_meta_limit_bytes"],
        max_meta_candidates=ap_cfg["max_meta_candidates_per_mouse"],
    )
    assets = client.manifest(prefix)
    listing_receipt = dict(client.ledger[0])
    part = audit_listing(prefix, candidate["probe_name"], base["sources"]["sort_revision"], assets, listing_receipt, prior_listing)
    foot = audit_footer(
        rank,
        prefix,
        candidate["probe_name"],
        base["sources"]["sort_revision"],
        assets,
        fit_row,
        client,
        enroll,
        limits,
        cache_dir,
    )
    ap = audit_ap(prefix, candidate["probe_name"], assets, client, ap_cfg["max_meta_candidates_per_mouse"])

    identity = {k: candidate[k] for k in ingress.ID_FIELDS}
    partition_entry = {**identity, **part, **foot}
    ap_entry = {**identity, **ap}
    transport_entry = {
        **identity,
        "GETs": client.request_count,
        "received_bytes": client.bytes_received,
        "objects": client.ledger,
        "opens": client.opens,
    }
    return partition_entry, ap_entry, transport_entry


def main() -> None:
    audit_proto, fit_proto, fit_receipt, base, multiscale_proto = _check_frozen_inputs()
    out_path = contract.ROOT / audit_proto["artifacts"]["result"]
    require(not out_path.exists() and not out_path.is_symlink(), "Refusing to overwrite existing source audit JSON")

    limits = {**multiscale_proto["transport"], **fit_proto["transport"], **audit_proto["transport"]}
    enroll = multiscale_proto["enrollment"]
    fit_rows = {int(row["rank"]): row for row in fit_receipt["candidates"]}
    cache_dir = Path.home() / "Library/Caches/magi-hg/ibl-m4-source-audit-v1"
    require(not cache_dir.is_symlink(), "Audit cache directory must not be a symlink")
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    started = datetime.now(timezone.utc).isoformat()
    partitions: list[dict] = []
    ap_entries: list[dict] = []
    transports: list[dict] = []

    for cand in fit_proto["candidates"]:
        rank = int(cand["rank"])
        part, ap, trans = audit_candidate(
            cand,
            fit_rows[rank],
            base,
            enroll,
            limits,
            audit_proto["ap"],
            cache_dir,
        )
        partitions.append(part)
        ap_entries.append(ap)
        transports.append(trans)
        print(
            f"[M4 source-audit] rank {rank} ({cand['subject']}): "
            f"snap={part['snapshot_verification']['matches_prior_receipt']} "
            f"isolated={part['isolated_fit_admitted']} "
            f"ap={ap['corroboration_status']} ({trans['GETs']} GETs, {trans['received_bytes']} B)",
            flush=True,
        )

    total_gets = sum(t["GETs"] for t in transports)
    total_bytes = sum(t["received_bytes"] for t in transports)
    report = {
        "schema": RESULT,
        "protocol": PROTOCOL,
        "reader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition_audit_registry": partitions,
        "ap_corroboration_registry": ap_entries,
        "transport_summary": {
            "total_GETs": total_gets,
            "total_received_bytes": total_bytes,
            "spike_column_bytes_requested": 0,
            "sync_array_bytes_requested": 0,
            "waveform_bytes_requested": 0,
            "per_mouse": transports,
        },
        "decision": {
            "snapshots_matched": sum(1 for p in partitions if p["snapshot_verification"]["matches_prior_receipt"]),
            "certified_source_side_partitions": sum(1 for p in partitions if p["certified_source_side_time_partition_found"]),
            "isolated_fit_admitted_mice": sum(1 for p in partitions if p["isolated_fit_admitted"]),
            "any_page_index_advertised": any(p["any_page_index_advertised"] for p in partitions),
            "ap_stem_joins_corroborated": sum(1 for a in ap_entries if a["exact_stem_join_corroborated"]),
            "outcome_split_created": False,
            "prediction_scores": None,
            "automatic_promotion": "none",
        },
    }
    with out_path.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(f"[M4 source-audit] wrote {out_path} ({total_gets} GETs, {total_bytes} B)", flush=True)


if __name__ == "__main__":
    main()
