"""Unit tests for M4 read-only source-partition & AP metadata corroboration audit."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, quote, unquote, urlsplit
from urllib.request import Request
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.magi_hg_round import m0_ibl_sources as src
from experiments.magi_hg_round import m4_ibl_source_audit as sa


def _build_parquet_bytes(row_groups: list[tuple[float, float, int]]) -> bytes:
    times_list, samples_list, clusters_list = [], [], []
    base_sample = 0
    for lo, hi, count in row_groups:
        ts = np.linspace(lo, hi, count, dtype=np.float64)
        times_list.append(ts)
        samples_list.append(np.arange(base_sample, base_sample + count, dtype=np.uint64) * 10)
        clusters_list.append(np.arange(count, dtype=np.uint16))
        base_sample += count
    table = pa.table(
        {
            "times": pa.array(np.concatenate(times_list), type=pa.float64()),
            "samples": pa.array(np.concatenate(samples_list), type=pa.uint64()),
            "clusters": pa.array(np.concatenate(clusters_list), type=pa.uint16()),
        }
    )
    out = pa.BufferOutputStream()
    pq.write_table(table, out, row_group_size=row_groups[0][2])
    return out.getvalue().to_pybytes()


def _s3_xml(prefix: str, items: list[tuple[str, int, str]]) -> bytes:
    root = ET.Element("ListBucketResult")
    ET.SubElement(root, "IsTruncated").text = "false"
    ET.SubElement(root, "Prefix").text = prefix
    ET.SubElement(root, "KeyCount").text = str(len(items))
    for key, size, etag in items:
        c = ET.SubElement(root, "Contents")
        ET.SubElement(c, "Key").text = key
        ET.SubElement(c, "Size").text = str(size)
        ET.SubElement(c, "ETag").text = etag
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _mock_client_cls(prefix: str, blobs: dict[str, tuple[bytes, str]], xml_bytes: bytes):
    bucket = "https://official.invalid/"
    xml_url = f"{bucket}?list-type=2&prefix={quote(prefix, safe='')}&max-keys=500"
    # Match m0_ibl_sources.manifest URL construction (urlencode)
    import urllib.parse

    manifest_url = bucket + "?" + urllib.parse.urlencode({"list-type": 2, "prefix": prefix, "max-keys": 500})
    opened: list[tuple[str, str | None]] = []

    class FakeSourceClient(sa.SourceAuditClient):
        def __init__(self, root: Path, base: dict, limits: dict, pfx: str, **kw):
            super().__init__(root, {**base, "sources": {**base["sources"], "bucket": bucket}}, limits, pfx, **kw)
            self._fake_opened = opened

        @contextmanager
        def _open(self, request):
            # Trigger all SourceAuditClient security & allowlist checks first, then serve from in-memory blobs.
            link = request if isinstance(request, str) else request.full_url
            headers = {} if isinstance(request, str) else {k.lower(): v for k, v in request.header_items()}
            byte_range = headers.get("range")
            loc = urlsplit(link)
            sa.require(loc.scheme == "https" and loc.netloc == "official.invalid" and not loc.fragment, "Non-official IBL endpoint")
            if loc.query:
                q = parse_qs(loc.query)
                sa.require(loc.path == "/" and q.get("prefix") == [self.session_prefix] and byte_range is None, "Bad query")
                self.request_count += 1
                self._fake_opened.append((link, None))
                resp = BytesIO(xml_bytes)
                resp.status = 200
                resp.headers = {"Content-Length": str(len(xml_bytes))}
                resp.geturl = lambda: link
                yield resp
                return

            path = unquote(loc.path).lstrip("/")
            sa.require(path.startswith(self.session_prefix), "Outside prefix")
            sa.require(not any(tok in path.lower() for tok in sa.FORBIDDEN_PATH_TOKENS), f"Forbidden token: {path}")
            if "passingSpikes.table" in path and path.endswith(".pqt"):
                sa.require(self.allow_footer_probe and byte_range is not None, "Footer probe disallowed or no range")
            elif path in self.allowed_ap_meta_keys:
                sa.require(byte_range is None, "AP meta requires full GET")
            else:
                raise src.IntakeError(f"Unpermitted object path: {path}")

            self.request_count += 1
            self._fake_opened.append((link, byte_range))
            raw, etag = blobs[path]
            if byte_range is not None:
                lo_s, hi_s = byte_range.removeprefix("bytes=").split("-")
                lo, hi = int(lo_s), int(hi_s)
                chunk = raw[lo:hi + 1]
                resp = BytesIO(chunk)
                resp.status = 206
                resp.headers = {
                    "ETag": etag,
                    "Content-Range": f"bytes {lo}-{hi}/{len(raw)}",
                    "Content-Length": str(len(chunk)),
                    "Content-Encoding": "identity",
                }
            else:
                resp = BytesIO(raw)
                resp.status = 200
                resp.headers = {"ETag": etag, "Content-Length": str(len(raw))}
            resp.geturl = lambda: link
            yield resp

    return FakeSourceClient, opened, manifest_url


def test_source_audit_client_blocks_forbidden_extensions_and_unlisted_paths(tmp_path: Path):
    base = {"sources": {"bucket": "https://official.invalid/"}, "budget": {}}
    limits = {"max_gets_per_mouse": 18, "max_bytes_per_mouse": 1_572_864, "socket_timeout_s": 5}
    prefix = "data/lab/Subjects/mouse/2021-01-01/001/"
    client = sa.SourceAuditClient(
        tmp_path,
        base,
        limits,
        prefix,
        allow_footer_probe=False,
        ap_meta_limit_bytes=65536,
        max_meta_candidates=4,
    )
    client.allowed_ap_meta_keys = {prefix + "raw_ephys_data/probe01/_spikeglx_ephysData_g0_t0.imec1.ap.00000000-0000-0000-0000-000000000001.meta"}

    for bad_path in (
        prefix + "raw_ephys_data/probe01/_spikeglx_ephysData_g0_t0.imec1.sync.00000000-0000-0000-0000-000000000002.npy",
        prefix + "raw_ephys_data/probe01/_spikeglx_ephysData_g0_t0.imec1.ap.00000000-0000-0000-0000-000000000003.cbin",
        prefix + "raw_ephys_data/probe01/_spikeglx_ephysData_g0_t0.imec1.ap.00000000-0000-0000-0000-000000000004.ch",
        prefix + "alf/probe01/pykilosort/#2024-05-06#/passingSpikes.table.00000000-0000-0000-0000-000000000005.pqt",
        "data/other/Subjects/x/meta",
    ):
        with pytest.raises(src.IntakeError):
            with client._open("https://official.invalid/" + quote(bad_path, safe="/")):
                pass
    assert client.request_count == 0


def test_parse_ap_meta_strips_paths_and_requires_positive_numeric_fields():
    raw = (
        "fileName=C:/sensitive/local/path/ephysData_g0_t0.imec1.ap.bin\n"
        "imRoFile=D:/secret/bank.imro\n"
        "imSampRate=30000.06234\n"
        "nSavedChans=385\n"
        "fileTimeSecs=4200.5\n"
        "fileSizeBytes=12345678\n"
        "imDatPrb_type=0\n"
        "typeThis=imec\n"
    )
    parsed = sa.parse_ap_meta_fields(raw)
    assert parsed["valid_numeric_header"] is True
    assert parsed["imSampRate"] == pytest.approx(30000.06234)
    assert parsed["nSavedChans"] == 385
    assert "fileName" not in parsed and "imRoFile" not in parsed
    assert "sensitive" not in json.dumps(parsed)

    bad = sa.parse_ap_meta_fields("imSampRate=0\nnSavedChans=385\n")
    assert bad["valid_numeric_header"] is False


def test_listing_snapshot_mismatch_partition_dictionary_and_rank36_footer(tmp_path: Path):
    prefix = "data/wittenlab/Subjects/ibl_witten_13/2019-12-03/001/"
    probe = "probe01"
    pqt_key = prefix + f"alf/{probe}/pykilosort/#2024-05-06#/passingSpikes.table.11111111-1111-1111-1111-111111111111.pqt"
    other_probe_key = prefix + "alf/probe00/pykilosort/#2024-05-06#/spikes.times.22222222-2222-2222-2222-222222222222.npy"
    cbin_key = prefix + f"raw_ephys_data/{probe}/_spikeglx_ephysData_g0_t0.imec1.ap.33333333-3333-3333-3333-333333333333.cbin"
    meta_a_key = prefix + f"raw_ephys_data/{probe}/_spikeglx_ephysData_g0_t0.imec1.ap.44444444-4444-4444-4444-444444444444.meta"
    meta_b_key = prefix + f"raw_ephys_data/{probe}/_spikeglx_altRun_g0_t0.imec1.ap.55555555-5555-5555-5555-555555555555.meta"
    sync_key = prefix + f"raw_ephys_data/{probe}/_spikeglx_ephysData_g0_t0.imec1.sync.66666666-6666-6666-6666-666666666666.npy"

    pqt_bytes = _build_parquet_bytes([(0.0, 2200.0, 16), (2200.0, 4000.0, 16)])
    meta_a = b"imSampRate=30000\nnSavedChans=385\nfileTimeSecs=4000\n"
    meta_b = b"imSampRate=30000\nnSavedChans=385\nfileTimeSecs=500\n"
    blobs = {
        pqt_key: (pqt_bytes, '"pqt-etag"'),
        meta_a_key: (meta_a, '"meta-a"'),
        meta_b_key: (meta_b, '"meta-b"'),
    }
    xml_items = [
        (pqt_key, len(pqt_bytes), '"pqt-etag"'),
        (other_probe_key, 999, '"other"'),
        (cbin_key, 88888, '"cbin"'),
        (meta_a_key, len(meta_a), '"meta-a"'),
        (meta_b_key, len(meta_b), '"meta-b"'),
        (sync_key, 2048, '"sync"'),
    ]
    xml_bytes = _s3_xml(prefix, xml_items)
    client_cls, opened, manifest_url = _mock_client_cls(prefix, blobs, xml_bytes)

    base = {
        "sources": {
            "bucket": "https://official.invalid/",
            "sort_revision": "alf/{probe}/pykilosort/#2024-05-06#",
        },
        "budget": {
            "manifest_per_session_key_limit": 500,
            "max_small_object_bytes": 1048576,
            "max_passing_spikes_bytes": 100663296,
        },
    }
    limits = {
        "max_gets_per_mouse": 18,
        "max_bytes_per_mouse": 1_572_864,
        "max_sorted_range_bytes": 10_000_000,
        "max_sort_logical_object_bytes": 10_000_000,
        "max_footer_bytes": 65536,
        "max_projected_bytes_per_target": 10_000_000,
        "max_projected_row_groups_per_target": 4,
        "socket_timeout_s": 5,
    }
    enroll = {"phase_s": 180, "fit_gap_s": 60, "grid_step_s": 30, "max_start_positions": 10}
    ap_cfg = {"ap_meta_limit_bytes": 65536, "max_meta_candidates_per_mouse": 4}

    client = client_cls(
        tmp_path,
        base,
        limits,
        prefix,
        allow_footer_probe=True,
        ap_meta_limit_bytes=ap_cfg["ap_meta_limit_bytes"],
        max_meta_candidates=ap_cfg["max_meta_candidates_per_mouse"],
    )
    assets = client.manifest(prefix)
    # Force snapshot mismatch check against an altered prior digest
    part = sa.audit_listing(
        prefix,
        probe,
        base["sources"]["sort_revision"],
        assets,
        client.ledger[0],
        {"url": manifest_url, "bytes": len(xml_bytes) + 1, "sha256": "deadbeef", "key_count": len(xml_items)},
    )
    assert part["snapshot_verification"]["matches_prior_receipt"] is False
    assert part["snapshot_verification"]["sha256_match"] is False
    assert part["other_probe_ignored_count"] == 1
    assert part["certified_source_side_time_partition_found"] is False
    assert any(c["key"] == cbin_key for c in part["raw_ephys_companions_not_time_shards"])

    foot = sa.audit_footer(36, prefix, probe, base["sources"]["sort_revision"], assets, {}, client, enroll, limits, tmp_path)
    assert foot["footer_source"] == "fresh_metadata_only_probe"
    assert foot["isolated_fit_admitted"] is False
    assert foot["row_group_count"] == 2
    assert foot["any_page_index_advertised"] is False

    ap = sa.audit_ap(prefix, probe, assets, client, ap_cfg["max_meta_candidates_per_mouse"])
    assert ap["ap_meta_count"] == 2 and ap["sync_npy_count"] == 1
    assert ap["distinct_ap_meta_digests"] == 2
    assert ap["all_ap_meta_digests_equal"] is False
    assert ap["exact_stem_join_corroborated"] is True
    assert ap["corroborated_ap_meta_key"] == meta_a_key
    assert ap["corroboration_status"] == "stem_join_corroborated_despite_multiple_ap_meta"
    assert "source_pairing_evidence_only" in ap["scope_note"]
    # Confirm zero column-chunk or sync-array opens occurred
    assert client.request_count == 6  # 1 manifest + 3 footer metadata + 2 ap .meta
    assert all("times" not in str(o) and "sync" not in o[0] for o in opened)


def test_identical_ap_digests_reported_without_false_unique_selection(tmp_path: Path):
    prefix = "data/lab/Subjects/m/2020-01-01/001/"
    probe = "probe00"
    k1 = prefix + f"raw_ephys_data/{probe}/_spikeglx_runA_g0_t0.imec0.ap.11111111-1111-1111-1111-111111111111.meta"
    k2 = prefix + f"raw_ephys_data/{probe}/_spikeglx_runB_g0_t0.imec0.ap.22222222-2222-2222-2222-222222222222.meta"
    same_meta = b"imSampRate=30000\nnSavedChans=385\n"
    xml_bytes = _s3_xml(prefix, [(k1, len(same_meta), '"e1"'), (k2, len(same_meta), '"e2"')])
    client_cls, _, _ = _mock_client_cls(prefix, {k1: (same_meta, '"e1"'), k2: (same_meta, '"e2"')}, xml_bytes)
    base = {"sources": {"bucket": "https://official.invalid/", "sort_revision": "alf/{probe}/pykilosort/#2024-05-06#"}, "budget": {"max_small_object_bytes": 1048576, "manifest_per_session_key_limit": 500}}
    limits = {"max_gets_per_mouse": 18, "max_bytes_per_mouse": 1_572_864, "socket_timeout_s": 5}
    client = client_cls(tmp_path, base, limits, prefix, allow_footer_probe=False, ap_meta_limit_bytes=65536, max_meta_candidates=4)
    assets = client.manifest(prefix)
    ap = sa.audit_ap(prefix, probe, assets, client, 4)
    assert ap["all_ap_meta_digests_equal"] is True
    assert ap["exact_stem_join_corroborated"] is False
    assert ap["corroboration_status"] == "content_equivalent_ap_meta_without_unique_stem_join"


def test_ranks_31_35_reuse_footer_without_extra_gets_and_refuse_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prefix = "data/mainenlab/Subjects/ZFM-01576/2020-12-03/001/"
    probe = "probe00"
    pqt_key = prefix + f"alf/{probe}/pykilosort/#2024-05-06#/passingSpikes.table.e4ba2e42-24c8-4d85-82f5-eecba025523c.pqt"
    asset = src.Asset(pqt_key, 100, '"etag31"')
    fit_row = {
        "rank": 31,
        "sorted_asset": asdict(asset),
        "footer": {"sha256": "abc", "upper_bytes": 10, "metadata_bytes": 5},
        "row_groups": [{"row_group": 0, "page_index_flags": {"times": {"column_index": False, "offset_index": False}}}],
        "physical_screen": {"isolated_complete_fit_plans": 0},
    }
    base = {"sources": {"bucket": "https://official.invalid/", "sort_revision": "alf/{probe}/pykilosort/#2024-05-06#"}, "budget": {"max_small_object_bytes": 1048576, "manifest_per_session_key_limit": 500}}
    limits = {"max_gets_per_mouse": 18, "max_bytes_per_mouse": 1_572_864, "socket_timeout_s": 5}
    client = sa.SourceAuditClient(tmp_path, base, limits, prefix, allow_footer_probe=False, ap_meta_limit_bytes=65536, max_meta_candidates=4)
    foot = sa.audit_footer(31, prefix, probe, base["sources"]["sort_revision"], {pqt_key: asset}, fit_row, client, {}, limits, tmp_path)
    assert foot["footer_source"] == "reused_from_fit_first_receipt"
    assert client.request_count == 0

    existing = tmp_path / "out.json"
    existing.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(sa, "_check_frozen_inputs", lambda: ({"artifacts": {"result": str(existing)}}, {}, {}, {}, {}))
    monkeypatch.setattr(sa.contract, "ROOT", Path("/"))
    with pytest.raises(src.IntakeError, match="Refusing to overwrite"):
        sa.main()


def test_audit_candidate_derives_prefix_without_date_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prefix = "data/mainenlab/Subjects/ZFM-01576/2020-12-03/001/"
    probe = "probe00"
    pqt_key = prefix + f"alf/{probe}/pykilosort/#2024-05-06#/passingSpikes.table.e4ba2e42-24c8-4d85-82f5-eecba025523c.pqt"
    meta_key = prefix + f"raw_ephys_data/{probe}/_spikeglx_ephysData_g0_t0.imec0.ap.44444444-4444-4444-4444-444444444444.meta"
    sync_key = prefix + f"raw_ephys_data/{probe}/_spikeglx_ephysData_g0_t0.imec0.sync.66666666-6666-6666-6666-666666666666.npy"
    meta_b = b"imSampRate=30000\nnSavedChans=385\n"
    pqt_asset = src.Asset(pqt_key, 100, '"etag31"')
    xml_bytes = _s3_xml(prefix, [(pqt_key, 100, '"etag31"'), (meta_key, len(meta_b), '"m1"'), (sync_key, 512, '"s1"')])
    client_cls, _, manifest_url = _mock_client_cls(prefix, {meta_key: (meta_b, '"m1"')}, xml_bytes)
    monkeypatch.setattr(sa, "SourceAuditClient", client_cls)

    cand = {"rank": 31, "subject": "ZFM-01576", "eid": "e1", "pid": "p1", "lab": "mainenlab", "probe_name": probe}
    fit_row = {
        **cand,
        "sorted_asset": asdict(pqt_asset),
        "footer": {"sha256": "abc", "upper_bytes": 10, "metadata_bytes": 5},
        "row_groups": [{"row_group": 0, "page_index_flags": {"times": {"column_index": False, "offset_index": False}}}],
        "physical_screen": {"isolated_complete_fit_plans": 0},
        "metadata_transport": {"objects": [{"url": manifest_url, "bytes": len(xml_bytes), "sha256": sha256(xml_bytes).hexdigest(), "key_count": 3}]},
    }
    base = {"sources": {"bucket": "https://official.invalid/", "sort_revision": "alf/{probe}/pykilosort/#2024-05-06#"}, "budget": {"max_small_object_bytes": 1048576, "manifest_per_session_key_limit": 500}}
    limits = {"max_gets_per_mouse": 18, "max_bytes_per_mouse": 1_572_864, "socket_timeout_s": 5}
    part, ap, trans = sa.audit_candidate(cand, fit_row, base, {}, limits, {"ap_meta_limit_bytes": 65536, "max_meta_candidates_per_mouse": 4}, tmp_path)
    assert part["snapshot_verification"]["matches_prior_receipt"] is True
    assert ap["exact_stem_join_corroborated"] is True
    assert trans["GETs"] == 2
