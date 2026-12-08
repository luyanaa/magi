"""Complete the interrupted H0 transport with one fresh object and one exact suffix."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import http.client
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

import SimpleITK as sitk

from . import h0_hcptrt_raw_audit as audit
from .h0_hcptrt_projection import _need
from .launch_contract import ROOT, pinned_json

CONTINUATION = {"path": "results/magi_hg/h0_hcptrt_raw_prefix_v1_transport_continuation.json",
                "sha256": "e35a24bc7ab3a1a618a019da409a467de07a22094142accf926b962fd06eab8c",
                "commit": "44ceee1398fe4a77ddf53da28af65045ffd59ea3"}


def copy_locked_prefix(partial, dest, prefix):
    _need(partial.parent.is_dir() and not partial.parent.is_symlink() and partial.parent.stat().st_uid == os.getuid()
          and not (partial.parent.stat().st_mode & 0o077) and partial.is_file() and not partial.is_symlink()
          and partial.stat().st_uid == os.getuid() and partial.stat().st_size == prefix["bytes"],
          "The protected interrupted scratch file differs from the continuation lock")
    digest = sha256()
    with partial.open("rb") as source, dest.open("xb") as target:
        head = source.read(65536)
        _need(sha256(head).hexdigest() == prefix["first_65536_sha256"], "Carried raw header digest differs")
        digest.update(head)
        target.write(head)
        while part := source.read(1 << 20):
            digest.update(part)
            target.write(part)
    _need(dest.stat().st_size == prefix["bytes"] and digest.hexdigest() == prefix["sha256"],
          "Carried incomplete transport digest differs")
    return digest


def append_exact_suffix(response, out, digest, start, total, expected_sha):
    size = total - start
    _need(response.status == 206 and response.getheader("Content-Range") == f"bytes {start}-{total - 1}/{total}"
          and response.getheader("Content-Length") == str(size)
          and response.getheader("Content-Encoding", "identity") == "identity", "Suffix response did not honor the locked exact byte range")
    suffix_digest = sha256()
    remaining = size
    while remaining:
        part = response.read(min(1 << 20, remaining))
        _need(bool(part), "Truncated exact suffix response")
        digest.update(part)
        suffix_digest.update(part)
        out.write(part)
        remaining -= len(part)
    _need(digest.hexdigest() == expected_sha, "Combined raw SHA-256 differs from the nominated whole object")
    return suffix_digest.hexdigest()


def resume_second(url, target, prefix, dest, socket_timeout):
    location = urlsplit(url)
    _need(location.scheme == "https" and location.netloc == "sftp.conp.ca"
          and not location.query and not location.fragment and not location.path.startswith("//"), "No approved public continuation URL")
    start, size = prefix["bytes"], prefix["remaining_bytes"]
    _need(65536 <= start < target["bytes"] and start + size == target["bytes"], "Continuation range is inconsistent")
    partial = Path(tempfile.gettempdir()) / prefix["temporary_directory_basename"] / prefix["file"]
    digest = copy_locked_prefix(partial, dest, prefix)
    connection = http.client.HTTPSConnection(location.hostname, timeout=socket_timeout)
    headers = {"Range": f'bytes={start}-{target["bytes"] - 1}',
               "Accept-Encoding": "identity", "User-Agent": "magi-hg-h0-raw-continuation/1"}
    try:
        connection.request("GET", location.path, headers=headers)
        with connection.getresponse() as response, dest.open("ab") as out:
            suffix_sha = append_exact_suffix(response, out, digest, start, target["bytes"], target["sha256"])
    finally:
        connection.close()
    _need(dest.stat().st_size == target["bytes"], "Combined file length differs after the exact suffix")
    return {"url": url, "mode": "suffix_continuation", "status": 206, "received_bytes": size,
            "byte_range_half_open": [start, target["bytes"]], "suffix_sha256": suffix_sha,
            "carried_prefix_sha256": prefix["sha256"], "assembled_object_bytes": target["bytes"],
            "sha256": target["sha256"], "object_digest_verified": True}


def fetch_first(url, target, limit, dest):
    reader = audit.Reader(limit)
    reader.get(url, target["bytes"], size=target["bytes"], dest=dest, expected=("sha256", target["sha256"]))
    return reader.ledger[0]


class StagedReader(audit.Reader):
    """Serve already verified raw objects from protected ephemeral staging."""
    def __init__(self, limits, receipts, paths):
        super().__init__(limits)
        self.ledger = list(receipts)
        self.gets = len(receipts)
        self.bytes = sum(r["received_bytes"] for r in receipts)
        self.paths = paths

    def annex(self, source, pointer, limit, *, dest=None, header=False):
        if dest is None:
            return super().annex(source, pointer, limit, dest=dest, header=header)
        _need(not header and pointer.algorithm == "sha256" and pointer.digest in self.paths,
              "Unexpected object in the continuation; no additional raw downloads are permitted")
        path = self.paths[pointer.digest]
        _need(path.stat().st_size == pointer.bytes and pointer.bytes <= limit,
              "Staged whole raw file does not match the locked size")
        return path


def main():
    protocol = pinned_json(audit.PROTOCOL)
    continuation = pinned_json(CONTINUATION)
    _need(continuation["parent_protocol"] == audit.PROTOCOL, "Recovery points to another scientific lock")
    output = ROOT / protocol["artifacts"]["result"]
    _need(not output.exists() and not output.is_symlink(), "Refusing to overwrite the locked raw replay result")
    previous = pinned_json(protocol["parents"]["result"])
    pair = protocol["pair"]
    bounds = continuation["execution"]
    limits = protocol["transport"]
    prefix = continuation["partial"]
    route = [next(r["url"] for r in previous["transport"]["requests"] if r["status"] == 206
                  and r["sha256"] == target["first_65536_sha256"]
                  and f'SHA256E-s{target["bytes"]}--{target["sha256"]}.nii.gz' in r["url"]) for target in pair]
    _need(bounds["max_anonymous_raw_continuation_gets"] == 2 and pair[1]["session"] == prefix["session"]
          and pair[0]["bytes"] + prefix["remaining_bytes"] == bounds["max_anonymous_raw_continuation_bytes"], "Raw continuation budget or identity differs")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    with tempfile.TemporaryDirectory(prefix="h0-transport-continued-") as work:
        work = Path(work)
        paths = [work / f'{target["session"]}.nii.gz' for target in pair]
        with ThreadPoolExecutor(max_workers=2) as workers:
            a = workers.submit(fetch_first, route[0], pair[0], limits, paths[0])
            b = workers.submit(resume_second, route[1], pair[1], prefix, paths[1], limits["socket_timeout_s"])
            receipts = [a.result(), b.result()]
        print(f'[H0 raw] continuation assembled and verified both frozen raw objects; new raw bytes={sum(r["received_bytes"] for r in receipts)}', flush=True)
        reader = StagedReader(limits, receipts, {target["sha256"]: path for target, path in zip(pair, paths, strict=True)})
        payload = audit.execute(protocol, reader=reader, checkpoint_dir=work)
        payload["continuation"] = {"lock": CONTINUATION, "initial_attempt": continuation["initial_attempt"],
                                   "raw_receipts_sha256": [x["sha256"] for x in receipts],
                                   "new_raw_bytes": sum(x["received_bytes"] for x in receipts)}
        code = Path(__file__).resolve()
        with code.open("rb") as handle:
            payload["code_sha256"][str(code.relative_to(ROOT))] = file_digest(handle, "sha256").hexdigest()
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f'[H0 raw] wrote {output.relative_to(ROOT)}; {json.dumps(payload["gates"])}', flush=True)


if __name__ == "__main__":
    main()
