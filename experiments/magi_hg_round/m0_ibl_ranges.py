"""Read a pinned sorted-insertion Parquet projection without fetching the object."""
from __future__ import annotations

import hashlib
import math
import struct
from typing import BinaryIO
from urllib.parse import quote
from urllib.request import Request

import numpy as np

from .m0_ibl_sources import Asset, IntakeError, PublicSources

CLOCK_COLUMNS = ("times", "samples")
CLUSTER_COLUMN = "clusters"


class SpikeProjection:
    def __init__(self, client: PublicSources, asset: Asset, file: BinaryIO,
                 policy: dict, footer_hash: str, upper_bytes: int):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.client, self.asset, self.file = client, asset, file
        self.url = client.bucket + quote(asset.key, safe="/")
        self.limit, self.received = policy["max_sorted_range_bytes"], 0
        file.truncate(asset.size)
        self._fetch(0, 4, purpose="header")
        self._fetch(asset.size - 8, asset.size, purpose="trailer")
        file.seek(0)
        header = file.read(4)
        file.seek(asset.size - 8)
        trailer = file.read(8)
        length, magic = struct.unpack("<I4s", trailer)
        offset = asset.size - 8 - length
        if header != b"PAR1" or magic != header or offset < 4 or not 0 < length <= policy["max_footer_bytes"] - 8:
            raise IntakeError("Missing or over-budget plain Parquet footer")
        self._fetch(offset, asset.size - 8, purpose="footer")
        file.seek(offset)
        footer = file.read(length + 8)
        if hashlib.sha256(footer).hexdigest() != footer_hash:
            raise IntakeError("Parquet footer SHA-256 differs from the pre-signal lock")
        self.metadata = pq.read_metadata(pa.BufferReader(header + footer))
        self.groups, self.row_edges = self._layout(offset)
        projected = self.received + sum(end - start for cols in self.groups for start, end in cols.values())
        if not projected == upper_bytes <= self.limit:
            raise IntakeError("Sorted projection differs from the locked upper bound or exceeds the byte ceiling")

    def _fetch(self, start: int, end: int, *, purpose: str, group: int | None = None):
        size = end - start
        if not (0 <= start < end <= self.asset.size and self.received + size <= self.limit):
            raise IntakeError("Invalid or over-budget sorted object range")
        match = f"bytes {start}-{end - 1}/{self.asset.size}"
        request = Request(self.url, headers={"Range": f"bytes={start}-{end - 1}",
                                            "If-Match": self.asset.etag, "Accept-Encoding": "identity"})
        sha, read = hashlib.sha256(), 0
        with self.client._open(request) as response:
            encoding = response.headers.get("Content-Encoding", "identity")
            if (response.status != 206 or response.geturl() != self.url or encoding != "identity"
                    or response.headers.get("ETag") != self.asset.etag
                    or response.headers.get("Content-Range") != match):
                raise IntakeError("Server did not honor the exact pinned S3 Range GET")
            self.file.seek(start)
            for data in self.client._read(response, size):
                sha.update(data)
                self.file.write(data)
                read += len(data)
                self.received += len(data)
        if read != size:
            raise IntakeError("Truncated S3 Range GET")
        self.client.ledger.append({"url": self.url, "listed_etag": self.asset.etag, "object_bytes": self.asset.size,
                                   "bytes": read, "byte_range_half_open": [start, end], "purpose": purpose,
                                   "row_group": group, "sha256": sha.hexdigest()})

    def _layout(self, footer_start: int) -> tuple[list[dict], list[int]]:
        import pyarrow as pa

        md = self.metadata
        schema = md.schema.to_arrow_schema()
        types = {"times": pa.float64(), "samples": pa.uint64(), "clusters": pa.uint16()}
        if any(name not in schema.names or schema.field(name).type != kind for name, kind in types.items()):
            raise IntakeError("Sorted object schema does not match the IBL release fields")
        row_edges, groups, spans = [0], [], []
        last_max = dict.fromkeys(CLOCK_COLUMNS, -math.inf)
        for g in range(md.num_row_groups):
            rg, selected = md.row_group(g), {}
            if rg.num_rows <= 0:
                raise IntakeError("Empty Parquet row group in sorted object")
            for i in range(rg.num_columns):
                col = rg.column(i)
                start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                end = start + col.total_compressed_size
                if col.file_path or not 4 <= start <= col.data_page_offset < end <= footer_start:
                    raise IntakeError("External or out-of-bounds Parquet chunk")
                spans.append((start, end))
                name = col.path_in_schema
                if name not in types:
                    continue
                selected[name] = (start, end)
                if name in last_max:
                    stat = col.statistics
                    if (stat is None or not stat.has_min_max or stat.null_count != 0
                            or not math.isfinite(stat.min) or not math.isfinite(stat.max)
                            or not last_max[name] <= stat.min <= stat.max):
                        raise IntakeError("Missing or unordered sorted clock row-group statistics")
                    last_max[name] = stat.max
            if set(selected) != set(types):
                raise IntakeError("Incomplete sorted column layout")
            groups.append(selected)
            row_edges.append(row_edges[-1] + rg.num_rows)
        spans.sort()
        if not groups or row_edges[-1] != md.num_rows or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise IntakeError("Invalid Parquet row counts or overlapping chunks")
        return groups, row_edges

    def _parquet(self):
        import pyarrow.parquet as pq

        self.file.flush()
        return pq.ParquetFile(self.file, metadata=self.metadata, pre_buffer=False)

    def read_clocks(self) -> tuple[np.ndarray, np.ndarray]:
        for group, cols in enumerate(self.groups):
            for name in CLOCK_COLUMNS:
                self._fetch(*cols[name], purpose=name, group=group)
        table = self._parquet().read(columns=list(CLOCK_COLUMNS), use_threads=False)
        if any(table[name].null_count for name in CLOCK_COLUMNS):
            raise IntakeError("Sorted clock columns contain missing rows")
        return table["times"].to_numpy(), table["samples"].to_numpy()

    def read_clusters(self, left: int, right: int) -> np.ndarray:
        if not 0 <= left < right <= self.row_edges[-1]:
            raise IntakeError("No valid sorted spike rows in the mandated score window")
        selected = []
        for group, (a, b) in enumerate(zip(self.row_edges, self.row_edges[1:])):
            lo, hi = max(a, left), min(b, right)
            if lo < hi:
                self._fetch(*self.groups[group][CLUSTER_COLUMN], purpose=CLUSTER_COLUMN, group=group)
                selected.append((group, lo - a, hi - lo))
        parquet = self._parquet()
        arrays = []
        for group, offset, count in selected:
            column = parquet.read_row_group(group, columns=[CLUSTER_COLUMN], use_threads=False)[0].slice(offset, count)
            if column.null_count or len(column) != count:
                raise IntakeError("Cluster column is missing sorted rows in the score window")
            arrays.append(column.to_numpy())
        return arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
