"""Fixed-panel IBL source acquisition on old and metadata-selected right anchors."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import http.client
from math import ceil, floor
from pathlib import Path
from ssl import SSLEOFError
from tempfile import TemporaryFile
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_v3_replay as replay
from . import m3_ibl_abc as m3, m3_ibl_launch as v1, m3_ibl_launch_intake as parent

_need = v1._require


class SelectedRanges:
    """Bounds every physical retry and exposes only complete version-matched logical slices."""

    def __init__(self, bucket, cache, limits):
        self.bucket, self.cache, self.limits = bucket, cache, limits
        self.ledger, self.attempts = [], []
        self.wire_bytes = 0
        self.allowed = {}

    def bind(self, asset, allowed):
        self.url = self.bucket + quote(asset.key, safe='/')
        self.location = urlsplit(self.url)
        self.asset = asset
        self.allowed = {f'bytes={lo}-{hi-1}': (lo, hi, pin) for (lo, hi), pin in allowed.items()}

    @contextmanager
    def _open(self, request):
        headers = {key.lower(): value for key, value in request.header_items()}
        tag = headers.get('range')
        _need(request.get_method() == 'GET' and request.full_url == self.url and tag in self.allowed
              and headers.get('if-match') == self.asset.etag and headers.get('accept-encoding') == 'identity',
              'Unapproved M4 range request')
        lo, hi, digest = self.allowed.pop(tag)
        data = {'Content-Length': str(hi - lo), 'ETag': self.asset.etag,
                'Content-Range': f'bytes {lo}-{hi - 1}/{self.asset.size}'}
        path = None if digest is None else self.cache / digest
        if path is not None and path.is_file():
            _need(not path.is_symlink(), 'Verified IBL range cache contains a symlink')
            src.PublicSources._inspect(path, hi - lo, hi - lo, digest, None)
            with path.open('rb') as body:
                yield SimpleNamespace(status=206, geturl=lambda: self.url, headers=data, read=body.read)
        else:
            with TemporaryFile() as body:
                self._download(tag, lo, hi, data, digest, body)
                body.seek(0)
                yield SimpleNamespace(status=206, geturl=lambda: self.url, headers=data, read=body.read)

    def _download(self, tag, lo, hi, expected, digest, body):
        package = self.limits
        amount = hi - lo
        for attempt in (1, 2):
            _need(len(self.attempts) < package['max_http_gets']
                  and self.wire_bytes + amount <= package['max_remote_bytes'], 'M4 wire budget exhausted')
            conn = http.client.HTTPSConnection(self.location.hostname, timeout=package['socket_timeout_s'])
            calls = {'range': [lo, hi], 'attempt': attempt, 'status': None, 'wire_bytes': 0}
            self.attempts.append(calls)
            remaining = amount
            sig = sha256() if digest is not None else None
            body.seek(0)
            body.truncate()
            try:
                conn.request('GET', self.location.path,
                             headers={'Range': tag, 'If-Match': self.asset.etag, 'Accept-Encoding': 'identity'})
                with conn.getresponse() as response:
                    calls['status'] = response.status
                    _need(response.status == 206 and response.getheader('Content-Encoding', 'identity') == 'identity'
                          and all(response.getheader(k) == v for k, v in expected.items()),
                          'M4 response did not preserve the approved source version and extent')
                    while remaining:
                        chunk = response.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        calls['wire_bytes'] += len(chunk)
                        remaining -= len(chunk)
                        if sig is not None:
                            sig.update(chunk)
                        body.write(chunk)
            except (http.client.IncompleteRead, ConnectionResetError, SSLEOFError, TimeoutError) as exc:
                calls['wire_bytes'] += len(getattr(exc, 'partial', b''))
                calls['error'] = type(exc).__name__
            finally:
                conn.close()
                self.wire_bytes += calls['wire_bytes']
            if remaining == 0:
                _need(sig is None or sig.hexdigest() == digest, 'Archived IBL extent SHA-256 differs')
                return
        raise src.IntakeError(f'Truncated M4 byte range {lo}:{hi} after exact retry')

    @staticmethod
    def _read(stream, size):
        remaining = size
        while remaining:
            chunk = stream.read(min(1 << 20, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _right_anchor(cfg, anchors, support, trials, wheel_t, wheel_x, minimum):
    split = cfg['split']
    length = max(split['training_lengths_s'])
    gap, cal, ev = (split[k] for k in ('embargo_s', 'calibration_s', 'evaluation_s'))
    extent = gap + cal + ev
    lo = max(split['minimum_fit_stop_s'], ceil(max(anchors[0], support[0]) + length))
    hi = floor(min(anchors[-1], support[-1], wheel_t[-1]) - extent)
    candidates = range(lo, hi + 1, split['anchor_step_s'])
    for offset in range(0, len(candidates), 32):
        blocks = [[[anchor-length, anchor], [anchor+gap, anchor+gap+cal], [anchor+gap+cal, anchor+extent]]
                  for anchor in candidates[offset:offset+32]]
        cover = temporal._windows_cover_behavior(trials, wheel_t, wheel_x,
                                                 [span for block in blocks for span in block], minimum)
        for i, windows in enumerate(blocks):
            receipts = cover[3*i:3*i+3]
            if all(r['task_coverage_pass'] and r['wheel_coverage_pass'] for r in receipts):
                return windows, receipts
    raise src.IntakeError('No right anchor covers AP, sorted timestamps, task trials and wheel')


def _time_span(metadata):
    index = metadata.schema.to_arrow_schema().get_field_index('times')
    first = metadata.row_group(0).column(index).statistics
    last = metadata.row_group(metadata.num_row_groups - 1).column(index).statistics
    _need(first is not None and last is not None and first.has_min_max and last.has_min_max,
          'Missing sorted time support in frozen footer')
    return [float(first.min), float(last.max)]


def _phase_counts(groups, plans, windows, ids, fs, knots, gate, witness):
    counts, phases = [], []
    for i, (window, plan) in enumerate(zip(windows, plans, strict=True)):
        times, samples, clusters = parent._clip_checked([groups[g] for g in plan], window)
        ap = parent._phase_ap(times, samples, fs, knots, window, gate)
        table = v1._unit_counts(times, clusters, ids, v1._phase_edges(*window, 50))
        if i < 3:
            old = v1._region_counts(table.reshape(-1, 20, 40).sum(axis=1))
            _need(np.array_equal(old, witness[parent.PHASES[i]]['counts']), 'Old frozen M3 count witness failed')
        counts.append(table)
        phases.append({'window_s': window, 'row_groups': plan, 'ap': ap, 'sorted_rows': len(times)})
    return counts, phases


def _ranges_for(remote, spec, prior, cfg, select, consume):
    if spec['kind'] == 'range_csh':
        info = spec['object']
        asset = src.Asset(info['key'], info['bytes'], info['listed_etag'])
        digest, upper = spec['footer_sha256'], spec['upper_bytes']
        limit = spec['range_transport']['max_sorted_range_bytes']
    else:
        asset = src.Asset(**spec['asset'])
        digest, upper = spec['footer']['sha256'], spec['footer']['upper_bytes']
        limit = upper
    url = remote.bucket + quote(asset.key, safe='/')
    pins, metadata = {}, {}
    for row in (*spec['prior_ranges'], *prior):
        _need(row['url'] == url and row['listed_etag'] == asset.etag, 'IBL archived asset pin diverged')
        k = tuple(row['byte_range_half_open'])
        h = row['sha256']
        _need(pins.setdefault(k, h) == h, 'Conflicting IBL priors for an identical byte span')
        if row['purpose'] in ('header', 'trailer', 'footer'):
            metadata[k] = h
    _need(len(metadata) == 3, 'Expected exactly three pinned metadata receipts')
    before = len(remote.ledger), len(remote.attempts), remote.wire_bytes
    remote.bind(asset, metadata)
    policy = {'max_sorted_range_bytes': limit, 'max_footer_bytes': cfg['transport']['max_footer_bytes']}
    with TemporaryFile() as spool:
        view = ranges.SpikeProjection(remote, asset, spool, policy, digest, upper)
        _need(not remote.allowed, 'Frozen Parquet metadata roster was not consumed')
        right, coverage = select(_time_span(view.metadata))
        windows = [*spec['windows'], *right]
        plans, projection = parent._plan_windows(view, windows, limit)
        fields = [(g, field, view.groups[g][field]) for g in sorted({g for plan in plans for g in plan})
                  for field in temporal.SORT_FIELDS]
        remote.bind(asset, {extent: pins.get(extent) for _, _, extent in fields})
        for group, field, extent in fields:
            view._fetch(*extent, purpose=field, group=group)
        receipts = remote.ledger[before[0]:]
        _need(not remote.allowed and sum(r['bytes'] for r in receipts) == projection,
              'M4 range plan was not consumed exactly')
        for row in receipts:
            pinned = pins.get(tuple(row['byte_range_half_open']))
            _need(pinned is None or row['sha256'] == pinned, 'M4 replay of pinned bytes differs')
            row['matches_prior_receipt'] = pinned is not None
        counts, phases = consume(replay._load_events(view, plans), plans, windows)
    return right, coverage, counts, phases, {'requests': len(remote.attempts) - before[1],
           'wire_bytes': remote.wire_bytes - before[2], 'attempts': remote.attempts[before[1]:],
           'projected_bytes': projection, 'ranges': receipts}


def _read_mouse(spec, materials, ref, cfg, remote):
    base = materials['m0_protocol']
    gate = base['clock_gate']
    offline = src.PublicSources(materials[f"{spec['cache']}_cache"], remote.bucket, {'max_http_gets': 0})
    if spec['kind'] == 'replay_v3':
        files = replay._sidecar_files(spec['v3_record'], offline)
    else:
        files, _ = parent._offline_files(spec['sidecars'], offline)
    fs, knots = parent._knots(files)
    trials = m0._read_trials(files['trial'])
    bpod = m0._bpod_alignment(trials['intervals_0'], np.load(files['bpod'], allow_pickle=False), gate)
    _need(bpod['bpod_pass'], 'Frozen Bpod clock failed')
    wt, wx = (np.load(files[k], allow_pickle=False) for k in ('wheel_t', 'wheel_x'))
    anchors = knots[:, 1]
    ids = [i for region in spec['panel'] for i in region]

    def select(support):
        return _right_anchor(cfg, anchors, support, trials, wt, wx, gate['min_scored_window_trials'])

    def consume(groups, plans, windows):
        return _phase_counts(groups, plans, windows, ids, fs, knots, gate, spec['witness'])

    if spec['kind'] == 'local_m0':
        cache = materials['m0_cache']
        path = cache / parent._cache_name(spec['object']['url'])
        _need(not path.is_symlink(), 'Symlink is not a pinned local IBL object')
        parquet = pq.ParquetFile(path, pre_buffer=False)
        parent._local_plan(parquet, spec['windows'])
        right, coverage = select(_time_span(parquet.metadata))
        windows = [*spec['windows'], *right]
        plans, groups, info = parent._local_projection(spec['object'], cache, windows,
                                                       [*spec['expected_local_row_groups'], None, None, None])
        counts, phases = consume(groups, plans, windows)
        transport = {'requests': 0, 'wire_bytes': 0, 'ranges': [], 'local_projection': info,
                     'object_sha256': spec['object']['sha256']}
    else:
        right, coverage, counts, phases, transport = _ranges_for(remote, spec, ref['transport']['ranges'], cfg, select, consume)
    return {'subject': spec['subject'], 'panel_cluster_ids_by_region': spec['panel'],
            'old_windows': spec['windows'], 'right_windows': right,
            'old_counts': tuple(counts[:3]), 'right_counts': tuple(counts[3:]),
            'acquisition': {'identity': spec['identity'], 'sidecars': offline.ledger,
                            'new_phase_coverage': coverage, 'phases': phases, 'bpod': bpod,
                            'ap_anchor_span_s': [float(anchors[0]), float(anchors[-1])], 'transport': transport}}


def iter_mice(cfg, cache_root):
    """Materialize only the two locked phase triples, then discard source rows."""
    m3_config = contract.pinned_json(cfg['sources']['m3_abc_protocol'])
    refs, _ = m3.frozen_references(m3_config)
    materials = parent._load_materials(cache_root/'ibl-m0-v1', cache_root/'ibl-m2-loao-v3')
    specs = parent.build_specs(materials)
    _need([spec['subject'] for spec in specs] == cfg['cohort'], 'Unexpected frozen IBL cohort')
    remote = SelectedRanges(materials['m0_protocol']['sources']['bucket'], cache_root/'ibl-r1-verified-ranges', cfg['transport'])
    for spec in specs:
        try:
            mouse = _read_mouse(spec, materials, refs[spec['subject']], cfg, remote)
        except (src.IntakeError, OSError, http.client.HTTPException, pa.ArrowInvalid) as exc:
            raise src.IntakeError(f"{spec['subject']}: {exc}") from exc
        yield mouse
