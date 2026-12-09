"""Anonymous, bounded MSC admission and the inherited framewise native atlas operator."""
from __future__ import annotations

from hashlib import sha256
import http.client
import json
from ssl import SSLEOFError
from urllib.parse import urlsplit

import nibabel as nib
import numpy as np

from . import h0_hcptrt_feasibility as prior
from . import h0_hcptrt_projection as nifti
from . import h0_hcptrt_raw_audit as raw_audit
from . import h0_hcptrt_raw_operator as raw
from .launch_contract import pinned_json

_need = nifti._need


class Source(raw_audit.Reader):
    """Reuse the template transport; add only the exact frozen MSC object paths."""

    def __init__(self, cfg):
        super().__init__(cfg['transport'])
        msc = cfg['sources']['msc']
        self.root = msc['root']
        self.allowed = {msc['dataset_description'], *(msc['bold_pattern'].format(subject=s)
                                                      for s in msc['candidate_order'])}

    def _connection(self, url, mode):
        _need(self.gets < self.limits['max_gets'], 'MSC transport request cap exceeded')
        self.gets += 1
        location = urlsplit(url)
        row = {'url': url, 'mode': mode, 'status': None, 'received_bytes': 0, 'sha256': None}
        self.ledger.append(row)
        return location.path, http.client.HTTPSConnection(location.hostname, timeout=self.limits['socket_timeout_s']), row

    def fetch_msc(self, relative, dest, cap):
        _need(relative in self.allowed, 'Unapproved OpenNeuro object')
        url = self.root + relative
        request_path, conn, head = self._connection(url, 'HEAD')
        try:
            conn.request('HEAD', request_path, headers={'Accept-Encoding': 'identity'})
            with conn.getresponse() as response:
                head['status'] = response.status
                length = response.getheader('Content-Length')
                etag = response.getheader('ETag')
                version_id = response.getheader('x-amz-version-id')
                _need(response.status == 200 and length is not None and length.isdecimal()
                      and 0 < int(length) <= cap and etag is not None and etag.startswith('"') and etag.endswith('"'),
                      f'MSC HEAD did not identify a bounded public object (HTTP {response.status})')
                head.update(object_bytes=int(length), etag=etag, version_id=version_id)
        finally:
            conn.close()
        amount = int(length)
        for attempt in (1, 2):
            _need(self.bytes + amount <= self.limits['max_total_bytes'], 'MSC transport byte cap exceeded')
            request_path, conn, receipt = self._connection(url, 'GET')
            receipt.update(object_bytes=amount, etag=etag, version_id=version_id, attempt=attempt)
            remaining = amount
            digest = sha256()
            try:
                conn.request('GET', request_path, headers={'If-Match': etag, 'Accept-Encoding': 'identity'})
                with conn.getresponse() as response:
                    receipt['status'] = response.status
                    _need(response.status == 200 and response.getheader('Content-Length') == length
                          and response.getheader('ETag') == etag and response.getheader('x-amz-version-id') == version_id
                          and response.getheader('Content-Encoding', 'identity') == 'identity',
                          f'MSC GET does not match the admitted source version (HTTP {response.status})')
                    with dest.open('wb') as stream:
                        while remaining:
                            chunk = response.read(min(1 << 20, remaining))
                            if not chunk:
                                break
                            remaining -= len(chunk)
                            receipt['received_bytes'] += len(chunk)
                            digest.update(chunk)
                            stream.write(chunk)
            except (http.client.IncompleteRead, ConnectionResetError, SSLEOFError, TimeoutError) as exc:
                receipt['received_bytes'] += len(getattr(exc, 'partial', b''))
                receipt['error'] = type(exc).__name__
            finally:
                conn.close()
                self.bytes += receipt['received_bytes']
            if remaining == 0:
                receipt['sha256'] = digest.hexdigest()
                return receipt
        raise nifti.AuditError('Truncated MSC object after one exact retry')


def _header(image, cfg):
    info = nifti.nifti_clock(image.header, cfg['transport'])
    s = cfg['stage0']
    _need(info['frames'] == s['volumes'] and info['spatial_unit'] == 'mm'
          and abs(info['tr_s'] - s['nominal_tr_s']) <= s['max_abs_tr_delta_s'], 'MSC native frame count, spatial units or TR changed')
    return info


def _operator_spec(cfg, template_protocol, shape):
    s = cfg['stage0']
    spec = {**template_protocol['replay'], 'shape': shape}
    spec.update({k: s[k] for k in ('fit_window_half_open', 'probe_frames', 'withheld_indices_zero_based',
                                  'prefix_cuts_half_open', 'gain_probe_frame', 'minimum_available_fit_volumes')})
    spec['readout'] = {**spec['readout'], 'atlas_count': s['required_parcels'],
                       'max_abs_prefix_delta': s['max_abs_prefix_delta']}
    return spec


def _probe(frame, affine, nominal_tr, standard, spec, poison):
    n = spec['probe_frames']
    tol = spec['readout']['max_abs_prefix_delta']
    missing = np.array(spec['withheld_indices_zero_based'])
    available = np.ones(n, dtype=bool)
    available[missing] = False
    args = affine, nominal_tr, standard, spec
    base = raw.replay(frame, available, *args)
    _need(not set(missing).intersection(base.requested), 'Base replay opened a withheld frame')
    trials = []

    def compare(name, candidate, cut):
        _need(not set(missing).intersection(candidate.requested), 'A withheld raw frame was opened during an audit')
        trials.append({'name': name, **raw.compare(base, candidate, cut, tol)})

    def replacement(value):
        return np.broadcast_to(np.float32(value), tuple(spec['shape'][:3]))

    for cut in spec['prefix_cuts_half_open']:
        def clipped(i):
            _need(i < cut, 'Truncated replay accessed a hidden suffix')
            return frame(i)
        compare('truncated', raw.replay(clipped, available[:cut], *args), cut)
        for label, value in (('future_nan', np.nan), ('future_large', poison)):
            repl = replacement(value)
            compare(label, raw.replay(lambda i: repl if i >= cut else frame(i), available, *args), cut)
    for label, value in (('withheld_nan', np.nan), ('withheld_large', poison)):
        repl = replacement(value)
        compare(label, raw.replay(lambda i: repl if i in missing else frame(i), available, *args), n)

    k = spec['gain_probe_frame']
    gain = raw.replay(lambda i: 1.25 * frame(i) if i == k else frame(i), available, *args)
    gain_delta = raw._diff(base.native[k], gain.native[k])['max_abs_delta']
    delivered_gain = bool(raw.compare(base, gain, k, tol)['native_pass'] and gain_delta is not None and gain_delta > tol)
    present = np.flatnonzero(available)
    whole = np.fromiter((np.mean(frame(i), dtype=np.float64) for i in present), dtype=np.float64)
    suffix_changed = np.where(present >= spec['prefix_cuts_half_open'][0], poison, whole)
    acausal = bool(abs(float(whole.mean() - suffix_changed.mean())) > tol)
    clean = raw.replay(frame, np.ones(n, dtype=bool), *args)
    clean_full = int(np.isfinite(clean.atlas).all(axis=1).sum())
    base_full = int(np.isfinite(base.atlas).all(axis=1).sum())
    cover = (base.fit_info['atlas'].get('supported_labels', 0), clean.fit_info['atlas'].get('supported_labels', 0))
    required = spec['readout']['atlas_count']
    return {'interventions': trials, 'delivered_gain_detected': delivered_gain,
            'acausal_reference_detected': acausal, 'fit_withheld': base.fit_info, 'fit_clean': clean.fit_info,
            'atlas_full_frames_withheld': base_full, 'atlas_full_frames_clean': clean_full,
            'coverage_pass': bool(min(cover) == required and clean_full > 0 and base_full > 0),
            'geometry_pass': bool(base.fit_info['atlas']['coarse_gate_pass'] and clean.fit_info['atlas']['coarse_gate_pass']),
            'prefix_pass': bool(len(trials) == 8 and delivered_gain and acausal
                                and all(t['atlas_pass'] and t['native_pass'] for t in trials))}


def _candidate(cfg, work, parent, standard, reader, subject, row):
    msc = cfg['sources']['msc']
    directory = work / subject
    directory.mkdir()
    compressed = directory / 'bold.nii.gz'
    dest = directory / 'bold.nii'
    row['source'] = reader.fetch_msc(msc['bold_pattern'].format(subject=subject), compressed,
                                    cfg['transport']['max_raw_gzip_bytes_each'])
    image = nifti.unpack_volume_series(compressed, dest, cfg['transport']['max_uncompressed_run_bytes'])
    compressed.unlink()
    clock = row['volume_clock'] = _header(image, cfg)
    spec = _operator_spec(cfg, parent, clock['shape'])
    stage0 = cfg['stage0']
    proxy = image.dataobj
    row['prefix'] = _probe(lambda i: np.asarray(proxy[..., int(i)], dtype=np.float32), nifti._affine(image),
                           stage0['nominal_tr_s'], standard, spec, stage0['poison_constant'])
    status = row['prefix']
    if not status['coverage_pass']:
        row['status'] = 'spatial_coverage_reject'
        dest.unlink()
        return None
    _need(status['geometry_pass'], 'Schaefer-100 rigid geometry gate failed despite full label coverage')
    _need(status['prefix_pass'], 'Exact MSC prefix invariance or sensitivity-control gate failed')
    row['status'] = 'admitted'
    return {'subject': subject, 'path': dest, 'spec': spec, 'clean_fit': status['fit_clean']}


def admit(cfg, work_dir):
    parent = pinned_json(cfg['sources']['raw_prefix'])
    msc = cfg['sources']['msc']
    reader = Source(cfg)
    admitted, candidates = [], []
    standard = None
    failure, dataset = None, None
    try:
        desc = work_dir / 'dataset_description.json'
        reader.fetch_msc(msc['dataset_description'], desc, cfg['transport']['max_metadata_bytes'])
        info = json.loads(desc.read_bytes())
        lic = info.get('License')
        _need(lic in msc['open_licenses'], 'MSC dataset metadata did not attest a frozen open license')
        dataset = {'dataset': msc['dataset'], 'license': lic, 'bids_version': info.get('BIDSVersion')}
        standard = raw_audit.fetch_templates(reader, parent['templates'], work_dir)
        for subject in msc['candidate_order']:
            row = {'subject': subject, 'status': 'engineering_failure'}
            candidates.append(row)
            try:
                run = _candidate(cfg, work_dir, parent, standard, reader, subject, row)
            except prior.INPUT_ERRORS as exc:
                row['issue'] = str(exc)
                raise
            if run is not None:
                admitted.append(run)
                if len(admitted) == msc['required_subjects']:
                    break
        _need(len(admitted) == msc['required_subjects'], 'Fewer than two runs passed preflight in the sealed reserve order')
    except prior.INPUT_ERRORS as exc:
        failure = {'kind': type(exc).__name__, 'issue': str(exc)}
    evidence = {'pass': failure is None, 'dataset': dataset, 'candidates': candidates, 'failure': failure,
                'transport': {'requests': reader.gets, 'wire_bytes': reader.bytes, 'receipts': reader.ledger}}
    return admitted, evidence, standard


def extract_observations(run, template, cfg):
    """Release no embargo frames, and reproduce the preflight's clean calibration exactly."""
    image = nib.load(run['path'], mmap='r')
    _header(image, cfg)
    spec = run['spec']
    spans = cfg['stage1']['split_frames']
    availability = np.ones(image.shape[-1], dtype=bool)
    gap = slice(*spans['embargo'])
    availability[gap] = False
    nominal = cfg['stage0']['nominal_tr_s']
    proxy = image.dataobj
    trace = raw.replay(lambda i: np.asarray(proxy[..., int(i)], dtype=np.float32), availability,
                       nifti._affine(image), nominal, template, spec)
    ready = np.flatnonzero(trace.state == 3)
    _need(trace.fit_info == run['clean_fit'] and all(availability[i] for i in trace.requested)
          and np.array_equal(trace.release_s[ready], (ready + 1) * nominal)
          and np.isnan(trace.atlas[gap]).all(), 'Full-run release or clean calibration changed after preflight')
    return trace.atlas, {'clean_calibration_match': True, 'embargo_volumes_opened': 0,
                         'clock': '(i+1)*TR, offline nominal', 'requested_volumes': len(trace.requested),
                         'accepted_motion_volumes': len(ready),
                         'full_atlas_volumes': int(np.isfinite(trace.atlas).all(axis=1).sum())}
