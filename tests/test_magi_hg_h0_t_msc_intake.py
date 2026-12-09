"""Probe withholding, source shape and coverage-only reserve order."""
import json

import nibabel as nib
import numpy as np
import pytest

from experiments.magi_hg_round import h0_t_msc_intake as study, launch_contract as contract
from experiments.magi_hg_round.h0_hcptrt_projection import AuditError

PIN = {'path': 'results/magi_hg/h0_t_msc_v1_protocol.json',
       'sha256': '969fc96dfc20c4e4c859ce924783a2c8bce68b3dc6b344cf4b5f94668e99e415'}


def test_native_bold_clock_rejects_wrong_tr_and_trajectory_length():
    cfg = contract.pinned_json(PIN)
    hdr = nib.Nifti1Header()
    hdr.set_data_shape((4,4,4,818))
    hdr.set_xyzt_units('mm', 'sec')
    hdr.set_zooms((4,4,4,2.2))
    image = type('SyntheticHeader', (), {'header': hdr})
    assert study._header(image, cfg)['frames'] == 818
    hdr.set_zooms((4,4,4,2.0))
    with pytest.raises(AuditError, match='frame count, spatial units or TR'):
        study._header(image, cfg)
    hdr.set_data_shape((4,4,4,817))
    hdr.set_zooms((4,4,4,2.2))
    with pytest.raises(AuditError, match='frame count, spatial units or TR'):
        study._header(image, cfg)


def test_eight_interventions_preserve_real_framewise_readout(monkeypatch):
    cfg = contract.pinned_json(PIN)
    previous = contract.pinned_json(cfg['sources']['raw_prefix'])
    spec = study._operator_spec(cfg, previous, [16,16,16,818])
    spec['calibration'] = {**spec['calibration'], 'mask_min_voxels': 8}
    voxels = 100 + np.random.default_rng(239).normal(size=(16,16,16)).astype(np.float32)
    labels = 1 + np.arange(voxels.size).reshape(voxels.shape) % 100
    def atlas(ref, mask, _affine, _template, _reg, readout):
        index = study.raw.Index.from_grid(np.where(mask, labels, 0), 100, readout)
        return index, np.zeros(6), {'coarse_gate_pass': bool((index.sizes >= index.minimum).all()),
                                    'supported_labels': int((index.sizes >= index.minimum).sum())}
    monkeypatch.setattr(study.raw, 'fit_template', atlas)
    got = study._probe(lambda i: voxels*(1+i/1000), np.eye(4), 2.2, object(), spec, 1e5)
    assert got['prefix_pass'] and got['coverage_pass'] and got['geometry_pass']
    assert len(got['interventions']) == 8 and got['acausal_reference_detected'] and got['delivered_gain_detected']
    assert all(x['atlas']['max_abs_delta'] == 0 for x in got['interventions'])


def test_reserve_order_stops_when_second_full_coverage_arrives(monkeypatch, tmp_path):
    cfg = contract.pinned_json(PIN)
    def description(_self, _name, dest, _cap):
        dest.write_text(json.dumps({'License':'CC0', 'BIDSVersion':'1.0.0'}))
    attempted = []
    def candidate(_cfg, _work, _parent, _std, _reader, subject, evidence):
        attempted.append(subject)
        evidence['status'] = 'spatial_coverage_reject' if subject.endswith('01') else 'admitted'
        return None if subject.endswith('01') else {'subject':subject}
    monkeypatch.setattr(study.Source, 'fetch_msc', description)
    monkeypatch.setattr(study.raw_audit, 'fetch_templates', lambda *_: object())
    monkeypatch.setattr(study, '_candidate', candidate)
    admitted, evidence, _ = study.admit(cfg, tmp_path)
    assert attempted == ['sub-MSC01','sub-MSC02','sub-MSC03']
    assert [r['subject'] for r in admitted] == ['sub-MSC02','sub-MSC03'] and evidence['pass']
