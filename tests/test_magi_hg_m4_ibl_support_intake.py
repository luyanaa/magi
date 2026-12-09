"""Earliest eligible right split and pinned retry behavior before Parquet decode."""
from hashlib import sha256
from io import BytesIO
from urllib.request import Request

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract, m0_ibl as m0
from experiments.magi_hg_round import m4_ibl_support_intake as intake
from experiments.magi_hg_round.m0_ibl_sources import Asset, IntakeError

PIN = {'path': 'results/magi_hg/m4_ibl_support_v1_protocol.json',
       'sha256': 'c3ac2f518d21d8b64f4c5bf8647c09f71844f56c5d6176f43903d42151ef7384'}


def test_earliest_anchor_respects_exact_wheel_left_endpoint():
    cfg = contract.pinned_json(PIN)
    a = np.arange(0., 2000., 5.)
    trials = dict(zip(m0.TRIAL_COLS, [a, a+4, a+1, a+2, np.ones_like(a)], strict=True))
    wt = np.arange(30., 2000.)
    windows, coverage = intake._right_anchor(cfg, [0., 2000.], [4., 2000.], trials, wt, wt, 20)
    assert windows == [[31,1231], [1291,1471], [1471,1651]]
    assert all(x['task_coverage_pass'] and x['wheel_coverage_pass'] for x in coverage)
    with pytest.raises(IntakeError, match='No right anchor'):
        intake._right_anchor(cfg, [0., 1649.], [4., 2000.], trials, wt, wt, 20)


def test_truncated_range_restarts_same_extent_before_serving(tmp_path, monkeypatch):
    class Reply(BytesIO):
        status = 206
        def getheader(self, key, default=None):
            return {'Content-Length':'4', 'ETag':'"e"', 'Content-Range':'bytes 0-3/100'}.get(key, default)
    payloads = [b'PA', b'PAR1']
    requests = []
    class Wire:
        def __init__(self, *_args, **_kwargs):
            pass
        def request(self, *args, **kwargs):
            requests.append((args, kwargs))
        def getresponse(self):
            return Reply(payloads.pop(0))
        def close(self):
            pass
    monkeypatch.setattr(intake.http.client, 'HTTPSConnection', Wire)
    client = intake.SelectedRanges('https://example.invalid/', tmp_path,
                                  {'max_http_gets':2, 'max_remote_bytes':10, 'socket_timeout_s':1})
    client.bind(Asset('old.pqt', 100, '"e"'), {(0,4):sha256(b'PAR1').hexdigest()})
    request = Request(client.url, headers={'Range':'bytes=0-3', 'If-Match':'"e"', 'Accept-Encoding':'identity'})
    with client._open(request) as body:
        assert body.read(4) == b'PAR1'
    assert requests[0] == requests[1] and client.wire_bytes == 6
    with pytest.raises(IntakeError, match='Unapproved'):
        with client._open(request):
            raise AssertionError('A repeated extent must not open')
