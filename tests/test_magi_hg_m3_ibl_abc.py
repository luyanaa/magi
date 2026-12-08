from io import BytesIO
import ssl
from urllib.request import Request

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract, m3_ibl_abc as audit
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def test_only_the_same_frozen_range_retries_an_open_stream_failure(tmp_path, monkeypatch):
    url = "https://public.example.test/locked.pqt"
    expected = {"url": url, "byte_range_half_open": [4, 7], "listed_etag": '"e1"', "bytes": 3,
                "matches_prior_receipt": True, "object_bytes": 8, "purpose": "footer"}
    calls = []

    class Response(BytesIO):
        status = 206
        headers = {"Content-Length": "3", "Content-Range": "bytes 4-6/8", "ETag": '"e1"'}

    class Client:
        def __init__(self, hostname, timeout):
            assert hostname == "public.example.test"

        def request(self, method, path, headers):
            calls.append((method, path, headers))

        def getresponse(self):
            if len(calls) == 1:
                raise ssl.SSLEOFError("interrupted before any headers")
            return Response(b"XYZ")

        def close(self):
            pass

    monkeypatch.setattr(audit.http.client, "HTTPSConnection", Client)
    client = audit.BoundRanges(tmp_path, "https://public.example.test/", [expected], 1)
    headers = {"Range": "bytes=4-6", "If-Match": '"e1"', "Accept-Encoding": "identity"}
    with pytest.raises(IntakeError, match="Unregistered"):
        with client._open(Request(url, headers={**headers, "Range": "bytes=1-3"})):
            raise AssertionError("Unregistered bytes reached the experiment")
    assert not calls
    with client._open(Request(url, headers=headers)) as response:
        assert b"".join(client._read(response, 3)) == b"XYZ"
    assert len(calls) == 2 and calls[0] == calls[1] and client.bytes_received == 3
    assert client.attempts[0]["transport_error"] == "SSLEOFError"
    with pytest.raises(IntakeError, match="duplicate"):
        with client._open(Request(url, headers=headers)):
            raise AssertionError("Reopened an already accepted range")


def test_behavior_cannot_pass_from_a_good_paired_mean_that_loses_to_its_placebo():
    lock = contract.pinned_json(audit.PROTOCOL)
    name = "C_behavior"
    cfg = {**lock, "primaries": {name: lock["primaries"][name]}}
    m = lambda x: {"30000": {"matched_mse_hz2": x}}
    entries = [{"subject": mouse, "engineering_pass": True,
                "new": {"factorial_arms": {"d2-bin1000ms-C0": m(100.0), "d2-bin1000ms-C2": m(94.0)},
                        "controls": {"behavior_only": m(101.0)},
                        "additional_arms": {"d2-bin1000ms-C2_time_shift": m(94.0)}}}
               for mouse in lock["cohort"]]
    out = audit.contrast_summary(entries, cfg)[name]
    assert out["paired_wins"] == 6 and out["equal_mouse_mean_relative_improvement"] == pytest.approx(.06)
    assert not out["development_support"]
    entries[0]["new"]["additional_arms"]["d2-bin1000ms-C2_time_shift"] = m(95.0)
    assert audit.contrast_summary(entries, cfg)[name]["development_support"]
    assert not audit.contrast_summary(entries[:-1], cfg)[name]["development_support"]


def test_real_consumer_path_scores_identical_origins_and_keeps_the_100ms_target_separate():
    rng = np.random.default_rng(811)
    lock = contract.pinned_json(audit.PROTOCOL)
    spans = [[1, 181], [260, 440], [440, 620]]
    ids = np.r_[np.arange(200, 220), np.arange(10, 30)]
    phases, witness = [], {}
    for label, (a, b) in zip(audit.legacy.PHASES, spans, strict=True):
        times = np.sort(rng.uniform(a, b, 14500))
        labels = rng.choice(ids, times.size).astype(np.uint16)
        phases.append({"span": [a, b], "times": times, "clusters": labels})
        units = audit.legacy._unit_counts(times, labels, ids, audit.legacy._phase_edges(a, b, 1000))
        witness[label] = {"source": "fixture counts", "counts": audit.legacy._region_counts(units)}
    wheel_t = np.arange(0, 620.01, .02)
    trials = np.arange(0, 620, 3.0)
    behavior = {"wheel_t": wheel_t, "wheel_x": np.sin(wheel_t),
                "trials": {"intervals_0": trials, "stimOn_times": trials + .2, "feedback_times": trials + 1.0}}
    r = audit.evaluate({"windows": spans, "panel": [ids[:20].tolist(), ids[20:].tolist()], "witness": witness},
                       {"phases": phases, "behavior": behavior}, lock)
    a, b = [r["factorial_arms"][k] for k in ("d2-bin1000ms-C0", "d8-bin100ms-C2")]
    assert a.keys() == b.keys() == {"100", "500", "1000", "5000", "15000", "30000"}
    assert all(a[k]["n_origins"] == b[k]["n_origins"] == 151 for k in a)
    assert a["100"]["matched_mse_hz2"] != a["1000"]["matched_mse_hz2"]
    assert r["prefix"]["neural"]["pass"] and r["prefix"]["behavior"]["pass"]
    assert sum(r["anchor_strata"][k]["origins"] for k in ("moving", "still")) == 151
