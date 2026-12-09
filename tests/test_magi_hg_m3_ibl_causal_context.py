from contextlib import contextmanager
from io import BytesIO
import sys
from urllib.request import Request

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m0_ibl_sources as src
from experiments.magi_hg_round import m3_ibl_abc_context as prior_context, m3_ibl_abc_neural as prior_neural
from experiments.magi_hg_round import m3_ibl_causal_context as runner, m3_ibl_causal_context_assay as assay
from experiments.magi_hg_round import m3_ibl_launch as legacy, m3_ibl_short_assay as short


def config():
    return contract.pinned_json(runner.PROTOCOL)


@pytest.fixture
def matched():
    rng = np.random.default_rng(115)
    windows = [[5, 185], [245, 425], [425, 605]]
    panel = [list(range(25, 45)), list(range(20))]
    ids = sum(panel, [])
    phases, witness = [], {}
    for name, (a, b) in zip(legacy.PHASES, windows, strict=True):
        t = np.sort(rng.uniform(a, b, 9000))
        c = rng.choice(ids, t.size).astype(np.uint16)
        phases.append({"span": [a, b], "times": t, "clusters": c})
        counts = short.bin_panel(t, c, ids, [a, b]).coarse
        witness[name] = {"source": "fixture", "counts": legacy._region_counts(counts)}
    wheel_t = np.arange(0., 605., .20)
    starts = np.arange(0., 604., 3.97)
    raw = {"wheel_t": wheel_t, "wheel_x": np.cumsum(rng.normal(0., .032, len(wheel_t))),
           "trials": dict(zip(prior_context.TASK_KEYS, (starts, starts + 1.18, starts + 2.43), strict=True))}
    old = short.evaluate(phases, panel, contract.pinned_json(config()["sources"]["short_protocol"])["assay"])
    return phases, panel, raw, old["arms"], witness


def test_matched_assay_equals_existing_v2_controls_at_locked_horizons(matched):
    phases, panel, raw, prior_scores, witness = matched
    cfg = config()
    result = assay.evaluate(phases, panel, raw, prior_scores, cfg)
    spans = [p["span"] for p in phases]
    dev = contract.pinned_json(cfg["sources"]["development_protocol"])
    prior = prior_neural.prepare({"windows": spans, "panel": panel, "witness": witness}, {"phases": phases}, dev)
    train = prior_context.make_context(assay.phase_behavior(raw, 5, 185), prior.fit_origins_s, 5)
    test = prior_context.make_context(assay.phase_behavior(raw, 245, 605), prior.eval_origins_s, 245)
    only = prior_context.behavior_only(train, test, prior.targets_fit)
    for h, b in ((500, 250), (5000, 1000), (30000, 1000)):
        pred_fit, pred_eval = prior_neural.neural_predictions(prior, b, 2)
        j = prior.horizons_ms.index(h)
        extras = prior_context.context_predictions(train, test, prior.targets_fit - pred_fit)
        p = {"C0": pred_eval, "behavior_only": only, **{k: pred_eval + v for k, v in extras.items()}}
        for arm, pred in p.items():
            ref = legacy._score(pred[:, j], prior.targets_eval[:, j])
            got = result["arms"][arm][str(h)]
            assert got["n_origins"] == 151
            assert got["matched_mse_hz2"] == pytest.approx(ref["matched_mse_hz2"], abs=1e-12)
    assert len(result["prefix"]) == 2
    for cut in result["prefix"]:
        assert all(n > 0 for n in cut["dropped"].values())
        assert all(v == 0 for group in cut["prefix_max_abs_difference_by_input_and_arm"].values() for v in group.values())
        assert min(cut[k] for k in ("delivered_spike_max_abs_prediction_change_hz", "delivered_wheel_max_abs_feature_change_rad",
                                    "delivered_task_max_abs_recency_change_s")) > 0


def test_fit_and_calibration_start_are_real_availability_barriers():
    raw = {"wheel_t": np.array([9.25, 9.75, 10., 11., 11.5, 12.]),
           "wheel_x": np.array([2., 20., 7., 8., 8.1, -200.]),
           "trials": {"intervals_0": np.array([9.75, 10.25]), "stimOn_times": np.array([9.9, 11.]),
                      "feedback_times": np.array([9.95, 12.])}}
    batch = assay.phase_behavior(raw, 10., 12.5)
    x = prior_context.make_context(batch, np.array([10., 11., 12.]), 10.)
    np.testing.assert_allclose(x.wheel[:, 0], [0., 0., .1])
    np.testing.assert_array_equal(x.wheel_samples, [0, 1, 2])
    np.testing.assert_array_equal(x.task, [[180., 180., 180.], [.75, 180., 180.], [1.75, 1., 180.]])
    np.testing.assert_array_equal(x.phase, ["no_event", "start", "stim_on"])


def test_exact_half_open_target_boundaries():
    times = np.array([10., 10.25, 10.50, 13.999, 14., 14.999, 15., 38.999, 39., 39.999, 40.])
    labels = np.full(len(times), 0, dtype=np.uint16)
    bins = short.bin_panel(times, labels, list(range(40)), [10, 190])
    np.testing.assert_array_equal(assay.physical_targets(bins, np.array([0])), [[[.2, 0.], [.1, 0.], [.1, 0.]]])


def test_example_with_shortened_evaluation_does_not_silently_drop_origins(matched):
    phases, panel, raw, prior_scores, _ = matched
    keep = phases[2]["times"] < 604
    shorter = {"span": [425, 604], "times": phases[2]["times"][keep], "clusters": phases[2]["clusters"][keep]}
    with pytest.raises(src.IntakeError, match="Evaluation origins"):
        assay.evaluate([*phases[:2], shorter], panel, raw, prior_scores, config())


def test_sha_mismatch_is_rejected_before_parquet_decode(tmp_path):
    url = "https://sealed.example/fixture.pqt"
    asset = src.Asset("fixture.pqt", 100, '"etag"')
    receipt = {"url": url, "listed_etag": asset.etag, "object_bytes": 100, "bytes": 4, "purpose": "header",
               "row_group": None, "byte_range_half_open": [0, 4], "sha256": "0" * 64}

    class Source:
        bucket = "https://sealed.example/"

        def __init__(self):
            self.ledger, self.requests = [], []

        @contextmanager
        def _open(self, request):
            self.requests.append(request.get_header("Range"))
            body = BytesIO(b"PAR1")
            body.geturl = lambda: url
            body.status = 206
            body.headers = {"ETag": asset.etag, "Content-Range": "bytes 0-3/100"}
            yield body

        def _read(self, response, cap):
            yield response.read(cap)

    source = Source()
    with (tmp_path / "sparse.pqt").open("w+b") as spool, pytest.raises(src.IntakeError, match="SHA-256 receipt"):
        runner.ReceiptProjection(source, asset, spool, {"max_sorted_range_bytes": 1024, "max_footer_bytes": 64},
                                 {"sha256": "x", "upper_bytes": 40}, [receipt])
    assert source.requests == ["bytes=0-3"]


def test_control_failure_and_tail_failure_cannot_be_rescued_by_other_endpoints():
    cfg = config()
    rows = []
    for i, subject in enumerate(cfg["cohort_order"]):
        fixture = {arm: {"500": {"matched_mse_hz2": 100.}, "5000": {"matched_mse_hz2": 100.},
                         "30000": {"matched_mse_hz2": 100.}} for arm in cfg["assay"]["arms"]}
        fixture["C2"]["500"]["matched_mse_hz2"] = 96. if i < 5 else 101.
        fixture["C2"]["30000"]["matched_mse_hz2"] = 95.
        fixture["C2_time_shift"]["30000"]["matched_mse_hz2"] = 94.
        fixture["C2"]["5000"]["matched_mse_hz2"] = 111. if i == 0 else 100.
        rows.append({"subject": subject, "engineering_pass": True, "assay": {"arms": fixture}})
    result = assay.verdict(rows, cfg)
    assert result["endpoints"]["500"]["passed"]
    assert result["endpoints"]["500"]["paired_vs_C0"]["C2"]["descriptive_one_sided_sign_p"] == .109375
    assert not result["primary_replication_supported"]
    assert not result["endpoints"]["5000"]["passed"]
    assert result["policy"]["behavior_promotion"] == "none"
    assert not assay.verdict(rows[:-1], cfg)["endpoints"]["500"]["passed"]


def test_prior_behavior_exposure_cannot_be_relabelled_as_a_replication(monkeypatch):
    cfg = config()
    load = contract.pinned_json

    def mismatched_risk_set(pin):
        value = load(pin)
        if pin == cfg["sources"]["development_protocol"]:
            return {**value, "cohort": [*value["cohort"], cfg["cohort_order"][0]]}
        return value

    monkeypatch.setattr(contract, "pinned_json", mismatched_risk_set)
    with pytest.raises(src.IntakeError, match="Cohort overlaps"):
        runner.inputs(cfg)


@pytest.mark.parametrize(("case", "expected_gets"), [("ok", 1), ("pre_header", 2), ("body_failure", 1), ("changed", 1)])
def test_curl_continuation_retries_only_before_a_header(tmp_path, case, expected_gets):
    base_url = "https://sealed.example/"
    url = base_url + "release.pqt"
    receipt = {"url": url, "byte_range_half_open": [10, 14], "listed_etag": '"version"', "bytes": 4,
               "object_bytes": 44, "purpose": "times"}
    cli = tmp_path / "curl-fixture"
    marker = tmp_path / "already_opened"
    cli.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
case = {case!r}
marker = Path({str(marker)!r})
if case == "pre_header" and not marker.exists():
    marker.touch()
    sys.exit(28)
etag = '"changed"' if case == "changed" else '"version"'
lines = ['HTTP/1.1 206 Partial Content', 'Content-Range: bytes 10-13/44',
         'Content-Length: 4', 'ETag: ' + etag, '', '']
sys.stdout.buffer.write('\\r\\n'.join(lines).encode() + (b'PA' if case == "body_failure" else b'PAR1'))
sys.exit(18 if case == "body_failure" else 0)
""")
    cli.chmod(0o700)
    policy = contract.pinned_json(runner.CONTINUATION)["continuation"]
    client = runner.CurlRanges(tmp_path, base_url, {"max_open_retries_per_mouse": 1},
                               {**policy, "direct_anonymous_https_client": str(cli)}, [receipt])
    req = Request(url, headers={"Range": "bytes=10-13", "If-Match": '"version"', "Accept-Encoding": "identity"})

    def transfer():
        with client._open(req) as response:
            return b"".join(client._read(response, 4))

    if case == "changed":
        with pytest.raises(src.IntakeError, match="HTTP metadata"):
            transfer()
        assert client.bytes_received == 0
    elif case == "body_failure":
        with pytest.raises(src.IntakeError, match="not retried"):
            transfer()
        assert client.bytes_received == 2
    else:
        assert transfer() == b"PAR1"
    assert client.request_count == expected_gets
