from hashlib import sha256

import numpy as np
import pytest

from experiments.magi_hg_round import m0_stim_train_diagnostics as runner, m0_stim_train_stats as stats


def cfg_for_tests():
    p = runner.contract.pinned_json(runner.PROTOCOL)
    return {**p, "bootstrap": {**p["bootstrap"], "draws": 128}}


def make_excerpt(path, pre_tail, post_tail, *, fortran=False):
    rng = np.random.default_rng(1703)
    pre = np.zeros((2, 48, 18, 10))
    post = np.zeros((2, 48, 28, 10))
    for arr in (pre, post):
        shape = arr[:, :28].shape
        arr[:, :28, :, :8] = rng.standard_normal((*shape[:3], 8))
        arr[:, :28, :, 8:] = 6.25 * rng.integers(8, size=(*shape[:3], 2))
    pre[:, 28:], post[:, 28:] = pre_tail, post_tail
    t = 3. * np.arange(48, dtype=float)
    t[28:] = np.nan
    centers = np.stack((t, t + 1.))
    if fortran:
        pre = np.asfortranarray(pre)
    np.savez_compressed(path, pre=pre, post=post, centers_s=centers, audit=np.array("must not read"))
    raw = path.read_bytes()
    cfg = cfg_for_tests()
    return {**cfg, "source": {**cfg["source"], "bytes": len(raw), "sha256": sha256(raw).hexdigest()}}


def test_embargo_and_test_changes_cannot_enter_either_stream(tmp_path):
    a, b = (tmp_path / (f"{name}.npz") for name in ("a", "b"))
    ca = make_excerpt(a, np.nan, np.inf)
    cb = make_excerpt(b, -1e30, 1e30)
    ap, aq, ar = runner.read_training_excerpt(a, ca)
    bp, bq, br = runner.read_training_excerpt(b, cb)
    np.testing.assert_array_equal(ap, bp)
    np.testing.assert_array_equal(aq, bq)
    assert stats.evaluate(ap, aq, ca) == stats.evaluate(bp, bq, cb)
    assert ar["numerically_decoded_members"] == br["numerically_decoded_members"]
    assert ar["decoded_training_numeric_bytes"] == 8 * (ap.size + aq.size + 56) == 206528
    for m in ar["numerically_decoded_members"]:
        original_rows, frame = m["verified_full_shape_from_header"][1], m["decoded_numeric_bytes"] // 56
        a0, a1 = (r["member_uncompressed_bytes_half_open"] for r in m["training_extents"])
        assert a1[0] - a0[0] == original_rows * frame
        assert a0[1] - a0[0] == a1[1] - a1[0] == 28 * frame


def test_mismatched_digest_is_rejected_before_numeric_decode(tmp_path, monkeypatch):
    path = tmp_path / "archive.npz"
    cfg = make_excerpt(path, 0., 0.)
    cfg["source"]["sha256"] = "0" * 64

    def forbidden(*_, **__):
        raise AssertionError("A payload with the wrong SHA-256 reached the NPZ decoder")

    monkeypatch.setattr(runner, "ZipFile", forbidden)
    with pytest.raises(ValueError, match="SHA-256 changed"):
        runner.read_training_excerpt(path, cfg)


def test_non_trial_major_arrays_cannot_pass_the_prefix_reader(tmp_path):
    path = tmp_path / "fortran.npz"
    cfg = make_excerpt(path, 0., 0., fortran=True)
    with pytest.raises(ValueError, match="shape, order or dtype"):
        runner.read_training_excerpt(path, cfg)


def example():
    v = np.linspace(-1., 1., 28)
    pre = np.tile(v[None, :, None, None], (2, 1, 18, 10))
    template = np.linspace(-1., 1., 28)[None, :, None]
    post = np.tile(v[None, :, None, None], (2, 1, 28, 10))
    post[0] += template
    return pre, post, template


def test_consistent_prestate_and_lag_profile_pass_only_the_fixed_held_in_checks():
    pre, post, _ = example()
    val = stats.evaluate(pre, post, cfg_for_tests())["VAL"]
    assert val["prestate_consistency"]["status"] == "supported"
    assert val["response_repeatability"]["status"] == "supported"
    result = val["response_repeatability"]["components"]["paired_shape"]
    assert result["gain_fit_early_score_late"]["estimate"] == pytest.approx(1.)
    assert result["gain_fit_late_score_early"]["estimate"] == pytest.approx(1.)


def test_block_drift_does_not_turn_into_prestate_consistency():
    _, post, _ = example()
    pre = np.zeros((2, 28, 18, 10))
    drift = np.repeat(np.arange(7), 4) * 10.
    local = np.tile([-1., -.5, .5, 1.], 7)
    pre[:, :, :7] = (drift + local)[None, :, None, None]
    pre[:, :, 11:] = (drift - local)[None, :, None, None]
    r = stats.evaluate(pre, post, cfg_for_tests())["VAL"]["prestate_consistency"]
    assert r["streams"]["true"]["raw_r"]["estimate"] > .95
    assert r["streams"]["true"]["block_centered_r"]["estimate"] == pytest.approx(-1.)
    assert r["status"] == "not_supported"


def test_reversing_the_late_waveform_keeps_negative_cross_power():
    pre, post, template = example()
    post[0, 14:] -= 2 * template
    r = stats.evaluate(pre, post, cfg_for_tests())["VAL"]["response_repeatability"]
    assert r["components"]["paired_shape"]["cross_power"]["estimate"] < 0.
    assert r["components"]["paired_shape"]["gain_pooled"]["estimate"] < 0.
    assert r["status"] == "not_supported"


def test_repeatability_in_both_streams_is_not_repeatability_of_their_contrast():
    pre, post, template = example()
    post[1] += template
    r = stats.evaluate(pre, post, cfg_for_tests())["VAL"]["response_repeatability"]
    assert r["components"]["true_shape"]["gain_pooled"]["estimate"] > .99
    assert r["components"]["shifted_shape"]["gain_pooled"]["estimate"] > .99
    assert r["components"]["paired_shape"]["cross_power"]["estimate"] == 0.
    assert r["status"] == "unscored"


def test_block_sufficient_statistics_match_direct_resampling_of_trial_rows():
    rng = np.random.default_rng(89)
    arr = rng.normal(size=(28, 11, 2))
    weights = tuple(stats.block_weights(rng, 7, 5) for _ in range(2))
    scores = stats.waveform_repeats(arr, 2, weights)
    for index, (wa, wb) in enumerate(zip(*weights, strict=True)):
        a, b = (x[np.repeat(np.arange(7), w.astype(int))].reshape(14, 11, 2)
                for x, w in zip(arr.reshape(2, 7, 2, 11, 2), (wa, wb), strict=True))
        aa, bb = a.mean(axis=0), b.mean(axis=0)
        np.testing.assert_allclose(scores["cross_power"][index], (aa * bb).mean(), atol=1e-14, rtol=0.)
        expected = 1 - (np.square(a - bb).mean() + np.square(b - aa).mean()) / (np.square(a).mean() + np.square(b).mean())
        assert scores["gain_pooled"][index] == pytest.approx(expected, abs=1e-14)
