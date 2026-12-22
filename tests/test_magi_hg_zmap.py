"""Independent coordinate and rotation oracles for the locked Z-map study."""
from __future__ import annotations

from hashlib import md5
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_matrix, save_npz

from experiments.zebrafish_v2_round import zmap
from experiments.zebrafish_v2_round import zmap_alignment as zmap_model
from experiments.zebrafish_v2_round import zmap_intake as zmap_data


def test_sparse_registration_matches_authors_dense_axis_operations_and_reflection() -> None:
    grid = (4, 5, 3)
    cells = np.indices(grid).reshape(3, -1).T
    rng = np.random.default_rng(14)
    source = rng.random((*grid, 3)) < np.array([.16, .46, .74])
    sparse = csc_matrix(source.reshape((-1, 3), order="F"))

    # Independent oracle: authors' explicit array-axis manipulation, not a flattened index.
    def dense(c):
        r = np.rot90(source, k=3, axes=(0, 1)).swapaxes(0, 2).swapaxes(1, 2)
        r = np.flip(r, axis=(1, 0, 2))
        return r[c[:, 2], c[:, 1], c[:, 0]]

    native = zmap_data.atlas_membership(sparse, cells, grid)
    np.testing.assert_array_equal(native, dense(cells))
    mirror = zmap_data.reflect_x(cells, grid[0])
    np.testing.assert_array_equal(mirror[:, 0], [grid[0]-1-x for x in cells[:, 0]])
    np.testing.assert_array_equal(mirror[:, 1:], cells[:, 1:])
    np.testing.assert_array_equal(zmap_data.reflect_x(mirror, grid[0]), cells)
    assert not np.array_equal(dense(mirror), native)
    np.testing.assert_array_equal(zmap_data.atlas_membership(sparse, mirror, grid), dense(mirror))


def test_atlas_accepts_nonzero_encoded_masks_and_ignores_explicit_zeros(tmp_path) -> None:
    grid = (4, 3, 2)
    matrix = csc_matrix((np.array([161,0,255],dtype=np.uint8),([0,5,3],[0,0,1])),shape=(24,2))
    path = tmp_path / "mask.npz"
    save_npz(path,matrix)
    sparse = zmap_data.load_atlas_mask(path,grid,2)
    query = np.array([[0,2,1],[1,1,1],[3,2,1]])
    np.testing.assert_array_equal(zmap_data.atlas_membership(sparse,query,grid),[[True,False],[False,False],[False,True]])


def test_clock_does_not_use_future_samples_or_pad_after_last() -> None:
    p = zmap.read_protocol()["clock"]
    times = np.array([13., 13.9, 15.2, 15.9, 17.25])
    origins, _ = zmap_data.causal_grid(times, p)
    np.testing.assert_array_equal(origins, [0, 1, 1, 3, 3])
    t = times-times[0]
    np.testing.assert_array_less(t[origins], np.arange(5)+1e-12)
    with pytest.raises(ValueError):
        zmap_data.causal_grid(times[[0, 2, 1, 3, 4]], p)


def test_alignment_recovers_an_exact_heldout_loading_and_transition() -> None:
    rng = np.random.default_rng(34)
    src = rng.normal(size=(17, 4))
    r = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    B = rng.normal(size=(4, 4)) * .2
    trg = src @ r
    est = zmap_model.orthogonal_alignment(src[:13], trg[:13], 1e-6)
    np.testing.assert_allclose(src[13:] @ est, trg[13:], atol=1e-12)
    np.testing.assert_allclose(est.T @ B @ est, r.T @ B @ r, atol=1e-12)
    reverse = zmap_model.orthogonal_alignment(src[:13], trg[:13][::-1], 1e-6)
    assert np.linalg.norm(src[13:] @ reverse - trg[13:]) > 1.0


def test_unlabeled_time_shape_is_rotation_and_energy_invariant() -> None:
    rng = np.random.default_rng(3)
    z = rng.normal(size=(60, 3, 4))
    z[:, 1] += 0.7*z[:, 0]
    z[:, 2] += 0.45*z[:, 1]
    r = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    flat = z.reshape(60, -1)
    rotated = (z @ r).reshape(60, -1)
    shape = zmap_model.temporal_shape(flat.T @ flat, 4)
    manual = np.mean(np.stack([z[:, :, i].T @ z[:, :, i] for i in range(4)]), axis=0)
    manual /= np.trace(manual) / 3
    np.testing.assert_allclose(shape, manual, atol=1e-12)
    np.testing.assert_allclose(shape, zmap_model.temporal_shape(19*rotated.T @ rotated, 4), atol=1e-12)


def test_target_test_signals_do_not_leak_into_other_fish_folds() -> None:
    protocol = zmap.read_protocol()
    panel = {"region_ids": list(range(30)), "rostrocaudal_y": list(range(30))}
    rng = np.random.default_rng(41)
    records = {}
    for i in range(1, 23):
        x = rng.normal(size=(780, 30))
        x[1:] += 0.6*x[:-1]
        y = 0.8*x + rng.normal(scale=0.3, size=x.shape)
        records[f"fish{i}"] = SimpleNamespace(context_target=x, probe_target=y, context_covariance=x,
                                                context_donor=x[:420])
    before = zmap_model.run_analysis(records, panel, protocol)
    r = records["fish1"]
    changed = {name: getattr(r,name).copy() for name in ("probe_target","context_target","context_covariance")}
    for arr in changed.values():
        arr[420:] *= 7.0
    after = zmap_model.run_analysis({**records, "fish1": SimpleNamespace(**{**vars(r), **changed})}, panel, protocol)
    a,b = before["rows"],after["rows"]
    assert a["fish1"]["forecast"] != b["fish1"]["forecast"]
    assert a["fish1"]["uncertainty"] != b["fish1"]["uncertainty"]
    assert a["fish1"]["alignment"] == b["fish1"]["alignment"]
    assert all(a[k]==b[k] for k in records if k!="fish1")


def test_refuses_to_overwrite_immutable_score_without_opening_cache(tmp_path, monkeypatch) -> None:
    out = tmp_path / "sealed.json"
    out.write_text("prior evidence")
    monkeypatch.setattr(zmap, "ROOT", tmp_path)
    with pytest.raises(FileExistsError):
        zmap.execute(tmp_path / "does_not_exist", {"output": "sealed.json"})
    assert out.read_text() == "prior evidence"


def test_resumed_fetch_appends_only_matching_ranges(tmp_path, monkeypatch) -> None:
    target = tmp_path / "data.hdf5"
    partial = target.with_suffix(".hdf5.partial")
    payload = b"trusted public test bytes"
    partial.write_bytes(payload[:5])
    calls = []

    def transport(args, **_):
        span = args[args.index("--range")+1]
        a,b = map(int,span.split("-"))
        calls.append((a,b))
        path = Path(args[args.index("--output")+1])
        if len(calls)==1:
            path.write_bytes(b"!"*(b-a+1))
            return SimpleNamespace(returncode=0,stdout=f"206\nbytes {a+1}-{b+1}/{len(payload)}\n")
        path.write_bytes(payload[a:b+1])
        return SimpleNamespace(returncode=0,stdout=f"206\nbytes {span}/{len(payload)}\n")

    monkeypatch.setattr(zmap,"RANGE_BYTES",8)
    monkeypatch.setattr(zmap.subprocess,"run",transport)
    monkeypatch.setattr(zmap.time,"sleep",lambda _:None)
    zmap._fetch_one(tmp_path,"https://example.test/{id}?format=original",
                    [target.name,3,len(payload),md5(payload).hexdigest()])
    assert target.read_bytes()==payload and not partial.exists()
    assert calls[:3]==[(5,12),(5,12),(13,20)]
