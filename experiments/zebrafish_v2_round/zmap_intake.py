"""Read the pinned Borealis release; keep geometry, timing and ROI roles separate."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5, sha256
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz


@dataclass(frozen=True)
class Regional:
    context_target: np.ndarray
    probe_target: np.ndarray
    context_covariance: np.ndarray
    context_donor: np.ndarray


def reflect_x(xyz: np.ndarray, width: int) -> np.ndarray:
    reflected = xyz.copy()
    reflected[:, 0] = width-1-xyz[:, 0]
    return reflected


def atlas_membership(sparse, xyz: np.ndarray, grid: tuple[int, int, int]) -> np.ndarray:
    """Sparse equivalent of the publisher's vertical rot90/swapaxes/flip lookup."""
    x, y, z = xyz.T
    nx, ny, nz = grid
    rows = np.ravel_multi_index((x, ny-1-y, nz-1-z), grid, order="F")
    return sparse[rows, :].toarray() != 0


def load_atlas_mask(path: Path, grid: tuple[int,int,int], regions: int):
    mask = load_npz(path).tocsc()
    # The published masks encode membership with nonzero intensities, not necessarily 1.
    mask.eliminate_zeros()
    if mask.shape!=(int(np.prod(grid)),regions) or np.any(np.diff(mask.indptr)==0):
        raise ValueError("Unexpected pinned mapZebrain atlas structure")
    return mask


def _rostrocaudal_y(mask, grid: tuple[int, int, int]) -> np.ndarray:
    nx, ny, _ = grid
    return np.array([ny-1-(mask.indices[lo:hi]//nx % ny).mean()
                     for lo, hi in zip(mask.indptr[:-1], mask.indptr[1:], strict=True)])


def causal_grid(timestamps: np.ndarray, clock: dict) -> tuple[np.ndarray, dict]:
    if timestamps.ndim != 1 or len(timestamps) < 2 or not np.isfinite(timestamps).all():
        raise ValueError("Invalid released volume timestamps")
    t = timestamps-timestamps[0]
    gaps = np.diff(t)
    if np.any(gaps <= 0):
        raise ValueError("Volume timestamps must strictly increase")
    median, max_gap = float(np.median(gaps)), float(gaps.max())
    low, high = clock["source_median_dt_s"]
    end = clock["dark_flash_test_s"][1]
    grid = np.arange(min(end, int(t[-1])+1))
    indices = np.searchsorted(t, grid, side="right")-1
    ages = grid-t[indices]
    valid = (ages <= clock["max_grid_age_s"])
    # Maintain a contiguous source-supported prefix; do not invent a held value across a gap.
    stop = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(grid)
    clock_pass = low <= median <= high and max_gap <= clock["max_source_gap_s"]
    return indices[:stop], {"source_frames": len(t), "duration_s": float(t[-1]),
                            "median_source_step_s": median, "maximum_source_step_s": max_gap,
                            "grid_frames": stop, "max_used_grid_age_s": float(ages[:stop].max()),
                            "clock_pass": clock_pass, "unavailable_interval_s": [stop,end] if stop < end else None}


def _checked_file(cache: Path, item: list) -> tuple[Path, dict]:
    path, file_id, expected_size, expected_md5 = item
    file = cache / path
    if file.resolve(strict=True) != file or file.stat().st_size != expected_size:
        raise ValueError(f"Pinned file path or size differs: {path}")
    m, s = md5(), sha256()
    with file.open("rb") as f:
        while block := f.read(8*1024**2):
            m.update(block)
            s.update(block)
    if m.hexdigest() != expected_md5:
        raise ValueError(f"Borealis v1.1 digest differs: {path}")
    return file, {"file_id": file_id, "bytes": expected_size, "md5": expected_md5, "sha256": s.hexdigest()}


def _read_datasets(handle, names):
    import h5py
    out = []
    for name in names:
        if not isinstance(handle.get(name, getlink=True), h5py.HardLink):
            raise ValueError(f"Missing or linked Borealis dataset: {name}")
        arr = handle[name]
        if (not isinstance(arr, h5py.Dataset) or arr.is_virtual or arr.external
                or arr.compression not in (None, "gzip", "lzf") or arr.dtype.kind not in "buif"):
            raise ValueError(f"Unsupported Borealis dataset: {name}")
        out.append(arr)
    return out


def _compare(pred: np.ndarray, source: np.ndarray) -> dict:
    n = int(np.count_nonzero(pred & source))
    denom = int(np.count_nonzero(pred | source))
    assigned = source.any(axis=1)
    exact = int(np.count_nonzero(assigned & np.all(pred==source, axis=1)))
    return {"intersection": n, "union": denom, "positive_jaccard": n/denom if denom else None,
            "exact_assigned_rows": exact, "published_assigned_in_grid": int(assigned.sum())}


def _geometry(mask, xyz: np.ndarray, labels: np.ndarray, grid, spec: dict, acronyms: list[str]) -> tuple[dict, np.ndarray]:
    bounds = np.asarray(grid)
    valid = np.flatnonzero(((xyz >= 0) & (xyz < bounds)).all(axis=1) & np.isfinite(xyz).all(axis=1))
    coords = xyz[valid].astype(np.int64, copy=False)
    native = atlas_membership(mask, coords, grid)
    corrected = reflect_x(coords, grid[0])
    mirrored = atlas_membership(mask, corrected, grid)
    labels_in_grid = labels[valid]
    a, b = _compare(native, labels_in_grid), _compare(mirrored, labels_in_grid)
    boundary = spec["midline_boundary_release"]
    reflected_boundary = grid[0]-boundary
    involution = bool(np.array_equal(reflect_x(corrected, grid[0]), coords))
    sides = bool(np.array_equal(coords[:,0]<boundary,corrected[:,0]>=reflected_boundary))
    sentinels = {}
    for name in ("DH", "VH"):
        j = acronyms.index(name)
        x0, x1 = coords[labels_in_grid[:,j], 0], corrected[labels_in_grid[:,j], 0]
        sentinels[name] = {"rois": len(x0), "native_median_x_offset": float(np.median(x0)-(boundary-.5)) if len(x0) else None,
                           "mirrored_median_x_offset": float(np.median(x1)-(reflected_boundary-.5)) if len(x1) else None}
    in_grid_fraction = len(coords)/len(xyz)
    assigned_fraction = float(labels.any(axis=1).mean())
    ok = (a["positive_jaccard"] is not None and a["positive_jaccard"] >= spec["positive_membership_jaccard_min"]
          and in_grid_fraction >= spec["minimum_finite_in_grid_fraction"]
          and assigned_fraction >= spec["minimum_assigned_fraction"] and involution and sides)
    counts = labels_in_grid.sum(axis=1)
    exclusive_roi = valid[counts==1]
    membership = np.full(len(xyz),-1,dtype=np.int16)
    membership[exclusive_roi] = np.argmax(labels_in_grid[counts==1],axis=1)
    return {"passed": bool(ok), "rois": len(xyz), "valid_grid_rois": len(valid), "grid_fraction": in_grid_fraction,
            "assigned_fraction": assigned_fraction, "multiple_membership_in_grid": int(np.count_nonzero(counts>1)),
            "mirror_involution": involution, "mirror_half_box": sides, "native": a, "reflected": b,
            "signed_habenula": sentinels}, membership


def _regional_views(raw: np.ndarray, halves: list[tuple[np.ndarray,np.ndarray]], protocol: dict) -> Regional:
    cfg = protocol["clock"]
    target = cfg["target_fit_s"][1]
    cov = cfg["target_covariance_fit_s"][1]
    donor = cfg["donor_fit_s"][1]
    n = raw.shape[1]
    C = np.empty((n,len(halves)))
    P, V = np.empty_like(C), np.empty_like(C)
    D = np.empty((min(n,donor),len(halves)))

    def average(values: np.ndarray, k: int, stop: int) -> np.ndarray:
        prefix = values[:,:k]
        scale = np.maximum(prefix.std(axis=1),1.0)
        # Linear reduction after individual ROI normalization, without copying the normalized block.
        return (values[:,:stop].T @ (1.0/scale) - np.sum(prefix.mean(axis=1)/scale)) / len(values)

    for r,(ctx,probe) in enumerate(halves):
        x, y = raw[ctx], raw[probe]
        C[:,r], P[:,r] = average(x,target,n), average(y,target,n)
        V[:,r], D[:,r] = average(x,cov,n), average(x,donor,min(n,donor))
    return Regional(C,P,V,D)


def ingest(cache: Path, protocol: dict) -> tuple[dict[str,Regional],dict,dict]:
    import h5py

    source = protocol["source"]
    files, fingerprints = {}, {}
    for pin in source["atlas_assets"] + source["subjects"]:
        files[pin[0]], fingerprints[pin[0]] = _checked_file(cache,pin)
    names = files["Atlas/names.txt"].read_text(encoding="utf-8").splitlines()
    acronyms = files["Atlas/acronyms.txt"].read_text(encoding="utf-8").splitlines()
    grid = tuple(protocol["geometry"]["xyz_grid"])
    if len(names)!=70 or len(acronyms)!=70 or len(set(acronyms))!=70:
        raise ValueError("Unexpected pinned mapZebrain atlas labels")
    mask = load_atlas_mask(files["Atlas/regions.npz"],grid,len(names))
    y = _rostrocaudal_y(mask,grid)
    measurements = {}
    roster = []
    for pin in source["subjects"]:
        path = pin[0]
        name = Path(path).parent.name
        with h5py.File(files[path],"r") as h:
            centers, lab, t, signal = _read_datasets(h,("centroids_atlas","region_labels","timesteps","timeseries"))
            n = centers.shape[0]
            if centers.shape!=(n,3) or lab.shape!=(n,70) or t.ndim!=1 or signal.shape!=(n,len(t)):
                raise ValueError(f"Borealis array layout mismatch for {name}")
            label = lab[:]
            if label.dtype.kind!="b":
                if not np.all((label == 0) | (label == 1)):
                    raise ValueError(f"Nonbinary atlas membership for {name}")
                label = label!=0
            g,members = _geometry(mask,centers[:],label,grid,protocol["geometry"],acronyms)
            index, c = causal_grid(t[:],protocol["clock"])
            measurements[name] = {"geometry":g,"clock":c,"fluorescence_storage_dtype":str(signal.dtype),
                                  "exclusive_counts":np.bincount(members[members>=0],minlength=70).tolist()}
        roster.append((name,files[path],members,index))
    del mask
    limit = protocol["panel"]["minimum_exclusive_rois_per_region"]
    counts = np.array([row["exclusive_counts"] for row in measurements.values()])
    joint = (counts>=limit).all(axis=0)
    joint[protocol["geometry"]["published_bilateral_exclude_zero_based"]] = False
    region_ids = np.flatnonzero(joint)
    panel = {"region_ids":region_ids.tolist(),"rostrocaudal_y":y[region_ids].tolist(),
             "names":[names[i] for i in region_ids],"acronyms":[acronyms[i] for i in region_ids]}
    evidence = {"geometry_pass":len(roster)==protocol["acceptance"]["required_geometry_fish"] and
                all(row["geometry"]["passed"] for row in measurements.values()),
                "pinned_inputs":fingerprints,"fish":measurements}
    records = {}
    limit = protocol["panel"]["maximum_rois_per_region"]
    seed = protocol["panel"]["seed"]
    for number,(name,path,membership,index) in enumerate(roster,1):
        row = measurements[name]
        if not row["clock"]["clock_pass"] or not len(region_ids):
            row["signal_unavailable"] = "clock_or_common_region_support"
            continue
        group = [np.random.default_rng([seed,number,int(r)]).permutation(np.flatnonzero(membership==r))[:limit]
                 for r in region_ids]
        selected = np.sort(np.concatenate(group))
        arr = np.searchsorted(selected,np.concatenate(group))
        pieces = np.split(arr,np.cumsum([len(part) for part in group[:-1]]))
        halves = [(p[:len(p)//2],p[len(p)//2:]) for p in pieces]
        with h5py.File(path,"r") as h:
            trace, = _read_datasets(h,("timeseries",))
            raw = trace[selected,:index[-1]+1][:,index]
        if not np.isfinite(raw).all():
            row["signal_unavailable"] = "nonfinite_locked_roi_panel"
            continue
        records[name] = _regional_views(raw,halves,protocol)
        row["panel"] = {"n_context_rois":sum(len(c) for c,_ in halves),"n_probe_rois":sum(len(p) for _,p in halves),
                        "roi_membership_sha256":sha256(np.asarray(np.concatenate(group),dtype="<i8")).hexdigest(),
                        "disjoint":len(selected)==len(np.unique(selected))}
        print(f"[Z-map intake] {name}: geometry={row['geometry']['passed']}, grid={len(index)}",flush=True)
    return records,panel,evidence
