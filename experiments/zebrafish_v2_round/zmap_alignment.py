"""Separate anatomy, conditional forecast transfer, and coordinate-free uncertainty."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def orthogonal_alignment(source: np.ndarray, target: np.ndarray, rtol: float) -> np.ndarray:
    u,s,v = np.linalg.svd(source.T @ target, full_matrices=False)
    if s[-1] <= rtol*s[0]:
        raise ValueError("The anchor cross-Gram does not identify a full-rank rotation")
    return u @ v


def temporal_shape(cov: np.ndarray, d: int) -> np.ndarray:
    h = cov.shape[0]//d
    k = np.einsum("iaja->ij",cov.reshape(h,d,h,d))/d
    return k/(np.trace(k)/h)


def _cap(A: np.ndarray, radius: float) -> np.ndarray:
    rho = np.max(np.abs(np.linalg.eigvals(A)))
    return A * (radius/rho) if rho > radius else A


@dataclass(frozen=True)
class Chart:
    loadings: np.ndarray
    z: np.ndarray
    private: np.ndarray


def _chart(x: np.ndarray, stop: int, d: int, tol: float) -> Chart:
    p = x[:stop]
    w = (x-p.mean(axis=0))/np.maximum(p.std(axis=0),tol)
    _,s,vt = np.linalg.svd(w[:stop],full_matrices=False)
    if len(s)<d or s[d-1]<=tol*s[0]:
        raise ValueError("Regional prefix cannot support the locked global rank")
    V = vt[:d].T.copy()
    V *= np.sign(V[np.argmax(np.abs(V),axis=0),np.arange(d)])
    scale = s[:d]/np.sqrt(len(p))
    u = w @ V
    return Chart(V*scale, u/scale, w-u @ V.T)


def _fit_global(z: np.ndarray, cfg: dict) -> np.ndarray:
    x,y = z[:-1],z[1:]
    ridge = np.eye(z.shape[1])*(cfg["ridge"]*len(x))
    return _cap(np.linalg.solve(x.T@x+ridge,x.T@y),cfg["max_transition_radius"])


def _fit_private(p: np.ndarray, cfg: dict) -> np.ndarray:
    x,y = p[:-1],p[1:]
    val = (x*y).sum(axis=0)/(np.square(x).sum(axis=0)+cfg["ridge"]*len(x))
    cap = cfg["max_transition_radius"]
    return np.clip(val,-cap,cap)


def _row_unit(v: np.ndarray, tol: float) -> np.ndarray:
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),tol)


def _origins(interval: list[int], have: int, horizons: np.ndarray, stride: int) -> np.ndarray:
    lo,hi = interval
    return np.arange(lo,min(hi,have)-int(horizons[-1]),stride)


def _moment(z: np.ndarray, period: list[int], h: np.ndarray, stride: int) -> np.ndarray:
    e = _errors(z,period,h,stride)
    return e.T @ e/len(e)


def _errors(z: np.ndarray, period: list[int], h: np.ndarray, stride: int) -> np.ndarray:
    t = _origins(period,len(z),h,stride)
    return (z[t[:,None]+h]-z[t,None]).reshape(len(t),len(h)*z.shape[1])


def _prior_scores(cov: np.ndarray, cal: np.ndarray, test: np.ndarray) -> dict:
    L = np.linalg.cholesky(cov)
    dim = len(cov)
    q = np.square(np.linalg.solve(L,cal.T)).sum(axis=0)
    scale = max(1e-8,float(q.mean())/dim)
    i = min(len(q),int(np.ceil(.90*(len(q)+1))))-1
    q90 = max(1e-8,float(np.partition(q,i)[i])/scale)
    d2 = np.square(np.linalg.solve(L,test.T)).sum(axis=0)/scale
    logdet_per_dim = 2*np.log(L.diagonal()).mean()+np.log(scale)
    return {"nll_per_dim":float(.5*(np.log(2*np.pi)+logdet_per_dim+d2.mean()/dim)),
            "coverage90":float(np.mean(d2<=q90)),"cal_scale":scale,"q90":q90}


@dataclass(frozen=True)
class Donor:
    loading: np.ndarray
    transition: np.ndarray
    temporal: np.ndarray
    invariance_error: float


def _donor(x: np.ndarray, clock: dict, cfg: dict, h: np.ndarray, number: int) -> Donor:
    fit = clock["donor_fit_s"]
    chart = _chart(x,fit[1],cfg["rank_global"],cfg["numeric_tol"])
    d, stride = cfg["rank_global"], clock["origin_stride_s"]
    S = _moment(chart.z,fit,h,stride)
    K = temporal_shape(S,d)
    O = np.linalg.qr(np.random.default_rng([101,number]).normal(size=(d,d)))[0]
    G = np.kron(np.eye(len(h)),O)
    err = float(np.max(np.abs(K-temporal_shape(G.T @ S @ G,d))))
    return Donor(_row_unit(chart.loadings,cfg["numeric_tol"]),_fit_global(chart.z,cfg),K,err)


def _shuffles(anchors: np.ndarray, y: np.ndarray, cfg: dict, seed: int, number: int) -> list[np.ndarray]:
    strata = np.array_split(np.argsort(y[anchors],kind="stable"),cfg["rostrocaudal_strata"])
    rng = np.random.default_rng([seed,number])
    out = []
    for _ in range(cfg["shuffles"]):
        ix = np.empty(len(anchors),dtype=np.int64)
        for g in strata:
            ix[g] = np.roll(g,int(rng.integers(1,len(g))))
        out.append(ix)
    return out


def _alignment(target: np.ndarray, donors: list[Donor], keep: np.ndarray, test: np.ndarray,
               shuffled: list[np.ndarray], rtol: float) -> tuple[dict,dict]:
    tgt_anchor, tgt_test = target[keep],target[test]
    norm = np.linalg.norm(tgt_test)
    sums = np.zeros((2+len(shuffled),*donors[0].transition.shape))
    loss = np.zeros(len(sums))
    for donor in donors:
        A = donor.transition
        src_anchor, src_test = donor.loading[keep],donor.loading[test]
        sums[1] += A
        loss[1] += np.linalg.norm(src_test-tgt_test)/norm
        matches = [(0,tgt_anchor),*((i,tgt_anchor[q]) for i,q in enumerate(shuffled,2))]
        for i, B in matches:
            R = orthogonal_alignment(src_anchor,B,rtol)
            sums[i] += R.T @ A @ R
            loss[i] += np.linalg.norm(src_test @ R-tgt_test)/norm
    sums /= len(donors)
    loss /= len(donors)
    return {"aligned_population":[sums[0]],"identity_population":[sums[1]],"shuffled_population":list(sums[2:])}, {
        "aligned_population":float(loss[0]),"identity_population":float(loss[1]),"shuffled_population":float(loss[2:].mean())}


def _probe(chart: Chart, probes: np.ndarray, hold: np.ndarray, stop: int, cfg: dict) -> tuple:
    y = probes[:,hold]
    fit = y[:stop]
    y = (y-fit.mean(axis=0))/np.maximum(fit.std(axis=0),cfg["numeric_tol"])
    coefs = []
    for i,r in enumerate(hold):
        x = np.column_stack((np.ones(stop),chart.z[:stop],chart.private[:stop,r]))
        penalty = np.diag(np.r_[0.,np.ones(x.shape[1]-1)])*(cfg["ridge"]*stop)
        coefs.append(np.linalg.solve(x.T@x+penalty,x.T@y[:stop,i]))
    return y,np.stack(coefs,axis=1)


def _forecast(chart: Chart, probe: np.ndarray, hold: np.ndarray, local: np.ndarray, private: np.ndarray,
              others: dict, clock: dict, cfg: dict, h: np.ndarray) -> dict:
    stop = clock["target_fit_s"][1]
    y,B = _probe(chart,probe,hold,stop,cfg)
    regimes = {"spontaneous":"spontaneous_test_s","dark_flash":"dark_flash_test_s"}
    gamma,cap = cfg["population_weight"],cfg["max_transition_radius"]
    all_arms = {"local":[local],**{name:[_cap((1-gamma)*local+gamma*A,cap) for A in vals]
                                  for name,vals in others.items()}}
    ans = {}
    for label, key in regimes.items():
        interval = clock[key]
        t = _origins(interval,len(y),h,clock["origin_stride_s"])
        arms = {}
        if len(t):
            x0, p0 = chart.z[t],chart.private[t][:,hold]
            for name,maps in all_arms.items():
                mse = []
                for k in h:
                    private_pred = B[0] + p0*(private[hold]**k)*B[-1]
                    truth = y[t+k]
                    errors = [np.mean(np.square((x0 @ np.linalg.matrix_power(A,int(k))) @ B[1:-1]+private_pred-truth))
                              for A in maps]
                    mse.append(float(np.mean(errors)))
                arms[name] = {"rmse":np.sqrt(mse).tolist(),"mse":mse}
        ans[label] = {"nominal_interval_s":interval,"full_interval":len(y)>=interval[1],
                      "origins":t.tolist(),"arms":arms}
    return ans


def _uncertainty(x: np.ndarray, donors: list[Donor], clock: dict, cfg: dict, h: np.ndarray) -> dict:
    d,stride = cfg["rank_global"],clock["origin_stride_s"]
    first,calibration = clock["target_covariance_fit_s"],clock["target_covariance_cal_s"]
    z = _chart(x,first[1],d,cfg["numeric_tol"]).z
    S = _moment(z,first,h,stride)
    dim = len(S)
    trace = np.trace(S)/dim
    I = np.eye(dim)
    local = S+max(1e-8,1e-3*trace)*I
    K = np.mean([r.temporal for r in donors],axis=0) if donors else None
    w = cfg["population_weight"]
    candidates = {"local":local}
    if K is not None:
        candidates["population_isotropic"] = (1-w)*local+w*trace*I
        candidates["population_temporal"] = (1-w)*local+w*trace*np.kron(K,np.eye(d))
    cal = _errors(z,calibration,h,stride)
    out = {}
    for label,key in (("spontaneous","spontaneous_test_s"),("dark_flash","dark_flash_test_s")):
        period = clock[key]
        residual = _errors(z,period,h,stride)
        out[label] = {"n_cal":len(cal),"n_test":len(residual),"full_interval":len(z)>=period[1],
                      "arms":{k:_prior_scores(M,cal,residual) for k,M in candidates.items()} if len(cal) and len(residual) else {}}
    return out


def _pair(candidate: list[float], reference: list[float], relative: bool) -> dict:
    if not candidate:
        return {"n":0,"wins":0,"median_gain":None}
    diff = np.asarray(reference)-candidate
    if relative:
        diff /= reference
    return {"n":len(diff),"wins":int(np.count_nonzero(diff>0)),"median_gain":float(np.median(diff))}


def _average_scores(rows: dict, modes: dict[str,tuple[str,...]]) -> dict:
    out = {}
    for endpoint,arms in modes.items():
        out[endpoint] = {}
        for condition in ("spontaneous","dark_flash"):
            scores = [r[endpoint][condition]["arms"] for r in rows.values() if endpoint in r]
            out[endpoint][condition] = group = {}
            for arm in arms:
                actual = [r[arm] for r in scores if arm in r]
                if actual:
                    group[arm] = {"fish":len(actual),**{k:np.mean([v[k] for v in actual],axis=0).tolist() for k in actual[0]}}
    return out


def _verdicts(rows: dict, protocol: dict) -> dict:
    g = protocol["acceptance"]
    expected = g["required_functional_fish"]
    anchor_vs = ["identity_population","shuffled_population"]
    chart_pairs, forecast_pairs, prior_pairs = {}, {}, {}
    samples = [r["alignment"] for r in rows.values() if r.get("alignment")]
    for ref in anchor_vs:
        chart_pairs[ref] = _pair([r["aligned_population"] for r in samples],[r[ref] for r in samples],True)
    for cond in ("spontaneous","dark_flash"):
        forecast_pairs[cond], prior_pairs[cond] = {}, {}
        for key,candidate,refs,metric in (("forecast","aligned_population",["local",*anchor_vs],"rmse"),
                                         ("uncertainty","population_temporal",["local","population_isotropic"],"nll_per_dim")):
            full = [r[key][cond]["arms"] for r in rows.values() if key in r and r[key][cond]["full_interval"]]
            for ref in refs:
                a = [r for r in full if candidate in r and ref in r]
                x,y = [r[candidate][metric] for r in a],[r[ref][metric] for r in a]
                if key=="forecast":
                    forecast_pairs[cond][ref] = _pair([z[-1] for z in x],[z[-1] for z in y],True)
                else:
                    prior_pairs[cond][ref] = _pair(x,y,False)
                    if a:
                        prior_pairs[cond][ref]["coverage_diff_pp"] = float(100*np.mean(
                            [r[candidate]["coverage90"]-r[ref]["coverage90"] for r in a]))
    def meets(row: dict, gain: float, wins: int) -> bool:
        return row["n"]==expected and row["wins"]>=wins and row["median_gain"]>=gain

    anchor = all(meets(r,g["alignment_min_median_relative_gain"],g["alignment_min_wins"]) for r in chart_pairs.values())
    p,d = forecast_pairs["spontaneous"],forecast_pairs["dark_flash"]
    forecast = (meets(p["local"],g["transfer_min_spontaneous_median_rmse_gain_at_15s"],g["transfer_min_wins"])
                and meets(d["local"],-g["transfer_dark_max_median_rmse_degradation_at_15s"],0)
                and all(meets(p[r],0.,0) and p[r]["median_gain"]>0. for r in anchor_vs))
    a = prior_pairs["spontaneous"]
    uncertainty = (all(meets(r,g["temporal_min_median_nll_gain_nats_per_dim"],g["temporal_min_wins"]) for r in a.values())
                   and a["local"]["coverage_diff_pp"]>=-g["coverage_max_mean_drop_pp"])
    return {"anchor_pass":anchor,"forecast_transport_pass":forecast,"temporal_prior_pass":uncertainty,
            "alignment_pairs":chart_pairs,"forecast_15s_pairs":forecast_pairs,"temporal_pairs":prior_pairs}


def run_analysis(records: dict, panel: dict, protocol: dict) -> dict:
    cfg,clock = protocol["functional"],protocol["clock"]
    h = np.asarray(clock["horizons_s"])
    ids,y = np.asarray(panel["region_ids"],dtype=int),np.asarray(panel["rostrocaudal_y"])
    keep = np.flatnonzero(ids%3!=cfg["holdout_region_remainder_mod_3"])
    test = np.flatnonzero(ids%3==cfg["holdout_region_remainder_mod_3"])
    specs = {"anchor_ids":ids[keep].tolist(),"holdout_ids":ids[test].tolist()}
    fish = [f"fish{i}" for i in range(1,len(protocol["source"]["subjects"])+1)]
    if len(keep)<protocol["panel"]["minimum_anchors"] or len(test)<protocol["panel"]["minimum_heldout_regions"]:
        return {"split":specs,"rows":{},"summary":{},"acceptance":_verdicts({},protocol),"checks":{"panel_supported":False}}
    donor_stop = clock["donor_fit_s"][1]
    donor = {k:_donor(records[k].context_donor,clock,cfg,h,i) for i,k in enumerate(fish,1)
             if k in records and len(records[k].context_donor)>=donor_stop}
    stop = clock["target_fit_s"][1]
    rows = {}
    for i,k in enumerate(fish,1):
        if k not in records or len(records[k].context_target)<stop:
            rows[k] = {"unavailable":"target_fit_prefix"}
            continue
        target = records[k]
        used = [a for a in donor if a!=k]
        group = [donor[a] for a in used]
        z = _chart(target.context_target,stop,cfg["rank_global"],cfg["numeric_tol"])
        local = _fit_global(z.z[:stop],cfg)
        private = _fit_private(z.private[:stop],cfg)
        row = {"eligible_donors":used}
        transfers = {}
        if len(group)==len(fish)-1:
            perm = _shuffles(keep,y,cfg,protocol["panel"]["seed"],i)
            try:
                transfers,row["alignment"] = _alignment(_row_unit(z.loadings,cfg["numeric_tol"]),group,keep,test,
                                                        perm,cfg["anchor_rank_rtol"])
            except ValueError as err:
                row["alignment_unavailable"] = str(err)
        row["forecast"] = _forecast(z,target.probe_target,test,local,private,transfers,clock,cfg,h)
        row["uncertainty"] = _uncertainty(target.context_covariance,group if len(group)==len(fish)-1 else [],clock,cfg,h)
        rows[k] = row
    error = max((v.invariance_error for v in donor.values()),default=0.)
    if error>cfg["numeric_tol"]:
        raise AssertionError("The donor time prior changed under a latent rotation")
    return {"split":specs,"rows":rows,"acceptance":_verdicts(rows,protocol),
            "summary":_average_scores(rows,{"forecast":cfg["arms"],"uncertainty":protocol["time_prior"]["arms"]}),
            "checks":{"panel_supported":True,"max_temporal_rotation_error":error,"horizons_s":h.tolist(),
                      "donors_with_full_fit":list(donor)}}
