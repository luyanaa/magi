"""One frozen M2 population prior comparison per independently held-out IBL mouse."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
from urllib.error import URLError

import numpy as np

from . import m0_ibl as m0, m0_ibl_sources as src
from . import m1_ibl_mean_calibration as mc, m1_ibl_mean_replication as mr, m1_ibl_regional_baseline as m1, m1_ibl_temporal as temporal
from .m0_ibl_sources import IntakeError

PROTOCOL = m1.ROOT / "results/magi_hg/m2_ibl_loao_v1_protocol.json"
PROTOCOL_SHA256 = "db0a04e435b22eaa9530e3ff9a739049f298efb14c8bf48c2ea1a3fd39bf31ed"
LOCAL, MEAN, COV, JOINT = "local_causal", "borrow_mean", "borrow_cov", "borrow_both"
ARMS = (LOCAL, MEAN, COV, JOINT)


@dataclass(frozen=True)
class Fit:
    center: np.ndarray
    scale: np.ndarray
    a: np.ndarray
    q: np.ndarray


@dataclass(frozen=True)
class Borrowing:
    donors: tuple[str, ...]
    donor_hz: np.ndarray
    donor_correlation: float
    mean_z: np.ndarray
    q: np.ndarray


def _make_fit(fitted: dict, arm: str) -> Fit:
    return Fit(np.asarray(fitted["fit_mean_hz_per_unit"]), np.asarray(fitted["fit_scale_hz_per_unit"]),
               np.asarray(fitted["fit_models_in_z"][arm]["a"]), np.asarray(fitted["fit_models_in_z"][arm]["q"]))


def _prior(fits: dict[str, Fit], target: str, cfg: dict) -> Borrowing:
    donors = tuple(name for name in fits if name != target)
    if len(donors) != 2:
        raise IntakeError("M2 pilot requires exactly two fit-only donors per target")
    local = fits[target]
    weight, cap = cfg["borrow_weight"], cfg["mean_prior_cap_target_sd"]
    donor_hz = sum(fits[name].center for name in donors) / len(donors)
    donor_r = sum(float(fits[name].q[0,1]) / math.sqrt(fits[name].q[0,0]*fits[name].q[1,1]) for name in donors) / len(donors)
    target_noise = math.sqrt(local.q[0,0]*local.q[1,1])
    q = local.q.copy()
    q[0,1] = q[1,0] = (1-weight)*q[0,1] + weight*donor_r*target_noise
    anchor = np.clip((donor_hz-local.center)/local.scale, -cap, cap)
    return Borrowing(donors, donor_hz, donor_r, anchor, q)


def _scoring_kernels(fit: Fit, sharing: Borrowing, leads: set[int]) -> tuple[dict, dict]:
    modes = (m1.GaussianAR(fit.a,fit.q), m1.GaussianAR(fit.a,sharing.q))
    local, borrowed = (m1._moments(mode, leads) for mode in modes)
    kernels, covariance = {}, {}
    for h,(power,q0) in local.items():
        q1 = borrowed[h][1]
        params = []
        for cov in (q0,q1):
            factor = np.linalg.cholesky(cov)
            constant = len(fit.scale)/2*math.log(2*math.pi) + float(np.log(np.diag(factor)*fit.scale).sum())
            params.append((factor, m1.Z90*np.sqrt(np.diag(cov)), constant))
        kernels[h] = (power, *params)
        covariance[str(h)] = {"local_q": (q0*np.outer(fit.scale,fit.scale)).tolist(),
                              "borrowed_q": (q1*np.outer(fit.scale,fit.scale)).tolist()}
    return kernels, covariance


def _advance(z: np.ndarray, initial: np.ndarray, eta: float) -> np.ndarray:
    offset = initial.copy()
    result = np.empty_like(z)
    for t,row in enumerate(z):
        offset += eta*(row-offset)
        result[t] = offset
    return result


def _score_phase(z: np.ndarray, cause: np.ndarray, fit: Fit, sharing: Borrowing, weight: float,
                 kernels: dict, groups: dict, start: int) -> dict:
    blended = (1-weight)*cause + weight*sharing.mean_z
    score = {arm:{} for arm in ARMS}
    origins = {}
    for kind, hs in groups.items():
        n = len(z)-max(hs)
        if n < 1:
            raise IntakeError("No common origins for the locked M2 lead group")
        origins[kind] = {"count": n, "first_origin_bin_start_s": start,
                         "last_origin_bin_start_s": start+n-1, "leads_s": hs}
        now = z[:n]
        for h in hs:
            power, local, cov = kernels[h]
            base = now@power.T - z[h:h+n]
            err_local = base + cause[:n] - cause[:n]@power.T
            err_mean = base + blended[:n] - blended[:n]@power.T
            for arm, err, key in ((LOCAL,err_local,local),(MEAN,err_mean,local),(COV,err_local,cov),(JOINT,err_mean,cov)):
                score[arm][str(h)] = mc._score(err,fit.scale,*key)
    gains = {arm:{h:score[LOCAL][h]["joint_nll_nats"]-s["joint_nll_nats"] for h,s in arm_scores.items()}
             for arm,arm_scores in score.items()}
    return {"origins":origins,"scores":score,"nll_gain_vs_local":gains}


def _passes(gains: dict, cfg: dict) -> bool:
    return gains["30"] >= cfg["min_30s_nll_gain_nats"] and gains["1"] >= -cfg["max_adverse_nll_nats"]


def _choose(gains: dict, cfg: dict) -> dict:
    mean = _passes(gains[MEAN],cfg)
    cov = _passes(gains[COV],cfg)
    joint = _passes(gains[JOINT],cfg) if mean and cov else None
    chosen = JOINT if joint else COV if cov else MEAN if mean else LOCAL
    return {"mean_gate_pass":mean,"covariance_gate_pass":cov,"joint_guard_pass_if_both":joint,"selected_arm":chosen}


def _calibrate(prefix_z: np.ndarray, fit: Fit, pop: Borrowing, cfg: dict, kernels: dict, eta: float, first_s: int) -> tuple:
    full_history = _advance(prefix_z,np.zeros_like(fit.center),eta)
    k = cfg["gates"]["warmup_s"] // cfg["panel"]["bin_s"]
    scores = _score_phase(prefix_z[k:],full_history[k:],fit,pop,cfg["prior"]["borrow_weight"],kernels,
                          {"gate":cfg["gates"]["gate_leads_s"]},first_s+cfg["gates"]["warmup_s"])
    gate = _choose(scores["nll_gain_vs_local"],cfg["gates"])
    return scores, gate, full_history[-1]


def _assess(fold: dict, fit: Fit, pop: Borrowing, config: dict, original: dict) -> None:
    data, gate_cfg, weights = config["panel"], config["gates"], config["prior"]
    prefix, test = fold["windows"]
    dims = (data["phase_duration_s"] // data["bin_s"],len(data["region_order"]))
    s = data["units_per_region"]*data["bin_s"]
    prefix_z = (np.asarray(prefix["panel_counts_by_bin"])/s-fit.center)/fit.scale
    if prefix_z.shape != dims:
        raise IntakeError("Incomplete M2 target calibration phase")
    leads = {"primary":original["forecast"]["primary_leads_bins"],"secondary":original["forecast"]["secondary_leads_bins"]}
    kernel, cov = _scoring_kernels(fit,pop,set(leads["primary"]+leads["secondary"]))
    eta = -math.expm1(-math.log(2)*data["bin_s"]/gate_cfg["half_life_s"])
    cal, gate, b_end = _calibrate(prefix_z,fit,pop,config,kernel,eta,prefix["session_s_half_open"][0])
    fold.update(mean_update_weight=eta,calibration=cal,prefix_gate=gate,
                calibration_end_local_offset_hz=(b_end*fit.scale).tolist())
    # The chosen arm is fixed by the prefix, before any evaluation values reach the scorer.
    test_z = (np.asarray(test["panel_counts_by_bin"])/s-fit.center)/fit.scale
    if test_z.shape != dims:
        raise IntakeError("Incomplete M2 target evaluation phase")
    test_offset = _advance(test_z,b_end,eta)
    result = _score_phase(test_z,test_offset,fit,pop,weights["borrow_weight"],kernel,leads,test["session_s_half_open"][0])
    selected = gate["selected_arm"]
    gain = result["nll_gain_vs_local"][selected]
    penalty = gate_cfg["max_adverse_nll_nats"]
    fold.update(evaluation=result,conditional_covariance_hz2=cov,
                target_decision={"selected_arm":selected,"selected_nll_gain_nats":gain,
                                 "borrowed":selected!=LOCAL,"wins":selected!=LOCAL and _passes(gain,gate_cfg),
                                 "adverse_evaluation":gain["1"] < -penalty or gain["30"] < -penalty},engineering_pass=True)


def _prior_record(pop: Borrowing) -> dict:
    return {"donors":list(pop.donors),"donor_fitted_mean_hz":pop.donor_hz.tolist(),"donor_innovation_correlation":pop.donor_correlation,
            "clipped_anchor_z":pop.mean_z.tolist(),"borrowed_q_z":pop.q.tolist()}


def _verdict(folds: list[dict], cfg: dict) -> dict:
    accepted = [f for f in folds if f["engineering_pass"]]
    count = len(accepted)
    borrowed = [f["subject"] for f in accepted if f["target_decision"]["borrowed"]]
    wins = [f["subject"] for f in accepted if f["target_decision"]["wins"]]
    adverse = [f["subject"] for f in accepted if f["target_decision"]["adverse_evaluation"]]
    complete = count == cfg["required_targets"]
    supported = complete and len(wins) >= cfg["min_target_wins"] and not adverse
    status = ("incomplete" if not complete else "increment_supported" if supported else
              "all_abstained" if not borrowed else "increment_not_demonstrated")
    return {"engineering_complete":complete,"status":status,"population_increment_supported":supported,
            "n_evaluated_targets":count,"borrowed_targets":borrowed,"winning_targets":wins,"adverse_targets":adverse}


def _pinned_inputs(config: dict) -> tuple:
    pins = config["sources"]
    old = temporal._load_pin(pins["m0_results"])
    range_old = temporal._load_pin(pins["m0_range_results"])
    range_spec = temporal._load_pin(pins["m0_range_protocol"])
    base = temporal._load_pin(pins["m1_baseline"])
    single = temporal._load_pin(pins["m1_mean_calibration"])
    replicated = temporal._load_pin(pins["m1_replication"])
    m1_proto = m1._pinned_json(m1.PROTOCOL,m1.PROTOCOL_SHA256)
    mc_proto = m1._pinned_json(mc.PROTOCOL,mc.PROTOCOL_SHA256)
    if (old["protocol_sha256"] != m0.PROTOCOL_SHA256 or range_old["protocol_sha256"] != pins["m0_range_protocol"]["sha256"]
            or not range_old["supplement_acceptance"] or base["source_archive_sha256"] != pins["m0_range_results"]["sha256"]
            or base["protocol_sha256"] != m1.PROTOCOL_SHA256 or base["runner_sha256"] != temporal._sha(Path(m1.__file__))
            or single["protocol_sha256"] != mc.PROTOCOL_SHA256 or single["runner_sha256"] != temporal._sha(Path(mc.__file__))
            or single["m0_archive_sha256"] != pins["m0_range_results"]["sha256"]
            or replicated["runner_sha256"] != temporal._sha(Path(mr.__file__)) or not replicated["acceptance"]["replication_pass"]
            or pins["m1_temporal_reader_sha256"] != temporal._sha(Path(temporal.__file__))
            or not single["acceptance"]["engineering_pass"] or mc_proto["forecast"]["half_life_s"] != config["gates"]["half_life_s"]):
        raise IntakeError("M2 does not bind the frozen M0/M1 code or evidence")
    for a, tier_key in ((old,"chosen_units_per_region"),(range_old,"units_per_region")):
        if any(temporal._sha(m1.ROOT / path) != sha for path,sha in a["source_sha256"].items()):
            raise IntakeError("M0 intake code changed since evidence freezing")
        if a["regions_in_column_order"] != config["panel"]["region_order"] or a[tier_key] != config["panel"]["units_per_region"]:
            raise IntakeError("M0 admitted regional and unit contract differs from M2")
    a_old = {a["subject"]:a for a in old["sessions"] if a["pass"]}
    a_range = range_old["session"]
    targets = config["targets"]
    if (len(targets)!=config["decision"]["required_targets"] or len({a["eid"] for a in targets})!=len(targets)
            or {a["subject"] for a in targets} != set(a_old)|{a_range["subject"]}):
        raise IntakeError("Unexpected or repeated M2 animal")
    population = {**a_old, a_range["subject"]:a_range}
    earlier = {a["subject"]:a for a in replicated["animals"]}
    earlier[single["identity"]["subject"]] = single
    for t in targets:
        name = t["subject"]
        if earlier[name]["pairs"][-1]["evaluation_s"][1] != t["prior_last_evaluation_end_s"]:
            raise IntakeError("Last scored M1 endpoint disagrees with the M2 holdout lock")
    pin, = [row for row in range_spec["metadata_feasibility"]["eligible_in_order"] if row["pid"] == a_range["pid"]]
    return old, range_old, m1_proto, single, population, pin, range_spec["transport"]


def _phases(pin: dict, panel: dict) -> list:
    a,b = pin["calibration_s"]
    c,d = pin["evaluation_s"]
    if not (pin["prior_last_evaluation_end_s"] + panel["min_gap_after_previous_s"] <= a < b == c < d
            and b-a == d-c == panel["phase_duration_s"]):
        raise IntakeError("M2 phases violate frozen non-overlap, washout or phase lengths")
    return [[a,b],[c,d]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True,type=Path)
    args = parser.parse_args()
    config = m1._pinned_json(PROTOCOL,PROTOCOL_SHA256)
    output = m1.ROOT / config["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked M2 LOAO baseline: {output.name}")

    from pyarrow import ArrowInvalid

    stamp = datetime.now(timezone.utc).isoformat()
    old, range_old, original, single, sessions, range_pin, old_transport = _pinned_inputs(config)
    base, panel = m0.load_protocol(), config["panel"]
    file_budget = dict(base["budget"],max_http_gets=0,max_total_bytes=0)
    local = src.PublicSources(args.cache,base["sources"]["bucket"],file_budget)
    csh_policy = config["intake"]["csh_range"]
    remote = src.PublicSources(args.cache,base["sources"]["bucket"],dict(base["budget"],
                               max_http_gets=csh_policy["max_http_gets"],max_total_bytes=csh_policy["max_total_bytes"]))
    release = {r["pid"]:r for r in old["shortlist"]}
    local_fits = {p["subject"]:mr._local_fit(sessions[p["subject"]],p,original,config["prior"]["arm_fit"],panel["bin_s"])
                  for p in config["targets"]}  # All local fits complete before any new window is opened.
    fits = {name:_make_fit(data,config["prior"]["arm_fit"]) for name,data in local_fits.items()}
    folds = []
    for pin in config["targets"]:
        name, dt, tier = pin["subject"], panel["bin_s"], panel["units_per_region"]
        session = sessions[name]
        ids = [session["selected_panel"][r]["selected_cluster_ids"] for r in panel["region_order"]]
        pop = _prior(fits,name,config["prior"])
        fold = {**{k:pin[k] for k in mr.IDENTITY},"engineering_pass":False,"local_fit_span_s":pin["local_fit_span_s"],
                "fixed_panel":ids,"donor_prior":_prior_record(pop),"transport_kind":pin["source_kind"]}
        folds.append(fold)
        try:
            if any(len(x) != tier for x in ids) or len({i for x in ids for i in x}) != tier*len(ids):
                raise IntakeError("Fixed M0 selected panel has overlap or insufficient size")
            windows = _phases(pin,panel)
            if pin["source_kind"] == "cache_m0_v1":
                files = mr._locked_cache(local,release[pin["pid"]],old["remote"]["objects"],base)
                mr._read_phases(files,windows,pin,ids,dt,base["clock_gate"],fold)
            else:
                if pin["source_kind"] != "range_m0_supplement" or range_pin["pid"] != pin["pid"]:
                    raise IntakeError("M2 sorted Range asset identity disagrees with the locked target")
                acq = {"windows":dict(panel,session_axis_half_open_s=windows),"transport":csh_policy}
                temporal._intake(remote,acq,range_old,ids,range_pin,old_transport,base,fold)
                mc._verify_temporal_ranges(remote.ledger,single["remote"]["objects"])
                for entry in remote.ledger:
                    if "matches_prior_temporal_range" in entry:
                        entry["matches_m1_mean_calibration_range"] = entry.pop("matches_prior_temporal_range")
            if all(w["coverage_pass"] for w in fold["windows"]):
                _assess(fold,fits[name],pop,config,original)
        except (IntakeError, ArrowInvalid, URLError, TimeoutError, FileNotFoundError) as exc:
            fold["issue"] = str(exc)
    runner = Path(__file__).resolve()
    verdict = _verdict(folds,config["decision"])
    out = {"schema":"magi_hg.m2_ibl.loao.results.v1","protocol_sha256":PROTOCOL_SHA256,
           "runner_sha256":temporal._sha(runner),"runner_path":str(runner.relative_to(m1.ROOT)),
           "started_at_utc":stamp,"versions":{k:version(k) for k in ("numpy","pyarrow")},"sources":config["sources"],
           "panel":panel,"local_fits":local_fits,"folds":folds,"acceptance":verdict,
           "transport":{"local_http_gets":local.request_count,"local_objects":local.ledger,
                        "range_http_gets":remote.request_count,"range_bytes_received":remote.bytes_received,
                        "range_sorted_bytes":sum(o["bytes"] for o in remote.ledger if "byte_range_half_open" in o),
                        "range_objects":remote.ledger}}
    text = json.dumps(out,indent=2,allow_nan=False)+"\n"
    with output.open("x",encoding="utf-8") as file:
        file.write(text)
    print(f"[M2 LOAO] {verdict['status']}; {output.relative_to(m1.ROOT)}")
    if not verdict["engineering_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
