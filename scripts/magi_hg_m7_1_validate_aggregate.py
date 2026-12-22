"""Aggregate M7-1 placebo cells into the validation ledger. Deterministic: sorted keys."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/magi_hg/m7_1_validation.json"
proto_file = ROOT / "results/magi_hg/m7_1_protocol.json"
import hashlib
proto = {"sha256": hashlib.sha256(proto_file.read_bytes()).hexdigest()}
trunc = json.loads((ROOT / "results/magi_hg/m7_1_truncation.json").read_text())
score = json.loads((ROOT / "results/magi_hg/m7_1_score.json").read_text())

cells = sorted(ROOT.glob("results/magi_hg/m7_1_val_*.json"))
rows = {}
for c in cells:
    d = json.loads(c.read_text())
    rows.setdefault(d["subject"], {})[str(d["seed"])] = {
        "E_hist_given_U": d["E_hist_given_U"], "R_I3_placebo": d["R_I3_placebo"],
        "R_I1_placebo": d["R_I1_placebo"], "shift_s": d["shift_s"],
        "i3_converged": d["i3_fit"]["converged"]}

# real per-animal endpoint from score ledger
real = {a["subject"]: a["E_hist_given_U"] for a in score["animals"]}
out = {"schema": "magi_hg.m7_1.validation.v1", "protocol_sha256": proto["sha256"],
       "input_causality": {"test": "truncation perturbation leaves strictly-prior filtered states bitwise identical",
                           "pass_per_animal": {s: r["pass"] for s, r in trunc["animals"].items()},
                           "pass_all": all(r["pass"] for r in trunc["animals"].values())},
       "placebo": {"seeds": ["771000", "771001", "771002", "771003", "771004"],
                   "cells_complete": sum(len(v) for v in rows.values()), "per_animal": {}},
       "scored": False, "promotion": "none"}
n_inversion = 0
for s in sorted(rows):
    vals = rows[s]
    if len(vals) < 5:
        out["placebo"]["per_animal"][s] = {"complete": False, "n_cells": len(vals)}
        continue
    pv = sorted(vals[k]["E_hist_given_U"] for k in vals)
    rv = real.get(s)
    frac_below = sum(1 for x in pv if x < rv) / len(pv)
    if rv is not None and rv < max(pv):
        n_inversion += 1
    out["placebo"]["per_animal"][s] = {
        "complete": True, "real_E": rv, "placebo_mean": sum(pv) / len(pv),
        "placebo_min": pv[0], "placebo_max": pv[-1],
        "placebo_frac_below_real": frac_below,
        "separation": "real_below_placebo_max" if (rv is not None and rv < max(pv)) else "real_within_or_above_placebo",
        "cells": vals}
out["placebo"]["n_animals_real_below_placebo_max"] = n_inversion
# artifact analysis: seed 771001 (shift 164.74 s) injects a wheel-trace discontinuity spike
# (z ~ +632 sigma at the wrap bin) that explodes the I1 GLM rate; those cells measure the
# placebo construction artifact, not machine sensitivity.  Report clean cells (seeds != 771001).
out["placebo"]["artifact_disclosure"] = {
    "seed": 771001, "shift_s": 164.7414,
    "mechanism": "circular shift discontinuity in the wheel trace produces a one-bin wheel-speed spike; "
                 "z-scoring amplifies it to ~632 sigma and the I1 GLM exponential rate explodes on origins "
                 "whose frozen rollout rows carry the spike.  The same cells are present in the M7-0 validation "
                 "ledger (identical construction), where the sign criterion passed them silently.",
    "affected_animals": sorted(s for s, v in rows.items() if "771001" in v and abs(v["771001"]["E_hist_given_U"]) > 1.0),
    "i3_refit_healthy": "I3 refits on the same shifted inputs converged with normal R_I3 values in all animals"},
clean = {}
for s in sorted(rows):
    vals = rows[s]
    cv = sorted(vals[k]["E_hist_given_U"] for k in vals if k != "771001")
    rv = real.get(s)
    if len(cv) == 4 and rv is not None:
        clean[s] = {"real_E": rv, "placebo_mean": sum(cv) / len(cv), "placebo_min": cv[0], "placebo_max": cv[-1],
                    "real_below_placebo_max": rv < cv[-1]}
out["placebo"]["clean_cells_excluding_artifact_seed"] = clean
out["placebo"]["n_clean_animals_real_below_placebo_max"] = sum(1 for v in clean.values() if v["real_below_placebo_max"])
OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print("validation ledger:", out["input_causality"]["pass_all"], "cells:", out["placebo"]["cells_complete"])
for s in sorted(out["placebo"]["per_animal"]):
    r = out["placebo"]["per_animal"][s]
    if r.get("complete"):
        print(f"  {s}: real={r['real_E']:+.4f} placebo[{r['placebo_min']:+.4f},{r['placebo_max']:+.4f}] mean={r['placebo_mean']:+.4f} {r['separation']}")
