"""Reproduce Wave-1 chain A (P2-Audit) analysis from archived artifacts.

Read-only; writes results/magi_hg/wave1_p2_audit_details.json.
Run: PYTHONPATH=. .venv/bin/python -u scripts/magi_hg_wave1_p2_audit.py
"""
import json, glob
import numpy as np
from experiments.magi_hg_round import m6_1a_horizon_v3 as hv3

def rankdata(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks

def spearman(x, y):
    rx = rankdata(np.asarray(x, float)) - 1.0
    ry = rankdata(np.asarray(y, float)) - 1.0
    rx -= rx.mean(); ry -= ry.mean()
    d = float(np.sqrt((rx**2).sum() * (ry**2).sum()))
    return float((rx * ry).sum() / d) if d else float("nan")

def main():
    out = {"protocol_sha256": "93afee99ddee88ff2e61b477e72e03e3212fb7db29dc8c4f658985a56369917c",
           "scored": False, "promotion": "none", "animals": {}}
    for f in sorted(glob.glob("results/magi_hg/p2_cosmoothing_real_cells/*bin250*.json")):
        d = json.load(open(f))
        animal = d["animal"]
        idx = d["heldout_indices"]
        arms = d["arms"]
        c1 = np.array(arms["C1"]["risk_1s_per_heldout_unit"], float)
        c2 = np.array(arms["C2"]["risk_1s_per_heldout_unit"], float)
        c3 = np.array(arms["C3"]["risk_1s_per_heldout_unit"], float)
        g = np.minimum(c1, c2) - c3
        meta = json.load(open(f"artifacts/magi_hg/m6_1a/bin250/{animal}_m61a_fitmeta.json"))
        z = np.load(meta["plds_fit_path"])
        norms = np.linalg.norm(z["C"], axis=1)
        fit_counts, _ = hv3.load_panels(animal, "bin250")
        rates = fit_counts.mean(axis=0) / 0.25
        ln = norms[idx]; rt = rates[idx]
        units = []
        for i, u in enumerate(idx):
            units.append({
                "unit_index": int(u), "gain_g": float(g[i]),
                "loading_norm": float(ln[i]), "firing_rate_hz": float(rt[i]),
                "C0": float(np.array(arms["C0"]["risk_1s_per_heldout_unit"])[i]),
                "C1": float(c1[i]), "C2": float(c2[i]), "C3": float(c3[i]),
                "C4": float(np.array(arms["C4"]["risk_1s_per_heldout_unit"])[i]),
            })
        out["animals"][animal] = {
            "n_heldout": len(units),
            "spearman_loading_gain": spearman(ln, g),
            "spearman_rate_gain": spearman(rt, g),
            "spearman_loading_rate": spearman(ln, rt),
            "units": units,
        }
    json.dump(out, open("results/magi_hg/wave1_p2_audit_details.json", "w"),
              indent=1, sort_keys=True)
    print("written", len(out["animals"]), "animals")

if __name__ == "__main__":
    main()
