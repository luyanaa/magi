"""Summarize a source JSON's frozen 76 animal/AN/neuron units.

Input unit_risks rows contain animal, AN, neuron, status, contrasts, and
losses. Only status == "scored" contributes a difference. This driver reads
no producer code; it calls the independent audit aggregator in this directory.
"""

import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .hierarchical_aggregation import UnitDifference, aggregate_unit_differences

EXPECTED_UNIT_COUNT = 76
VISUAL_STATUS = "NOT_VERIFIED_SIGNAL_CONTENT_UNAVAILABLE"
CONTRAST_NAMES = ("H_noP", "H_vs_Q", "BH_minus_B0")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: conditional_source_driver SOURCE.json")

    source_path = Path(sys.argv[1])
    raw = source_path.read_bytes()
    source = json.loads(raw)
    unit_risks = source["unit_risks"]
    expected_units = [
        (str(row["animal"]), int(row["AN"]), str(row["neuron"]))
        for row in unit_risks
    ]
    if len(expected_units) != EXPECTED_UNIT_COUNT or len(set(expected_units)) != EXPECTED_UNIT_COUNT:
        raise ValueError("unit_risks must contain exactly 76 distinct frozen unit keys")

    status_counts = Counter(str(row["status"]) for row in unit_risks)
    scored = [row for row in unit_risks if row["status"] == "scored"]
    results = {}
    for name in CONTRAST_NAMES:
        rows = []
        for row in scored:
            animal, anesthesia, neuron = (
                str(row["animal"]), int(row["AN"]), str(row["neuron"])
            )
            if name == "BH_minus_B0":
                losses = row["losses"]
                difference = float(losses["BH"]) - float(losses["B0"])
            else:
                difference = float(row["contrasts"][name])
            rows.append(UnitDifference(animal, anesthesia, neuron, difference))
        results[name] = asdict(aggregate_unit_differences(rows, expected_units))

    print(json.dumps({
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "unit_risk_rows": len(unit_risks),
        "scored_rows": len(scored),
        "status_counts": dict(sorted(status_counts.items())),
        "visual_status": VISUAL_STATUS,
        "contrasts": results,
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
