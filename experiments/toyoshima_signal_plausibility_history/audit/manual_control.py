"""Run and check the hand-calculated A/B/C nesting control."""

import json
from dataclasses import asdict
from math import fsum
from pathlib import Path

from .hierarchical_aggregation import UnitDifference, aggregate_unit_differences


def main() -> None:
    fixture = json.loads(Path(__file__).with_name("manual_nested_control.json").read_text())
    expected_units = [tuple(unit) for unit in fixture["expected_units"]]
    rows = [UnitDifference(**row) for row in fixture["unit_rows"]]
    result = aggregate_unit_differences(rows, expected_units)
    expected = fixture["hand_calculation"]

    actual_by_animal = {item.animal: item for item in result.animals}
    for expected_animal in expected["animals"]:
        animal = actual_by_animal[expected_animal["animal"]]
        assert animal.difference == expected_animal["animal_difference"]
        actual_by_an = {str(item.anesthesia): item for item in animal.anesthesia}
        for an, expected_stratum in expected_animal["per_an"].items():
            stratum = actual_by_an[an]
            assert stratum.available_units == expected_stratum["available_units"]
            assert stratum.expected_units == expected_stratum["expected_units"]
            assert stratum.coverage == expected_stratum["coverage"]
            assert stratum.difference == expected_stratum["difference"]
    assert asdict(result.overall) == expected["overall"]

    pooled_unit_mean = fsum(row.difference for row in rows) / len(rows)
    assert pooled_unit_mean == expected["incorrect_pooled_unit_mean"]
    print(json.dumps({
        "control": "PASS",
        "animals": [asdict(item) for item in result.animals],
        "overall": asdict(result.overall),
        "pooled_unit_mean_not_target": pooled_unit_mean,
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
