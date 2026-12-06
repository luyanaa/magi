"""Permanent behaviour and edge tests for the support-stability producer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from experiments.toyoshima_support_stability.support_stability import (
    ContractError,
    Risk,
    exact_leverage_risk,
    exact_outside_mass,
    spearman_rho,
    summarize_association,
    summarize_contrast,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE = "experiments.toyoshima_support_stability.support_stability"
ENVIRONMENT = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _episode(episode_id: str, weight: str, h_b1: float | None, h_bq: float | None) -> dict:
    return {
        "episode_id": episode_id,
        "target_weight_exact": weight,
        "models": {
            "B1": {"weighted_leverage": h_b1, "status": "inherited"},
            "BQ": {"weighted_leverage": h_bq, "status": "supported"},
        },
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _c_block(block_id: str, sign: int | None, psi: float | None, status: str) -> dict:
    return {"block_id": block_id, "sign": sign, "psi": psi, "status": status}


def build_controlled_study(root: Path) -> dict:
    """Minimal but internally coherent controlled snapshot: weights, groups, statuses agree."""
    unit_ids = [
        "animal=1|AN=0|neuron=ASEL",
        "animal=2|AN=0|neuron=ASEL",
        "animal=3|AN=0|neuron=ASEL",
        "animal=4|AN=1|neuron=ASER",
    ]
    c_blocks: list[dict] = []
    episodes: list[dict] = []
    records: list[dict] = []
    specs = [
        ("r1", "animal=1|AN=0|neuron=ASEL", 0, "ASEL", 0, "1/2", 3.0, 2.0, 4.0, "scored"),
        ("r2", "animal=1|AN=0|neuron=ASEL", 0, "ASEL", 0, "1/6", 0.5, 8.0, 4.0, "scored"),
        ("r2", "animal=1|AN=0|neuron=ASEL", 1, "ASEL", 0, "1/6", 2.0, 8.0, 4.0, "scored"),
        ("r2", "animal=1|AN=0|neuron=ASEL", 2, "ASEL", 0, "1/6", 4.0, 8.0, 4.0, "scored"),
        ("r3", "animal=2|AN=0|neuron=ASEL", 0, "ASEL", 0, "1/2", 1.0, 6.0, 5.0, "scored"),
        ("r3", "animal=2|AN=0|neuron=ASEL", 1, "ASEL", 0, "1/2", 3.0, 8.0, 5.0, "scored"),
        ("r4", "animal=3|AN=0|neuron=ASEL", 0, "ASEL", 0, "1", 2.0, 10.0, 9.0, "scored"),
        ("r5", "animal=4|AN=1|neuron=ASER", 0, "ASER", 1, "1", None, None, None, "unsupported_target_unit"),
    ]
    for record_id, unit_id, anchor, neuron, AN, weight, psi, h_b1, h_bq, status in specs:
        episode_id = f"record={record_id}|anchor={anchor}|neuron={neuron}"
        block_id = f"{episode_id}|block=C"
        if status == "scored":
            c_blocks.append(_c_block(block_id, 1, psi, "supported"))
            models = {
                "B1": {"weighted_leverage": h_b1},
                "BQ": {"weighted_leverage": h_bq},
            }
            target_status = "scored"
        else:
            c_blocks.append(_c_block(block_id, None, None, "missing_label"))
            models = {}
            target_status = "unsupported_target_unit"
        episodes.append(
            {
                "episode_id": episode_id,
                "target_unit_id": unit_id,
                "animal": unit_id.split("|")[0].split("=")[1],
                "AN": AN,
                "neuron": neuron,
                "record_id": record_id,
                "anchor_index": anchor,
                "block_refs": {"C": block_id},
                "target_weight_exact": weight,
                "target_status": target_status,
                "models": models,
            }
        )
    for record_id, unit_id, neuron in [
        ("r1", unit_ids[0], "ASEL"), ("r2", unit_ids[0], "ASEL"), ("r3", unit_ids[1], "ASEL"),
        ("r4", unit_ids[2], "ASEL"), ("r5", unit_ids[3], "ASER"),
    ]:
        records.append(
            {
                "record_neuron_id": f"record={record_id}|neuron={neuron}",
                "record_id": record_id,
                "target_unit_id": unit_id,
                "animal": unit_id.split("|")[0].split("=")[1],
                "AN": 0 if neuron == "ASEL" else 1,
                "neuron": neuron,
                "status": "scored" if record_id != "r5" else "unsupported_target_unit",
            }
        )

    episode_by_id = {row["episode_id"]: row for row in episodes}
    folds = []
    fold_specs = [
        (
            unit_ids[0],
            ["record=r3|anchor=0|neuron=ASEL", "record=r3|anchor=1|neuron=ASEL", "record=r4|anchor=0|neuron=ASEL"],
            ["1/4", "1/4", "1/2"],
        ),
        (
            unit_ids[1],
            ["record=r1|anchor=0|neuron=ASEL", "record=r2|anchor=0|neuron=ASEL",
             "record=r2|anchor=1|neuron=ASEL", "record=r2|anchor=2|neuron=ASEL", "record=r4|anchor=0|neuron=ASEL"],
            ["1/4", "1/12", "1/12", "1/12", "1/2"],
        ),
        (
            unit_ids[2],
            ["record=r1|anchor=0|neuron=ASEL", "record=r2|anchor=0|neuron=ASEL",
             "record=r2|anchor=1|neuron=ASEL", "record=r2|anchor=2|neuron=ASEL",
             "record=r3|anchor=0|neuron=ASEL", "record=r3|anchor=1|neuron=ASEL"],
            ["1/4", "1/12", "1/12", "1/12", "1/4", "1/4"],
        ),
    ]
    for unit_id, source_ids, weights in fold_specs:
        source_rows = []
        for episode_id, weight in zip(source_ids, weights):
            episode = episode_by_id[episode_id]
            source_rows.append(
                {
                    "episode_id": episode_id,
                    "animal": episode["animal"],
                    "record_id": episode["record_id"],
                    "anchor_index": episode["anchor_index"],
                    "weight_exact": weight,
                }
            )
        folds.append(
            {
                "target_unit_id": unit_id,
                "target_animal": unit_id.split("|")[0].split("=")[1],
                "AN": 0,
                "neuron": "ASEL",
                "status": "fits_estimable",
                "requested": True,
                "source_episode_weights": source_rows,
            }
        )

    units = [
        {
            "target_unit_id": unit_ids[0], "animal": "1", "AN": 0, "neuron": "ASEL",
            "status": "scored", "scored_episode_count": 4, "expected_record_ids": ["r1", "r2"],
            "requested": True,
            "losses": {"B0": 9.0, "B1": 10.0, "BH": 7.0, "BQ": 6.0},
            "contrasts": {"H_noP": -3.0, "H_vs_Q": 1.0, "BH_minus_B0": -2.0},
        },
        {
            "target_unit_id": unit_ids[1], "animal": "2", "AN": 0, "neuron": "ASEL",
            "status": "scored", "scored_episode_count": 2, "expected_record_ids": ["r3"],
            "requested": True,
            "losses": {"B0": 11.0, "B1": 10.0, "BH": 8.0, "BQ": 10.0},
            "contrasts": {"H_noP": -2.0, "H_vs_Q": -2.0, "BH_minus_B0": -3.0},
        },
        {
            "target_unit_id": unit_ids[2], "animal": "3", "AN": 0, "neuron": "ASEL",
            "status": "scored", "scored_episode_count": 1, "expected_record_ids": ["r4"],
            "requested": True,
            "losses": {"B0": 11.0, "B1": 9.0, "BH": 10.0, "BQ": 7.0},
            "contrasts": {"H_noP": 1.0, "H_vs_Q": 3.0, "BH_minus_B0": -1.0},
        },
        {
            "target_unit_id": unit_ids[3], "animal": "4", "AN": 1, "neuron": "ASER",
            "status": "unsupported_target_unit", "scored_episode_count": 0, "expected_record_ids": ["r5"],
            "requested": True, "losses": None, "contrasts": None,
        },
    ]
    strata = [
        {
            "stratum_id": "AN=0|neuron=ASEL", "AN": 0, "neuron": "ASEL", "expected_units": 3,
            "status": "complete_domain",
            "mean_loss": {"B0": 31.0 / 3.0, "B1": 29.0 / 3.0, "BH": 25.0 / 3.0, "BQ": 23.0 / 3.0},
            "secondary_mean_contrast": {"BH_minus_B0": -2.0},
        },
        {
            "stratum_id": "AN=1|neuron=ASER", "AN": 1, "neuron": "ASER", "expected_units": 1,
            "status": "empty_domain",
            "mean_loss": {"B0": None, "B1": None, "BH": None, "BQ": None},
            "secondary_mean_contrast": {"BH_minus_B0": None},
        },
    ]
    snapshot = {
        "schema": "toyoshima_current_quadratic_results_v1",
        "phase": "full",
        "block_rows": c_blocks,
        "episode_rows": episodes,
        "source_fold_rows": folds,
        "record_rows": records,
        "unit_rows": units,
        "stratum_rows": strata,
        "numeric_discrepancies": 0,
    }
    source_path = root / "source.json"
    _write_json(source_path, snapshot)

    card_path = root / "CARD.zh-CN.md"
    card_path.write_text("# controlled card\n", encoding="utf-8")
    provenance_paths = []
    for name in ("prov_run_receipt.json", "prov_numerical_run_receipt.json", "prov_claim_review_receipt.json"):
        path = root / name
        _write_json(path, {"role": name, "controlled": True})
        provenance_paths.append(path)

    manifest = {
        "schema": "toyoshima_support_stability_input_plan_v1",
        "status": "FROZEN",
        "direct_runtime_input": {
            "path": str(source_path),
            "sha256": _sha(source_path),
            "size_bytes": source_path.stat().st_size,
        },
        "model_names": ["B0", "B1", "BH", "BQ"],
        "expected_structure": {
            "row_counts": {
                "block_rows": 8, "episode_rows": 8, "source_fold_rows": 3,
                "record_rows": 5, "unit_rows": 4, "stratum_rows": 2,
            },
            "units": {"scored": 3, "unsupported": 1, "total": 4},
            "records": {"scored": 4, "unsupported": 1, "total": 5},
            "episodes": {"scored": 7, "unsupported": 1, "total": 8},
            "strata": {"count": 2, "expected_units": {"AN=0|neuron=ASEL": 3, "AN=1|neuron=ASER": 1}},
        },
    }
    manifest_path = root / "input_plan.json"
    _write_json(manifest_path, manifest)

    protocol = {
        "schema": "toyoshima_support_stability_protocol_v1",
        "canonical_artifacts": {
            "card": {"path": str(card_path), "sha256": _sha(card_path)},
            "input_plan": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
            "source_snapshot": {
                "path": str(source_path), "sha256": _sha(source_path), "size_bytes": source_path.stat().st_size,
            },
            "provenance_inputs": [
                {"role": "controlled", "path": str(path), "sha256": _sha(path)} for path in provenance_paths
            ],
        },
    }
    protocol_path = root / "protocol.json"
    _write_json(protocol_path, protocol)
    return {"manifest": manifest_path, "protocol": protocol_path, "output": root / "results.json", "receipt": root / "run_receipt.json"}


def _run_study(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(ENVIRONMENT)
    return subprocess.run(
        [sys.executable, "-B", "-m", MODULE, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class RiskMathTests(unittest.TestCase):
    def test_nested_target_weights_not_naive_episode_mean(self) -> None:
        episodes = [
            _episode("a", "1/2", 2.0, 4.0),
            _episode("b", "1/6", 8.0, 4.0),
            _episode("c", "1/6", 8.0, 4.0),
            _episode("d", "1/6", 8.0, 4.0),
        ]
        risk = exact_leverage_risk(episodes, "B1")
        self.assertEqual(risk.exact, Fraction(5))
        self.assertEqual(risk.value, 5.0)
        self.assertEqual(math.fsum(row["models"]["B1"]["weighted_leverage"] for row in episodes) / 4, 6.5)

    def test_missing_leverage_is_null_not_partial_sum(self) -> None:
        episodes = [_episode("a", "1/2", 2.0, 4.0), _episode("b", "1/2", None, 4.0)]
        risk = exact_leverage_risk(episodes, "B1")
        self.assertIsNone(risk.exact)
        self.assertEqual(risk.reason, "missing_B1_leverage")
        self.assertIsNone(risk.value)

    def test_invalid_stored_leverage_is_null(self) -> None:
        risk = exact_leverage_risk([_episode("a", "1", float("inf"), 1.0)], "B1")
        self.assertIsNone(risk.exact)
        self.assertEqual(risk.reason, "nonfinite_or_invalid_B1_leverage")

    def test_target_weights_must_sum_to_one(self) -> None:
        with self.assertRaises(ContractError):
            exact_leverage_risk([_episode("a", "1/2", 2.0, 4.0)], "B1")


class OutsideMassTests(unittest.TestCase):
    def test_same_sign_endpoints_and_nested_weights(self) -> None:
        risk = exact_outside_mass(
            {1: [1.0, 3.0]},
            [(1, 3.0, "1/2"), (1, 0.5, "1/6"), (1, 2.0, "1/6"), (1, 4.0, "1/6")],
        )
        self.assertEqual(risk.exact, Fraction(1, 3))

    def test_zero_width_interval_uses_exact_endpoint(self) -> None:
        inside = exact_outside_mass({1: [2.0, 2.0]}, [(1, 2.0, "1")])
        self.assertEqual(inside.exact, Fraction(0))
        above = exact_outside_mass({1: [2.0, 2.0]}, [(1, math.nextafter(2.0, math.inf), "1")])
        self.assertEqual(above.exact, Fraction(1))
        below = exact_outside_mass({1: [2.0, 2.0]}, [(1, math.nextafter(2.0, -math.inf), "1")])
        self.assertEqual(below.exact, Fraction(1))

    def test_missing_same_sign_interval_is_not_zero(self) -> None:
        risk = exact_outside_mass({-1: [-2.0, -1.0]}, [(1, 0.5, "1")])
        self.assertIsNone(risk.exact)
        self.assertEqual(risk.reason, "missing_same_sign_source_interval")

    def test_missing_source_intervals_is_not_zero(self) -> None:
        risk = exact_outside_mass({}, [(1, 0.5, "1")])
        self.assertIsNone(risk.exact)
        self.assertEqual(risk.reason, "missing_source_sign_intervals")


class RankTests(unittest.TestCase):
    def test_average_ranks_give_negative_root_three_over_two(self) -> None:
        rho, reasons = spearman_rho([Fraction(1), Fraction(1), Fraction(0)], [-3.0, -2.0, 1.0])
        self.assertEqual(reasons, [])
        self.assertAlmostEqual(rho, -math.sqrt(3) / 2, places=15)
        self.assertLess(rho, 0)

    def test_small_n_and_constant_reasons(self) -> None:
        rho, reasons = spearman_rho([Fraction(1), Fraction(2)], [1.0, 2.0])
        self.assertIsNone(rho)
        self.assertEqual(reasons, ["prespecified_min_pairs_n_lt_3"])
        rho, reasons = spearman_rho([Fraction(1), Fraction(1)], [1.0, 1.0])
        self.assertIsNone(rho)
        self.assertEqual(reasons, ["prespecified_min_pairs_n_lt_3", "constant_risk", "constant_contrast"])
        rho, reasons = spearman_rho([Fraction(1), Fraction(1), Fraction(1)], [1.0, 1.0, 1.0])
        self.assertIsNone(rho)
        self.assertEqual(reasons, ["constant_risk", "constant_contrast"])

    def test_zero_covariance_is_computable_zero(self) -> None:
        rho, reasons = spearman_rho([Fraction(1, 3), Fraction(0), Fraction(0)], [1.0, -2.0, 3.0])
        self.assertEqual(reasons, [])
        self.assertEqual(rho, 0.0)


class SummaryTests(unittest.TestCase):
    def _unit(self, unit_id: str, animal: str, status: str, value: float | None) -> dict:
        return {
            "target_unit_id": unit_id,
            "animal": animal,
            "status": status,
            "contrasts": None if value is None else {"H_noP": value},
        }

    def test_fixed_leave_one_profile(self) -> None:
        units = [
            self._unit("u1", "1", "scored", -3.0),
            self._unit("u2", "2", "scored", -2.0),
            self._unit("u3", "3", "scored", 1.0),
        ]
        summary = summarize_contrast(units, "H_noP")
        self.assertEqual([row["mean"] for row in summary["loo_by_omitted_unit"]], [-0.5, -1.0, -2.5])
        self.assertEqual(summary["loo_mean_range"], {"min": -2.5, "max": -0.5})
        self.assertEqual(summary["sign_counts"], {"negative": 2, "zero": 0, "positive": 1})

    def test_single_scored_unit_has_no_leave_one_mean(self) -> None:
        summary = summarize_contrast([self._unit("u1", "1", "scored", 4.0)], "H_noP")
        self.assertIsNone(summary["loo_by_omitted_unit"][0]["mean"])
        self.assertEqual(summary["loo_reason"], "fewer_than_two_scored_units")

    def test_null_risk_does_not_shrink_score_domain(self) -> None:
        units = [
            self._unit("u1", "1", "scored", -3.0),
            self._unit("u2", "2", "scored", -2.0),
            self._unit("u3", "3", "scored", 1.0),
            self._unit("u4", "4", "unsupported_target_unit", None),
        ]
        risks = {
            "u1": {"B1_target_leverage": Risk(None, "missing_B1_leverage")},
            "u2": {"B1_target_leverage": Risk(Fraction(1))},
            "u3": {"B1_target_leverage": Risk(Fraction(2))},
            "u4": {"B1_target_leverage": Risk(None, "unsupported_target_unit")},
        }
        association = summarize_association(units, risks, "H_noP", "B1_target_leverage")
        self.assertEqual(association["n_pairs"], 2)
        self.assertEqual(association["null_reasons"], ["prespecified_min_pairs_n_lt_3"])

        summary = summarize_contrast(units, "H_noP")
        self.assertEqual(summary["scored_units"], 3)
        self.assertEqual(summary["unsupported_units"], 1)
        self.assertAlmostEqual(summary["full_mean"], -4.0 / 3.0, places=15)
        self.assertEqual([row["mean"] for row in summary["loo_by_omitted_unit"][:3]], [-0.5, -1.0, -2.5])
        unsupported = [row for row in summary["loo_by_omitted_unit"] if row["target_unit_id"] == "u4"][0]
        self.assertIsNone(unsupported["mean"])
        self.assertEqual(unsupported["reason"], "unsupported_target_unit")


class ControlledCliTests(unittest.TestCase):
    def test_end_to_end_write_consume_and_read_only_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = build_controlled_study(Path(tmp))
            write = _run_study([
                "--manifest", str(paths["manifest"]), "--protocol", str(paths["protocol"]),
                "--output", str(paths["output"]), "--receipt", str(paths["receipt"]),
            ])
            self.assertEqual(write.returncode, 0, write.stderr)
            written = json.loads(paths["output"].read_text(encoding="utf-8"))
            first_digest = hashlib.sha256(paths["output"].read_bytes()).hexdigest()

            units = {row["target_unit_id"]: row for row in written["unit_risks"]}
            u1 = units["animal=1|AN=0|neuron=ASEL"]
            self.assertEqual(u1["risks"]["B1_target_leverage"], {"exact": "5", "value": 5.0, "reason": None})
            self.assertEqual(u1["risks"]["BQ_target_leverage"], {"exact": "4", "value": 4.0, "reason": None})
            self.assertEqual(u1["risks"]["same_sign_C_outside_mass"]["exact"], "1/3")
            u4 = units["animal=4|AN=1|neuron=ASER"]
            self.assertEqual(u4["risks"]["B1_target_leverage"], {"exact": None, "value": None, "reason": "unsupported_target_unit"})
            self.assertIsNone(u4["contrasts"]["H_noP"])

            strata = {row["stratum_id"]: row for row in written["strata"]}
            asel = strata["AN=0|neuron=ASEL"]
            correlations = {(row["contrast"], row["risk"]): row for row in asel["correlations"]}
            self.assertEqual(correlations[("H_noP", "B1_target_leverage")]["rho"], 1.0)
            self.assertAlmostEqual(correlations[("H_noP", "same_sign_C_outside_mass")]["rho"], -math.sqrt(3) / 2, places=15)
            self.assertEqual(correlations[("H_vs_Q", "BQ_target_leverage")]["rho"], 0.5)
            self.assertEqual(correlations[("H_vs_Q", "same_sign_C_outside_mass")]["rho"], 0.0)
            self.assertEqual(asel["contrasts"]["H_noP"]["loo_by_omitted_unit"][0]["mean"], -0.5)
            aser = strata["AN=1|neuron=ASER"]
            self.assertIsNone(aser["contrasts"]["H_noP"]["full_mean"])
            self.assertEqual(aser["correlations"][0]["n_pairs"], 0)
            self.assertEqual(aser["correlations"][0]["null_reasons"],
                             ["prespecified_min_pairs_n_lt_3", "constant_risk", "constant_contrast"])

            conflict = _run_study([
                "--manifest", str(paths["manifest"]), "--protocol", str(paths["protocol"]),
                "--output", str(paths["output"]), "--receipt", str(paths["receipt"]),
            ])
            self.assertEqual(conflict.returncode, 2)
            self.assertEqual(hashlib.sha256(paths["output"].read_bytes()).hexdigest(), first_digest)

            verify = _run_study(["--manifest", str(paths["manifest"]), "--protocol", str(paths["protocol"]), "--verify", str(paths["output"])])
            self.assertEqual(verify.returncode, 0, verify.stderr)

            tampered = json.loads(paths["output"].read_text(encoding="utf-8"))
            tampered["unit_risks"][0]["risks"]["B1_target_leverage"]["value"] = 5.25
            paths["output"].write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tampered_verify = _run_study([
                "--manifest", str(paths["manifest"]), "--protocol", str(paths["protocol"]),
                "--verify", str(paths["output"]),
            ])
            self.assertEqual(tampered_verify.returncode, 2)


if __name__ == "__main__":
    unittest.main()
