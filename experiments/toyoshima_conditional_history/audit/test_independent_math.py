"""Synthetic edge fixtures only; these never read experiment results or data."""

import sys
sys.dont_write_bytecode = True

from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.toyoshima_conditional_history.audit.independent_math import (
    audit_cached_source_fold,
    audit_new_source_fold,
    audit_pair_coverage,
    audit_record_row,
    audit_stratum_summary,
    audit_unit_row,
    brier,
    complete_repeat_mean,
    conditional_current,
    conditional_history,
    future_prior,
    empty_joint,
    joint_from_weighted_records,
    lcm_weighted_joint,
    observed_zero_loss_ceiling,
    pair_diagnostics_from_cached_fold,
    summarize,
    total_variation,
    unit_forecast_scores,
)


def check_xor_history_adds_information():
    records = []
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            records.append((s0, s1, s0 * s1, Fraction(1, 4)))
    joint = joint_from_weighted_records(records)
    probabilities = conditional_history(joint, -1, 1)
    assert probabilities == (Fraction(1), Fraction(0), Fraction(0))
    assert conditional_current(joint, 1) == (Fraction(1, 2), Fraction(0), Fraction(1, 2))
    assert brier(probabilities, -1 * 1) == 0
    assert brier(conditional_current(joint, 1), 1) == Fraction(1, 2)


def check_asymmetric_s1_axis():
    joint = joint_from_weighted_records([
        (0, 1, 1, Fraction(1, 2)),
        (1, 0, 0, Fraction(1, 2)),
    ])
    assert conditional_history(joint, 0, 1) == (Fraction(0), Fraction(0), Fraction(1))
    assert conditional_history(joint, 1, 0) == (Fraction(0), Fraction(1), Fraction(0))
    assert conditional_current(joint, 1) == (Fraction(0), Fraction(0), Fraction(1))


def check_unseen_pair_keeps_baseline():
    joint = joint_from_weighted_records([
        (-1, 0, -1, Fraction(1, 2)),
        (1, 1, 1, Fraction(1, 2)),
    ])
    assert conditional_history(joint, -1, 1) is None
    assert conditional_current(joint, 1) == (Fraction(0), Fraction(0), Fraction(1))
    scores = unit_forecast_scores([{"S0": -1, "S1": 1, "S2": 1}], 1, joint)
    assert scores["history"] is None
    assert scores["current"] == 0
    assert scores["prior"] == Fraction(1, 2)


def check_complete_baseline_prior_support_can_exceed_history_pair_mask():
    joint = joint_from_weighted_records([
        (-1, 0, -1, Fraction(1, 2)),
        (1, 1, 1, Fraction(1, 2)),
    ])
    rows = [
        {"S0": -1, "S1": 0, "S2": -1},
        {"S0": -1, "S1": 1, "S2": 1},
    ]
    scores = unit_forecast_scores(rows, 2, joint)
    assert scores["history"] is None
    assert scores["current"] == 0
    assert scores["prior"] == Fraction(1, 2)
    assert scores["current"] - scores["prior"] == Fraction(-1, 2)


def check_lcm_joint_preserves_joint_record_weights():
    donors = [
        ("animal-a", [(0, 0, -1)]),
        ("animal-b", [(0, 0, 1), (1, 1, 1)]),
    ]
    joint, denominator, weights = lcm_weighted_joint(donors)
    assert denominator == 4
    assert weights == (
        ("animal-a", (0, 0, -1), Fraction(1, 2)),
        ("animal-b", (0, 0, 1), Fraction(1, 4)),
        ("animal-b", (1, 1, 1), Fraction(1, 4)),
    )
    # Pair (0,0) contains 1/2 of animal-a and 1/4 of animal-b. Conditioning
    # on the observed pair must not re-equalize the animals to 1/2 each.
    assert sum(joint[1][1]) == Fraction(3, 4)
    assert conditional_history(joint, 0, 0) == (Fraction(2, 3), Fraction(0), Fraction(1, 3))


def check_target_future_is_not_a_forecast_input():
    joint = joint_from_weighted_records([
        (-1, 1, -1, Fraction(3, 4)),
        (-1, 1, 1, Fraction(1, 4)),
    ])
    # Forecast construction receives only source J and target past states;
    # changing the held-out S2 target cannot change the returned vector.
    targets = (-1, 1)
    forecasts = [conditional_history(joint, -1, 1) for _target in targets]
    assert forecasts[0] == forecasts[1] == (Fraction(3, 4), Fraction(0), Fraction(1, 4))
    assert brier(forecasts[0], -1) == Fraction(1, 8)
    assert brier(forecasts[1], 1) == Fraction(9, 8)


def check_empty_source_keeps_priors_undefined():
    joint = empty_joint()
    assert future_prior(joint) is None
    assert conditional_history(joint, 0, 0) is None
    assert conditional_current(joint, 0) is None


def check_brier_is_three_class_sum():
    assert brier((Fraction(1), Fraction(0), Fraction(0)), 1) == 2
    assert total_variation(None, (Fraction(1), Fraction(0), Fraction(0))) is None


def check_complete_repeat_averaging_is_strict():
    assert complete_repeat_mean([Fraction(2), Fraction(4)], 2) == 3
    assert complete_repeat_mean([Fraction(2), None], 2) is None
    assert complete_repeat_mean([Fraction(2)], 2) is None


def check_empty_or_incomplete_ceiling_domain_is_not_zero():
    assert observed_zero_loss_ceiling([], []) is False
    assert observed_zero_loss_ceiling([[1]], [None]) is False
    assert observed_zero_loss_ceiling([[1], [1]], [Fraction(0), Fraction(0)]) is True
    assert observed_zero_loss_ceiling([[1], [0]], [Fraction(0), Fraction(0)]) is False


def check_equal_unit_mean_is_visible_alongside_median():
    summary = summarize([Fraction(-1), Fraction(0), Fraction(4)])
    assert summary["mean"] == 1
    assert summary["median"] == 0
    assert summary["min"] == -1 and summary["max"] == 4
    assert summary["sign_counts"] == {"negative": 1, "zero": 1, "positive": 1}


def check_cached_j_rebuild_uses_complete_units_and_whole_animal_holdout():
    triples = [
        {"record_id": "1", "animal": "10", "anesthesia": 0, "neuron": "ASEL",
         "status": "supported", "reasons": [],
         "states": {"S0": -1, "S1": 0, "S2": 1}},
        {"record_id": "2", "animal": "10", "anesthesia": 0, "neuron": "ASEL",
         "status": "supported", "reasons": [],
         "states": {"S0": 1, "S1": 0, "S2": -1}},
        {"record_id": "3", "animal": "10", "anesthesia": 1, "neuron": "ASEL",
         "status": "supported", "reasons": [],
         "states": {"S0": 0, "S1": 0, "S2": 0}},
        {"record_id": "4", "animal": "20", "anesthesia": 0, "neuron": "ASEL",
         "status": "supported", "reasons": [],
         "states": {"S0": 0, "S1": 0, "S2": 1}},
        {"record_id": "5", "animal": "21", "anesthesia": 0, "neuron": "ASEL",
         "status": "supported", "reasons": [],
         "states": {"S0": 0, "S1": 1, "S2": 1}},
        {"record_id": "6", "animal": "21", "anesthesia": 0, "neuron": "ASEL",
         "status": "unsupported", "reasons": ["S1_missing"],
         "states": {"S0": -1, "S1": None, "S2": 1}},
    ]
    cells = []
    for s0 in (-1, 0, 1):
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                mass = Fraction(int((s0, s1, s2) == (0, 0, 1)))
                cells.append({
                    "S0": s0, "S1": s1, "S2": s2,
                    "mass": {"exact": str(mass), "value": float(mass)},
                })
    cached_fold = {
        "fold_id": "10:AN0:ASEL",
        "animal": "10",
        "anesthesia": 0,
        "neuron": "ASEL",
        "requested": True,
        "status": "computed",
        "expected_record_ids": ["1", "2"],
        "heldout_record_ids_across_AN": ["1", "2", "3"],
        "candidate_source_animals": ["20", "21"],
        "eligible_source_animals": ["20"],
        "excluded_source_animals": [{
            "animal": "21",
            "failures": [{"record_id": "6", "reasons": ["S1_missing"]}],
        }],
        "source_contributions": [{
            "record_id": "4", "animal": "20", "states": [0, 0, 1],
            "weight": {"exact": "1", "value": 1.0},
        }],
        "source_joint_cells": cells,
    }
    rebuilt = audit_cached_source_fold(triples, cached_fold)
    assert rebuilt["lcm_denominator"] == 1
    assert rebuilt["heldout_record_ids_across_AN"] == ["1", "2", "3"]
    assert rebuilt["eligible_source_animals"] == ["20"]
    assert rebuilt["excluded_source_animals"][0]["animal"] == "21"


def check_pair_table_preserves_all_zero_support_pairs():
    joint = joint_from_weighted_records([(0, 0, 1, Fraction(1))])
    cached_cells = []
    for i, s0 in enumerate((-1, 0, 1)):
        for j, s1 in enumerate((-1, 0, 1)):
            for k, s2 in enumerate((-1, 0, 1)):
                mass = joint[i][j][k]
                cached_cells.append({
                    "S0": s0, "S1": s1, "S2": s2,
                    "mass": {"exact": str(mass), "value": float(mass)},
                })
    cached_fold = {
        "source_joint_cells": cached_cells,
        "source_contributions": [{
            "record_id": "r", "animal": "a", "states": [0, 0, 1],
            "weight": {"exact": "1", "value": 1.0},
        }],
    }
    expected = pair_diagnostics_from_cached_fold(cached_fold)

    def rational(value):
        return {"exact": str(value), "value": float(value)}

    def class_map(values):
        return None if values is None else {key: rational(value) for key, value in values.items()}

    pair_rows = []
    for row in expected:
        pair_rows.append({
            "S0": row["S0"], "S1": row["S1"],
            "pair_mass": rational(row["pair_mass"]),
            "history_status": row["history_status"],
            "probabilities": class_map(row["probabilities"]),
            "current_status": row["current_status"],
            "current_probabilities": class_map(row["current_probabilities"]),
            "source_matching_record_count": row["source_matching_record_count"],
            "source_matching_animal_count": row["source_matching_animal_count"],
            "source_matching_record_ids": row["source_matching_record_ids"],
            "source_matching_animal_ids": row["source_matching_animal_ids"],
            "source_matching_records": [
                {"record_id": record["record_id"], "animal": record["animal"],
                 "contribution_mass": rational(record["contribution_mass"])}
                for record in row["source_matching_records"]
            ],
            "source_matching_record_mass": rational(row["source_matching_record_mass"]),
            "tv_status": row["tv_status"],
            "tv": None if row["tv"] is None else rational(row["tv"]),
        })
    assert audit_pair_coverage(cached_fold, {"fold_id": "synthetic", "pair_coverage": pair_rows}) == {
        "checked_pair_count": 9
    }
    try:
        audit_pair_coverage(cached_fold, {"fold_id": "synthetic", "pair_coverage": pair_rows[:-1]})
    except ValueError as error:
        assert "all 9" in str(error)
    else:
        raise AssertionError("missing zero-support pair row was accepted")


def check_no_source_and_unrequested_folds_keep_conditionals_undefined():
    cached_fold = {
        "fold_id": "9:AN0:ASEL",
        "animal": "9",
        "anesthesia": 0,
        "neuron": "ASEL",
        "status": "no_source_donors",
        "heldout_record_ids_across_AN": ["90"],
        "candidate_source_animals": ["8"],
        "eligible_source_animals": [],
        "excluded_source_animals": [{
            "animal": "8",
            "failures": [{"record_id": "80", "reasons": ["S0_missing"]}],
        }],
        "n_source_records": 0,
        "n_eligible_source_animals": 0,
        "source_joint_cells": [],
        "source_contributions": [],
    }
    expected = pair_diagnostics_from_cached_fold(cached_fold)

    def rational(value):
        return {"exact": str(value), "value": float(value)}

    def class_map(values):
        return None if values is None else {key: rational(value) for key, value in values.items()}

    pair_rows = []
    for row in expected:
        pair_rows.append({
            "S0": row["S0"], "S1": row["S1"],
            "pair_mass": rational(row["pair_mass"]),
            "history_status": row["history_status"],
            "probabilities": class_map(row["probabilities"]),
            "current_status": row["current_status"],
            "current_probabilities": class_map(row["current_probabilities"]),
            "source_matching_record_count": row["source_matching_record_count"],
            "source_matching_animal_count": row["source_matching_animal_count"],
            "source_matching_record_ids": row["source_matching_record_ids"],
            "source_matching_animal_ids": row["source_matching_animal_ids"],
            "source_matching_records": [],
            "source_matching_record_mass": rational(row["source_matching_record_mass"]),
            "tv_status": row["tv_status"],
            "tv": None,
        })
    requested_fold = {
        "fold_id": cached_fold["fold_id"], "animal": cached_fold["animal"],
        "anesthesia": 0, "neuron": "ASEL", "requested": True, "status": "no_source",
        "source_fold_id": cached_fold["fold_id"], "source_result_status": "no_source_donors",
        "heldout_record_ids_across_AN": cached_fold["heldout_record_ids_across_AN"],
        "candidate_source_animals": cached_fold["candidate_source_animals"],
        "eligible_source_animals": [], "excluded_source_animals": cached_fold["excluded_source_animals"],
        "source_record_count": 0, "source_animal_count": 0,
        "source_joint_mass": rational(Fraction(0)), "pair_coverage": pair_rows,
    }
    assert audit_new_source_fold(cached_fold, requested_fold, True)["pair_count"] == 9
    assert all(row["history_status"] == row["current_status"] == "undefined_source_prior"
               and row["probabilities"] is None and row["current_probabilities"] is None
               and row["tv"] is None for row in pair_rows)

    unrequested_fold = {
        **requested_fold,
        "requested": False,
        "status": "not_requested_smoke",
        "source_joint_mass": None,
        "pair_coverage": [],
    }
    assert audit_new_source_fold(cached_fold, unrequested_fold, False) == {
        "requested": False, "pair_count": 0,
    }


def check_record_row_rebuilds_forecasts_and_old_parity():
    joint = joint_from_weighted_records([
        (-1, 0, -1, Fraction(1, 2)),
        (1, 1, 1, Fraction(1, 2)),
    ])
    cells = []
    for i, s0 in enumerate((-1, 0, 1)):
        for j, s1 in enumerate((-1, 0, 1)):
            for k, s2 in enumerate((-1, 0, 1)):
                mass = joint[i][j][k]
                cells.append({
                    "S0": s0, "S1": s1, "S2": s2,
                    "mass": {"exact": str(mass), "value": float(mass)},
                })
    cached_fold = {"source_joint_cells": cells}
    target = {
        "triple_id": "1:ASEL", "record_id": "1", "animal": "1",
        "anesthesia": 0, "neuron": "ASEL", "status": "supported",
        "reasons": [], "states": {"S0": -1, "S1": 1, "S2": 1},
    }

    def encoded(probabilities):
        return {
            str(state): {
                "exact": str(probabilities[state]),
                "value": float(probabilities[state]),
            }
            for state in (-1, 0, 1)
        }

    current = {-1: Fraction(0), 0: Fraction(0), 1: Fraction(1)}
    prior = {-1: Fraction(1, 2), 0: Fraction(0), 1: Fraction(1, 2)}
    new_record = {
        **{key: target[key] for key in ("triple_id", "record_id", "animal", "anesthesia", "neuron", "reasons", "states")},
        "requested": True, "target_status": "supported",
        "query": {
            "S0": -1, "S1": 1,
            "pair_mass": {"exact": "0", "value": 0.0},
            "history_status": "undefined_source_pair",
            "current_status": "defined",
            "history_probabilities": None,
            "current_probabilities": encoded(current),
            "tv_status": "undefined_source_pair", "tv": None,
        },
        "forecasts": {
            "history": {
                "status": "undefined_source_pair", "probabilities": None,
                "score_status": "forecast_undefined", "target_s2": 1, "brier": None,
            },
            "current": {
                "status": "defined", "probabilities": encoded(current),
                "score_status": "scored", "target_s2": 1,
                "brier": {"exact": "0", "value": 0.0},
            },
            "future_prior": {
                "status": "defined", "probabilities": encoded(prior),
                "score_status": "scored", "target_s2": 1,
                "brier": {"exact": "1/2", "value": 0.5},
            },
        },
    }
    old_record = {
        "forecasts": {
            "late_direct": {
                "status": "defined", "probabilities": encoded(current),
                "brier": {"exact": "0", "value": 0.0},
            },
            "future_prior": {
                "status": "defined", "probabilities": encoded(prior),
                "brier": {"exact": "1/2", "value": 0.5},
            },
        },
    }
    counts = audit_record_row(target, cached_fold, old_record, new_record, True)
    assert counts == {
        "current_probability_n": 1, "current_record_brier_n": 1,
        "future_prior_probability_n": 1, "future_prior_record_brier_n": 1,
    }


def check_unit_and_stratum_rebuild_complete_support_summaries():
    joint = joint_from_weighted_records([
        (-1, -1, -1, Fraction(1, 2)),
        (1, 1, 1, Fraction(1, 2)),
    ])
    cells = []
    for i, s0 in enumerate((-1, 0, 1)):
        for j, s1 in enumerate((-1, 0, 1)):
            for k, s2 in enumerate((-1, 0, 1)):
                mass = joint[i][j][k]
                cells.append({
                    "S0": s0, "S1": s1, "S2": s2,
                    "mass": {"exact": str(mass), "value": float(mass)},
                })

    def encoded(probabilities):
        return {
            str(state): {
                "exact": str(probabilities[state]),
                "value": float(probabilities[state]),
            }
            for state in (-1, 0, 1)
        }


    def point(state):
        return {value: Fraction(value == state) for value in (-1, 0, 1)}
    deterministic = {-1: Fraction(1), 0: Fraction(0), 1: Fraction(0)}
    prior = {-1: Fraction(1, 2), 0: Fraction(0), 1: Fraction(1, 2)}
    zero = {"exact": "0", "value": 0.0}
    half = {"exact": "1/2", "value": 0.5}
    all_units = []
    cached_triples = {}
    conditional_records = {}
    record_ids = []
    for index in range(11):
        animal = str(index + 1)
        record_id = animal
        unit_id = f"{animal}:AN0:ASEL"
        record_ids.append(record_id)
        fold = {
            "fold_id": unit_id, "animal": animal, "anesthesia": 0,
            "neuron": "ASEL", "expected_record_ids": [record_id],
            "source_joint_cells": cells,
        }
        triple = {
            "triple_id": f"{record_id}:ASEL", "record_id": record_id,
            "animal": animal, "anesthesia": 0, "neuron": "ASEL",
            "status": "supported", "reasons": [],
            "states": {
                "S0": -1, "S1": 1 if index == 10 else -1,
                "S2": 1 if index == 10 else -1,
            },
        }
        cached_triples[(record_id, "ASEL")] = triple
        pair_undefined = index == 10
        target_state = triple["states"]["S2"]
        target_probabilities = point(target_state)
        query = {
            "S0": -1, "S1": triple["states"]["S1"],
            "pair_mass": zero if pair_undefined else half,
            "history_status": "undefined_source_pair" if pair_undefined else "defined",
            "current_status": "defined",
            "history_probabilities": None if pair_undefined else encoded(deterministic),
            "current_probabilities": encoded(target_probabilities),
            "tv_status": "undefined_source_pair" if pair_undefined else "defined",
            "tv": None if pair_undefined else zero,
        }
        record = {
            "record_id": record_id, "neuron": "ASEL", "requested": True,
            "states": triple["states"], "query": query,
            "forecasts": {
                "history": {
                    "status": "undefined_source_pair" if pair_undefined else "defined",
                    "score_status": "forecast_undefined" if pair_undefined else "scored",
                    "probabilities": None if pair_undefined else encoded(deterministic),
                    "target_s2": target_state, "brier": None if pair_undefined else zero,
                },
                "current": {
                    "status": "defined", "score_status": "scored",
                    "probabilities": encoded(target_probabilities),
                    "target_s2": target_state, "brier": zero,
                },
                "future_prior": {
                    "status": "defined", "score_status": "scored",
                    "probabilities": encoded(prior),
                    "target_s2": target_state, "brier": half,
                },
            },
        }
        conditional_records[(record_id, "ASEL")] = record
        old_unit = {
            "unit_id": unit_id, "animal": animal, "anesthesia": 0, "neuron": "ASEL",
            "expected_record_ids": [record_id],
            "forecast_scores": {
                "late_direct": {"status": "defined", "score_mean": zero},
                "future_prior": {"status": "defined", "score_mean": half},
            },
        }
        conditional_unit = {
            "unit_id": unit_id, "animal": animal, "anesthesia": 0, "neuron": "ASEL",
            "requested": True, "expected_record_ids": [record_id],
            "n_expected_repeats": 1, "status": "supported",
            "current": {"status": "defined", "score_mean": zero},
            "history": {
                "status": "undefined_source_pair" if pair_undefined else "defined",
                "score_mean": None if pair_undefined else zero,
            },
            "future_prior": {"status": "defined", "score_mean": half},
            "primary": {
                "status": "undefined_source_pair" if pair_undefined else "paired",
                "history_brier_mean": None if pair_undefined else zero,
                "current_brier_mean": None if pair_undefined else zero,
                "delta_brier_mean": None if pair_undefined else zero,
                "tv_mean": None if pair_undefined else zero,
                "missing_target_pair_repeat_count": 0,
                "missing_target_s2_repeat_count": 0,
                "undefined_source_pair_repeat_count": int(pair_undefined),
                "undefined_source_current_repeat_count": 0,
            },
            "current_vs_prior": {
                "status": "paired", "left_brier_mean": zero,
                "right_brier_mean": half,
                "delta_brier_mean": {"exact": "-1/2", "value": -0.5},
            },
            "history_vs_prior": {
                "status": "undefined_source_pair" if pair_undefined else "paired",
                "left_brier_mean": None if pair_undefined else zero,
                "right_brier_mean": None if pair_undefined else half,
                "delta_brier_mean": None if pair_undefined else {"exact": "-1/2", "value": -0.5},
            },
        }
        expected, parity = audit_unit_row(
            fold, cached_triples, conditional_records, old_unit,
            conditional_unit, True,
        )
        assert parity == {"current_unit_loss_n": 1, "future_prior_unit_loss_n": 1}
        all_units.append(expected)

    ids = [unit["unit_id"] for unit in all_units]

    def summary(values):
        values = list(values)
        if not values:
            return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
        ordered = sorted(values)
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 else (
            ordered[middle - 1] + ordered[middle]
        ) / 2
        encode = lambda value: {"exact": str(value), "value": float(value)}
        return {
            "n": len(ordered),
            "mean": encode(sum(ordered, Fraction()) / len(ordered)),
            "median": encode(median), "min": encode(ordered[0]), "max": encode(ordered[-1]),
        }

    ids = [unit["unit_id"] for unit in all_units]
    paired_ids = ids[:-1]
    endpoint = {
        "domain_status": "current_baseline_complete",
        "domain_unit_ids": ids, "domain_record_ids": record_ids,
        "unknown_or_missing_unit_ids": [], "not_requested_unit_ids": [],
        "s2_class_counts": {"-1": 10, "0": 0, "1": 1},
        "s2_record_n": 11, "s2_coverage_complete": True, "s2_constant": False,
        "future_prior_defined_unit_ids": ids, "future_prior_undefined_unit_ids": [],
        "observed_zero_prior_loss_ceiling": False, "classification_status": "not_zero_prior_loss",
    }
    pair_endpoint = {
        "domain_status": "history_pair_complete",
        "domain_unit_ids": paired_ids, "domain_record_ids": record_ids[:-1],
        "unknown_or_missing_unit_ids": [ids[-1]], "not_requested_unit_ids": [],
        "s2_class_counts": {"-1": 10, "0": 0, "1": 0},
        "s2_record_n": 10, "s2_coverage_complete": True, "s2_constant": True,
        "future_prior_defined_unit_ids": paired_ids, "future_prior_undefined_unit_ids": [],
        "observed_zero_prior_loss_ceiling": False, "classification_status": "not_zero_prior_loss",
    }
    actual_summary = {
        "anesthesia": 0, "neuron": "ASEL", "expected_unit_n": 11,
        "requested_unit_n": 11, "baseline_defined_n": 11, "history_defined_n": 10,
        "future_prior_defined_n": 11, "primary_paired_n": 10,
        "missing_expected_repeat_n": 0, "undefined_source_pair_repeat_n": 1,
        "baseline_defined_excluded_from_pair": [{
            "unit_id": ids[-1], "baseline_loss": {"exact": "0", "value": 0.0},
            "exclusion_reason": "undefined_source_pair",
        }],
        "current_alone": {"unit_ids": ids, "score_summary": summary([Fraction(0)] * 11)},
        "history_alone": {"unit_ids": paired_ids, "score_summary": summary([Fraction(0)] * 10)},
        "future_prior_alone": {
            "unit_ids": ids, "score_summary": summary([Fraction(1, 2)] * 11),
        },
        "primary_paired": {
            "unit_ids": paired_ids, "delta_summary": summary([Fraction(0)] * 10),
            "history_score_summary": summary([Fraction(0)] * 10),
            "current_score_summary": summary([Fraction(0)] * 10),
            "delta_sign_counts": {"negative": 0, "zero": 10, "positive": 0},
            "tv_summary": summary([Fraction(0)] * 10),
        },
        "secondary_current_vs_prior": {
            "unit_ids": ids, "delta_summary": summary([Fraction(-1, 2)] * 11),
            "current_score_summary": summary([Fraction(0)] * 11),
            "future_prior_score_summary": summary([Fraction(1, 2)] * 11),
            "delta_sign_counts": {"negative": 11, "zero": 0, "positive": 0},
        },
        "secondary_history_vs_prior": {
            "unit_ids": paired_ids, "delta_summary": summary([Fraction(-1, 2)] * 10),
            "history_score_summary": summary([Fraction(0)] * 10),
            "future_prior_score_summary": summary([Fraction(1, 2)] * 10),
            "delta_sign_counts": {"negative": 10, "zero": 0, "positive": 0},
        },
        "endpoint_domains": {
            "current_baseline_complete": endpoint,
            "history_pair_complete": pair_endpoint,
        },
    }
    audit_stratum_summary(
        actual_summary, all_units, cached_triples, conditional_records
    )



def check_unrequested_record_and_unit_have_only_empty_placeholders():
    triple = {
        "triple_id": "1:ASEL", "record_id": "1", "animal": "1",
        "anesthesia": 0, "neuron": "ASEL", "status": "supported",
        "reasons": [], "states": {"S0": -1, "S1": -1, "S2": -1},
    }
    empty_forecast = {
        "status": "not_requested_smoke", "score_status": "not_requested_smoke",
        "probabilities": None, "target_s2": None, "brier": None,
    }
    record = {
        **{key: triple[key] for key in (
            "triple_id", "record_id", "animal", "anesthesia", "neuron", "status", "reasons", "states"
        )},
        "target_status": "supported", "requested": False, "query": None,
        "forecasts": {
            name: dict(empty_forecast)
            for name in ("history", "current", "future_prior")
        },
    }
    assert audit_record_row(triple, {}, {}, record, False) == {
        "current_probability_n": 0, "current_record_brier_n": 0,
        "future_prior_probability_n": 0, "future_prior_record_brier_n": 0,
    }
    fold = {
        "fold_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
        "neuron": "ASEL", "expected_record_ids": ["1"], "source_joint_cells": [],
    }
    cached_unit = {
        "unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
        "neuron": "ASEL", "expected_record_ids": ["1"],
    }
    empty_score = {"status": "not_requested_smoke", "score_mean": None}
    empty_anchor = {
        "status": "not_requested_smoke", "left_brier_mean": None,
        "right_brier_mean": None, "delta_brier_mean": None,
    }
    conditional_unit = {
        "unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
        "neuron": "ASEL", "requested": False, "expected_record_ids": ["1"],
        "n_expected_repeats": 1, "status": "not_requested_smoke",
        "current": dict(empty_score), "history": dict(empty_score),
        "future_prior": dict(empty_score),
        "primary": {
            "status": "not_requested_smoke", "history_brier_mean": None,
            "current_brier_mean": None, "delta_brier_mean": None, "tv_mean": None,
            "missing_target_pair_repeat_count": 0, "missing_target_s2_repeat_count": 0,
            "undefined_source_pair_repeat_count": 0, "undefined_source_current_repeat_count": 0,
        },
        "current_vs_prior": dict(empty_anchor), "history_vs_prior": dict(empty_anchor),
    }
    expected, parity = audit_unit_row(
        fold, {("1", "ASEL"): triple}, {("1", "ASEL"): record},
        cached_unit, conditional_unit, False,
    )
    assert parity == {"current_unit_loss_n": 0, "future_prior_unit_loss_n": 0}
    assert expected["status"] == "not_requested_smoke"
    assert all(expected["scores"][name]["score"] is None for name in (
        "current", "history", "future_prior"
    ))
def run_all():
    check_xor_history_adds_information()
    check_asymmetric_s1_axis()
    check_unseen_pair_keeps_baseline()
    check_complete_baseline_prior_support_can_exceed_history_pair_mask()
    check_lcm_joint_preserves_joint_record_weights()
    check_target_future_is_not_a_forecast_input()
    check_empty_source_keeps_priors_undefined()
    check_brier_is_three_class_sum()
    check_complete_repeat_averaging_is_strict()
    check_empty_or_incomplete_ceiling_domain_is_not_zero()
    check_equal_unit_mean_is_visible_alongside_median()
    check_cached_j_rebuild_uses_complete_units_and_whole_animal_holdout()
    check_pair_table_preserves_all_zero_support_pairs()
    check_no_source_and_unrequested_folds_keep_conditionals_undefined()
    check_record_row_rebuilds_forecasts_and_old_parity()
    check_unit_and_stratum_rebuild_complete_support_summaries()
    check_unrequested_record_and_unit_have_only_empty_placeholders()


if __name__ == "__main__":
    run_all()
    print("synthetic independent conditional-history math fixtures passed")
