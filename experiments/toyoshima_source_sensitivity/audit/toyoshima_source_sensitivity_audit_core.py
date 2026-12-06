"""Independent exact-math primitives for whole-source-animal deletions.

No experiment runner or frozen producer helpers are imported here.  Expected
source distributions are rebuilt from filtered whole-animal repeat records.
"""

from fractions import Fraction
from math import lcm

CLASSES = (-1, 0, 1)


def _states(record):
    states = record.get("states", record)
    values = tuple(states[name] for name in ("S0", "S1", "S2"))
    if any(value not in CLASSES for value in values):
        raise ValueError("source repeats must have complete frozen three-class states")
    return values


def _record_id(record, fallback):
    if isinstance(record, dict) and "record_id" in record:
        return str(record["record_id"])
    return str(fallback)


def rebuild_joint_from_animal_repeats(donors):
    """Rebuild equal-animal, equal-within-animal-repeats J via integer LCM.

    ``donors`` maps animal IDs to records.  Each record has ``states`` (or is
    itself a state mapping) and may have a ``record_id``.  Returns exact J,
    the integer common denominator/counts, and exact record weights.  An empty
    donor mapping represents an empty source, not a zero vector.
    """
    donor_rows = {}
    seen_record_ids = set()
    for animal, records in donors.items():
        animal = str(animal)
        rows = list(records)
        if not rows:
            raise ValueError(f"eligible source animal {animal} has no repeats")
        parsed = []
        for index, record in enumerate(rows):
            record_id = _record_id(record, f"{animal}:{index}")
            if record_id in seen_record_ids:
                raise ValueError(f"duplicate source record ID: {record_id}")
            seen_record_ids.add(record_id)
            parsed.append((record_id, _states(record)))
        donor_rows[animal] = parsed

    if not donor_rows:
        return {
            "joint": {}, "denominator": 0, "integer_counts": {},
            "record_weights": {}, "donor_record_counts": {},
        }

    counts = {animal: len(rows) for animal, rows in donor_rows.items()}
    repeat_lcm = lcm(*counts.values())
    donor_n = len(donor_rows)
    denominator = donor_n * repeat_lcm
    integer_counts = {triple: 0 for triple in _triples()}
    record_weights = {}
    for animal in sorted(donor_rows):
        multiplier = repeat_lcm // counts[animal]
        for record_id, triple in donor_rows[animal]:
            integer_counts[triple] += multiplier
            record_weights[record_id] = Fraction(multiplier, denominator)

    joint = {
        triple: Fraction(count, denominator)
        for triple, count in integer_counts.items()
    }
    if sum(joint.values(), Fraction()) != 1:
        raise AssertionError("integer repeat counts failed to normalize")
    return {
        "joint": joint,
        "denominator": denominator,
        "integer_counts": integer_counts,
        "record_weights": record_weights,
        "donor_record_counts": counts,
    }


def _triples():
    return ((s0, s1, s2) for s0 in CLASSES for s1 in CLASSES for s2 in CLASSES)


def classify_source_deletion(deleted_animal, eligible_animals, heldout_animals=()):
    """Classify only by pre-deletion eligibility/target holdout, never outcomes."""
    deleted_animal = str(deleted_animal)
    heldout = {str(animal) for animal in heldout_animals}
    eligible = {str(animal) for animal in eligible_animals}
    if deleted_animal in heldout:
        return "already_target_held_out"
    if deleted_animal not in eligible:
        return "not_eligible"
    return "affected"


def scenario_donors(deleted_animal, donors, heldout_animals=()):
    """Apply one source deletion; no-op cases retain the exact whole pool."""
    applicability = classify_source_deletion(
        deleted_animal, donors.keys(), heldout_animals
    )
    if applicability != "affected":
        return applicability, {str(animal): list(rows) for animal, rows in donors.items()}
    deleted_animal = str(deleted_animal)
    return applicability, {
        str(animal): list(rows)
        for animal, rows in donors.items()
        if str(animal) != deleted_animal
    }


def derive_conditionals(joint):
    """Derive p(S2|S0,S1), p(S2|S1), and q2 from exact J; preserve nulls."""
    if not joint:
        return {
            "source_status": "no_source",
            "history": {(s0, s1): None for s0 in CLASSES for s1 in CLASSES},
            "pair_mass": {(s0, s1): Fraction() for s0 in CLASSES for s1 in CLASSES},
            "current": {s1: None for s1 in CLASSES},
            "prior": None,
        }

    full_joint = {triple: Fraction(joint.get(triple, 0)) for triple in _triples()}
    if any(mass < 0 for mass in full_joint.values()):
        raise ValueError("joint masses must be nonnegative")
    if sum(full_joint.values(), Fraction()) != 1:
        raise ValueError("nonempty source joint must be normalized")

    history = {}
    pair_mass = {}
    for s0 in CLASSES:
        for s1 in CLASSES:
            denominator = sum((full_joint[(s0, s1, s2)] for s2 in CLASSES), Fraction())
            pair_mass[(s0, s1)] = denominator
            history[(s0, s1)] = (
                tuple(full_joint[(s0, s1, s2)] / denominator for s2 in CLASSES)
                if denominator else None
            )

    current = {}
    for s1 in CLASSES:
        denominator = sum(
            (full_joint[(s0, s1, s2)] for s0 in CLASSES for s2 in CLASSES),
            Fraction(),
        )
        current[s1] = (
            tuple(
                sum((full_joint[(s0, s1, s2)] for s0 in CLASSES), Fraction()) / denominator
                for s2 in CLASSES
            )
            if denominator else None
        )

    prior = tuple(
        sum(
            (full_joint[(s0, s1, s2)] for s0 in CLASSES for s1 in CLASSES),
            Fraction(),
        )
        for s2 in CLASSES
    )
    if sum(prior, Fraction()) != 1:
        raise AssertionError("nonempty-source prior failed to normalize")
    return {
        "source_status": "computed", "history": history,
        "pair_mass": pair_mass, "current": current, "prior": prior,
    }


def brier(probabilities, target_state):
    if probabilities is None or target_state not in CLASSES:
        return None
    if len(probabilities) != len(CLASSES) or sum(probabilities, Fraction()) != 1:
        raise ValueError("Brier forecast must be a normalized three-class vector")
    return sum(
        (probabilities[index] - int(state == target_state)) ** 2
        for index, state in enumerate(CLASSES)
    )


def record_forecasts(states, conditionals):
    """Return query forecasts and record Briers without fallback/smoothing."""
    s0, s1, s2 = (states[name] for name in ("S0", "S1", "S2"))
    prior = conditionals["prior"]
    history = conditionals["history"].get((s0, s1)) if s0 in CLASSES and s1 in CLASSES else None
    current = conditionals["current"].get(s1) if s1 in CLASSES else None
    return {
        "history": {"probabilities": history, "brier": brier(history, s2)},
        "current": {"probabilities": current, "brier": brier(current, s2)},
        "prior": {"probabilities": prior, "brier": brier(prior, s2)},
    }


def unit_losses(record_rows, expected_record_ids, conditionals):
    """Score each expected repeat first; only then form equal-repeat unit means."""
    ids = [str(record_id) for record_id in expected_record_ids]
    if not ids:
        return {"status": "empty_expected_repeats", "record_scores": {},
                "history": None, "current": None, "prior": None,
                "delta": None, "tv": None}
    missing = [record_id for record_id in ids if record_id not in record_rows]
    if missing:
        return {"status": "missing_expected_repeat", "missing_record_ids": missing,
                "record_scores": {}, "history": None, "current": None,
                "prior": None, "delta": None, "tv": None}

    record_scores = {record_id: record_forecasts(record_rows[record_id]["states"], conditionals)
                     for record_id in ids}
    models = ("history", "current", "prior")
    complete = {
        model: all(record_scores[rid][model]["brier"] is not None for rid in ids)
        for model in models
    }
    means = {
        model: (sum((record_scores[rid][model]["brier"] for rid in ids), Fraction()) / len(ids)
                if complete[model] else None)
        for model in models
    }
    paired = complete["history"] and complete["current"]
    tv_values = []
    if paired:
        for record_id in ids:
            history = record_scores[record_id]["history"]["probabilities"]
            current = record_scores[record_id]["current"]["probabilities"]
            tv_values.append(sum((abs(h - c) for h, c in zip(history, current)), Fraction()) / 2)
    return {
        "status": "defined" if all(complete.values()) else "undefined_or_incomplete",
        "record_scores": record_scores,
        "history": means["history"], "current": means["current"],
        "prior": means["prior"],
        "delta": means["history"] - means["current"] if paired else None,
        "tv": sum(tv_values, Fraction()) / len(tv_values) if tv_values else None,
        "complete": complete,
    }


def distribution_tv(left, right):
    """Exact TV between two defined three-class probability vectors only."""
    if left is None or right is None:
        return None
    left = tuple(Fraction(value) for value in left)
    right = tuple(Fraction(value) for value in right)
    if len(left) != len(CLASSES) or len(right) != len(CLASSES):
        raise ValueError("TV inputs must retain all three classes")
    if any(value < 0 for value in left + right):
        raise ValueError("TV inputs must be nonnegative")
    if sum(left, Fraction()) != 1 or sum(right, Fraction()) != 1:
        raise ValueError("TV inputs must be normalized")
    return sum((abs(a - b) for a, b in zip(left, right)), Fraction()) / 2


def unit_deletion_tvs(baseline_record_forecasts, scenario_record_forecasts,
                      expected_record_ids):
    """Average record-first deletion-vs-baseline TV only on complete units."""
    ids = [str(record_id) for record_id in expected_record_ids]
    if not ids:
        return {
            "status": "empty_expected_repeats", "missing_record_ids": [],
            "record_tvs": {},
            "models": {name: {"status": "empty_expected_repeats", "tv_mean": None}
                       for name in ("history", "current", "prior")},
        }
    missing = [record_id for record_id in ids
               if record_id not in baseline_record_forecasts
               or record_id not in scenario_record_forecasts]
    if missing:
        return {
            "status": "missing_expected_repeat", "missing_record_ids": missing,
            "record_tvs": {},
            "models": {name: {"status": "missing_expected_repeat", "tv_mean": None}
                       for name in ("history", "current", "prior")},
        }

    record_tvs = {}
    models = {}
    for name in ("history", "current", "prior"):
        model_tvs = {}
        for record_id in ids:
            left = baseline_record_forecasts[record_id][name]["probabilities"]
            right = scenario_record_forecasts[record_id][name]["probabilities"]
            model_tvs[record_id] = distribution_tv(left, right)
        record_tvs[name] = model_tvs
        complete = all(value is not None for value in model_tvs.values())
        models[name] = {
            "status": "defined" if complete else "undefined_repeat",
            "tv_mean": (sum(model_tvs.values(), Fraction()) / len(ids) if complete else None),
        }
    return {
        "status": "defined" if all(row["status"] == "defined" for row in models.values())
                  else "undefined_or_incomplete",
        "missing_record_ids": [],
        "record_tvs": record_tvs,
        "models": models,
    }


def shared_complete_mask(m0_ids, applicable_support_sets):
    """M*=M0 intersected with every predeclared applicable-scenario support."""
    shared = {str(unit_id) for unit_id in m0_ids}
    for supported_ids in applicable_support_sets:
        shared.intersection_update(str(unit_id) for unit_id in supported_ids)
    return shared


def active_scenarios(m_star_ids, scenario_to_fold_donors):
    """Keep scenario j iff j was originally eligible in at least one M* fold."""
    active = set()
    for unit_id in m_star_ids:
        for scenario, eligible_donors in scenario_to_fold_donors[unit_id].items():
            if str(scenario) in {str(animal) for animal in eligible_donors}:
                active.add(str(scenario))
    return active


def exact_summary(values):
    values = sorted(Fraction(value) for value in values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                "negative": 0, "zero": 0, "positive": 0}
    n = len(values)
    middle = n // 2
    median = values[middle] if n % 2 else (values[middle - 1] + values[middle]) / 2
    return {
        "n": n,
        "mean": sum(values, Fraction()) / n,
        "median": median,
        "min": values[0],
        "max": values[-1],
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
        "positive": sum(value > 0 for value in values),
    }


def negative_to_nonnegative_flip(baseline_mean, scenario_mean):
    """Allow this directional flip label only from a negative shared baseline."""
    if baseline_mean is None or scenario_mean is None:
        return None
    return Fraction(baseline_mean) < 0 and Fraction(scenario_mean) >= 0


def delta_change_from_baseline(baseline_delta, scenario_delta):
    """Scenario raw Δ stays separate; this is only after-minus-before change."""
    if baseline_delta is None or scenario_delta is None:
        return None
    return Fraction(scenario_delta) - Fraction(baseline_delta)


def same_mask_risk_summary(unit_losses_by_id, unit_ids):
    """Summarize only the explicitly shared domain; missing scores stay null."""
    ids = sorted(str(unit_id) for unit_id in unit_ids)
    if not ids:
        return {"unit_ids": [], "history": exact_summary([]),
                "current": exact_summary([]), "delta": exact_summary([])}
    selected = [unit_losses_by_id[unit_id] for unit_id in ids]
    if any(row["history"] is None or row["current"] is None or row["delta"] is None
           for row in selected):
        raise ValueError("shared-mask summary contains an undefined paired unit")
    return {
        "unit_ids": ids,
        "history": exact_summary(row["history"] for row in selected),
        "current": exact_summary(row["current"] for row in selected),
        "delta": exact_summary(row["delta"] for row in selected),
    }


def pair_donor_contributions(donors, record_weights, pair, joint):
    """Return original pair-mass contribution by whole donor, and rho values."""
    s0, s1 = pair
    pair_mass = sum(
        (Fraction(joint.get((s0, s1, s2), 0)) for s2 in CLASSES), Fraction()
    )
    contributions = {}
    for animal, records in donors.items():
        mass = Fraction()
        for record in records:
            record_id = _record_id(record, "")
            if _states(record)[:2] == (s0, s1):
                mass += Fraction(record_weights[record_id])
        if mass:
            contributions[str(animal)] = mass
    rho = ({animal: mass / pair_mass for animal, mass in contributions.items()}
           if pair_mass else None)
    max_ids = []
    max_rho = None
    if rho:
        max_rho = max(rho.values())
        max_ids = sorted(animal for animal, value in rho.items() if value == max_rho)
    return {
        "pair_mass": pair_mass,
        "donor_contributions": contributions,
        "rho": rho,
        "max_rho": max_rho,
        "max_animal_ids": max_ids,
    }


def endpoint_domain(unit_ids, records_by_unit, expected_record_ids_by_unit, prior_losses):
    """Describe late-state classes and the conservative zero-prior-loss ceiling."""
    unit_ids = sorted(str(unit_id) for unit_id in unit_ids)
    zero_counts = {str(state): 0 for state in CLASSES}
    if not unit_ids:
        return {
            "status": "unknown_empty_domain", "unit_ids": [], "record_n": 0,
            "class_counts": zero_counts, "coverage_complete": False,
            "constant": None, "zero_prior_loss_ceiling_status": "unknown_empty_domain",
            "zero_prior_loss_ceiling": None,
        }

    states = []
    complete = True
    for unit_id in unit_ids:
        expected = [str(record_id) for record_id in expected_record_ids_by_unit[unit_id]]
        unit_records = records_by_unit.get(unit_id, {})
        if not expected or any(record_id not in unit_records for record_id in expected):
            complete = False
            continue
        late = [unit_records[record_id]["states"]["S2"] for record_id in expected]
        if any(state not in CLASSES for state in late):
            complete = False
        else:
            states.extend(late)
    if not complete or not states:
        return {
            "status": "unknown_incomplete_domain", "unit_ids": unit_ids,
            "record_n": len(states), "class_counts": zero_counts,
            "coverage_complete": False, "constant": None,
            "zero_prior_loss_ceiling_status": "unknown_incomplete_domain",
            "zero_prior_loss_ceiling": None,
        }

    counts = {str(state): sum(value == state for value in states) for state in CLASSES}
    losses = [prior_losses.get(unit_id) for unit_id in unit_ids]
    if any(loss is None for loss in losses):
        ceiling_status = "unknown_prior_loss"
        zero_ceiling = None
    else:
        zero_ceiling = all(Fraction(loss) == 0 for loss in losses)
        ceiling_status = (
            "observed_zero_loss_ceiling" if zero_ceiling
            else "not_zero_prior_loss_ceiling"
        )
    return {
        "status": "observed", "unit_ids": unit_ids, "record_n": len(states),
        "class_counts": counts, "coverage_complete": True,
        "constant": len({state for state in states}) == 1,
        "zero_prior_loss_ceiling_status": ceiling_status,
        "zero_prior_loss_ceiling": zero_ceiling,
    }
