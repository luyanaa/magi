"""Small, independent exact-math helpers for conditional-history audits."""

from fractions import Fraction
from math import lcm

CLASSES = (-1, 0, 1)


def empty_joint():
    return [[[Fraction(0) for _ in CLASSES] for _ in CLASSES] for _ in CLASSES]


def joint_from_weighted_records(records):
    """Build J from (S0, S1, S2, exact weight) records."""
    joint = empty_joint()
    for s0, s1, s2, weight in records:
        if s0 not in CLASSES or s1 not in CLASSES or s2 not in CLASSES:
            raise ValueError("joint records require all three supported states")
        weight = Fraction(weight)
        if weight < 0:
            raise ValueError("joint weights cannot be negative")
        joint[CLASSES.index(s0)][CLASSES.index(s1)][CLASSES.index(s2)] += weight
    if sum(sum(sum(row) for row in plane) for plane in joint) != 1:
        raise ValueError("joint mass must sum exactly to one")
    return joint


def conditional_history(joint, s0, s1):
    """Return p(S2 | S0=s0,S1=s1), or None for an unseen pair."""
    if s0 not in CLASSES or s1 not in CLASSES:
        return None
    a, b = CLASSES.index(s0), CLASSES.index(s1)
    denominator = sum(joint[a][b])
    if denominator == 0:
        return None
    return tuple(mass / denominator for mass in joint[a][b])


def conditional_current(joint, s1):
    """Return p(S2 | S1=s1), summing over S0 from the same J."""
    if s1 not in CLASSES:
        return None
    b = CLASSES.index(s1)
    row = tuple(sum(joint[a][b][c] for a in range(3)) for c in range(3))
    denominator = sum(row)
    if denominator == 0:
        return None
    return tuple(mass / denominator for mass in row)


def future_prior(joint):
    """Return p(S2) from J, or None when J is empty."""
    marginal = tuple(sum(joint[a][b][c] for a in range(3) for b in range(3))
                     for c in range(3))
    denominator = sum(marginal)
    if denominator == 0:
        return None
    return tuple(mass / denominator for mass in marginal)


def pair_mass(joint, s0, s1):
    if s0 not in CLASSES or s1 not in CLASSES:
        return Fraction(0)
    return sum(joint[CLASSES.index(s0)][CLASSES.index(s1)])


def brier(probabilities, target):
    """Three-class Brier sum (not divided by three)."""
    if probabilities is None or target not in CLASSES:
        return None
    target_index = CLASSES.index(target)
    return sum((probability - int(index == target_index)) ** 2
               for index, probability in enumerate(probabilities))


def total_variation(left, right):
    if left is None or right is None:
        return None
    return sum(abs(a - b) for a, b in zip(left, right)) / 2


def complete_repeat_mean(values, expected_n):
    """Average only a fully observed expected-repeat vector; otherwise undefined."""
    if expected_n <= 0 or len(values) != expected_n or any(value is None for value in values):
        return None
    return sum((Fraction(value) for value in values), Fraction(0)) / expected_n


def unit_forecast_scores(repeat_rows, expected_n, joint):
    """Score history/current/prior separately over expected repeats.

    Each repeat row is a mapping with S0, S1, S2. Forecasts condition only on
    past states; S2 is used solely as the scoring target.
    """
    if len(repeat_rows) != expected_n:
        return {name: None for name in ("history", "current", "prior")}
    history, current, prior = [], [], []
    prior_distribution = future_prior(joint)
    for row in repeat_rows:
        s0, s1, target = row.get("S0"), row.get("S1"), row.get("S2")
        history_distribution = conditional_history(joint, s0, s1)
        current_distribution = conditional_current(joint, s1)
        history.append(brier(history_distribution, target))
        current.append(brier(current_distribution, target))
        prior.append(brier(prior_distribution, target))
    return {
        "history": complete_repeat_mean(history, expected_n),
        "current": complete_repeat_mean(current, expected_n),
        "prior": complete_repeat_mean(prior, expected_n),
    }


def lcm_weighted_joint(donor_records):
    """Rebuild exact J using integer LCM tuple counts.

    donor_records is an ordered sequence of (animal_id, sequence[(S0,S1,S2)]).
    Each donor must contribute all of its expected repeats, and each animal is
    equally weighted regardless of its repeat count.
    """
    if not donor_records:
        return None, (), ()
    donor_counts = [len(rows) for _, rows in donor_records]
    if any(count == 0 for count in donor_counts):
        raise ValueError("eligible donors must have expected repeats")
    scale = lcm(*donor_counts)
    denominator = len(donor_records) * scale
    records = []
    expected_weights = []
    for animal, rows in donor_records:
        per_record_count = scale // len(rows)
        per_record_weight = Fraction(1, len(donor_records) * len(rows))
        for states in rows:
            if len(states) != 3:
                raise ValueError("donor records require exactly three states")
            records.append((*states, Fraction(per_record_count, denominator)))
            expected_weights.append((str(animal), tuple(states), per_record_weight))
    return joint_from_weighted_records(records), denominator, tuple(expected_weights)


def summarize(values):
    """Exact equal-unit summary; empty support remains explicitly undefined."""
    values = [Fraction(value) for value in values]
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                "sign_counts": {"negative": 0, "zero": 0, "positive": 0}}
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "n": len(values),
        "mean": sum(values, Fraction(0)) / len(values),
        "median": median,
        "min": ordered[0],
        "max": ordered[-1],
        "sign_counts": {
            "negative": sum(value < 0 for value in values),
            "zero": sum(value == 0 for value in values),
            "positive": sum(value > 0 for value in values),
        },
    }


def observed_zero_loss_ceiling(unit_states, prior_losses):
    """False for empty, incomplete, varying-endpoint, or incomplete-loss domains."""
    if not unit_states or len(unit_states) != len(prior_losses):
        return False
    if any(state not in CLASSES for states in unit_states for state in states):
        return False
    endpoints = [state for states in unit_states for state in states]
    if not endpoints or len(set(endpoints)) != 1:
        return False
    if any(loss is None for loss in prior_losses):
        return False
    return all(Fraction(loss) == 0 for loss in prior_losses)
def _exact_rational(value):
    if not isinstance(value, dict) or "exact" not in value:
        raise ValueError("cached exact value must contain an exact field")
    return Fraction(value["exact"])


def _cached_joint_map(cells):
    result = {}
    for cell in cells:
        key = (cell["S0"], cell["S1"], cell["S2"])
        if key in result:
            raise ValueError(f"duplicate cached joint cell {key}")
        result[key] = _exact_rational(cell["mass"])
    return result


def rebuild_cached_source_fold(triple_rows, source_fold):
    """Independently rebuild one old J, donors, and weights from cached triples.

    No producer helper or current Y/feature files are read. Cohort repeat sets
    and donor eligibility are reconstructed from the fixed cached triple rows.
    """
    target_animal = str(source_fold["animal"])
    target_an = source_fold["anesthesia"]
    neuron = source_fold["neuron"]
    metadata = {}
    record_order = []
    rows_by_key = {}
    for row in triple_rows:
        record_id = str(row["record_id"])
        row_metadata = (str(row["animal"]), row["anesthesia"])
        if record_id in metadata and metadata[record_id] != row_metadata:
            raise ValueError(f"cached record metadata changes across rows: {record_id}")
        if record_id not in metadata:
            metadata[record_id] = row_metadata
            record_order.append(record_id)
        key = (record_id, row["neuron"])
        if key in rows_by_key:
            raise ValueError(f"duplicate cached triple row: {key}")
        rows_by_key[key] = row

    records_by_unit = {}
    animals_by_an = {}
    all_record_ids_by_animal = {}
    for record_id in record_order:
        animal, anesthesia = metadata[record_id]
        records_by_unit.setdefault((animal, anesthesia), []).append(record_id)
        animals_by_an.setdefault(anesthesia, [])
        if animal not in animals_by_an[anesthesia]:
            animals_by_an[anesthesia].append(animal)
        all_record_ids_by_animal.setdefault(animal, []).append(record_id)

    if neuron not in CLASSES and neuron not in ("ASEL", "ASER", "BAGL", "BAGR"):
        raise ValueError(f"unexpected literal neuron {neuron!r}")
    expected = records_by_unit.get((target_animal, target_an), [])
    if expected != list(source_fold["expected_record_ids"]):
        raise ValueError(f"{source_fold['fold_id']}: target expected repeats disagree")
    heldout = all_record_ids_by_animal.get(target_animal, [])
    if heldout != list(source_fold["heldout_record_ids_across_AN"]):
        raise ValueError(f"{source_fold['fold_id']}: held-out records omit a target-animal record")

    candidates = [animal for animal in animals_by_an.get(target_an, [])
                  if animal != target_animal]
    eligible = []
    excluded = []
    donors = []
    for animal in candidates:
        donor_record_ids = records_by_unit[(animal, target_an)]
        donor_rows = [rows_by_key[(record_id, neuron)] for record_id in donor_record_ids]
        failures = []
        for record_id, row in zip(donor_record_ids, donor_rows):
            states = row["states"]
            if row["status"] != "supported" or any(states[name] not in CLASSES
                                                   for name in ("S0", "S1", "S2")):
                failures.append({"record_id": record_id, "reasons": list(row["reasons"])})
        if failures:
            excluded.append({"animal": animal, "failures": failures})
            continue
        eligible.append(animal)
        donor_states = [tuple(row["states"][name] for name in ("S0", "S1", "S2"))
                        for row in donor_rows]
        donors.append((animal, donor_record_ids, donor_states))

    if donors:
        weighted_donors = [(animal, states) for animal, _record_ids, states in donors]
        joint, denominator, _ = lcm_weighted_joint(weighted_donors)
    else:
        joint, denominator = None, None
    contributions = []
    donor_count = len(donors)
    for animal, record_ids, donor_states in donors:
        record_weight = Fraction(1, donor_count * len(record_ids))
        for record_id, states in zip(record_ids, donor_states):
            # Each exact contribution is recorded separately; conditionalization
            # must retain these source-level weights instead of re-equalizing pairs.
            contributions.append({
                "animal": animal,
                "record_id": record_id,
                "states": list(states),
                "weight": record_weight,
            })
    return {
        "candidate_source_animals": candidates,
        "eligible_source_animals": eligible,
        "excluded_source_animals": excluded,
        "heldout_record_ids_across_AN": heldout,
        "contributions": contributions,
        "joint": joint,
        "lcm_denominator": denominator,
    }


def audit_cached_source_fold(triple_rows, source_fold):
    rebuilt = rebuild_cached_source_fold(triple_rows, source_fold)
    if source_fold["status"] != "computed" or source_fold["requested"] is not True:
        raise ValueError(f"{source_fold['fold_id']}: expected a computed requested cached fold")
    for key in ("candidate_source_animals", "eligible_source_animals",
                "excluded_source_animals", "heldout_record_ids_across_AN"):
        if rebuilt[key] != source_fold[key]:
            raise ValueError(f"{source_fold['fold_id']}: cached {key} differs from independent rebuild")

    expected_contributions = [
        (item["animal"], item["record_id"], tuple(item["states"]),
         _exact_rational(item["weight"]))
        for item in source_fold["source_contributions"]
    ]
    rebuilt_contributions = [
        (item["animal"], item["record_id"], tuple(item["states"]), item["weight"])
        for item in rebuilt["contributions"]
    ]
    if expected_contributions != rebuilt_contributions:
        raise ValueError(f"{source_fold['fold_id']}: cached donor record weights/states differ")

    if rebuilt["joint"] is None:
        if source_fold["source_joint_cells"]:
            raise ValueError(f"{source_fold['fold_id']}: joint exists despite empty donor pool")
    else:
        expected_cells = {
            (s0, s1, s2): rebuilt["joint"][i][j][k]
            for i, s0 in enumerate(CLASSES)
            for j, s1 in enumerate(CLASSES)
            for k, s2 in enumerate(CLASSES)
        }
        cached_cells = _cached_joint_map(source_fold["source_joint_cells"])
        if cached_cells != expected_cells:
            raise ValueError(f"{source_fold['fold_id']}: cached J differs from integer-LCM rebuild")
    return rebuilt


def audit_all_cached_source_folds(triple_rows, source_folds):
    if len(source_folds) != 76:
        raise ValueError("cached full source must contain all 76 target folds")
    audited = [audit_cached_source_fold(triple_rows, fold) for fold in source_folds]
    return {"audited_fold_n": len(audited), "rebuilds": audited}
def _joint_tensor_from_cells(cells):
    cell_map = _cached_joint_map(cells)
    expected_keys = {(a, b, c) for a in CLASSES for b in CLASSES for c in CLASSES}
    if set(cell_map) != expected_keys:
        raise ValueError("cached source J must enumerate all 27 class tuples")
    return [[[cell_map[(a, b, c)] for c in CLASSES] for b in CLASSES] for a in CLASSES]


def _probability_map(probabilities):
    if probabilities is None:
        return None
    return {str(state): value for state, value in zip(CLASSES, probabilities)}

def _exact_probability_map(probabilities):
    if probabilities is None:
        return None
    if not isinstance(probabilities, dict) or set(probabilities) != {"-1", "0", "1"}:
        raise ValueError("cached probability map must preserve all three classes")
    return {state: _exact_rational(probabilities[str(state)]) for state in CLASSES}


def pair_diagnostics_from_cached_fold(source_fold):
    """Rebuild every pair diagnostic from cached J and contribution metadata."""
    cells = source_fold.get("source_joint_cells", [])
    contributions = source_fold.get("source_contributions", [])
    joint = _joint_tensor_from_cells(cells) if cells else None
    if joint is None and contributions:
        raise ValueError("empty cached source J has nonempty contributions")
    rows = []
    for s0 in CLASSES:
        for s1 in CLASSES:
            matching = []
            mass = Fraction(0)
            animals = []
            record_ids = []
            for contribution in contributions:
                states = contribution["states"]
                if len(states) != 3 or any(state not in CLASSES for state in states):
                    raise ValueError("cached source contribution has invalid triple states")
                if states[0] == s0 and states[1] == s1:
                    weight = _exact_rational(contribution["weight"])
                    mass += weight
                    record_ids.append(str(contribution["record_id"]))
                    animal = str(contribution["animal"])
                    if animal not in animals:
                        animals.append(animal)
                    matching.append({
                        "record_id": str(contribution["record_id"]),
                        "animal": animal,
                        "contribution_mass": weight,
                    })
            expected_mass = pair_mass(joint, s0, s1) if joint is not None else Fraction(0)
            if mass != expected_mass:
                raise ValueError(f"cached pair contribution mass differs from J for {(s0, s1)}")
            if joint is None:
                history = current = None
                history_status = current_status = tv_status = "undefined_source_prior"
                tv = None
            else:
                history = conditional_history(joint, s0, s1)
                current = conditional_current(joint, s1)
                history_status = "defined" if history is not None else "undefined_source_pair"
                current_status = "defined" if current is not None else "undefined_source_current"
                if expected_mass > 0 and current is None:
                    raise ValueError(f"positive pair mass has undefined current row for {(s0, s1)}")
                tv = total_variation(history, current)
                tv_status = "defined" if tv is not None else (
                    "undefined_source_pair" if history is None else "undefined_source_current")
            rows.append({
                "S0": s0,
                "S1": s1,
                "pair_mass": expected_mass,
                "history_status": history_status,
                "probabilities": _probability_map(history),
                "current_status": current_status,
                "current_probabilities": _probability_map(current),
                "source_matching_record_count": len(matching),
                "source_matching_animal_count": len(animals),
                "source_matching_record_ids": record_ids,
                "source_matching_animal_ids": animals,
                "source_matching_records": matching,
                "source_matching_record_mass": mass,
                "tv_status": tv_status,
                "tv": tv,
            })
    return rows


def _assert_exact_value(actual, expected, where):
    if expected is None:
        if actual is not None:
            raise ValueError(f"{where}: expected null exact value")
        return
    exact = _exact_rational(actual)
    if exact != expected:
        raise ValueError(f"{where}: exact value differs")
    numeric = actual["value"]
    expected_numeric = float(expected)
    if abs(numeric - expected_numeric) > 1e-12 * max(1.0, abs(numeric), abs(expected_numeric)):
        raise ValueError(f"{where}: float cross-check differs from exact value")


def _assert_probability_map(actual, expected, where):
    if expected is None:
        if actual is not None:
            raise ValueError(f"{where}: undefined probabilities must remain null")
        return
    if not isinstance(actual, dict) or set(actual) != {"-1", "0", "1"}:
        raise ValueError(f"{where}: probability map must preserve all three classes")
    for state in CLASSES:
        _assert_exact_value(actual[str(state)], expected[str(state)], f"{where}/{state}")


def audit_pair_coverage(cached_fold, conditional_fold):
    """Compare all nine reported pairs to independent conditionals from cached J."""
    expected_rows = pair_diagnostics_from_cached_fold(cached_fold)
    actual_rows = conditional_fold["pair_coverage"]
    if len(actual_rows) != 9:
        raise ValueError(f"{conditional_fold['fold_id']}: expected all 9 S0×S1 pair rows")
    actual_by_pair = {}
    for row in actual_rows:
        key = (row["S0"], row["S1"])
        if key in actual_by_pair:
            raise ValueError(f"{conditional_fold['fold_id']}: duplicate pair coverage row {key}")
        actual_by_pair[key] = row
    for expected in expected_rows:
        key = (expected["S0"], expected["S1"])
        if key not in actual_by_pair:
            raise ValueError(f"{conditional_fold['fold_id']}: missing pair coverage row {key}")
        actual = actual_by_pair[key]
        for field in ("history_status", "current_status", "tv_status",
                      "source_matching_record_count", "source_matching_animal_count",
                      "source_matching_record_ids", "source_matching_animal_ids"):
            if actual[field] != expected[field]:
                raise ValueError(f"{conditional_fold['fold_id']}/{key}: {field} differs")
        _assert_exact_value(actual["pair_mass"], expected["pair_mass"],
                            f"{conditional_fold['fold_id']}/{key}/pair_mass")
        _assert_exact_value(actual["source_matching_record_mass"], expected["source_matching_record_mass"],
                            f"{conditional_fold['fold_id']}/{key}/source_matching_record_mass")
        _assert_probability_map(actual["probabilities"], expected["probabilities"],
                                f"{conditional_fold['fold_id']}/{key}/history")
        _assert_probability_map(actual["current_probabilities"], expected["current_probabilities"],
                                f"{conditional_fold['fold_id']}/{key}/current")
        _assert_exact_value(actual["tv"], expected["tv"], f"{conditional_fold['fold_id']}/{key}/tv")
        actual_records = actual["source_matching_records"]
        if len(actual_records) != len(expected["source_matching_records"]):
            raise ValueError(f"{conditional_fold['fold_id']}/{key}: matching record list length differs")
        for actual_record, expected_record in zip(actual_records, expected["source_matching_records"]):
            if (actual_record["record_id"], actual_record["animal"]) != (
                    expected_record["record_id"], expected_record["animal"]):
                raise ValueError(f"{conditional_fold['fold_id']}/{key}: matching record identity differs")
            _assert_exact_value(actual_record["contribution_mass"],
                                expected_record["contribution_mass"],
                                f"{conditional_fold['fold_id']}/{key}/{actual_record['record_id']}/mass")
    return {"checked_pair_count": 9}
def audit_new_source_fold(cached_fold, conditional_fold, requested):
    """Verify the producer reused the pinned fold without altering its donors."""
    expected_unit_id = cached_fold["fold_id"]
    metadata_fields = (
        "heldout_record_ids_across_AN",
        "candidate_source_animals",
        "eligible_source_animals",
        "excluded_source_animals",
    )
    if conditional_fold["fold_id"] != expected_unit_id:
        raise ValueError(f"{expected_unit_id}: producer fold ID changed")
    if conditional_fold["source_fold_id"] != expected_unit_id:
        raise ValueError(f"{expected_unit_id}: cached source-fold reference changed")
    for key in ("animal", "anesthesia", "neuron"):
        if conditional_fold[key] != cached_fold[key]:
            raise ValueError(f"{expected_unit_id}: producer {key} metadata changed")
    if conditional_fold["source_result_status"] != cached_fold["status"]:
        raise ValueError(f"{expected_unit_id}: cached source status changed")
    for key in metadata_fields:
        if conditional_fold[key] != cached_fold[key]:
            raise ValueError(f"{expected_unit_id}: producer {key} metadata changed")
    if conditional_fold["source_record_count"] != cached_fold["n_source_records"]:
        raise ValueError(f"{expected_unit_id}: source record count changed")
    if conditional_fold["source_animal_count"] != cached_fold["n_eligible_source_animals"]:
        raise ValueError(f"{expected_unit_id}: source animal count changed")
    if conditional_fold["requested"] is not requested:
        raise ValueError(f"{expected_unit_id}: requested status changed")

    if not requested:
        if conditional_fold["status"] != "not_requested_smoke":
            raise ValueError(f"{expected_unit_id}: unrequested fold was computed")
        if conditional_fold["pair_coverage"]:
            raise ValueError(f"{expected_unit_id}: unrequested fold has computed pair values")
        _assert_exact_value(conditional_fold["source_joint_mass"], None,
                            f"{expected_unit_id}/unrequested source mass")
        return {"requested": False, "pair_count": 0}

    old_status = cached_fold["status"]
    if old_status == "computed":
        expected_status = "computed"
        expected_mass = Fraction(1)
    elif old_status == "no_source_donors":
        expected_status = "no_source"
        expected_mass = Fraction(0)
    else:
        raise ValueError(f"{expected_unit_id}: unsupported cached source status {old_status!r}")
    if conditional_fold["status"] != expected_status:
        raise ValueError(f"{expected_unit_id}: producer source status changed")
    _assert_exact_value(conditional_fold["source_joint_mass"], expected_mass,
                        f"{expected_unit_id}/source mass")
    pair_audit = audit_pair_coverage(cached_fold, conditional_fold)
    return {"requested": True, "pair_count": pair_audit["checked_pair_count"]}
def audit_record_row(cached_triple, cached_fold, cached_record, conditional_record, requested):
    """Verify one target record's past-only forecasts and optional old parity."""
    key_fields = ("triple_id", "record_id", "animal", "anesthesia", "neuron")
    for key in key_fields:
        if conditional_record[key] != cached_triple[key]:
            raise ValueError(f"{cached_triple['triple_id']}: record {key} changed")
    if conditional_record["requested"] is not requested:
        raise ValueError(f"{cached_triple['triple_id']}: requested flag changed")
    if conditional_record["target_status"] != cached_triple["status"]:
        raise ValueError(f"{cached_triple['triple_id']}: target support status changed")
    if conditional_record["reasons"] != cached_triple["reasons"]:
        raise ValueError(f"{cached_triple['triple_id']}: target support reasons changed")
    states = cached_triple["states"]
    if conditional_record["states"] != states:
        raise ValueError(f"{cached_triple['triple_id']}: target states changed")

    if not requested:
        if conditional_record["query"] is not None:
            raise ValueError(f"{cached_triple['triple_id']}: unrequested query contains computed values")
        for forecast in conditional_record["forecasts"].values():
            if (forecast["status"] != "not_requested_smoke"
                    or forecast["score_status"] != "not_requested_smoke"
                    or forecast["probabilities"] is not None
                    or forecast["target_s2"] is not None or forecast["brier"] is not None):
                raise ValueError(f"{cached_triple['triple_id']}: unrequested forecast is not empty")
        return {"current_probability_n": 0, "current_record_brier_n": 0,
                "future_prior_probability_n": 0, "future_prior_record_brier_n": 0}

    cells = cached_fold["source_joint_cells"]
    joint = _joint_tensor_from_cells(cells) if cells else empty_joint()
    source_empty = not cells
    s0, s1, target = states["S0"], states["S1"], states["S2"]
    history = conditional_history(joint, s0, s1) if s0 in CLASSES and s1 in CLASSES else None
    current = conditional_current(joint, s1) if s1 in CLASSES else None
    prior = future_prior(joint)

    if s0 not in CLASSES or s1 not in CLASSES:
        history_status = "unsupported_target_query"
    elif source_empty:
        history_status = "undefined_source_prior"
    else:
        history_status = "defined" if history is not None else "undefined_source_pair"
    if s1 not in CLASSES:
        current_status = "unsupported_target_query"
    elif source_empty:
        current_status = "undefined_source_prior"
    else:
        current_status = "defined" if current is not None else "undefined_source_current"
    if s0 not in CLASSES or s1 not in CLASSES:
        query_tv_status, query_tv = "unsupported_target_query", None
        expected_pair_mass = None
    elif source_empty:
        query_tv_status, query_tv = "undefined_source_prior", None
        expected_pair_mass = Fraction(0)
    else:
        expected_pair_mass = pair_mass(joint, s0, s1)
        if history is not None and current is not None:
            query_tv_status, query_tv = "defined", total_variation(history, current)
        elif history is None:
            query_tv_status, query_tv = "undefined_source_pair", None
        else:
            query_tv_status, query_tv = "undefined_source_current", None

    query = conditional_record["query"]
    if query is None or (query["S0"], query["S1"]) != (s0, s1):
        raise ValueError(f"{cached_triple['triple_id']}: target past query changed")
    if (query["history_status"] != history_status
            or query["current_status"] != current_status
            or query["tv_status"] != query_tv_status):
        raise ValueError(f"{cached_triple['triple_id']}: target query status differs")
    _assert_exact_value(query["pair_mass"], expected_pair_mass,
                        f"{cached_triple['triple_id']}/query/pair_mass")
    _assert_probability_map(query["history_probabilities"], _probability_map(history),
                            f"{cached_triple['triple_id']}/query/history")
    _assert_probability_map(query["current_probabilities"], _probability_map(current),
                            f"{cached_triple['triple_id']}/query/current")
    _assert_exact_value(query["tv"], query_tv, f"{cached_triple['triple_id']}/query/tv")

    expected_forecasts = (
        ("history", history_status, history, target),
        ("current", current_status, current, target),
        ("future_prior", "undefined_source_prior" if prior is None else "defined", prior, target),
    )
    for name, status, probabilities, target_state in expected_forecasts:
        forecast = conditional_record["forecasts"][name]
        if forecast["status"] != status:
            raise ValueError(f"{cached_triple['triple_id']}/{name}: forecast status differs")
        _assert_probability_map(forecast["probabilities"], _probability_map(probabilities),
                                f"{cached_triple['triple_id']}/{name}/probabilities")
        if status == "unsupported_target_query":
            score_status, recorded_target, score = "unsupported_target_query", None, None
        elif status != "defined":
            score_status, recorded_target, score = "forecast_undefined", target_state, None
        elif target_state not in CLASSES:
            score_status, recorded_target, score = "target_s2_unsupported", None, None
        else:
            score_status, recorded_target = "scored", target_state
            score = brier(probabilities, target_state)
        if forecast["score_status"] != score_status or forecast["target_s2"] != recorded_target:
            raise ValueError(f"{cached_triple['triple_id']}/{name}: score support/target differs")
        _assert_exact_value(forecast["brier"], score,
                            f"{cached_triple['triple_id']}/{name}/brier")

    parity_counts = {
        "current_probability_n": 0, "current_record_brier_n": 0,
        "future_prior_probability_n": 0, "future_prior_record_brier_n": 0,
    }
    if cached_triple["status"] == "supported":
        for model, old_name in (("current", "late_direct"), ("future_prior", "future_prior")):
            new_forecast = conditional_record["forecasts"][model]
            old_forecast = cached_record["forecasts"][old_name]
            new_defined = new_forecast["status"] == "defined"
            old_defined = old_forecast["status"] == "defined"
            if new_defined != old_defined:
                raise ValueError(f"{cached_triple['triple_id']}/{model}: old forecast support differs")
            old_probability_values = _exact_probability_map(old_forecast["probabilities"])
            old_probability_map = None if old_probability_values is None else {
                str(state): value for state, value in old_probability_values.items()
            }
            _assert_probability_map(
                new_forecast["probabilities"], old_probability_map,
                f"{cached_triple['triple_id']}/{model}/old_probability_parity",
            )
            probability_key = f"{model}_probability_n"
            parity_counts[probability_key] += 1
            if new_defined:
                if target not in CLASSES or old_forecast["brier"] is None:
                    raise ValueError(f"{cached_triple['triple_id']}/{model}: old score lacks target")
                old_score = _exact_rational(old_forecast["brier"])
                new_score = _exact_rational(new_forecast["brier"])
                old_probabilities = _exact_probability_map(old_forecast["probabilities"])
                if old_score != new_score or old_score != brier(
                        tuple(old_probabilities[state] for state in CLASSES), target):
                    raise ValueError(f"{cached_triple['triple_id']}/{model}: old record Brier parity differs")
                parity_counts[f"{model}_record_brier_n"] += 1
            elif old_forecast["brier"] is not None:
                raise ValueError(f"{cached_triple['triple_id']}/{model}: undefined old score is non-null")
    return parity_counts


def _expected_score_status(records, model):
    forecasts = [record["forecasts"][model] for record in records]
    if forecasts and all(row["score_status"] == "scored" for row in forecasts):
        return "defined"
    if not forecasts or any(row["score_status"] == "not_requested_smoke" for row in forecasts):
        return "not_requested_smoke"
    if any(row["score_status"] in ("target_s2_unsupported", "unsupported_target_query")
           for row in forecasts):
        return "missing_expected_repeat"
    statuses = {row["status"] for row in forecasts}
    return next((candidate for candidate in (
        "undefined_source_pair", "undefined_source_current", "undefined_source_prior"
    ) if candidate in statuses), "missing_expected_repeat")


def _expected_anchor(left, right):
    if left["status"] == "defined" and right["status"] == "defined":
        return {
            "status": "paired", "left": left["score"],
            "right": right["score"], "delta": left["score"] - right["score"],
        }
    statuses = (left["status"], right["status"])
    if "missing_expected_repeat" in statuses:
        status = "missing_expected_repeat"
    else:
        status = next((candidate for candidate in (
            "undefined_source_pair", "undefined_source_current", "undefined_source_prior"
        ) if candidate in statuses), "missing_expected_repeat")
    return {"status": status, "left": None, "right": None, "delta": None}


def audit_unit_row(cached_fold, cached_triple_map, conditional_record_map,
                   cached_unit, conditional_unit, requested):
    """Rebuild one unit's complete-repeat scores, paired losses, and old parity."""
    unit_id = cached_fold["fold_id"]
    for key in ("unit_id", "animal", "anesthesia", "neuron"):
        expected = unit_id if key == "unit_id" else cached_fold[key]
        if conditional_unit[key] != expected:
            raise ValueError(f"{unit_id}: unit {key} changed")
        if key != "unit_id" and cached_unit[key] != expected:
            raise ValueError(f"{unit_id}: cached unit {key} changed")
    expected_ids = list(cached_fold["expected_record_ids"])
    if (conditional_unit["expected_record_ids"] != expected_ids
            or cached_unit["expected_record_ids"] != expected_ids
            or conditional_unit["n_expected_repeats"] != len(expected_ids)):
        raise ValueError(f"{unit_id}: expected-repeat IDs/count changed")
    if conditional_unit["requested"] is not requested:
        raise ValueError(f"{unit_id}: requested flag changed")

    triples = [cached_triple_map[(record_id, cached_fold["neuron"])]
               for record_id in expected_ids]
    records = [conditional_record_map[(record_id, cached_fold["neuron"])]
               for record_id in expected_ids]
    if any(record["requested"] is not requested for record in records):
        raise ValueError(f"{unit_id}: record and unit request masks differ")

    cells = cached_fold["source_joint_cells"]
    joint = _joint_tensor_from_cells(cells) if cells else empty_joint()
    expected_status = "supported" if all(
        triple["status"] == "supported" for triple in triples
    ) else "unsupported_expected_repeat"
    if not requested:
        scores = {
            name: {"status": "not_requested_smoke", "score": None}
            for name in ("current", "history", "future_prior")
        }
    else:
        score_means = unit_forecast_scores(
            [triple["states"] for triple in triples], len(expected_ids), joint
        )
        scores = {}
        for name in ("current", "history", "future_prior"):
            status = _expected_score_status(records, name)
            score = score_means["prior" if name == "future_prior" else name]
            if (status == "defined") != (score is not None):
                raise ValueError(f"{unit_id}/{name}: complete-repeat support differs")
            actual = conditional_unit[name]
            if actual["status"] != status:
                raise ValueError(f"{unit_id}/{name}: score-set status differs")
            _assert_exact_value(actual["score_mean"], score, f"{unit_id}/{name}/score_mean")
            scores[name] = {"status": status, "score": score}

    if not requested:
        primary = {
            "status": "not_requested_smoke", "history": None, "current": None,
            "delta": None, "tv": None, "missing_pair": 0, "missing_s2": 0,
            "undefined_pair": 0, "undefined_current": 0,
        }
        anchors = {
            "current_vs_prior": {"status": "not_requested_smoke", "left": None, "right": None, "delta": None},
            "history_vs_prior": {"status": "not_requested_smoke", "left": None, "right": None, "delta": None},
        }
    else:
        current_complete = scores["current"]["status"] == "defined"
        history_complete = scores["history"]["status"] == "defined"
        if current_complete and history_complete:
            tv_values = []
            for triple in triples:
                states = triple["states"]
                history = conditional_history(joint, states["S0"], states["S1"])
                current = conditional_current(joint, states["S1"])
                tv = total_variation(history, current)
                if tv is None:
                    raise ValueError(f"{unit_id}: paired complete unit has undefined query TV")
                tv_values.append(tv)
            tv_mean = complete_repeat_mean(tv_values, len(expected_ids))
            primary = {
                "status": "paired", "history": scores["history"]["score"],
                "current": scores["current"]["score"],
                "delta": scores["history"]["score"] - scores["current"]["score"],
                "tv": tv_mean,
            }
        else:
            status = next((candidate for candidate in (
                "missing_expected_repeat", "undefined_source_pair",
                "undefined_source_current", "undefined_source_prior"
            ) if candidate in (scores["history"]["status"], scores["current"]["status"])),
                "missing_expected_repeat")
            primary = {
                "status": status, "history": None, "current": None,
                "delta": None, "tv": None,
            }
        primary.update({
            "missing_pair": sum(
                triple["states"]["S0"] is None or triple["states"]["S1"] is None
                for triple in triples
            ),
            "missing_s2": sum(triple["states"]["S2"] is None for triple in triples),
            "undefined_pair": sum(
                record["forecasts"]["history"]["status"] == "undefined_source_pair"
                for record in records
            ),
            "undefined_current": sum(
                record["forecasts"]["current"]["status"] == "undefined_source_current"
                for record in records
            ),
        })
        anchors = {
            "current_vs_prior": _expected_anchor(scores["current"], scores["future_prior"]),
            "history_vs_prior": _expected_anchor(scores["history"], scores["future_prior"]),
        }

    if conditional_unit["status"] != ("not_requested_smoke" if not requested else expected_status):
        raise ValueError(f"{unit_id}: unit target-support status differs")
    for name, expected in scores.items():
        actual = conditional_unit[name]
        if actual["status"] != expected["status"]:
            raise ValueError(f"{unit_id}/{name}: score-set status differs")
        _assert_exact_value(actual["score_mean"], expected["score"],
                            f"{unit_id}/{name}/score_mean")
    actual_primary = conditional_unit["primary"]
    if actual_primary["status"] != primary["status"]:
        raise ValueError(f"{unit_id}: primary mask status differs")
    for output_key, expected_key in (
        ("history_brier_mean", "history"), ("current_brier_mean", "current"),
        ("delta_brier_mean", "delta"), ("tv_mean", "tv"),
        ("missing_target_pair_repeat_count", "missing_pair"),
        ("missing_target_s2_repeat_count", "missing_s2"),
        ("undefined_source_pair_repeat_count", "undefined_pair"),
        ("undefined_source_current_repeat_count", "undefined_current"),
    ):
        expected = primary[expected_key]
        if output_key.endswith("_count"):
            if actual_primary[output_key] != expected:
                raise ValueError(f"{unit_id}/primary/{output_key} differs")
        else:
            _assert_exact_value(actual_primary[output_key], expected,
                                f"{unit_id}/primary/{output_key}")
    for name, expected in anchors.items():
        actual = conditional_unit[name]
        if actual["status"] != expected["status"]:
            raise ValueError(f"{unit_id}/{name}: anchor mask status differs")
        for output_key, expected_key in (
            ("left_brier_mean", "left"), ("right_brier_mean", "right"),
            ("delta_brier_mean", "delta"),
        ):
            _assert_exact_value(actual[output_key], expected[expected_key],
                                f"{unit_id}/{name}/{output_key}")

    parity = {"current_unit_loss_n": 0, "future_prior_unit_loss_n": 0}
    if requested and expected_status == "supported":
        old_scores = cached_unit["forecast_scores"]
        for model, old_name in (("current", "late_direct"), ("future_prior", "future_prior")):
            expected_score = scores[model]
            old = old_scores[old_name]
            old_defined = old["status"] == "defined"
            new_defined = expected_score["status"] == "defined"
            if old_defined is not new_defined:
                raise ValueError(f"{unit_id}/{model}: old unit-score support differs")
            if new_defined:
                old_score = _exact_rational(old["score_mean"])
                if expected_score["score"] != old_score:
                    raise ValueError(f"{unit_id}/{model}: old unit-loss parity differs")
                parity[f"{model}_unit_loss_n"] += 1

    return {
        "unit_id": unit_id, "animal": cached_fold["animal"],
        "anesthesia": cached_fold["anesthesia"], "neuron": cached_fold["neuron"],
        "expected_record_ids": expected_ids, "requested": requested,
        "status": "not_requested_smoke" if not requested else expected_status,
        "scores": scores, "primary": primary, **anchors,
    }, parity


def _assert_metric_summary(actual, values, where):
    expected = summarize(values)
    if actual["n"] != expected["n"]:
        raise ValueError(f"{where}: summary n differs")
    for key in ("mean", "median", "min", "max"):
        _assert_exact_value(actual[key], expected[key], f"{where}/{key}")


def _assert_sign_counts(actual, values, where):
    expected = {
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
        "positive": sum(value > 0 for value in values),
    }
    if actual != expected:
        raise ValueError(f"{where}: sign counts differ")


def _audit_endpoint_domain(actual, domain_status, domain_units, all_units,
                           cached_triple_map):
    domain_ids = [unit["unit_id"] for unit in domain_units]
    domain_id_set = set(domain_ids)
    record_ids = [
        record_id for unit in domain_units for record_id in unit["expected_record_ids"]
    ]
    triples = [
        cached_triple_map[(record_id, unit["neuron"])]
        for unit in domain_units for record_id in unit["expected_record_ids"]
    ]
    known = [triple["states"]["S2"] for triple in triples
             if triple["states"]["S2"] is not None]
    counts = {str(state): sum(value == state for value in known) for state in CLASSES}
    complete = bool(triples) and len(known) == len(triples)
    constant = len(set(known)) == 1 if known else None
    prior_defined = [
        unit["unit_id"] for unit in domain_units
        if unit["scores"]["future_prior"]["status"] == "defined"
    ]
    prior_undefined = [
        unit["unit_id"] for unit in domain_units
        if unit["scores"]["future_prior"]["status"] != "defined"
    ]
    prior_zero = bool(domain_ids) and not prior_undefined and all(
        unit["scores"]["future_prior"]["score"] == 0 for unit in domain_units
    )
    if not domain_ids:
        classification = "unknown_empty_domain"
        prior_zero = False
    elif not complete:
        classification = "unknown_incomplete_target"
        prior_zero = False
    elif prior_undefined:
        classification = "unknown_prior_loss_undefined"
        prior_zero = False
    elif prior_zero:
        classification = "observed_zero_prior_loss_ceiling"
    else:
        classification = "not_zero_prior_loss"
    expected = {
        "domain_status": domain_status,
        "domain_unit_ids": domain_ids,
        "domain_record_ids": record_ids,
        "unknown_or_missing_unit_ids": [
            unit["unit_id"] for unit in all_units
            if unit["requested"] and unit["unit_id"] not in domain_id_set
        ],
        "not_requested_unit_ids": [
            unit["unit_id"] for unit in all_units if not unit["requested"]
        ],
        "s2_class_counts": {str(state): counts[str(state)] for state in CLASSES},
        "s2_record_n": len(known),
        "s2_coverage_complete": complete,
        "s2_constant": constant,
        "future_prior_defined_unit_ids": prior_defined,
        "future_prior_undefined_unit_ids": prior_undefined,
        "observed_zero_prior_loss_ceiling": prior_zero,
        "classification_status": classification,
    }
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(f"{domain_status}/{key}: endpoint-domain value differs")


def audit_stratum_summary(actual, all_units, cached_triple_map,
                          conditional_record_map):
    """Recompute support masks, paired descriptors, and endpoint domains."""
    anesthesia, neuron = actual["anesthesia"], actual["neuron"]
    units = [unit for unit in all_units
             if unit["anesthesia"] == anesthesia and unit["neuron"] == neuron]
    expected_n = 11 if anesthesia == 0 else 8
    if actual["expected_unit_n"] != expected_n or len(units) != expected_n:
        raise ValueError(f"AN{anesthesia}/{neuron}: fixed unit denominator differs")
    requested = [unit for unit in units if unit["requested"]]
    current = [unit for unit in requested if unit["scores"]["current"]["status"] == "defined"]
    history = [unit for unit in requested if unit["scores"]["history"]["status"] == "defined"]
    prior = [unit for unit in requested if unit["scores"]["future_prior"]["status"] == "defined"]
    paired = [unit for unit in requested if unit["primary"]["status"] == "paired"]
    current_prior = [
        unit for unit in requested if unit["current_vs_prior"]["status"] == "paired"
    ]
    history_prior = [
        unit for unit in requested if unit["history_vs_prior"]["status"] == "paired"
    ]
    missing_expected = 0
    undefined_pairs = 0
    for unit in requested:
        for record_id in unit["expected_record_ids"]:
            triple = cached_triple_map[(record_id, neuron)]
            states = triple["states"]
            missing_expected += int(
                states["S0"] is None or states["S1"] is None or states["S2"] is None
            )
            record = conditional_record_map[(record_id, neuron)]
            undefined_pairs += int(
                record["forecasts"]["history"]["status"] == "undefined_source_pair"
            )

    excluded = []
    for unit in current:
        if unit["primary"]["status"] == "paired":
            continue
        triples = [
            cached_triple_map[(record_id, neuron)]
            for record_id in unit["expected_record_ids"]
        ]
        if unit["primary"]["status"] == "undefined_source_pair":
            reason = "undefined_source_pair"
        elif unit["primary"]["status"] == "undefined_source_prior":
            reason = "undefined_source_prior"
        elif any(
            triple["states"]["S0"] is None or triple["states"]["S1"] is None
            for triple in triples
        ):
            reason = "unsupported_target_pair"
        else:
            reason = "unsupported_target_s2"
        excluded.append((unit["unit_id"], unit["scores"]["current"]["score"], reason))

    deltas = [unit["primary"]["delta"] for unit in paired]
    history_scores = [unit["scores"]["history"]["score"] for unit in paired]
    current_scores = [unit["scores"]["current"]["score"] for unit in paired]
    tv_values = [unit["primary"]["tv"] for unit in paired]
    current_only = [unit["scores"]["current"]["score"] for unit in current]
    history_only = [unit["scores"]["history"]["score"] for unit in history]
    prior_only = [unit["scores"]["future_prior"]["score"] for unit in prior]
    current_prior_delta = [unit["current_vs_prior"]["delta"] for unit in current_prior]
    history_prior_delta = [unit["history_vs_prior"]["delta"] for unit in history_prior]

    for key, value in (
        ("requested_unit_n", len(requested)),
        ("baseline_defined_n", len(current)),
        ("history_defined_n", len(history)),
        ("future_prior_defined_n", len(prior)),
        ("primary_paired_n", len(paired)),
        ("missing_expected_repeat_n", missing_expected),
        ("undefined_source_pair_repeat_n", undefined_pairs),
    ):
        if actual[key] != value:
            raise ValueError(f"AN{anesthesia}/{neuron}/{key}: count differs")
    actual_excluded = actual["baseline_defined_excluded_from_pair"]
    if len(actual_excluded) != len(excluded):
        raise ValueError(f"AN{anesthesia}/{neuron}: baseline-exclusion count differs")
    for item, (unit_id, loss, reason) in zip(actual_excluded, excluded):
        if item["unit_id"] != unit_id or item["exclusion_reason"] != reason:
            raise ValueError(f"AN{anesthesia}/{neuron}: baseline-exclusion identity differs")
        _assert_exact_value(item["baseline_loss"], loss,
                            f"AN{anesthesia}/{neuron}/{unit_id}/baseline_loss")

    for key, selected, values in (
        ("current_alone", current, current_only),
        ("history_alone", history, history_only),
        ("future_prior_alone", prior, prior_only),
    ):
        section = actual[key]
        ids = [unit["unit_id"] for unit in selected]
        if section["unit_ids"] != ids:
            raise ValueError(f"AN{anesthesia}/{neuron}/{key}: unit IDs differ")
        _assert_metric_summary(section["score_summary"], values,
                               f"AN{anesthesia}/{neuron}/{key}")

    paired_section = actual["primary_paired"]
    paired_ids = [unit["unit_id"] for unit in paired]
    if paired_section["unit_ids"] != paired_ids:
        raise ValueError(f"AN{anesthesia}/{neuron}/primary: paired unit IDs differ")
    for key, values in (
        ("delta_summary", deltas),
        ("history_score_summary", history_scores),
        ("current_score_summary", current_scores),
        ("tv_summary", tv_values),
    ):
        _assert_metric_summary(paired_section[key], values,
                               f"AN{anesthesia}/{neuron}/primary/{key}")
    _assert_sign_counts(paired_section["delta_sign_counts"], deltas,
                        f"AN{anesthesia}/{neuron}/primary/delta_sign_counts")

    secondary_expectations = (
        ("secondary_current_vs_prior", current_prior, current_prior_delta,
         "current_score_summary", "current", "future_prior_score_summary", "future_prior"),
        ("secondary_history_vs_prior", history_prior, history_prior_delta,
         "history_score_summary", "history", "future_prior_score_summary", "future_prior"),
    )
    for (name, selected, deltas_for_pair, left_summary, left_name,
         right_summary, right_name) in secondary_expectations:
        section = actual[name]
        ids = [unit["unit_id"] for unit in selected]
        if section["unit_ids"] != ids:
            raise ValueError(f"AN{anesthesia}/{neuron}/{name}: unit IDs differ")
        left_scores = [unit["scores"][left_name]["score"] for unit in selected]
        right_scores = [unit["scores"][right_name]["score"] for unit in selected]
        _assert_metric_summary(section["delta_summary"], deltas_for_pair,
                               f"AN{anesthesia}/{neuron}/{name}/delta")
        _assert_metric_summary(section[left_summary], left_scores,
                               f"AN{anesthesia}/{neuron}/{name}/{left_summary}")
        _assert_metric_summary(section[right_summary], right_scores,
                               f"AN{anesthesia}/{neuron}/{name}/{right_summary}")
        _assert_sign_counts(section["delta_sign_counts"], deltas_for_pair,
                            f"AN{anesthesia}/{neuron}/{name}/signs")

    _audit_endpoint_domain(
        actual["endpoint_domains"]["current_baseline_complete"],
        "current_baseline_complete", current, units, cached_triple_map,
    )
    _audit_endpoint_domain(
        actual["endpoint_domains"]["history_pair_complete"],
        "history_pair_complete", paired, units, cached_triple_map,
    )
