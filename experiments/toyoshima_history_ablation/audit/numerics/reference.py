"""Independent numeric reference for the current+H (BH) ablation.

This module imports no producer code, no old scorer and no original signal.  It
rebuilds states from frozen exact Fraction strings, derives donor membership and
weights from the source plan, fits BH by an independent SVD-rank + QR solve, and
scores inherited B0-B3 observations exactly as frozen values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Mapping, Sequence

import numpy as np

EPS64 = float(np.finfo(np.float64).eps)
LABELS = ("ASEL", "ASER", "BAGL", "BAGR")
BLOCK_KINDS = ("P", "H", "C", "F")
MODEL_IDS = ("B0", "B1", "B2", "BH", "B3")
INHERITED_MODEL_IDS = ("B0", "B1", "B2", "B3")
PRIMARY_CONTRASTS = ("H_noP", "H_withP", "P_noH", "P_withH")
SECONDARY_CONTRASTS = ("H_noP", "H_withP", "P_noH", "P_withH", "DiD_H", "BH_minus_B0")
TOLERANCE = 1e-10
SMOKE_TARGET_ANIMALS = ("1", "15", "17", "23")
NOT_REQUESTED = "not_requested_smoke"


class ReferenceError(RuntimeError):
    """Raised when the frozen snapshot is structurally inconsistent."""


def as_fraction(text: object) -> Fraction:
    if not isinstance(text, str) or "/" not in text:
        raise ReferenceError(f"expected an exact Fraction string, got {text!r}")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ReferenceError(f"unparsable Fraction string {text!r}") from exc


def category_label(sign: int) -> str:
    return "onehot_s_C=%+d" % int(sign)


def unit_id(animal: str, an: int, neuron: str) -> str:
    return f"animal={animal}|AN={an}|neuron={neuron}"


def episode_id(record_id: str, anchor_index: int, neuron: str) -> str:
    return f"record={record_id}|anchor={anchor_index}|neuron={neuron}"


def record_neuron_id(record_id: str, neuron: str) -> str:
    return f"record={record_id}|neuron={neuron}"


def stratum_id(an: int, neuron: str) -> str:
    return f"AN={an}|neuron={neuron}"


def range_of(values) -> dict | None:
    values = list(values)
    if not values:
        return None
    return {"min": min(values), "max": max(values)}


def median_of(values) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def sign_counts(values) -> dict | None:
    values = list(values)
    if not values:
        return None
    return {
        "negative": sum(1 for v in values if v < 0.0),
        "zero": sum(1 for v in values if v == 0.0),
        "positive": sum(1 for v in values if v > 0.0),
    }


def mean_of(values) -> float | None:
    values = list(values)
    if not values:
        return None
    return math.fsum(values) / len(values)


@dataclass(frozen=True)
class State:
    status: str
    psi: float | None
    sign: int | None
    u_tilde: Fraction | None
    s2: Fraction | None

    @property
    def supported(self) -> bool:
        return self.status == "supported" and self.psi is not None and math.isfinite(float(self.psi)) and self.sign is not None and self.s2 is not None and self.s2 > 0

    @property
    def exact_constant_pair(self) -> tuple[int, Fraction] | None:
        if not self.supported:
            return None
        return int(self.sign), self.u_tilde * self.u_tilde / self.s2


@dataclass
class WLSFit:
    status: str
    n_rows: int
    n_columns: int
    column_names: tuple[str, ...]
    rank: int | None = None
    nominal_df: int | None = None
    tau: float | None = None
    sigma_max: float | None = None
    source_column_norms: tuple[float | None, ...] = ()
    singular_values: tuple[float, ...] = ()
    beta: tuple[float, ...] | None = None
    theta: np.ndarray | None = None
    r_matrix: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "K": None,
            "n_rows": self.n_rows,
            "p_columns": self.n_columns,
            "rank": self.rank,
            "nominal_df": self.nominal_df,
            "tau": self.tau,
            "sigma_max": self.sigma_max,
            "column_names": list(self.column_names),
            "source_column_norms": list(self.source_column_norms),
            "singular_values": list(self.singular_values),
            "beta_basis": "original_unscaled_declared_columns",
            "beta": list(self.beta) if self.beta is not None else None,
        }


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def fit_bh(rows: Sequence[Sequence[float]], labels: Sequence[float], weights: Sequence[Fraction], column_names: Sequence[str]) -> WLSFit:
    names = tuple(column_names)
    n = len(rows)
    p = len(names)
    if n == 0 or p == 0:
        return WLSFit("no_source_rows_or_columns", n, p, names)
    x = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if x.shape != (n, p) or y.shape != (n,) or w.shape != (n,):
        raise ReferenceError("BH design shape mismatch")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w <= 0):
        return WLSFit("nonfinite_or_nonpositive_source_input", n, p, names)
    squared = np.sum(w[:, None] * x * x, axis=0, dtype=np.float64)
    norms = np.sqrt(squared)
    if not np.isfinite(norms).all():
        return WLSFit("nonfinite_source_norm", n, p, names)
    if np.any(norms == 0.0):
        return WLSFit("source_zero_norm", n, p, names, source_column_norms=tuple(float(v) for v in norms))
    scaled = x / norms
    design = scaled * np.sqrt(w)[:, None]
    response = y * np.sqrt(w)
    try:
        _u, singular, _vt = np.linalg.svd(design, full_matrices=False)
    except np.linalg.LinAlgError:
        return WLSFit("svd_failure", n, p, names)
    sigma_max = float(singular[0]) if singular.size else 0.0
    tau = float(EPS64 * max(n, p) * sigma_max)
    rank = int(np.count_nonzero(singular > tau))
    singular_tuple = tuple(float(v) for v in singular)
    base = dict(n_rows=n, n_columns=p, column_names=names, rank=rank, nominal_df=n - rank, tau=tau, sigma_max=sigma_max, source_column_norms=tuple(float(v) for v in norms), singular_values=singular_tuple)
    if rank != p:
        return WLSFit("rank_deficient", **base)
    try:
        q, r = np.linalg.qr(design, mode="reduced")
        theta = np.linalg.solve(r, q.T @ response)
        beta = theta / norms
    except np.linalg.LinAlgError:
        return WLSFit("qr_failure", **base)
    if not np.isfinite(theta).all() or not np.isfinite(beta).all():
        return WLSFit("nonfinite_coefficients", **base)
    return WLSFit("full_rank", beta=tuple(float(v) for v in beta), theta=theta, r_matrix=r, **base)


def predict_and_leverage(fit: WLSFit, row: Sequence[float]) -> tuple[float | None, float | None, str]:
    if fit.status != "full_rank" or fit.theta is None or fit.r_matrix is None:
        return None, None, fit.status
    q = np.asarray(row, dtype=np.float64)
    norms = np.asarray([float(v) for v in fit.source_column_norms], dtype=np.float64)
    if q.shape != (fit.n_columns,) or norms.shape != q.shape or np.any(norms <= 0) or not np.isfinite(q).all():
        return None, None, "invalid_target_design"
    scaled = q / norms
    prediction = float(scaled @ fit.theta)
    try:
        leverage_vector = np.linalg.solve(fit.r_matrix.T, scaled)
    except np.linalg.LinAlgError:
        return None, None, "leverage_solve_failure"
    leverage = float(np.sum(leverage_vector * leverage_vector, dtype=np.float64))
    if not math.isfinite(prediction) or not math.isfinite(leverage):
        return None, None, "nonfinite_prediction_or_leverage"
    return prediction, leverage, "supported"


class Snapshot:
    def __init__(self, results: Mapping[str, Any], source_plan: Mapping[str, Any]):
        self.results = results
        self.plan = source_plan
        self.blocks = {str(row["block_id"]): row for row in results["block_rows"]}
        self.episodes = {str(row["episode_id"]): row for row in results["episode_rows"]}
        self.folds = {str(row["target_unit_id"]): row for row in results["source_fold_rows"]}
        self.units = {str(row["target_unit_id"]): row for row in results["unit_rows"]}
        self.records = {str(row["record_neuron_id"]): row for row in results["record_rows"]}
        self.stratum_rows = {str(row["stratum_id"]): row for row in results["stratum_rows"]}
        self.plan_records = {str(row["sample_id"]): row for row in source_plan["records"]}
        self.cohort = source_plan["cohort"]["expected_record_repeats_by_animal_an"]
        self.states = {identifier: self._state(row) for identifier, row in self.blocks.items()}
        block_rows = results["block_rows"]
        episode_rows = results["episode_rows"]
        if len(block_rows) != len(self.blocks) or len(episode_rows) != len(self.episodes):
            raise ReferenceError("duplicate block or episode identity")

    @staticmethod
    def _state(row: Mapping[str, Any]) -> State:
        status = str(row.get("status"))
        if status != "supported":
            return State(status, None, None, None, None)
        try:
            u_tilde = as_fraction(row.get("U_tilde_exact"))
            s2 = as_fraction(row.get("s2_exact"))
        except ReferenceError:
            return State("invalid_exact_state", None, None, None, None)
        if s2 <= 0:
            return State("nonpositive_scale", None, None, u_tilde, s2)
        psi = float(u_tilde) / math.sqrt(float(s2))
        sign = 1 if u_tilde > 0 else (-1 if u_tilde < 0 else 0)
        return State("supported", psi, sign, u_tilde, s2)

    def anchor_count(self, record_id: str) -> int:
        record = self.plan_records.get(str(record_id))
        if record is None:
            raise ReferenceError(f"record missing from source plan: {record_id}")
        return int(record["anchor_count"])

    def unit_specs(self) -> list[dict[str, Any]]:
        specs = []
        for identifier, row in self.units.items():
            animal = str(row["animal"])
            an = int(row["AN"])
            canonical = [str(v) for v in self.cohort[f"{animal}|{an}"]]
            inherited = [str(v) for v in row["expected_record_ids"]]
            if set(canonical) != set(inherited) or len(canonical) != len(inherited):
                raise ReferenceError(f"canonical expected records differ for {identifier}")
            specs.append({
                "unit_id": identifier,
                "animal": animal,
                "AN": an,
                "neuron": str(row["neuron"]),
                "expected_record_ids": canonical,
            })
        return sorted(specs, key=lambda s: (int(s["animal"]), int(s["AN"]), LABELS.index(s["neuron"])))

    def expected_slots(self, animal: str, an: int, neuron: str, records: Sequence[str] | None = None) -> list[tuple[str, int, str]]:
        if records is None:
            records = [str(v) for v in self.cohort[f"{str(animal)}|{int(an)}"]]
        slots = []
        for record_id in records:
            for anchor in range(self.anchor_count(record_id)):
                slots.append((record_id, anchor, episode_id(record_id, anchor, neuron)))
        return slots

    def state_for_ref(self, refs: Mapping[str, str], kind: str) -> State:
        identifier = refs.get(kind)
        if not identifier:
            return State("missing_block_ref", None, None, None, None)
        return self.states.get(str(identifier), State("missing_block", None, None, None, None))

    def episode_states(self, identifier: str) -> dict[str, State]:
        episode = self.episodes[identifier]
        return {kind: self.state_for_ref(episode["block_refs"], kind) for kind in BLOCK_KINDS}


@dataclass
class FoldReference:
    unit_id: str
    animal: str
    an: int
    neuron: str
    categories: tuple[int, ...] = ()
    donors: list[str] = field(default_factory=list)
    excluded_donors: list[dict[str, Any]] = field(default_factory=list)
    slots: list[dict[str, Any]] = field(default_factory=list)
    source_ranges: dict[str, Any] | None = None
    target_ranges: dict[str, Any] | None = None
    inherited_fits: dict[str, Any] = field(default_factory=dict)
    fit: WLSFit | None = None
    status: str = "source_fit_undefined"
    requested: bool = True
    source_support: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        diagnostics = None if self.fit is None else self.fit.to_dict()
        if diagnostics is not None:
            diagnostics["K"] = len(self.categories)
        return {
            "unit_id": self.unit_id,
            "target_unit_id": self.unit_id,
            "animal": self.animal,
            "AN": self.an,
            "neuron": self.neuron,
            "status": self.status,
            "requested": self.requested,
            "categories": list(self.categories),
            "donors": list(self.donors),
            "excluded_donors": self.excluded_donors,
            "source_episode_weights": [
                {"episode_id": slot["episode_id"], "record_id": slot["record_id"], "anchor_index": slot["anchor_index"], "animal": slot["animal"], "weight_exact": str(slot["weight"])}
                for slot in self.slots
            ],
            "category_support": self.source_support,
            "source_ranges": self.source_ranges,
            "target_ranges": self.target_ranges,
            "fits": dict(self.inherited_fits),
            "diagnostics": diagnostics,
            "inherited_fit_status": {model: self.inherited_fits.get(model, {}).get("status") for model in INHERITED_MODEL_IDS},
        }


def _fold_status(fold: FoldReference) -> str:
    if not fold.donors:
        return "unsupported_no_eligible_donor"
    inherited_ok = all(fold.inherited_fits.get(model, {}).get("status") == "full_rank" for model in ("B1", "B2", "B3"))
    bh_ok = fold.fit is not None and fold.fit.status == "full_rank"
    return "fits_estimable" if inherited_ok and bh_ok else "source_fit_undefined"


def derive_fold(snapshot: Snapshot, spec: Mapping[str, Any]) -> FoldReference:
    animal = str(spec["animal"])
    an = int(spec["AN"])
    neuron = str(spec["neuron"])
    target_id = unit_id(animal, an, neuron)
    fold = FoldReference(target_id, animal, an, neuron)
    fold.inherited_fits = dict(snapshot.folds.get(target_id, {}).get("fits", {}))
    candidate_animals = sorted(
        {str(record["animal"]) for record in snapshot.plan["records"] if int(record["anesthesia"]) == an and str(record["animal"]) != animal},
        key=lambda value: int(value),
    )
    donor_slots: list[dict[str, Any]] = []
    for donor in candidate_animals:
        records = [str(v) for v in snapshot.cohort.get(f"{donor}|{an}", [])]
        if not records:
            continue
        invalid: list[str] = []
        reasons: list[str] = []
        slots: list[dict[str, Any]] = []
        for record_id in records:
            for anchor in range(snapshot.anchor_count(record_id)):
                identifier = episode_id(record_id, anchor, neuron)
                episode = snapshot.episodes.get(identifier)
                if episode is None:
                    invalid.append(identifier)
                    reasons.append("missing_expected_episode")
                    continue
                states = snapshot.episode_states(identifier)
                bad = [kind for kind, state in states.items() if not state.supported]
                if bad:
                    invalid.append(identifier)
                    reasons.extend(states[kind].status for kind in bad)
                    continue
                slots.append({"episode_id": identifier, "record_id": record_id, "anchor_index": anchor, "animal": donor, "states": states})
        if invalid:
            fold.excluded_donors.append({
                "animal": donor,
                "expected_record_ids": records,
                "unsupported_episode_ids": invalid,
                "reason": sorted(set(reasons)),
            })
            continue
        fold.donors.append(donor)
        donor_slots.extend(slots)
    d = len(fold.donors)
    for slot in donor_slots:
        donor = str(slot["animal"])
        r_a = len(snapshot.cohort[f"{donor}|{an}"])
        j_r = snapshot.anchor_count(str(slot["record_id"]))
        slot["weight"] = Fraction(1, d * r_a * j_r)
        fold.slots.append(slot)
    fold.categories = tuple(sorted({int(slot["states"]["C"].sign) for slot in fold.slots}))
    support: dict[int, dict[str, Any]] = {}
    for slot in fold.slots:
        sign = int(slot["states"]["C"].sign)
        entry = support.setdefault(sign, {"s_C": sign, "episode_rows": 0, "mass": Fraction(0), "donors": set()})
        entry["episode_rows"] += 1
        entry["mass"] += slot["weight"]
        entry["donors"].add(str(slot["animal"]))
    fold.source_support = [
        {
            "s_C": sign,
            "episode_rows": entry["episode_rows"],
            "exact_weight_mass": str(entry["mass"]),
            "contributing_donor_animals": sorted(entry["donors"], key=int),
            "distinct_donor_animal_count": len(entry["donors"]),
        }
        for sign, entry in sorted(support.items())
    ]
    source_values = {kind: [] for kind in BLOCK_KINDS}
    for slot in fold.slots:
        for kind in BLOCK_KINDS:
            source_values[kind].append(slot["states"][kind].psi)
    fold.source_ranges = {f"psi_{kind}": range_of(values) for kind, values in source_values.items()} if fold.slots else None
    target_slots = snapshot.expected_slots(animal, an, neuron)
    target_values = {kind: [] for kind in BLOCK_KINDS}
    target_complete = True
    for _record_id, _anchor, identifier in target_slots:
        states = snapshot.episode_states(identifier)
        if any(not state.supported for state in states.values()):
            target_complete = False
            break
        for kind in BLOCK_KINDS:
            target_values[kind].append(states[kind].psi)
    fold.target_ranges = {f"psi_{kind}": range_of(values) for kind, values in target_values.items()} if target_complete and target_slots else None
    if fold.slots:
        rows = []
        labels = []
        weights = []
        names = tuple(category_label(sign) for sign in fold.categories) + ("psi_C", "psi_H")
        for slot in fold.slots:
            states = slot["states"]
            row = [1.0 if int(states["C"].sign) == sign else 0.0 for sign in fold.categories]
            row.extend([float(states["C"].psi), float(states["H"].psi)])
            rows.append(row)
            labels.append(float(states["F"].psi))
            weights.append(slot["weight"])
        fold.fit = fit_bh(rows, labels, weights, names)
    fold.status = _fold_status(fold)
    return fold


@dataclass
class UnitReference:
    unit_id: str
    animal: str
    an: int
    neuron: str
    expected_record_ids: list[str]
    requested: bool
    status: str
    complete_estimable: bool
    losses: dict[str, float] | None
    contrasts: dict[str, float] | None
    scored_episode_count: int
    record_losses: dict[str, dict[str, float]]
    episode_bh: dict[str, dict[str, Any]]
    target_ranges: dict[str, Any] | None
    expected_slots: list[tuple[str, int, str]]


def _inherited_models_ok(episode: Mapping[str, Any]) -> bool:
    models = episode.get("models")
    if not isinstance(models, Mapping):
        return False
    for model in INHERITED_MODEL_IDS:
        item = models.get(model)
        if not isinstance(item, Mapping) or item.get("status") != "scored":
            return False
        if not _finite(item.get("loss")) or not _finite(item.get("prediction")):
            return False
    return True


def score_unit(snapshot: Snapshot, spec: Mapping[str, Any], fold: FoldReference) -> UnitReference:
    animal = str(spec["animal"])
    an = int(spec["AN"])
    neuron = str(spec["neuron"])
    identifier = unit_id(animal, an, neuron)
    slots = snapshot.expected_slots(animal, an, neuron, spec["expected_record_ids"])
    unit_row = snapshot.units.get(identifier, {})
    requested = bool(unit_row.get("requested", True))
    base = dict(unit_id=identifier, animal=animal, an=an, neuron=neuron, expected_record_ids=[str(v) for v in spec["expected_record_ids"]], requested=requested, complete_estimable=False, losses=None, contrasts=None, scored_episode_count=0, record_losses={}, episode_bh={}, target_ranges=fold.target_ranges, expected_slots=slots)
    states_by_episode = {}
    for _record_id, _anchor, episode_identifier in slots:
        states = snapshot.episode_states(episode_identifier)
        if any(not state.supported for state in states.values()):
            return UnitReference(status="unsupported_target_unit", **base)
        states_by_episode[episode_identifier] = states
    if not all(fold.inherited_fits.get(model, {}).get("status") == "full_rank" for model in ("B1", "B2", "B3")):
        return UnitReference(status="undefined_source_fit", **base)
    if fold.fit is None or fold.fit.status != "full_rank":
        return UnitReference(status="undefined_source_fit", **base)
    if any(int(states["C"].sign) not in fold.categories for states in states_by_episode.values()):
        return UnitReference(status="undefined_source_sign_category", **base)
    if any(not _inherited_models_ok(snapshot.episodes[eid]) for eid in states_by_episode):
        return UnitReference(status="unsupported_target_unit", **base)
    inherited_losses = unit_row.get("losses")
    if not isinstance(inherited_losses, Mapping) or any(not _finite(inherited_losses.get(model)) for model in INHERITED_MODEL_IDS):
        return UnitReference(status="undefined_source_fit", **base)
    target_weights: dict[str, Fraction] = {}
    record_count = len(spec["expected_record_ids"])
    for record_id, _anchor, episode_identifier in slots:
        target_weights[episode_identifier] = Fraction(1, record_count * snapshot.anchor_count(record_id))
    if sum(target_weights.values(), Fraction(0)) != 1:
        raise ReferenceError(f"target weights do not sum to one for {identifier}")
    episode_bh: dict[str, dict[str, Any]] = {}
    bh_losses: dict[str, float] = {}
    for _record_id, _anchor, episode_identifier in slots:
        states = states_by_episode[episode_identifier]
        row = [1.0 if int(states["C"].sign) == sign else 0.0 for sign in fold.categories]
        row.extend([float(states["C"].psi), float(states["H"].psi)])
        prediction, leverage, status = predict_and_leverage(fold.fit, row)
        if status != "supported" or prediction is None or leverage is None:
            return UnitReference(status="undefined_prediction", **base)
        error = float(states["F"].psi - prediction)
        loss = float(error * error)
        if not math.isfinite(loss):
            return UnitReference(status="undefined_prediction", **base)
        bh_losses[episode_identifier] = loss
        episode_bh[episode_identifier] = {"status": "scored", "prediction": prediction, "loss": loss, "weighted_leverage": leverage}
    losses = {model: float(inherited_losses[model]) for model in INHERITED_MODEL_IDS}
    losses["BH"] = float(sum(float(target_weights[eid]) * bh_losses[eid] for eid in bh_losses))
    if not math.isfinite(losses["BH"]):
        return UnitReference(status="undefined_prediction", **base)
    contrasts = {
        "H_noP": losses["BH"] - losses["B1"],
        "H_withP": losses["B3"] - losses["B2"],
        "P_noH": losses["B2"] - losses["B1"],
        "P_withH": losses["B3"] - losses["BH"],
        "DiD_H": (losses["B3"] - losses["B2"]) - (losses["BH"] - losses["B1"]),
        "BH_minus_B0": losses["BH"] - losses["B0"],
    }
    record_losses: dict[str, dict[str, float]] = {}
    for record_id in spec["expected_record_ids"]:
        anchors = [eid for rid, _a, eid in slots if rid == record_id]
        record_losses[str(record_id)] = {"BH": float(math.fsum(bh_losses[eid] for eid in anchors) / len(anchors))}
    return UnitReference(status="scored", complete_estimable=True, losses=losses, contrasts=contrasts, scored_episode_count=len(slots), record_losses=record_losses, episode_bh=episode_bh, **{k: v for k, v in base.items() if k not in {"losses", "contrasts", "scored_episode_count", "record_losses", "episode_bh", "complete_estimable"}})


def build_records(snapshot: Snapshot, units: Mapping[str, UnitReference]) -> dict[str, dict[str, Any]]:
    records = {}
    for identifier, row in snapshot.records.items():
        unit = units[str(row["target_unit_id"])]
        if not unit.complete_estimable:
            records[identifier] = {
                "record_neuron_id": identifier,
                "unit_id": unit.unit_id,
                "target_unit_id": unit.unit_id,
                "record_id": str(row["record_id"]),
                "animal": unit.animal,
                "AN": unit.an,
                "neuron": unit.neuron,
                "status": unit.status,
                "expected_anchor_ids": [str(v) for v in row.get("expected_anchor_ids", [])],
                "losses": None,
            }
            continue
        inherited = row.get("losses")
        if not isinstance(inherited, Mapping):
            raise ReferenceError(f"scored record has no inherited losses: {identifier}")
        losses = {model: float(inherited[model]) for model in INHERITED_MODEL_IDS}
        losses["BH"] = unit.record_losses[str(row["record_id"])]["BH"]
        records[identifier] = {
            "record_neuron_id": identifier,
            "unit_id": unit.unit_id,
            "target_unit_id": unit.unit_id,
            "record_id": str(row["record_id"]),
            "animal": unit.animal,
            "AN": unit.an,
            "neuron": unit.neuron,
            "status": "scored",
            "expected_anchor_ids": [str(v) for v in row.get("expected_anchor_ids", [])],
            "losses": losses,
        }
    return records


def build_strata(snapshot: Snapshot, specs: Sequence[dict[str, Any]], units: Mapping[str, UnitReference], phase: str) -> dict[str, dict[str, Any]]:
    groups: dict[tuple[int, str], list[str]] = {}
    for spec in specs:
        groups.setdefault((int(spec["AN"]), str(spec["neuron"])), []).append(str(spec["unit_id"]))
    strata = {}
    for (an, neuron), identifiers in sorted(groups.items(), key=lambda item: (item[0][0], LABELS.index(item[0][1]))):
        requested_ids = [identifier for identifier in identifiers if units[identifier].requested]
        complete = [units[identifier] for identifier in requested_ids if units[identifier].complete_estimable]
        identifier = stratum_id(an, neuron)
        expected = len(identifiers)
        requested_count = len(requested_ids)
        unrequested_count = expected - requested_count
        complete_count = len(complete)
        undefined_count = requested_count - complete_count
        base = {
            "stratum_id": identifier,
            "AN": an,
            "neuron": neuron,
            "expected_units": expected,
            "requested_units": requested_count,
            "unrequested_units": unrequested_count,
            "complete_estimable_units": complete_count,
            "undefined_units": undefined_count,
            "coverage": {"n": complete_count, "expected": expected},
        }
        if not complete:
            strata[identifier] = {
                **base,
                "status": "empty_common_domain",
                "primary_mean_contrast": None,
                "secondary_median_contrast": None,
                "secondary_range_contrast": None,
                "contrast_sign_counts": None,
                "mean_loss": None,
                "mean_DiD_H": None,
                "mean_BH_minus_B0": None,
                "psi_F_range": None,
                "psi_F_target_weighted_population_variance": None,
                "exact_constant_psi_F": None,
            }
            continue
        contrasts = {key: [float(unit.contrasts[key]) for unit in complete] for key in SECONDARY_CONTRASTS}
        losses = {model: [float(unit.losses[model]) for unit in complete] for model in MODEL_IDS}
        unit_psi: list[list[tuple[float, Fraction]]] = []
        signatures: list[tuple[int, Fraction]] = []
        signature_valid = True
        for unit in complete:
            entries = []
            for _record_id, _anchor, episode_identifier in unit.expected_slots:
                states = snapshot.episode_states(episode_identifier)
                weight = Fraction(1, len(unit.expected_record_ids) * snapshot.anchor_count(_record_id))
                entries.append((float(states["F"].psi), weight))
                pair = states["F"].exact_constant_pair
                if pair is None:
                    signature_valid = False
                else:
                    signatures.append(pair)
            if sum(weight for _, weight in entries) != 1:
                raise ReferenceError(f"target weights do not sum to one for {unit.unit_id}")
            unit_psi.append(entries)
        unit_means = [sum(float(psi) * float(weight) for psi, weight in entries) for entries in unit_psi]
        mean_psi = math.fsum(unit_means) / len(unit_means)
        variance = math.fsum(
            math.fsum(float(weight) * (float(psi) - mean_psi) ** 2 for psi, weight in entries) / len(unit_psi)
            for entries in unit_psi
        )
        all_psi = [psi for entries in unit_psi for psi, _ in entries]
        exact_constant = None if not signature_valid or not signatures else len(set(signatures)) == 1
        strata[identifier] = {
            **base,
            "status": "complete_domain",
            "primary_mean_contrast": {key: mean_of([unit.contrasts[key] for unit in complete]) for key in PRIMARY_CONTRASTS},
            "secondary_median_contrast": {key: median_of(contrasts[key]) for key in PRIMARY_CONTRASTS},
            "secondary_range_contrast": {key: range_of(contrasts[key]) for key in PRIMARY_CONTRASTS},
            "contrast_sign_counts": {key: sign_counts(contrasts[key]) for key in PRIMARY_CONTRASTS},
            "mean_loss": {model: mean_of(losses[model]) for model in MODEL_IDS},
            "mean_DiD_H": mean_of(contrasts["DiD_H"]),
            "mean_BH_minus_B0": mean_of(contrasts["BH_minus_B0"]),
            "psi_F_range": range_of(all_psi),
            "psi_F_target_weighted_population_variance": float(variance),
            "exact_constant_psi_F": exact_constant,
        }
    return strata


def _lineage(snapshot: Snapshot, folds: Mapping[str, FoldReference], units: Mapping[str, UnitReference]) -> dict[str, Any]:
    donor_mismatch = []
    source_membership = []
    source_weight = []
    category_mismatch = []
    target_weight = []
    inherited_unit_delta = 0.0
    inherited_record_delta = 0.0
    for identifier, fold in folds.items():
        row = snapshot.folds.get(identifier, {})
        if sorted(fold.donors) != sorted(str(v) for v in row.get("eligible_donor_animals", [])):
            donor_mismatch.append(identifier)
        inherited_weights = {str(entry["episode_id"]): entry for entry in row.get("source_episode_weights", [])}
        if set(inherited_weights) != {slot["episode_id"] for slot in fold.slots}:
            source_membership.append(identifier)
        for slot in fold.slots:
            entry = inherited_weights.get(slot["episode_id"])
            if entry is None:
                continue
            if as_fraction(entry.get("weight_exact")) != slot["weight"]:
                source_weight.append(slot["episode_id"])
        support = {int(entry["s_C"]): entry for entry in row.get("category_support", [])}
        derived = {int(entry["s_C"]): entry for entry in fold.source_support}
        if set(support) != set(derived):
            category_mismatch.append(identifier)
    for unit in units.values():
        if unit.complete_estimable and unit.losses is not None:
            inherited = snapshot.units[unit.unit_id].get("losses")
            record_rows = {
                str(record_id): snapshot.records[record_neuron_id(record_id, unit.neuron)]
                for record_id in unit.expected_record_ids
            }
            unit_recomputed: dict[str, list[float]] = {model: [] for model in INHERITED_MODEL_IDS}
            for record_id, row in record_rows.items():
                for model in INHERITED_MODEL_IDS:
                    episode_losses = [
                        snapshot.episodes[identifier]["models"][model]["loss"]
                        for rid, _anchor, identifier in unit.expected_slots
                        if rid == record_id
                    ]
                    if not episode_losses:
                        continue
                    average = math.fsum(float(value) for value in episode_losses) / len(episode_losses)
                    unit_recomputed[model].append(average)
                    if row.get("losses") is not None:
                        inherited_record_delta = max(inherited_record_delta, abs(average - float(row["losses"][model])))
            if isinstance(inherited, Mapping):
                for model in INHERITED_MODEL_IDS:
                    if unit_recomputed[model]:
                        recomputed = math.fsum(unit_recomputed[model]) / len(unit_recomputed[model])
                        inherited_unit_delta = max(inherited_unit_delta, abs(recomputed - float(inherited[model])))
        for _record_id, _anchor, identifier in unit.expected_slots:
            episode = snapshot.episodes[identifier]
            stored = episode.get("target_weight_exact")
            if stored is None:
                continue
            expected = Fraction(1, len(unit.expected_record_ids) * snapshot.anchor_count(_record_id))
            if as_fraction(stored) != expected:
                target_weight.append(identifier)
    psi_restore_max = 0.0
    sign_mismatches: list[str] = []
    for identifier, row in snapshot.blocks.items():
        if row.get("status") != "supported":
            continue
        state = snapshot.states[identifier]
        if state.psi is None:
            continue
        if row.get("psi") is not None and _finite(row.get("psi")):
            psi_restore_max = max(psi_restore_max, abs(float(state.psi) - float(row["psi"])))
        if row.get("sign") is not None and int(state.sign) != int(row["sign"]):
            sign_mismatches.append(identifier)
    heldout_mismatch: list[str] = []
    source_pool_mismatch: list[str] = []
    expected_record_mismatch: list[str] = []
    all_record_ids = [str(record["sample_id"]) for record in snapshot.plan["records"]]
    for identifier, fold in folds.items():
        row = snapshot.folds.get(identifier, {})
        derived_heldout = sorted(str(record["sample_id"]) for record in snapshot.plan["records"] if str(record["animal"]) == fold.animal)
        inherited_heldout = sorted(str(v) for v in row.get("heldout_record_ids_all_AN", []))
        if set(derived_heldout) != set(inherited_heldout) or len(derived_heldout) != len(inherited_heldout):
            heldout_mismatch.append(identifier)
        inherited_pool = [str(v) for v in row.get("source_pool_record_ids", [])]
        if set(all_record_ids) != set(inherited_pool) or len(all_record_ids) != len(inherited_pool):
            source_pool_mismatch.append(identifier)
    for identifier, unit in units.items():
        canonical = [str(v) for v in snapshot.cohort[f"{unit.animal}|{unit.an}"]]
        inherited = [str(v) for v in snapshot.units[identifier].get("expected_record_ids", [])]
        if set(canonical) != set(inherited) or len(canonical) != len(inherited):
            expected_record_mismatch.append(identifier)
    return {
        "donor_membership_mismatches": donor_mismatch,
        "source_membership_mismatches": source_membership,
        "source_weight_mismatches": source_weight,
        "category_support_mismatches": category_mismatch,
        "target_weight_mismatches": target_weight,
        "heldout_record_mismatches": heldout_mismatch,
        "source_pool_mismatches": source_pool_mismatch,
        "expected_record_mismatches": expected_record_mismatch,
        "inherited_unit_loss_max_abs_delta": inherited_unit_delta,
        "inherited_record_loss_max_abs_delta": inherited_record_delta,
        "psi_restore_max_abs_error": psi_restore_max,
        "psi_restore_sign_mismatches": sign_mismatches,
    }


def build_reference(snapshot: Snapshot, phase: str) -> dict[str, Any]:
    if phase not in ("smoke", "full"):
        raise ReferenceError(f"unknown phase {phase}")
    specs = snapshot.unit_specs()
    folds = {spec["unit_id"]: derive_fold(snapshot, spec) for spec in specs}
    units = {spec["unit_id"]: score_unit(snapshot, spec, folds[spec["unit_id"]]) for spec in specs}
    requested = [spec["unit_id"] for spec in specs if phase == "full" or str(spec["animal"]) in SMOKE_TARGET_ANIMALS]
    requested_set = set(requested)
    for identifier, fold in folds.items():
        fold.requested = identifier in requested_set
        if not fold.requested:
            fold.status = NOT_REQUESTED
            fold.fit = None
    for identifier, unit in units.items():
        if identifier not in requested_set:
            unit.requested = False
            unit.status = NOT_REQUESTED
            unit.complete_estimable = False
            unit.losses = None
            unit.contrasts = None
            unit.scored_episode_count = 0
            unit.record_losses = {}
            unit.episode_bh = {}
    records = build_records(snapshot, units)
    for record in snapshot.records.values():
        unit = units[str(record["target_unit_id"])]
        if not unit.requested:
            records[str(record["record_neuron_id"])]["status"] = NOT_REQUESTED
            records[str(record["record_neuron_id"])]["losses"] = None
    strata = build_strata(snapshot, specs, units, phase)
    episodes = {}
    for spec in specs:
        unit = units[spec["unit_id"]]
        for record_id, anchor, identifier in unit.expected_slots:
            episode = snapshot.episodes[identifier]
            if not unit.requested:
                status = NOT_REQUESTED
                models = {model: {"status": NOT_REQUESTED, "prediction": None, "loss": None, "weighted_leverage": None} for model in MODEL_IDS}
            elif unit.complete_estimable:
                status = "scored"
                models = {}
                for model in INHERITED_MODEL_IDS:
                    source = episode["models"][model]
                    models[model] = {"status": "scored", "prediction": float(source["prediction"]), "loss": float(source["loss"]), "weighted_leverage": source.get("weighted_leverage")}
                models["BH"] = unit.episode_bh[identifier]
            else:
                status = unit.status
                models = {model: {"status": status, "prediction": None, "loss": None, "weighted_leverage": None} for model in MODEL_IDS}
            episodes[identifier] = {
                "episode_id": identifier,
                "unit_id": unit.unit_id,
                "target_unit_id": unit.unit_id,
                "record_id": str(record_id),
                "anchor_index": int(anchor),
                "animal": unit.animal,
                "AN": unit.an,
                "neuron": unit.neuron,
                "block_refs": dict(episode["block_refs"]),
                "target_weight_exact": episode.get("target_weight_exact"),
                "target_status": status,
                "models": models,
            }
    lineage = _lineage(snapshot, folds, units)
    return {
        "phase": phase,
        "requested_unit_ids": requested,
        "counts": {
            "block_rows": len(snapshot.blocks),
            "episode_rows": len(snapshot.episodes),
            "source_fold_rows": len(snapshot.folds),
            "record_rows": len(snapshot.records),
            "unit_rows": len(snapshot.units),
            "stratum_rows": len(snapshot.stratum_rows),
        },
        "lineage": lineage,
        "folds": {identifier: fold.to_dict() for identifier, fold in folds.items()},
        "units": {
            identifier: {
                "unit_id": unit.unit_id,
                "target_unit_id": unit.unit_id,
                "animal": unit.animal,
                "AN": unit.an,
                "neuron": unit.neuron,
                "status": unit.status,
                "requested": unit.requested,
                "complete_estimable": unit.complete_estimable,
                "expected_record_ids": unit.expected_record_ids,
                "scored_episode_count": unit.scored_episode_count,
                "losses": unit.losses,
                "contrasts": unit.contrasts,
                "snapshot_losses": snapshot.units[identifier].get("losses"),
                "target_ranges": unit.target_ranges,
            }
            for identifier, unit in units.items()
        },
        "records": {
            identifier: {
                **row,
                "snapshot_losses": snapshot.records[identifier].get("losses"),
            }
            for identifier, row in records.items()
        },
        "episodes": episodes,
        "strata": strata,
    }


def summarize(reference: Mapping[str, Any]) -> dict[str, Any]:
    folds = reference["folds"]
    units = reference["units"]
    strata = reference["strata"]
    bh_rank: dict[str, int] = {}
    for fold in folds.values():
        diagnostics = fold["diagnostics"]
        rank = "none" if diagnostics is None else str(diagnostics["rank"])
        bh_rank[rank] = bh_rank.get(rank, 0) + 1
    return {
        "phase": reference["phase"],
        "counts": reference["counts"],
        "requested_units": len(reference["requested_unit_ids"]),
        "scored_units": sum(1 for unit in units.values() if unit["status"] == "scored"),
        "not_requested_units": sum(1 for unit in units.values() if unit["status"] == NOT_REQUESTED),
        "bh_rank_histogram": dict(sorted(bh_rank.items())),
        "strata_status": {identifier: row["status"] for identifier, row in strata.items()},
    }
