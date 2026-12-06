"""Pure nested animal/AN aggregation for one precomputed loss contrast.

Rows are already-scored animal × anesthesia × neuron units; any original
record/anchor weights are already included in each row's difference. Negative
BH-minus-comparator differences favor BH. Missing expected units stay missing.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isclose, isfinite
from statistics import median
from typing import Iterable


UnitKey = tuple[str, int, str]


@dataclass(frozen=True)
class UnitDifference:
    animal: str
    anesthesia: int
    neuron: str
    difference: float


@dataclass(frozen=True)
class AnesthesiaSummary:
    anesthesia: int
    available_units: int
    expected_units: int
    coverage: float
    difference: float | None


@dataclass(frozen=True)
class AnimalSummary:
    animal: str
    available_anesthesia: int
    expected_anesthesia: int
    difference: float | None
    anesthesia: tuple[AnesthesiaSummary, ...]


@dataclass(frozen=True)
class OverallSummary:
    cohort_animals: int
    supported_animals: int
    unsupported_animals: int
    mean: float | None
    median: float | None
    improved_animals: int
    worse_animals: int
    tied_animals: int
    improve_fraction: float | None


@dataclass(frozen=True)
class AggregationResult:
    animals: tuple[AnimalSummary, ...]
    overall: OverallSummary


def _checked_float(exact: Fraction, independent_fsum: float) -> float:
    result = float(exact)
    if not isclose(result, independent_fsum, rel_tol=1e-12, abs_tol=1e-12):
        raise ArithmeticError("exact and fsum aggregation paths disagree")
    return result


def aggregate_unit_differences(
    unit_rows: Iterable[UnitDifference], expected_units: Iterable[UnitKey]
) -> AggregationResult:
    """Average scored neuron units within animal/AN, then ANs within animal.

    ``expected_units`` is the frozen animal/AN/neuron scoring domain. Animals
    with no scored unit remain present with a null difference; unsupported ANs
    are reported for coverage but do not enter the animal mean.
    """
    expected_order = list(expected_units)
    expected = set(expected_order)
    if len(expected) != len(expected_order):
        raise ValueError("duplicate expected unit")

    exact_by_unit: dict[UnitKey, Fraction] = {}
    grouped_exact: dict[tuple[str, int], list[Fraction]] = defaultdict(list)
    grouped_fsum: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in unit_rows:
        key = (row.animal, row.anesthesia, row.neuron)
        if key not in expected:
            raise ValueError("scored unit outside frozen domain")
        if key in exact_by_unit:
            raise ValueError("duplicate scored unit")
        value = float(row.difference)
        if not isfinite(value):
            raise ValueError("scored unit difference must be finite")
        exact = Fraction.from_float(value)
        exact_by_unit[key] = exact
        stratum = (row.animal, row.anesthesia)
        grouped_exact[stratum].append(exact)
        grouped_fsum[stratum].append(value)

    expected_by_stratum: dict[tuple[str, int], list[UnitKey]] = defaultdict(list)
    animal_order: list[str] = []
    expected_anesthesia: dict[str, list[int]] = defaultdict(list)
    for key in expected_order:
        animal, anesthesia, _ = key
        stratum = (animal, anesthesia)
        expected_by_stratum[stratum].append(key)
        if animal not in expected_anesthesia:
            animal_order.append(animal)
        if anesthesia not in expected_anesthesia[animal]:
            expected_anesthesia[animal].append(anesthesia)

    animals: list[AnimalSummary] = []
    supported_exact: list[Fraction] = []
    supported_fsum: list[float] = []
    for animal in animal_order:
        strata: list[AnesthesiaSummary] = []
        animal_exact: list[Fraction] = []
        animal_fsum: list[float] = []
        for anesthesia in expected_anesthesia[animal]:
            stratum = (animal, anesthesia)
            expected_count = len(expected_by_stratum[stratum])
            exact_values = grouped_exact.get(stratum, [])
            float_values = grouped_fsum.get(stratum, [])
            count = len(exact_values)
            difference: float | None = None
            if count:
                exact_mean = sum(exact_values, Fraction()) / count
                fsum_mean = fsum(float_values) / count
                difference = _checked_float(exact_mean, fsum_mean)
                animal_exact.append(exact_mean)
                animal_fsum.append(fsum_mean)
            strata.append(
                AnesthesiaSummary(
                    anesthesia=anesthesia,
                    available_units=count,
                    expected_units=expected_count,
                    coverage=count / expected_count,
                    difference=difference,
                )
            )

        animal_difference: float | None = None
        if animal_exact:
            exact_mean = sum(animal_exact, Fraction()) / len(animal_exact)
            fsum_mean = fsum(animal_fsum) / len(animal_fsum)
            animal_difference = _checked_float(exact_mean, fsum_mean)
            supported_exact.append(exact_mean)
            supported_fsum.append(fsum_mean)
        animals.append(
            AnimalSummary(
                animal=animal,
                available_anesthesia=len(animal_exact),
                expected_anesthesia=len(strata),
                difference=animal_difference,
                anesthesia=tuple(strata),
            )
        )

    supported_count = len(supported_exact)
    overall_mean: float | None = None
    overall_median: float | None = None
    improved = worse = tied = 0
    improve_fraction: float | None = None
    if supported_count:
        exact_mean = sum(supported_exact, Fraction()) / supported_count
        overall_mean = _checked_float(exact_mean, fsum(supported_fsum) / supported_count)
        exact_median = median(supported_exact)
        overall_median = _checked_float(exact_median, median(supported_fsum))
        improved = sum(value < 0 for value in supported_exact)
        worse = sum(value > 0 for value in supported_exact)
        tied = supported_count - improved - worse
        improve_fraction = float(Fraction(improved, supported_count))

    return AggregationResult(
        animals=tuple(animals),
        overall=OverallSummary(
            cohort_animals=len(animal_order),
            supported_animals=supported_count,
            unsupported_animals=len(animal_order) - supported_count,
            mean=overall_mean,
            median=overall_median,
            improved_animals=improved,
            worse_animals=worse,
            tied_animals=tied,
            improve_fraction=improve_fraction,
        ),
    )
