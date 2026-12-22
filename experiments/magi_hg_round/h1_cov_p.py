"""H1-Cov-P pure design calculations. No permission, data loading or signal execution."""
from itertools import combinations
from math import ceil, isfinite
from statistics import fmean, median

from .h1_cov_p_metadata import plan

PLAN = plan()
MINIMUM = PLAN['minimum_people']
SOURCES = ('own', 'donor', 'local', 'shrink', 'corr_own', 'corr_donor', 'scale_own', 'scale_donor')


def matched_cohort(records):
    """Conditional calculation for already attested common day offsets, never session ranks.

    records[person] = (10 ordered common-clock days, acquisition signature,
    864 baseline FD values). This geometry alone is not an access decision.
    """
    if not records.keys() <= set(PLAN['subjects']):
        raise ValueError('person outside frozen roster')
    eligible = {}
    for person, (days, signature, fd) in records.items():
        if (not signature or len(days) != 10 or not all(type(t) is int for t in days)
                or any(a >= b for a, b in zip(days, days[1:]))):
            continue
        if (len(fd) != 864 or not all(isfinite(v) and v >= 0 for v in fd)
                or sum(v > .5 for v in fd) * 10 > len(fd)):
            continue
        eligible[person] = (days, signature, fmean(fd))
    for n in range(len(eligible), MINIMUM - 1, -1):
        for cohort in combinations(sorted(eligible), n):
            clocks, signatures, motion = zip(*(eligible[s] for s in cohort))
            if len(set(signatures)) != 1 or max(motion) - min(motion) > .05:
                continue
            if max(d[3] for d in clocks) >= min(d[4] for d in clocks):
                continue
            if all(max(col) - min(col) <= 14 for col in zip(*(d[:4] for d in clocks))):
                return cohort
    return ()


def endpoint(cohort, losses):
    """Aggregate a sealed grid of per-bank NLLs; never select donors on outcomes.

    losses[recipient, target_index, origin_index] contains scalar own/local/shrink
    and diagnostic losses plus donor-keyed losses for each donor control.
    """
    people = set(cohort)
    if (len(people) < MINIMUM or len(people) != len(cohort) or not people <= set(PLAN['subjects'])
            or losses.keys() != {(s, d, w) for s in people for d in range(6) for w in range(8)}):
        raise ValueError('incomplete or ineligible target grid')
    for (person, _, _), cell in losses.items():
        if cell.keys() != set(SOURCES):
            raise ValueError('missing or extra arm')
        for name, value in cell.items():
            if name.endswith('donor'):
                if value.keys() != people - {person} or not all(map(isfinite, value.values())):
                    raise ValueError('incomplete donor panel')
            elif not isfinite(value):
                raise ValueError('nonfinite target loss')

    def contrast(left, right):
        def effects(keep):
            def difference(person, day, window):
                cell = losses[person, day, window]
                control = cell[right]
                if right.endswith('donor'):
                    # Exclude a deleted subject in the source role too.
                    control = fmean(control[s] for s in keep if s != person)
                return cell[left] - control
            return {s: median(fmean(difference(s, d, w) for w in range(8)) for d in range(6)) for s in keep}
        paired = effects(cohort)
        deleted = {s: fmean(effects([k for k in cohort if k != s]).values()) for s in cohort}
        avg = fmean(paired.values())
        wins = sum(v < 0 for v in paired.values())
        return dict(medians=paired, equal_person=avg, wins=wins, leave_one_person_out=deleted,
                    support=avg < 0 and wins >= ceil(.75 * len(people)) and max(deleted.values()) < 0)

    tests = {name: contrast('own', name) for name in ('donor', 'local', 'shrink')}
    return dict(comparisons=tests, useful_increment=all(r['support'] for r in tests.values()),
                correlation=contrast('corr_own', 'corr_donor'), scale=contrast('scale_own', 'scale_donor'))
