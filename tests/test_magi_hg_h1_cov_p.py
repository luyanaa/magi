import pytest

from experiments.magi_hg_round import h1_cov_p as p


ROSTER = tuple(p.PLAN['subjects'][:4])


def test_equal_minutes_and_pretest_motion_gates():
    days = [0, 1, 2, 3, 20, 21, 22, 23, 24, 25]
    baseline = [0.] * 864
    rows = dict.fromkeys(ROSTER, (days, 'site-protocol-A', baseline))
    for offset, fd, signature, expected in [
        (14, [.05] * 864, 'site-protocol-A', ROSTER),
        (15, baseline, 'site-protocol-A', ()),
        (0, baseline, 'site-protocol-B', ()),
        (0, baseline[:-1], 'site-protocol-A', ()),
        (0, [.051] * 864, 'site-protocol-A', ()),
        (0, [float('nan')] + baseline[1:], 'site-protocol-A', ()),
        (0, [.5001] * 86 + baseline[86:], 'site-protocol-A', ROSTER),
        (0, [.5001] * 87 + baseline[87:], 'site-protocol-A', ()),
    ]:
        rows[ROSTER[-1]] = ([t+offset for t in days], signature, fd)
        assert p.matched_cohort(rows) == expected


def _panel():
    def row(person):
        return {name: ({donor: 3. if donor == ROSTER[0] else 1. for donor in ROSTER if donor != person}
                       if name.endswith('donor') else 1.2 if name.endswith('own') else 1.5)
                for name in p.SOURCES}
    return {(s, d, t): row(s) for s in ROSTER for d in range(6) for t in range(8)}


def test_receiver_only_deletion_would_mistake_one_bad_donor_for_personalization():
    values = _panel()
    result = p.endpoint(ROSTER, values)
    main = result['comparisons']['donor']
    assert main['wins'] == 3 and main['equal_person'] < 0
    assert main['leave_one_person_out'][ROSTER[0]] == pytest.approx(.2)
    assert not result['useful_increment']
    for row in values.values():
        row['own'] = .8
    assert p.endpoint(ROSTER, values)['useful_increment']


def test_missing_window_or_self_donor_cannot_enter_analysis():
    grid = _panel()
    cell = grid.pop((ROSTER[0], 4, 7))
    with pytest.raises(ValueError, match='grid'):
        p.endpoint(ROSTER, grid)
    grid[ROSTER[0], 4, 7] = cell
    cell['donor'][ROSTER[0]] = 1.
    with pytest.raises(ValueError, match='donor'):
        p.endpoint(ROSTER, grid)
