import pytest

from experiments.magi_hg_round import h1_cov_p_short_admission as a


def test_equal_start_is_not_evidence_and_boundary_day_is_not_earlier():
    regular = tuple(range(0,30,3))
    late = (0,3,6,12,15,18,21,24,27,30)
    result = a.diagnostic([regular]*4 + [late])
    assert result['quartets'] == 5 and result['compatible_if_equal_start'] == 1
    assert result['certified_common_cut_people'] is None
    assert a.diagnostic([regular]*4)['compatible_if_equal_start'] == 1
    shifted = [tuple(day + person * 45 for day in regular) for person in range(4)]
    assert a.diagnostic(shifted)['compatible_if_equal_start'] == 0
    # Same within-person information, incompatible cross-person decisions.
    assert {tuple(x - d[0] for x in d) for d in shifted} == {regular}


def test_relative_days_require_one_identity_and_unambiguous_units():
    body = '\t'.join(a.COLUMNS) + '\n1234567\tses-1\t#\t#\n' + ''.join(
        f'1234567\tses-{i}\t{3*(i-1)}\tdays\n' for i in range(2,11))
    key, offsets = a.schedule(body,'root/')
    assert offsets == tuple(range(0,30,3))
    assert key == a.inv.digest('root/sub-1234567/sub-1234567_sessions.tsv')
    for bad in (body.replace('days','hours',1),body.replace('1234567','0000000',1),
                body.replace('ses-2','ses-3'),body.replace('\t6\t','\t3\t'),
                body.replace('retest_duration','acq_time'),body.rsplit('\n',2)[0]):
        with pytest.raises(ValueError):
            a.schedule(bad,'root/')
