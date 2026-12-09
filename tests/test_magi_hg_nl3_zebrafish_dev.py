"""NL3 runner discipline tests: pins, ledger ordering, seeds, decision logic.

These tests exercise the runner module structure and the pure decision/seed
logic without touching fish data.  Heavy execution-path correctness is covered
by the synthetic end-to-end fixture test, which builds a tiny chart space and
verifies the runner-facing evaluation functions compose correctly.
"""
from __future__ import annotations

import json

import numpy as np
import pytest


@pytest.fixture(scope='module')
def runner():
    import experiments.magi_hg_round.nl3_zebrafish_dev as dev
    return dev


@pytest.fixture(scope='module')
def proto():
    with open('results/magi_hg/nl3_zebrafish_generation_v1_protocol.json') as f:
        return json.load(f)


def test_protocol_pin_matches_sealed_file(runner, proto):
    from hashlib import sha256
    digest = sha256(open('results/magi_hg/nl3_zebrafish_generation_v1_protocol.json', 'rb').read()).hexdigest()
    assert runner.PROTOCOL['sha256'] == digest, 'pin sha must equal the sealed file digest at execution time'
    assert runner.PROTOCOL['path'] == 'results/magi_hg/nl3_zebrafish_generation_v1_protocol.json'


def test_arm_order_and_index(runner):
    import experiments.magi_hg_round.nl3_analysis as ana3
    assert ana3.ARMS == ('m0', 'm0h', 'm1', 'm2', 'm3', 'sp')
    assert [ana3.ARM_INDEX[a] for a in ana3.ARMS] == list(range(6))


def test_seed_determinism_and_separation():
    import experiments.magi_hg_round.nl3_generation as gen3
    a = gen3.rollout_rng(20261210, 0, 4, 0, 5164)
    b = gen3.rollout_rng(20261210, 0, 4, 0, 5164)
    assert np.array_equal(a.standard_normal(8), b.standard_normal(8))
    c = gen3.rollout_rng(20261210, 0, 4, 1, 5164)
    d = gen3.rollout_rng(20261210, 0, 4, 0, 5164)
    assert not np.array_equal(c.standard_normal(8), d.standard_normal(8))
    e = gen3.rollout_rng(20261210, 1, 4, 0, 5164)
    f = gen3.rollout_rng(20261210, 0, 4, 0, 5164)
    assert not np.array_equal(e.standard_normal(8), f.standard_normal(8))


def test_generation_origins_match_nl1_rule(proto):
    import experiments.magi_hg_round.nl3_generation as gen3
    origins = gen3.generation_origins(proto)
    info = proto['information']
    first = info['first_eligible_generation_origin']
    stop = info['score_frames'][1]
    grid = np.arange(first, stop - 55, 55)
    expected = grid[np.linspace(0, len(grid) - 1, 16, dtype=int)]
    assert np.array_equal(origins, expected)
    # non-overlapping 55-frame windows inside the score phase
    assert origins.min() >= first
    assert origins.max() + 55 < stop + 1


def test_evenly_spaced_origins():
    import experiments.magi_hg_round.nl3_generation as gen3
    a = gen3.evenly_spaced_origins(5160, 7480, 64)
    assert len(a) == 64
    assert a[0] == 5160 and a[-1] == 7480
    assert len(np.unique(a)) == len(a)
    b = gen3.evenly_spaced_origins(5160, 7350, 32)
    assert len(b) == 32 and b[0] == 5160 and b[-1] == 7350


def test_scored_origins_bitwise_nl2_rule(proto):
    import experiments.magi_hg_round.nl3_analysis as ana3
    import experiments.magi_hg_round.nl2_analysis as ana2
    nl2 = json.load(open('results/magi_hg/nl2_zebrafish_observation_closure_v1_protocol.json'))
    o3 = ana3.scored_origins_rel(proto, 'score')
    o2 = ana2.scored_origins_rel(nl2, 'score')
    assert np.array_equal(o3, o2), 'NL3 score origin set must be bitwise identical to NL2'


def test_multistep_origins(proto):
    import experiments.magi_hg_round.nl3_analysis as ana3
    o = ana3.multistep_origins_rel(proto)
    score_start = proto['information']['score_frames'][0]
    assert o[0] == 5160 - score_start
    assert o[-1] == 7543 - score_start
    assert len(o) == 2384
    # h=16 stays inside the phase for every origin
    assert o[-1] + 16 < proto['information']['score_frames'][1] - score_start


def test_runner_has_required_structure(runner):
    for name in ('PROTOCOL', 'TESTS', 'SOURCES', 'code_digests', 'runtime_identity', 'main'):
        assert hasattr(runner, name), f'runner missing {name}'
    assert 'test_magi_hg_nl3_statespace.py' in str(runner.TESTS)
    assert 'test_magi_hg_nl3_generation.py' in str(runner.TESTS)
    assert 'test_magi_hg_nl3_zebrafish_dev.py' in str(runner.TESTS)


def test_sources_cover_nl3_modules(runner):
    for needle in ('nl3_statespace.py', 'nl3_analysis.py', 'nl3_generation.py'):
        assert any(needle in s for s in runner.SOURCES), f'{needle} missing from SOURCES pin list'
