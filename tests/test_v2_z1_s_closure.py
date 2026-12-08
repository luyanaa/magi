"""Exact forward oracles and raw-level transport tests for Z1-S closure."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.zebrafish_v2_round import z1_p_preprocessing_causality as z1p
from experiments.zebrafish_v2_round import z1_s_closure_bounds as tight, z1_s_closure_dev as dev
from experiments.zebrafish_v2_round import z1_s_fault_audit as audit


def test_composed_norms_match_explicit_time_stack_and_terminal_product() -> None:
    phi = np.array([[[.3,0.],[.8,.2]], [[.5,1.1],[0.,.7]], [[.3,0.],[.6,.4]]])
    readout = np.array([[0.4,1.1]])
    src = (np.array([[0.1,0.4],[1.,.3]]), np.array([[0.0],[0.0]]), np.array([[0.2],[-1.0]]))
    forcing = tuple((mat,) for mat in src)
    n = tight.composed_norms(phi, readout, 0.5, forcing)
    for s in range(4):
        prod = np.eye(2)
        stacked = []
        for i in range(max(s,1), 4):
            if i > s:
                prod = phi[i-1] @ prod
            stacked.append(np.sqrt(0.5)*readout @ prod)
        explicit = np.concatenate(stacked)
        if s == 0:
            np.testing.assert_allclose(n.initial_energy,np.linalg.norm(explicit,2))
            np.testing.assert_allclose(n.initial_terminal,np.linalg.norm(prod,2))
        else:
            j = s-1
            np.testing.assert_allclose(n.composed_energy[j,0],np.linalg.norm(explicit @ src[j],2))
            np.testing.assert_allclose(n.composed_terminal[j,0],np.linalg.norm(prod @ src[j],2))
            assert n.composed_energy[j,0] <= n.split_energy[j,0]+1e-14
    assert n.composed_energy[-1,0] < n.split_energy[-1,0]


def test_hidden_task_direction_has_zero_cumulative_but_nonzero_terminal_bound() -> None:
    phi = np.repeat(np.diag([.5,.5])[None],2,axis=0)
    readout = np.array([[1.0,0.0]])
    source = np.array([[0.],[5.]])
    norms = tight.composed_norms(phi,readout,0.5,((source,),(source,)))
    old, new, ot, nt = tight.compare_path_bounds(norms,0.,np.ones((2,1)),0.,7.5,1e-12)
    assert old > 0 and new == 0 and ot == nt == 7.5
    with pytest.raises(AssertionError,match="failed to enclose"):
        tight.compare_path_bounds(norms,0.,np.ones((2,1)),0.1,7.5,1e-12)


def test_dense_ewma_snapshot_replays_from_strict_pre_window_history() -> None:
    raw = np.array([[10.,30.],[35.,16.],[8.,9.],[41.,20.],[4.,21.],[18.,22.]],dtype=np.float32)
    eta = z1p._ewma_weight(.5,180.)
    dense, baseline = dev.dense_ewma(raw,np.array([2,4]),eta)
    reference = z1p.preprocess_arm(raw,"causal_ewma",4)
    np.testing.assert_allclose(dense,reference,atol=1e-14)
    clipped, _ = dev.dense_ewma(raw[2:],np.empty(0,dtype=int),eta,baseline[0])
    np.testing.assert_array_equal(clipped,dense[2:])
    changed = raw.copy(); changed[2:] *= 5.
    _, changed_snapshot = dev.dense_ewma(changed,np.array([2]),eta)
    np.testing.assert_array_equal(changed_snapshot[0],baseline[0])


@pytest.mark.parametrize('fixed', [False,True])
def test_raw_hidden_mask_misses_and_uncommanded_values_do_not_change_state(fixed) -> None:
    ov = audit.OU(np.array([0.8]),np.array([[.2]]),np.array([[.7],[.5]]),np.ones(2))
    Q,R = np.linalg.qr(ov.white)
    model = dev.Model(ov,np.eye(1),np.zeros(2),np.ones(2),np.ones((1,1)),np.eye(1),Q,R,np.zeros((1,3,1)))
    raw = np.array([[[8.,21.],[9.,17.],[13.,23.],[16.,18.],[19.,22.],[17.,14.],[16.,25.]]])
    plan = np.array([[0],[1],[0]])
    arrivals = np.array([False,True,True])
    baseline = None if fixed else np.array([[11.,20.]])
    audit_result = dev._isolation(model,raw,baseline,0.25,plan,arrivals,2,2)
    assert audit_result['invariance_passes']==2 and audit_result['positive_control_pass']
    if not fixed:
        assert audit_result['offline_ewma_delivered_relative_fluorescence_delta_max'] > 0.5
    reader = dev.Reader(raw,model.center,model.scale,.25,baseline)
    initial = dev.prepare(model,reader,reader,2,2)
    packets = audit._operators(ov,ov,*initial.covariances,plan,arrivals,False)
    rolled = dev.play(model,initial,packets,4)
    assert rolled.residual < 1e-12 and np.isnan(rolled.received[0]).all()
    assert np.linalg.norm(rolled.gain[0]) > 0 and np.max(abs(rolled.prep[0])) == 0
    assert (np.max(abs(rolled.prep[1:])) == 0) == fixed


def test_probe_energy_and_absolute_error_agree_with_explicit_readout() -> None:
    ro = np.array([[1.,.4],[-1.,.8],[.6,-.5]])
    truth = np.arange(24,dtype=float).reshape(2,4,3)*.1
    m = SimpleNamespace(readout=ro, truth=truth)
    state = np.arange(16,dtype=float).reshape(4,2,2)*.15
    diff = np.flip(state,axis=0)*.15
    prep = diff*.3
    gain = diff*.9
    r = dev.Replay(state,diff,np.zeros((4,2,1)),gain,prep,np.zeros((2,4,2)),0.)
    score, windows = dev._metrics(r,dev.score_setup(m),dict(early_frames=2,dt_s=.5,recovery_rms=.1,recovery_streak=1))
    expected = np.square(state @ ro.T-truth.swapaxes(0,1))
    np.testing.assert_allclose(score['early_mse'],expected[:2].mean())
    np.testing.assert_allclose(score['full_mse'],expected.mean())
    np.testing.assert_allclose(windows, .5*np.square(diff @ ro.T).mean(axis=2).sum(axis=0))
    np.testing.assert_allclose(score['gain_injection'],.5*4*np.square(gain @ ro.T).mean())
    np.testing.assert_allclose(score['preprocessing_injection'],.5*4*np.square(prep @ ro.T).mean())
